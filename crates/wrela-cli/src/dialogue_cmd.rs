//! Thin pure-I/O TCB CLI, REPL, and HTTP/SSE backend (`wrela dialogue`) driving
//! ONLY compiled, Lean-verified `.Wrela` cartridges directly through generic
//! `WrelaHost` (Wasmtime) + generic `WrelaGpuSession` (`wgpu` Metal/Vulkan WGSL):
//!
//! 1. `cartridges/showcase/NorthlightLiving.Wrela` (`10/10` proved conservation laws)
//! 2. `cartridges/std/byte_latent_mind.Wrela` (`3/3` proved conservation laws,
//!    4-clock `ByteLatentMindWorld` with strict `BlanketScope` Stone-Wall isolation)
//!
//! Permanent TCB-Only Rust Lock (`AGENTS.md` Principle 2):
//! - ZERO `wrela_host::real_mind::*` imports
//! - ZERO `wrela_host::dialogue_channel::*` imports
//! - Shared compiled WMIND04 dispatcher, with no separate host mind dynamics
//! - ZERO floating-point arithmetic
//! - ZERO Rust physics, raycasting, acoustic attenuation, neural forward/backward/update,
//!   KBank/MCTS, or lexicon simulation — ALL dynamics run strictly inside the compiled
//!   `.Wrela` Wasm32 + WGSL kernels with `0-LSB` cross-backend parity verified every tick.

use std::fs;
use std::io::{self, BufRead, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use crate::inspect::{AlcovePose, AlcoveWorker};

use wrela_flash::chunk_pager::{ChunkCoord, ChunkPager, CHUNK_SIDE};
use wrela_flash::gutenberg_pack::{
    pack_curriculum_to_cold_bank, starter_curriculum_corpus, CurriculumManifest, CurriculumStage,
    LibraryAccessPolicy, LibraryPager, SEALED_EVAL_ZONE,
};
use wrela_flash::{OpfsMemorySlabStore, FLASH_SLAB_MIN_BYTES};
use wrela_gpu::mind_gpu::{
    generate_compiled_paid_reply_observed, run_compiled_mup_sleep_step,
    verify_compiled_paid_reply_profile, CompiledReplyObservation,
    ParADGpuTrainer,
    ParADWasmRunner, WrelaComputeBackend, WrelaTrunkMomenta,
};
use wrela_gpu::{validate_wgsl_zero_float, GpuContext, WrelaGpuSession};
use wrela_host::wmind04_io::{
    decode_wmind04_slabs, encode_wmind04_slabs, init_wmind04_tabula_rasa, save_wmind04_slabs_atomic,
    Wmind04Checkpoint, Wmind04Config,
};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};
use wrela_tune::world::World;
use wrela_web::dialogue_server::{
    AcousticArrivalDto, AlcoveExtent, AlcoveFramePoll, ApiError, ByteLatentTelemetryDto, ChatterRequest, ChatterResponse,
    CheckpointRequest, CheckpointResponse, ChessActionResponse, ChessCapturedPieceDto,
    ChessRequest, ChessResidentViewDto, ChessStateDto, ChunkPagerSummaryDto,
    DialogueSessionBackend, DialogueSessionServer, EnergyLedgerDto, LibraryCatalogDto,
    LibraryE4ReceiptDto, LibraryReadRequest, LibraryReadResponse, LibraryResidentReadDto,
    LibraryVolumeDto, LookRequest, LookResponse, MoveRequest,
    MoveResponse, NorthlightLiveSnapshotDto, PointRequest, PointResponse, PointingHitDto,
    ReceivedTokenDto, ResidentCheckpointSummaryDto, ResidentExchangeDto, ResidentPublicStateDto,
    ResidentTalkOutcomeDto, ScrollRequest, ScrollResponse, ScrollShelfSummaryDto, SessionStateDto,
    SleepReportDto, SleepRequest, SleepResponse, TalkRequest, TalkResponse, TokenDto,
    ValleyActionRequest, ValleyActionResponse, ValleyAgentSnapshotDto, ValleySiteSnapshotDto,
    VillageInfoDto, VillageZoneDto, VisitorReplyDisposition,
    DIR_Q14_ONE,
};

const DEFAULT_THETA_CHUNK_Q12: i32 = 10_240;
const RESIDENT_NAMES: [&str; 3] = ["hearth_keeper", "mill_observer", "alcove_archivist"];
const RESIDENT_FILENAMES: [&str; 3] = [
    "resident_0_hearth.wmind",
    "resident_1_terrace.wmind",
    "resident_2_alcove.wmind",
];
const RESIDENT_ALT_FILENAMES: [&str; 3] = ["vesper.wmind", "lumen.wmind", "cairn.wmind"];
const RESIDENT_ZONES: [(&str, &str); 3] = [
    ("hearth", "Open Study Hearth"),
    ("terrace", "Mill & Riverbank Terrace"),
    ("alcove", "Library Alcove (Behind Stone Partition)"),
];

const PARAD_CARTRIDGE_WRELA: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;
import "std/byte_latent_mind.Wrela" as ByteLatentMind;

world ParADDialogueWorld {
  clock fast = @1x;
  index Agent = fin(8);

  field h[Agent] : i32 = 0 @mind;
  field u[Agent] : i32 = 16 @mind;

  dynamics policy @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent {
      shear h[a] += clamp(u[a], 0, 32767);
    }
  }

  probe loss_probe { reduce(+, 0, for a: Agent => h[a]); }
}
"#;

/// Generic compiled `.Wrela` cartridge bundle (Wasm32 + zero-float WGSL + ABI manifest).
#[derive(Clone)]
pub struct CompiledWrelaCartridge {
    pub name: String,
    linked_artifact: Arc<[u8]>,
    pub abi_json: serde_json::Value,
    pub wasm_bytes: Vec<u8>,
    pub wasm_meta: serde_json::Value,
    pub wgsl_source: String,
    pub wgsl_meta: serde_json::Value,
    pub wgsl_sram_bytes: u32,
    pub init_state: Vec<u8>,
    pub certified_integer_laws: usize,
}

impl CompiledWrelaCartridge {
    pub fn compile_path(worker: &mut OracleWorker, path: &Path) -> Result<Self, String> {
        let src = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let linked = worker
            .link_file(path, &src)
            .map_err(|e| format!("link {}: {e}", path.display()))?;
        if !linked.accepted {
            return Err(format!("link {} rejected: {}", path.display(), linked.metadata));
        }
        let abi_rep = worker
            .request(Operation::Inspect, &linked.artifact, "abi")
            .map_err(|e| format!("inspect abi {}: {e}", path.display()))?;
        if !abi_rep.accepted {
            return Err(format!("abi {} failed: {}", path.display(), abi_rep.metadata));
        }
        let wasm_rep = worker
            .request(Operation::Inspect, &linked.artifact, "wasm")
            .map_err(|e| format!("inspect wasm {}: {e}", path.display()))?;
        if !wasm_rep.accepted {
            return Err(format!("wasm {} failed: {}", path.display(), wasm_rep.metadata));
        }
        let wgsl_rep = worker
            .request(Operation::Inspect, &linked.artifact, "wgsl")
            .map_err(|e| format!("inspect wgsl {}: {e}", path.display()))?;
        if !wgsl_rep.accepted {
            return Err(format!("wgsl {} failed: {}", path.display(), wgsl_rep.metadata));
        }
        let wgsl_source = String::from_utf8(wgsl_rep.artifact)
            .map_err(|e| format!("wgsl utf8 {}: {e}", path.display()))?;
        let audit = validate_wgsl_zero_float(&wgsl_source)
            .map_err(|e| format!("naga zero-float audit {}: {e}", path.display()))?;
        if audit.workgroup_shared_bytes > 16_384 {
            return Err(format!(
                "{} WGSL SRAM {} B exceeds 16,384 B cap",
                path.display(),
                audit.workgroup_shared_bytes
            ));
        }
        let law_rep = worker
            .request(Operation::Inspect, &linked.artifact, "laws")
            .map_err(|e| format!("inspect laws {}: {e}", path.display()))?;
        if !law_rep.accepted {
            return Err(format!("law inspection {} rejected: {}", path.display(), law_rep.metadata));
        }
        let certified_integer_laws = law_rep.metadata["laws"].as_array()
            .ok_or_else(|| format!("missing law receipts for {}", path.display()))?
            .iter()
            .filter(|law| law["proved"] == true && law["integerConservation"] == true)
            .count();
        let init_state = World::load_checked(worker, &linked.artifact)
            .map_err(|e| format!("World::load_checked {}: {e}", path.display()))?
            .state()
            .to_vec();
        Ok(Self {
            name: path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("cartridge.Wrela")
                .to_string(),
            linked_artifact: linked.artifact.into(),
            abi_json: abi_rep.metadata,
            wasm_bytes: wasm_rep.artifact,
            wasm_meta: wasm_rep.metadata,
            wgsl_source,
            wgsl_meta: wgsl_rep.metadata,
            wgsl_sram_bytes: audit.workgroup_shared_bytes,
            init_state,
            certified_integer_laws,
        })
    }

    pub fn spawn_vm(&self) -> Result<WrelaInstance, String> {
        let manifest = CartridgeManifest::parse(&self.abi_json)
            .map_err(|e| format!("parse manifest {}: {e}", self.name))?;
        let mut vm = WrelaHost::with_layout(manifest.layout().into())
            .map_err(|e| format!("WrelaHost {}: {e}", self.name))?
            .instantiate_cartridge(&self.wasm_bytes, &self.wasm_meta, manifest)
            .map_err(|e| format!("instantiate {}: {e}", self.name))?;
        vm.state_mut().copy_from_slice(&self.init_state);
        Ok(vm)
    }

    pub fn spawn_gpu(&self, ctx: &GpuContext) -> Result<WrelaGpuSession, String> {
        let manifest = CartridgeManifest::parse(&self.abi_json)
            .map_err(|e| format!("parse manifest {}: {e}", self.name))?;
        WrelaGpuSession::new(ctx.clone(), &self.wgsl_source, &self.wgsl_meta, manifest)
            .map_err(|e| format!("WrelaGpuSession {}: {e}", self.name))
    }
}

/// Pair of compiled checked `.Wrela` cartridges + Lean-compiled `ParADCode.lean`
/// WGSL/Wasm compute kernels for live `wrela dialogue`.
#[derive(Clone)]
pub struct CompiledNorthlightBundle {
    pub world: CompiledWrelaCartridge,
    pub mind: CompiledWrelaCartridge,
    pub parad_wgsl: String,
    pub parad_wasm: Vec<u8>,
}

impl CompiledNorthlightBundle {
    pub fn compile(oracle_bin: Option<&Path>) -> Result<Self, String> {
        let mut worker = spawn_oracle_worker(oracle_bin)?;
        let world_path = resolve_cartridge_path("cartridges/showcase/NorthlightLiving.Wrela");
        let mind_path = resolve_cartridge_path("cartridges/std/byte_latent_mind.Wrela");
        let anchor_path = resolve_cartridge_path("cartridges/showcase/EmbodiedFrontier.Wrela");
        let world = CompiledWrelaCartridge::compile_path(&mut worker, &world_path)?;
        let mind = CompiledWrelaCartridge::compile_path(&mut worker, &mind_path)?;
        let linked = worker
            .link_file(&anchor_path, PARAD_CARTRIDGE_WRELA.as_bytes())
            .map_err(|e| format!("link ParADDialogueWorld: {e}"))?;
        if !linked.accepted {
            return Err(format!("link ParADDialogueWorld rejected: {}", linked.metadata));
        }
        let wgsl_rep = worker
            .request(Operation::Inspect, &linked.artifact, "parad:wgsl:Agent:loss_probe:4")
            .map_err(|e| format!("parad:wgsl: {e}"))?;
        if !wgsl_rep.accepted {
            return Err(format!("parad:wgsl rejected: {}", wgsl_rep.metadata));
        }
        let parad_wgsl = String::from_utf8(wgsl_rep.artifact)
            .map_err(|e| format!("parad wgsl utf8: {e}"))?;
        let wasm_rep = worker
            .request(Operation::Inspect, &linked.artifact, "parad:wasm:Agent:loss_probe:4")
            .map_err(|e| format!("parad:wasm: {e}"))?;
        if !wasm_rep.accepted {
            return Err(format!("parad:wasm rejected: {}", wasm_rep.metadata));
        }
        Ok(Self {
            world,
            mind,
            parad_wgsl,
            parad_wasm: wasm_rep.artifact,
        })
    }
}

/// Pure-I/O TCB session backend driving compiled `NorthlightLiving.Wrela` and
/// Lean-compiled `ParAD` `WMIND04` minds
/// through generic Wasmtime + generic `wgpu` WGSL.
pub struct NorthlightWrelaBackend {
    world_vm: WrelaInstance,
    alcove_observer: Option<AlcoveWorker>,
    world_linked: Arc<[u8]>,
    world_gpu: Option<WrelaGpuSession>,
    compute_backend: WrelaComputeBackend,
    wmind_residents: Vec<Wmind04Checkpoint>,
    wmind_momenta: Vec<WrelaTrunkMomenta>,
    wmind_loaded_from_disk: Vec<bool>,
    wmind_last_bytes: Vec<usize>,
    wmind_sleep_cycles: Vec<u64>,
    wmind_teach_turns: Vec<usize>,
    lived_ring: Vec<Vec<HeardEpisode>>,
    // Transport cursor only. Retain one complete physical receipt per ABI row.
    lived_next: [usize; 3],
    gpu_adapter_name: Option<String>,
    gpu_steps_verified_0lsb: u64,
    wall_present: bool,
    soundproof_wall: bool,
    human_pos_mm: [i32; 3],
    human_look_q14: [i32; 3],
    last_chess_move_notation: Option<String>,
    checkpoint_dir: Option<PathBuf>,
    chunk_pager: ChunkPager,
    chunk_pager_initial_mass: u64,
    chunk_pager_mined_voxels: u64,
    chunk_pager_collapsed_voxels: u64,
    chunk_pager_last_mineral: Option<String>,
    library_manifest: CurriculumManifest,
    library_store: OpfsMemorySlabStore,
    library_pager: LibraryPager,
    recent_exchanges: Vec<ResidentExchangeDto>,
    // Installed only for the isolated loopback `dialogue --check` server.
    local_reply_check: Option<Arc<Mutex<Option<LocalReplyCheck>>>>,
}

#[derive(Clone, Copy)]
struct ResidentLocation {
    cell: [i32; 2],
    site: Option<u8>,
}

impl ResidentLocation {
    fn read(vm: &WrelaInstance, owner: usize) -> Result<Self, String> {
        let site: i32 = vm.read_field("agent_site_id", owner)?;
        let site = match site {
            -1 => None,
            0..=15 => Some(site as u8),
            _ => return Err(format!("invalid checked resident site {site}")),
        };
        Ok(Self {
            cell: [
                vm.read_field("obs_cell_x", owner)?,
                vm.read_field("obs_cell_z", owner)?,
            ],
            site,
        })
    }
}

/// A read-only loan of the frame accepted by one transport dispatch.
/// It cannot survive a second mutable step, and is not actuation authority.
struct CommittedResidentStep<'frame> {
    vm: &'frame WrelaInstance,
    owner: usize,
    requested: i32,
}

impl CommittedResidentStep<'_> {
    fn location(&self) -> Result<ResidentLocation, String> {
        ResidentLocation::read(self.vm, self.owner)
    }

    fn paid(&self) -> Result<bool, String> {
        Ok(self.vm.read_field::<i32>("Teleop__paid", self.owner)? == self.requested)
    }

    fn site_word(&self, field: &str, site: u8) -> Result<i32, String> {
        self.vm.read_field(field, usize::from(site))
    }

    fn placed_weir(&self, site: u8) -> Result<bool, String> {
        Ok(self.paid()?
            && self.location()?.site == Some(site)
            && self.site_word("weir_applied_actor_v1", site)? == (self.owner + 1) as i32
            && self.site_word("weir_applied_rock_v1", site)? == 1)
    }

    fn stoked(&self, site: u8, previous_damper: i32) -> Result<bool, String> {
        Ok(self.paid()?
            && self.location()?.site == Some(site)
            && (self.site_word("pending_stoke_mj", site)? > 0
                || self.site_word("air_damper", site)? != previous_damper))
    }
}

// Local sensor transport only. Overhearing a byte allows replay, not
// using its episode as the prompt for visitor-initiated chatter.
#[derive(Clone, Debug, PartialEq, Eq)]
struct HeardEpisode {
    bytes: Vec<u8>,
    chatter_cue: bool,
}

#[derive(Default)]
struct ResidentSpeechReceipt {
    visitor_bytes: Vec<u8>,
    visitor_tokens: Vec<TokenDto>,
    peer_bytes: Vec<u8>,
    jointly_heard_bytes: Vec<u8>,
    peer_distance_mm: i64,
    peer_wall_permille: u32,
    peer_energy_uj: u64,
    cost_mj: u64,
    paid_pulses: usize,
    rejected: bool,
}

#[derive(Debug, serde::Serialize)]
struct LocalReplyCheck {
    visitor_emitted_pulses: usize,
    resident_decoded_pulses: usize,
    evaluated_drafts: usize,
    displayable_drafts: usize,
    drafts_stopped_at_end_marker: usize,
    resident_paid_reply_pulses: usize,
    visitor_decoded_reply_pulses: usize,
    status: &'static str,
}

impl LocalReplyCheck {
    fn observe(
        visitor_emitted: usize,
        resident_decoded: usize,
        drafts: &CompiledReplyObservation,
        reply: &ResidentSpeechReceipt,
    ) -> Self {
        let status = if !reply.visitor_tokens.is_empty() {
            "reply_received"
        } else if resident_decoded == 0 {
            "visitor_input_not_decoded"
        } else if drafts.displayable_drafts == 0 {
            "no_displayable_draft"
        } else if reply.rejected && reply.paid_pulses == 0 {
            "no_affordable_reply_pulse"
        } else {
            "paid_reply_not_decoded"
        };
        Self {
            visitor_emitted_pulses: visitor_emitted,
            resident_decoded_pulses: resident_decoded,
            evaluated_drafts: drafts.evaluated_drafts,
            displayable_drafts: drafts.displayable_drafts,
            drafts_stopped_at_end_marker: drafts.stopped_drafts,
            resident_paid_reply_pulses: reply.paid_pulses,
            visitor_decoded_reply_pulses: reply.visitor_tokens.len(),
            status,
        }
    }
}

impl NorthlightWrelaBackend {
    pub fn new(
        bundle: &CompiledNorthlightBundle,
        use_gpu: bool,
        checkpoint_dir: Option<PathBuf>,
    ) -> Result<Self, String> {
        Self::new_with_mind_path(bundle, use_gpu, checkpoint_dir, None)
    }

    pub fn new_with_mind_path(
        bundle: &CompiledNorthlightBundle,
        use_gpu: bool,
        checkpoint_dir: Option<PathBuf>,
        mind_path: Option<&Path>,
    ) -> Result<Self, String> {
        let world_vm = bundle.world.spawn_vm()?;
        let (world_gpu, mut compute_backend, gpu_adapter_name) = if use_gpu {
            let ctx = GpuContext::acquire().map_err(|e| format!("acquire GPU context: {e}"))?;
            let adapter = ctx.info.name.clone();
            let wg = bundle.world.spawn_gpu(&ctx)?;
            let trainer = ParADGpuTrainer::new(ctx, &bundle.parad_wgsl)
                .map_err(|e| format!("ParADGpuTrainer::new: {e}"))?;
            (Some(wg), WrelaComputeBackend::Gpu(trainer), Some(adapter))
        } else {
            let runner = ParADWasmRunner::new(&bundle.parad_wasm)
                .map_err(|e| format!("ParADWasmRunner::new: {e}"))?;
            (None, WrelaComputeBackend::Wasm(runner), None)
        };

        verify_compiled_paid_reply_profile(&mut compute_backend)
            .map_err(|e| format!("Northlight requires the checked whole-origin speech profile: {e}"))?;

        let mut wmind_residents = Vec::with_capacity(3);
        let mut wmind_momenta = Vec::with_capacity(3);
        let mut wmind_loaded_from_disk = vec![false; 3];
        let mut wmind_last_bytes = vec![0usize; 3];
        for (idx, name) in RESIDENT_NAMES.iter().enumerate() {
            let candidate_path: Option<PathBuf> = if let Some(mp) = mind_path {
                if mp.is_file() {
                    if idx == 0 {
                        Some(mp.to_path_buf())
                    } else {
                        None
                    }
                } else if mp.is_dir() {
                    find_resident_wmind_in_dir(mp, idx)
                } else {
                    return Err(format!("--mind path does not exist: {}", mp.display()));
                }
            } else if let Some(dir) = checkpoint_dir.as_deref() {
                find_resident_wmind_in_dir(dir, idx)
            } else {
                None
            };
            let ckpt = if let Some(p) = candidate_path {
                let (loaded, bytes) = read_resident_file(&p, idx)?;
                wmind_loaded_from_disk[idx] = true;
                wmind_last_bytes[idx] = bytes;
                loaded
            } else {
                let cfg = Wmind04Config::scale_default(2026 + idx as u64, DEFAULT_THETA_CHUNK_Q12);
                init_wmind04_tabula_rasa(idx as u32, name, cfg)
            };
            wmind_momenta.push(WrelaTrunkMomenta::zeros_for(&ckpt));
            wmind_residents.push(ckpt);
        }

        let mut chunk_pager = ChunkPager::new(0x4E4C_2026_0001, 1024);
        let root_coord = ChunkCoord::new(0, 0, 0, 0);
        chunk_pager
            .ensure_resident(root_coord)
            .map_err(|e| format!("ChunkPager ensure_resident: {e:?}"))?;
        let chunk_pager_initial_mass = chunk_pager.global_ledger().total_matter_mass();

        let corpus = starter_curriculum_corpus();
        let mut library_store = OpfsMemorySlabStore::default();
        let (library_catalog, library_manifest) =
            pack_curriculum_to_cold_bank(&corpus, &mut library_store, FLASH_SLAB_MIN_BYTES)
                .map_err(|e| format!("pack starter 3D library: {e:?}"))?;
        let library_pager = LibraryPager::new(library_catalog, LibraryAccessPolicy::default())
            .map_err(|e| format!("LibraryPager::new: {e:?}"))?;

        let mut me = Self {
            world_vm,
            alcove_observer: None,
            world_linked: Arc::clone(&bundle.world.linked_artifact),
            world_gpu,
            compute_backend,
            wmind_residents,
            wmind_momenta,
            wmind_loaded_from_disk,
            wmind_last_bytes,
            wmind_sleep_cycles: vec![0; 3],
            wmind_teach_turns: vec![0; 3],
            lived_ring: vec![Vec::new(); 3],
            lived_next: [0; 3],
            gpu_adapter_name,
            gpu_steps_verified_0lsb: 0,
            wall_present: true,
            soundproof_wall: false,
            human_pos_mm: [0; 3], // Filled from the checked initialization frame below.
            human_look_q14: [0, 0, DIR_Q14_ONE],
            last_chess_move_notation: None,
            checkpoint_dir,
            chunk_pager,
            chunk_pager_initial_mass,
            chunk_pager_mined_voxels: 0,
            chunk_pager_collapsed_voxels: 0,
            chunk_pager_last_mineral: None,
            library_manifest,
            library_store,
            library_pager,
            recent_exchanges: Vec::new(),
            local_reply_check: None,
        };
        // Tick 0 initializes the 32 carved Study chess pieces inside NorthlightLiving.Wrela.
        me.step_world([0, 0, 0], 0, 0, 0, 0)?;
        me.human_pos_mm = me.committed_visitor_position()?;
        Ok(me)
    }

    /// Open a separate optional observer; the live simulation never waits on it.
    pub fn enable_alcove_observer(
        &mut self,
        oracle_bin: Option<&Path>,
    ) -> Result<(), String> {
        self.enable_alcove_profile(oracle_bin, AlcoveExtent::Standard)
    }

    fn enable_alcove_profile(
        &mut self,
        oracle_bin: Option<&Path>,
        extent: AlcoveExtent,
    ) -> Result<(), String> {
        if self.alcove_observer.is_some() {
            return Err("live Alcove observer is already running".into());
        }
        let oracle = OracleClient::discover(oracle_bin).map_err(|e| e.to_string())?;
        self.alcove_observer = Some(AlcoveWorker::new(oracle, Arc::clone(&self.world_linked), extent)
            .map_err(|e| e.to_string())?);
        Ok(())
    }

    /// Opt in to a physically soundproof Alcove. Ordinary stone still
    /// attenuates rather than mutes speech.
    pub fn with_soundproof_wall(mut self, soundproof: bool) -> Self {
        self.soundproof_wall = soundproof;
        self
    }

    pub fn gpu_adapter_name(&self) -> Option<&str> {
        self.gpu_adapter_name.as_deref()
    }

    pub fn gpu_steps_verified_0lsb(&self) -> u64 {
        self.gpu_steps_verified_0lsb
    }

    pub fn world_state_hash(&self) -> u64 {
        fnv1a64(self.world_vm.state())
    }

    fn pack_valley_cfg(&self, extra_flags: i32) -> i32 {
        i32::from(self.wall_present) | (i32::from(self.soundproof_wall) << 1) | extra_flags
    }

    fn step_world(
        &mut self,
        agent_cmds: [i32; 3],
        payload: i32,
        chess_cmd: i32,
        library_cmd: i32,
        extra_cfg: i32,
    ) -> Result<(), String> {
        self.step_world_with_visitor(agent_cmds, payload, chess_cmd, library_cmd, extra_cfg, 0)
    }

    fn step_world_with_visitor(
        &mut self,
        agent_cmds: [i32; 3],
        payload: i32,
        chess_cmd: i32,
        library_cmd: i32,
        extra_cfg: i32,
        speech_word: i32,
    ) -> Result<(), String> {
        self.world_transaction(|world| {
            world.try_world_frame(agent_cmds, payload, chess_cmd, library_cmd, extra_cfg, speech_word)
        })
    }

    fn committed_visitor_position(&self) -> Result<[i32; 3], String> {
        Ok([
            self.world_vm.read_field("visitor_pose_x_mm_v1", 0)?,
            self.world_vm.read_field("visitor_pose_y_mm_v1", 0)?,
            self.world_vm.read_field("visitor_pose_z_mm_v1", 0)?,
        ])
    }

    fn world_transaction<T, E>(&mut self, run: impl FnOnce(&mut Self) -> Result<T, E>) -> Result<T, E> {
        // Commit one world frame atomically. An enqueue rejection, Wasm trap,
        // device failure, mismatch or ledger error cannot leave a receipt or
        // half frame available to the next request.
        let previous_state = self.world_vm.state().to_vec();
        let previous_input = self.world_vm.input().to_vec();
        let previous_output = self.world_vm.output().to_vec();
        let previous_verified = self.gpu_steps_verified_0lsb;
        let result = run(self);
        if result.is_err() {
            // The GPU receives all three authoritative buffers before every dispatch.
            self.gpu_steps_verified_0lsb = previous_verified;
            self.world_vm.state_mut().copy_from_slice(&previous_state);
            self.world_vm.input_mut().copy_from_slice(&previous_input);
            self.world_vm.output_mut().copy_from_slice(&previous_output);
        }
        result
    }

    fn enqueue_words(&mut self, inputs: &[(&str, i32)]) -> Result<(), String> {
        for &(channel, word) in inputs {
            if !self.world_vm.push_channel(channel, &word.to_le_bytes())
                .map_err(|err| format!("push {channel}: {err}"))?
            {
                return Err(format!("input channel {channel} full"));
            }
        }
        Ok(())
    }

    fn try_world_frame(
        &mut self,
        agent_cmds: [i32; 3],
        payload: i32,
        chess_cmd: i32,
        library_cmd: i32,
        extra_cfg: i32,
        speech_word: i32,
    ) -> Result<(), String> {
        let cfg = self.pack_valley_cfg(extra_cfg);
        let [x, y, z] = self.committed_visitor_position()?;
        let inputs = [
            ("valley_cfg", cfg),
            ("agent_cmd0", agent_cmds[0]),
            ("agent_cmd1", agent_cmds[1]),
            ("agent_cmd2", agent_cmds[2]),
            ("shared_payload", payload),
            ("chess_cmd", chess_cmd),
            ("library_cmd", library_cmd),
            ("visitor_speech_v1", speech_word),
            ("visitor_speech_x_mm_v1", x),
            ("visitor_speech_y_mm_v1", y),
            ("visitor_speech_z_mm_v1", z),
        ];
        self.enqueue_words(&inputs)?;

        if let Some(gpu) = self.world_gpu.as_mut() {
            gpu.write_frame(
                self.world_vm.state(),
                self.world_vm.input(),
                self.world_vm.output(),
            )
            .map_err(|e| format!("world gpu.write_frame: {e}"))?;
            self.world_vm
                .step_v2(200_000_000)
                .map_err(|e| format!("world step_v2: {e}"))?;
            gpu.run(1);
            let gpu_state = gpu
                .read_state()
                .map_err(|e| format!("world gpu.read_state: {e}"))?;
            if gpu_state.as_slice() != self.world_vm.state() {
                return Err("0-LSB divergence on NorthlightLiving.Wrela (GPU != Wasmtime)".into());
            }
        } else {
            self.world_vm
                .step_v2(200_000_000)
                .map_err(|e| format!("world step_v2: {e}"))?;
        }
        verify_northlight_conservation(&self.world_vm)?;
        if self.world_gpu.is_some() {
            self.gpu_steps_verified_0lsb += 1;
        }
        Ok(())
    }

    fn speak_resident(
        &mut self,
        speaker: usize,
        peer: Option<usize>,
        bytes: &[u8],
        journal: bool,
    ) -> Result<ResidentSpeechReceipt, ApiError> {
        let mut receipt = ResidentSpeechReceipt::default();
        let mut opened = [false; 3];
        for (pos, byte) in bytes.iter().copied().enumerate() {
            let mut cmds = [0; 3];
            cmds[speaker] = 6;
            self.step_world_with_visitor(cmds, i32::from(byte), 0, 0, 0, -1)
                .map_err(ApiError::BadRequest)?;
            if self.world_receipt("agent_spoke_ok", speaker)? == 0 {
                receipt.rejected = true;
                break;
            }
            receipt.paid_pulses += 1;
            receipt.cost_mj += u64::try_from(self.world_receipt("pending_r_spent", speaker)?)
                .map_err(|_| ApiError::BadRequest("invalid resident debit receipt".into()))?;
            let visitor = speech_receipt_byte(self.world_receipt("visitor_heard_byte_v1", 0)?)?;
            if let Some(observed) = visitor {
                receipt.visitor_bytes.push(observed);
                receipt.visitor_tokens.push(speech_byte_token(
                    (pos + 1) as u32, observed, self.world_receipt("pending_r_rad", speaker)?,
                ));
            }
            // Only one emitter can transact here. Capture *this* paid
            // frame for every actual receiver, not just the named peer.
            // Never reconstruct a private arrival from the public echo.
            for (listener, started) in opened.iter_mut().enumerate() {
                if listener == speaker {
                    continue;
                }
                let Some(observed) = speech_receipt_byte(self.world_receipt("obs_peer_byte_v1", listener)?)? else {
                    continue;
                };
                if journal {
                    self.record_arrival(listener, observed, !*started, peer == Some(listener));
                    *started = true;
                }
                if let Some(peer) = peer.filter(|&p| p == listener) {
                    receipt.peer_bytes.push(observed);
                    if visitor == Some(observed) {
                        receipt.jointly_heard_bytes.push(observed);
                        receipt.peer_distance_mm = i64::from(self.world_receipt("peer_dist_dm", peer)?) * 100;
                        receipt.peer_wall_permille = self.world_receipt("peer_wall_trans", peer)? as u32;
                        receipt.peer_energy_uj = self.world_receipt("obs_peer_recv_uj", peer)? as u64;
                    }
                }
            }
        }
        Ok(receipt)
    }

    // One episode per receiving owner and utterance, opened on that
    // owner's first decoded pulse. Record committed prefixes immediately:
    // later emission or inference failure cannot erase an earlier arrival.
    fn record_arrival(&mut self, resident: usize, observed: u8, first: bool, chatter_cue: bool) {
        let ring = &mut self.lived_ring[resident];
        if first {
            if ring.len() >= 64 {
                ring.remove(0);
                self.lived_next[resident] = self.lived_next[resident].saturating_sub(1);
            }
            ring.push(HeardEpisode { bytes: Vec::new(), chatter_cue });
        }
        ring.last_mut().expect("first decoded pulse opens episode").bytes.push(observed);
    }

    fn draft_for(&mut self, resident: usize, heard: &[u8], tick: u64) -> Result<CompiledReplyObservation, ApiError> {
        let seed = resident_reply_seed(tick, resident);
        generate_compiled_paid_reply_observed(
            &mut self.compute_backend, &self.wmind_residents[resident], heard, 24, 4, seed,
        )
        .map_err(|e| ApiError::BadRequest(format!("compiled boltzmann reply: {e}")))
    }

    fn scroll_summary(&self) -> Result<ScrollShelfSummaryDto, ApiError> {
        Ok(ScrollShelfSummaryDto {
            slot_count: 1,
            occupied_slots: u32::from(self.world_receipt("scroll_word", 0)? != 0),
            last_event: format!("intact={}", self.world_receipt("scroll_intact", 0)? != 0),
        })
    }

    fn world_receipt(&self, field: &str, index: usize) -> Result<i32, ApiError> {
        self.world_vm.read_field::<i32>(field, index)
            .map_err(ApiError::BadRequest)
    }

    fn current_tick(&self) -> u64 {
        self.world_vm.read_field::<i32>("world_tick", 0).unwrap_or(0).max(0) as u64
    }

    fn human_ledger_dto(&self) -> EnergyLedgerDto {
        let avail = self.world_vm.read_field::<i32>("human_energy_mj", 0).unwrap_or(0).max(0) as u64;
        let resv = self.world_vm.read_field::<i32>("human_reserve_mj", 0).unwrap_or(0).max(0) as u64;
        let heat = self.world_vm.read_field::<i32>("human_heat_mj", 0).unwrap_or(0).max(0) as u64;
        let ac = self.world_vm.read_field::<i32>("human_acoustic_mj", 0).unwrap_or(0).max(0) as u64;
        let spent = heat + ac;
        let drift = (avail + resv + spent) as i64 - 20_000;
        EnergyLedgerDto {
            initial_total_mj: 20_000,
            available_mj: avail,
            thermal_heat_mj: heat,
            acoustic_radiated_mj: ac,
            total_spent_mj: spent,
            drift_mj: drift,
        }
    }

    fn resident_ledger_dto(&self, idx: usize) -> EnergyLedgerDto {
        let avail = self.world_vm.read_field::<i32>("res_energy_mj", idx).unwrap_or(0).max(0) as u64;
        let resv = self.world_vm.read_field::<i32>("res_reserve_mj", idx).unwrap_or(0).max(0) as u64;
        let heat = self.world_vm.read_field::<i32>("res_heat_mj", idx).unwrap_or(0).max(0) as u64;
        let ac = self.world_vm.read_field::<i32>("res_acoustic_mj", idx).unwrap_or(0).max(0) as u64;
        let spent = heat + ac;
        let drift = (avail + resv + spent) as i64 - 20_000;
        EnergyLedgerDto {
            initial_total_mj: 20_000,
            available_mj: avail,
            thermal_heat_mj: heat,
            acoustic_radiated_mj: ac,
            total_spent_mj: spent,
            drift_mj: drift,
        }
    }

    fn step_resident_command(
        &mut self,
        owner: usize,
        requested: i32,
        payload: i32,
    ) -> Result<CommittedResidentStep<'_>, String> {
        let mut commands = [0; 3];
        *commands.get_mut(owner).ok_or("unknown resident for checked step")? = requested;
        self.step_world(commands, payload, 0, 0, 0)?;
        Ok(CommittedResidentStep { vm: &self.world_vm, owner, requested })
    }

    fn walk_resident_to_cell(
        &mut self,
        idx: usize,
        tx: i32,
        tz: i32,
    ) -> Result<(u32, ResidentLocation, bool), String> {
        let target = [tx.clamp(0, 7), tz.clamp(0, 7)];
        let mut location = ResidentLocation::read(&self.world_vm, idx)?;
        let mut steps = 0;
        for _ in 0..16 {
            let [cx, cz] = location.cell;
            if location.cell == target {
                return Ok((steps, location, true));
            }
            let cmd = if cx < target[0] {
                2 // east (+x)
            } else if cx > target[0] {
                4 // west (-x)
            } else if cz < target[1] {
                3 // south (+z)
            } else {
                1 // north (-z)
            };
            let frame = self.step_resident_command(idx, cmd, 0)?;
            let resolved = frame.location()?;
            if !frame.paid()? || resolved.cell == location.cell {
                return Ok((steps, resolved, false));
            }
            steps += 1;
            location = resolved;
        }
        Ok((steps, location, location.cell == target))
    }

    fn sync_chunk_pager_mine(&mut self, site_id: u8, _depth: i32) -> Result<Option<String>, String> {
        let root = ChunkCoord::new(0, 0, 0, 0);
        let now = self.current_tick();
        let sx = (site_id % 4) as usize;
        let sz = (site_id / 4) as usize;
        let vx = (2 + sx * 3).min(CHUNK_SIDE - 1) as u8;
        let vz = (2 + sz * 3).min(CHUNK_SIDE - 1) as u8;
        let chunk = self
            .chunk_pager
            .ensure_resident(root)
            .map_err(|e| format!("ChunkPager ensure_resident: {e:?}"))?;
        let mut mined_outcome = None;
        for y in (1..CHUNK_SIDE).rev() {
            if let Ok(outcome) = chunk.mine_voxel(vx, y as u8, vz, now) {
                mined_outcome = Some(outcome);
                break;
            }
        }
        if let Some(outcome) = mined_outcome {
            self.chunk_pager_mined_voxels += 1;
            self.chunk_pager_collapsed_voxels += outcome.collapsed_count as u64;
            let _ = self.chunk_pager.step_tick();
            let label = format!("{:?}", outcome.mined_mineral);
            self.chunk_pager_last_mineral = Some(label.clone());
            let total_mass = self.chunk_pager.global_ledger().total_matter_mass();
            if total_mass != self.chunk_pager_initial_mass {
                return Err(format!(
                    "ChunkPager mass conservation drift: {} != {}",
                    total_mass, self.chunk_pager_initial_mass
                ));
            }
            return Ok(Some(label));
        }
        Ok(self.chunk_pager_last_mineral.clone())
    }

    fn chunk_pager_summary(&self) -> ChunkPagerSummaryDto {
        let ledger = self.chunk_pager.global_ledger();
        let total = ledger.total_matter_mass();
        ChunkPagerSummaryDto {
            resident_chunks: self.chunk_pager.resident.len(),
            sleeping_chunks: self.chunk_pager.cold_bank.len(),
            total_mined_voxels: self.chunk_pager_mined_voxels,
            total_collapsed_voxels: self.chunk_pager_collapsed_voxels,
            solid_mass: ledger.solid_mass,
            fragment_mass: ledger.fragment_mass,
            total_matter_mass: total,
            initial_matter_mass: self.chunk_pager_initial_mass,
            mass_conservation_drift: total as i64 - self.chunk_pager_initial_mass as i64,
            last_mined_mineral: self.chunk_pager_last_mineral.clone(),
        }
    }

    fn build_valley_snapshot(&self) -> NorthlightLiveSnapshotDto {
        let mut agent_pos = Vec::with_capacity(3);
        let mut agents = Vec::with_capacity(3);
        for (idx, name) in RESIDENT_NAMES.iter().enumerate() {
            let cx = self.world_vm.read_field::<i32>("obs_cell_x", idx).unwrap_or(0);
            let cz = self.world_vm.read_field::<i32>("obs_cell_z", idx).unwrap_or(0);
            let wx = self.world_vm.read_field::<i32>("obs_world_x_q8", idx).unwrap_or(0);
            let wz = self.world_vm.read_field::<i32>("obs_world_z_q8", idx).unwrap_or(0);
            let site_id = if (2..=5).contains(&cx) && (3..=6).contains(&cz) {
                (cz - 3) * 4 + (cx - 2)
            } else {
                -1
            };
            agent_pos.push([wx, 0, wz]);
            agents.push(ValleyAgentSnapshotDto {
                resident_id: idx as u32,
                resident_name: (*name).to_string(),
                cell_x: cx,
                cell_z: cz,
                world_x_q8: wx,
                world_z_q8: wz,
                site_id,
                local_water: self.world_vm.read_field::<i32>("obs_local_water", idx).unwrap_or(0),
                local_weir: self.world_vm.read_field::<i32>("obs_local_weir", idx).unwrap_or(0),
                self_energy_mj: self
                    .world_vm
                    .read_field::<i32>("obs_self_energy_mj", idx)
                    .unwrap_or(0),
            });
        }

        let mut site_temp_k = Vec::with_capacity(16);
        let mut weir_height = Vec::with_capacity(16);
        let mut mine_depth = Vec::with_capacity(16);
        let mut coke = Vec::with_capacity(16);
        let mut iron = Vec::with_capacity(16);
        let mut steel_alloy = Vec::with_capacity(16);
        let mut ceramic = Vec::with_capacity(16);
        let mut sites = Vec::with_capacity(16);

        for s in 0..16usize {
            let tk = self.world_vm.read_field::<i32>("temp_k", s).unwrap_or(300);
            let wh = self.world_vm.read_field::<i32>("weir_stone", s).unwrap_or(0);
            let md = self.world_vm.read_field::<i32>("mine_depth", s).unwrap_or(0);
            let ck = self.world_vm.read_field::<i32>("coke", s).unwrap_or(0);
            let fe = self.world_vm.read_field::<i32>("iron", s).unwrap_or(0);
            let al = self.world_vm.read_field::<i32>("alloy", s).unwrap_or(0);
            let cer = self.world_vm.read_field::<i32>("ceramic_si", s).unwrap_or(0) / 2;
            site_temp_k.push(tk);
            weir_height.push(wh);
            mine_depth.push(md);
            coke.push(ck);
            iron.push(fe);
            steel_alloy.push(al);
            ceramic.push(cer);
            sites.push(ValleySiteSnapshotDto {
                site_id: s as u8,
                cell_x: 2 + (s as i32 % 4),
                cell_z: 3 + (s as i32 / 4),
                site_alder: self.world_vm.read_field::<i32>("site_alder", s).unwrap_or(0),
                site_fir: self.world_vm.read_field::<i32>("site_fir", s).unwrap_or(0),
                site_felled: self.world_vm.read_field::<i32>("site_felled", s).unwrap_or(0),
                wood: self.world_vm.read_field::<i32>("wood", s).unwrap_or(0),
                coke: ck,
                gas: self.world_vm.read_field::<i32>("gas", s).unwrap_or(0),
                oxide_fe: self.world_vm.read_field::<i32>("oxide_fe", s).unwrap_or(0),
                iron: fe,
                steel_alloy: al,
                clay_si: self.world_vm.read_field::<i32>("clay_si", s).unwrap_or(0),
                ceramic: cer,
                weir_stone: self.world_vm.read_field::<i32>("weir_stone", s).unwrap_or(0),
                weir_height: wh,
                temp_k: tk,
                air_damper: self.world_vm.read_field::<i32>("air_damper", s).unwrap_or(0),
                mine_depth: md,
                extracted_ore: self.world_vm.read_field::<i32>("extracted_ore", s).unwrap_or(0),
            });
        }

        let reaches = [
            self.world_vm.read_field::<i32>("reach_water_0", 0).unwrap_or(0),
            self.world_vm.read_field::<i32>("reach_water_1", 0).unwrap_or(0),
            self.world_vm.read_field::<i32>("reach_water_2", 0).unwrap_or(0),
            self.world_vm.read_field::<i32>("reach_water_3", 0).unwrap_or(0),
            self.world_vm.read_field::<i32>("reach_water_4", 0).unwrap_or(0),
        ];

        NorthlightLiveSnapshotDto {
            ok: true,
            cartridge: "NorthlightLiving.Wrela".to_string(),
            tick: self.current_tick(),
            agent_pos,
            agents,
            valley_tree_felled_bits: self
                .world_vm
                .read_field::<i32>("valley_tree_felled_bits", 0)
                .unwrap_or(0),
            site_temp_k,
            weir_height,
            mine_depth,
            coke,
            iron,
            steel_alloy,
            ceramic,
            upstream_river_depth: reaches[0],
            river_reaches: reaches,
            conservation_laws_verified: verify_northlight_conservation(&self.world_vm).is_ok(),
            conservation_laws_count: 10,
            sites,
            chunk_pager: self.chunk_pager_summary(),
            human_energy_ledger: self.human_ledger_dto(),
        }
    }

    fn build_chess_state_dto(&self) -> ChessStateDto {
        let mut squares = vec![0i32; 64];
        for (sq, slot) in squares.iter_mut().enumerate() {
            *slot = self.world_vm.read_field::<i32>("chess_sq_piece", sq).unwrap_or(0);
        }
        let mut on_board = 0u32;
        let mut in_tray = 0u32;
        let mut captured_tray = Vec::new();
        for pid in 0..32usize {
            let ob = self.world_vm.read_field::<i32>("piece_on_board", pid).unwrap_or(0).max(0) as u32;
            let tr = self.world_vm.read_field::<i32>("piece_in_tray", pid).unwrap_or(0).max(0) as u32;
            on_board += ob;
            in_tray += tr;
            if tr > 0 {
                let kind = self.world_vm.read_field::<i32>("piece_kind", pid).unwrap_or(0);
                captured_tray.push(ChessCapturedPieceDto {
                    piece_id: pid as u32,
                    kind,
                    symbol: chess_piece_symbol(kind).to_string(),
                    color: chess_piece_color(kind).to_string(),
                });
            }
        }
        let pieces_closed_total = on_board + in_tray;
        let board_digest = self.world_vm.read_field::<i32>("chess_board_digest", 0).unwrap_or(0);
        let moves_applied = self.world_vm.read_field::<i32>("chess_moves_applied", 0).unwrap_or(0);
        let last_move_pack = self.world_vm.read_field::<i32>("chess_last_move_pack", 0).unwrap_or(0);
        let mut resident_views = Vec::with_capacity(3);
        for (idx, name) in RESIDENT_NAMES.iter().enumerate() {
            let obs_dig = self
                .world_vm
                .read_field::<i32>("obs_chess_board_digest", idx)
                .unwrap_or(0);
            let cx = self.world_vm.read_field::<i32>("obs_cell_x", idx).unwrap_or(0);
            let cz = self.world_vm.read_field::<i32>("obs_cell_z", idx).unwrap_or(0);
            resident_views.push(ChessResidentViewDto {
                resident_id: idx as u32,
                resident_name: (*name).to_string(),
                sees_board: obs_dig != 0,
                in_reach: cx >= 2 && cz <= 2,
                board_digest: obs_dig,
                last_move_pack: if obs_dig != 0 { last_move_pack } else { 0 },
                tray_count: self
                    .world_vm
                    .read_field::<i32>("obs_chess_tray_count", idx)
                    .unwrap_or(0),
            });
        }
        ChessStateDto {
            ok: true,
            tick: self.current_tick(),
            squares,
            ascii_board: format!("pieces={on_board}/32 tray={in_tray} moves={moves_applied}"),
            board_digest,
            on_board_count: on_board,
            in_tray_count: in_tray,
            pieces_closed_total,
            pieces_conservation_drift: pieces_closed_total as i32 - 32,
            moves_applied,
            last_move_pack,
            last_move_notation: self.last_chess_move_notation.clone(),
            human_in_reach: self.human_pos_mm[0] > -4_900,
            captured_tray,
            resident_views,
            human_energy_ledger: self.human_ledger_dto(),
        }
    }

    fn resident_summaries(&self) -> Vec<ResidentCheckpointSummaryDto> {
        let mut out = Vec::with_capacity(3);
        for (idx, name) in RESIDENT_NAMES.iter().enumerate() {
            let ckpt = &self.wmind_residents[idx];
            let encoded = encode_wmind04_slabs(ckpt);
            let state_hash = fnv1a64(&encoded);
            let params = ckpt.cfg.total_params();
            out.push(ResidentCheckpointSummaryDto {
                resident_id: idx as u32,
                resident_name: (*name).to_string(),
                loaded_from_disk: self.wmind_loaded_from_disk[idx],
                path: self
                    .checkpoint_dir
                    .as_ref()
                    .map(|d| d.join(RESIDENT_FILENAMES[idx]).display().to_string())
                    .unwrap_or_default(),
                checkpoint_bytes: if self.wmind_last_bytes[idx] > 0 {
                    self.wmind_last_bytes[idx]
                } else {
                    encoded.len()
                },
                state_hash_hex: format!("{state_hash:016x}"),
                // Capacity is reported separately; neither speech nor optimizer
                // drift identifies how many parameters or byte types were learned.
                learned_params: 0,
                heard_vocab_size: 0,
                teaching_turns: self.wmind_teach_turns[idx],
                sleep_cycles: self.wmind_sleep_cycles[idx],
                kbank_active_concepts: 0,
                kbank_unresolved_tensions: 0,
                kbank_concepts: Vec::new(),
                byte_latent: ByteLatentTelemetryDto {
                    has_byte_latent: true,
                    byte_params: params,
                    journal_episodes: self.lived_ring[idx].len(),
                    ..ByteLatentTelemetryDto::default()
                },
            });
        }
        out
    }
}

impl DialogueSessionBackend for NorthlightWrelaBackend {
    fn get_state(&self) -> SessionStateDto {
        let mut residents = Vec::with_capacity(3);
        for (idx, name) in RESIDENT_NAMES.iter().enumerate() {
            let wx = self.world_vm.read_field::<i32>("obs_world_x_q8", idx).unwrap_or(0);
            let wz = self.world_vm.read_field::<i32>("obs_world_z_q8", idx).unwrap_or(0);
            residents.push(ResidentPublicStateDto {
                resident_id: idx as u32,
                name: (*name).to_string(),
                position_mm: [wx * 4, 8_000, wz * 4],
                look_dir_q14: [0, 0, DIR_Q14_ONE],
                energy_ledger: self.resident_ledger_dto(idx),
                last_utterance_tokens: Vec::new(),
                last_utterance_transcript: String::new(),
                last_pointing_dir_q14: None,
                last_heard_token_count: 0,
                last_saw_pointing: false,
                sleep_cycles: self.wmind_sleep_cycles[idx],
                episodes_consolidated: 0,
                learned_associations_count: 0,
            });
        }
        SessionStateDto {
            tick: self.current_tick(),
            human_position_mm: self.human_pos_mm,
            human_look_dir_q14: self.human_look_q14,
            human_energy_ledger: self.human_ledger_dto(),
            objects: Vec::new(),
            walls: Vec::new(),
            residents,
        }
    }

    fn poll_alcove_frame(&mut self) -> AlcoveFramePoll {
        let tick = self.current_tick();
        let Ok(position_mm) = self.committed_visitor_position() else {
            return AlcoveFramePoll::Unavailable;
        };
        let state = self.world_vm.state();
        let pose = AlcovePose {
            tick,
            header_tick: u32::from_le_bytes(state[..4].try_into().expect("V2 state header")),
            position_mm,
            look_dir_q14: self.human_look_q14,
        };
        match &mut self.alcove_observer {
            Some(worker) => worker.poll(pose, state),
            None => AlcoveFramePoll::Unavailable,
        }
    }

    fn move_human(&mut self, req: MoveRequest) -> Result<MoveResponse, ApiError> {
        let (mode, coordinates) = match (req.position_mm, req.delta_mm) {
            (Some(p), None) => (1, p),
            (None, Some(d)) => (2, d),
            _ => return Err(ApiError::BadRequest(
                "supply exactly one of position_mm or delta_mm".into(),
            )),
        };
        // v1 uses zero as the empty-channel sentinel, not the coordinate zero.
        // Encode only; all accumulation, chart checks and collision are checked Wrela.
        let encode = |word| i16::try_from(word)
            .map(|v| i32::from(v) + 32_769)
            .map_err(|_| ApiError::BadRequest("move exceeds signed 16-bit mm encoding".into()));
        let [x, y, z] = coordinates;
        let inputs = [
            ("visitor_motion_v1", mode),
            ("visitor_motion_x_mm_v1", encode(x)?),
            ("visitor_motion_y_mm_v1", encode(y)?),
            ("visitor_motion_z_mm_v1", encode(z)?),
        ];
        self.human_pos_mm = self.world_transaction(|world| {
            world.enqueue_words(&inputs).map_err(ApiError::BadRequest)?;
            world.try_world_frame([0; 3], 0, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
            match world.world_receipt("visitor_motion_receipt_v1", 0)? {
                1 => world.committed_visitor_position().map_err(ApiError::BadRequest),
                -1 => Err(ApiError::Collision("visitor path rejected by Northlight".into())),
                _ => Err(ApiError::BadRequest("missing checked visitor motion receipt".into())),
            }
        })?;
        Ok(MoveResponse {
            ok: true,
            tick: self.current_tick(),
            position_mm: self.human_pos_mm,
            look_dir_q14: self.human_look_q14,
        })
    }

    fn look_human(&mut self, req: LookRequest) -> Result<LookResponse, ApiError> {
        if let Some(d) = req.dir_q14 {
            self.human_look_q14 = d;
        }
        Ok(LookResponse {
            ok: true,
            tick: self.current_tick(),
            position_mm: self.human_pos_mm,
            look_dir_q14: self.human_look_q14,
        })
    }

    fn point_human(&mut self, _req: PointRequest) -> Result<PointResponse, ApiError> {
        // A resident index and a partition flag are not optical evidence.
        // Do not emit a point event until the live world attests both paths.
        Err(ApiError::BadRequest(
            "Northlight has no checked visitor pointing receipt".into(),
        ))
    }

    fn talk(&mut self, req: TalkRequest) -> Result<TalkResponse, ApiError> {
        let text = req.text.as_deref().unwrap_or("").trim();
        if req.tokens.is_some()
            || req.intensity_per_token_mj.is_some()
            || req.point_dir_q14.is_some()
            || req.point_target_mm.is_some()
            || req.use_last_point == Some(true)
        {
            return Err(ApiError::BadRequest(
                "visitor speech v1 supports text at the world tariff, not token, intensity or pointing overrides".into(),
            ));
        }
        let query = text.starts_with('?');
        let prompt = text.strip_prefix('?').unwrap_or(text).trim();
        if prompt.len() > 128 {
            return Err(ApiError::BadRequest("visitor speech v1 accepts up to 128 UTF-8 bytes".into()));
        }
        let speaker_spent_before = self.human_ledger_dto().total_spent_mj;
        let mut emitted_bytes = Vec::new();
        let mut emitted_tokens = Vec::new();
        let mut heard_bytes = [Vec::new(), Vec::new(), Vec::new()];
        let mut arrivals: [AcousticArrivalDto; 3] = std::array::from_fn(|_| AcousticArrivalDto {
            distance_mm: 0,
            inv_square_gain_q16: 0,
            wall_transmission_permille: 0,
            occluded_by_wall: false,
            out_of_range: false,
            received_tokens: Vec::new(),
            received_transcript: String::new(),
        });

        for byte in prompt.bytes() {
            self.step_world_with_visitor([0; 3], 0, 0, 0, 0, i32::from(byte) + 1)
                .map_err(ApiError::BadRequest)?;
            if self.world_receipt("visitor_speech_paid_v1", 0)? == 0 {
                break;
            }
            emitted_bytes.push(byte);
            let pulse = speech_byte_token(
                emitted_bytes.len() as u32, byte, self.world_receipt("pending_h_rad", 0)?,
            );
            for (idx, arrival) in arrivals.iter_mut().enumerate() {
                arrival.distance_mm = i64::from(self.world_receipt("peer_dist_dm", idx)?) * 100;
                arrival.inv_square_gain_q16 = self.world_receipt("peer_gain_q16", idx)? as u32;
                arrival.wall_transmission_permille = self.world_receipt("peer_wall_trans", idx)? as u32;
                arrival.occluded_by_wall = self.world_receipt("obs_peer_sees_spk", idx)? == 0;
                arrival.out_of_range = self.world_receipt("peer_below_range", idx)? != 0;
                if let Some(observed) = speech_receipt_byte(self.world_receipt("obs_visitor_byte_v1", idx)?)? {
                    if !query {
                        let first = heard_bytes[idx].is_empty();
                        self.record_arrival(idx, observed, first, true);
                        self.wmind_teach_turns[idx] += usize::from(first);
                    }
                    heard_bytes[idx].push(observed);
                    arrival.received_tokens.push(ReceivedTokenDto {
                        token: speech_byte_token(pulse.token_id, observed, pulse.intensity_mj as i32),
                        received_energy_uj: self.world_receipt("obs_peer_recv_uj", idx)? as u64,
                        // V1 models signal coupling and a decoder threshold, not noise.
                        snr_q12: 0,
                    });
                }
            }
            emitted_tokens.push(pulse);
        }
        let end_of_ingress = self.current_tick();
        let mut resident_outcomes = Vec::with_capacity(3);
        for (idx, mut arrival) in arrivals.into_iter().enumerate() {
            let heard = &heard_bytes[idx];
            arrival.received_transcript = String::from_utf8_lossy(heard).into_owned();
            let draft = if heard.is_empty() {
                CompiledReplyObservation::default()
            } else {
                // Condition only on this resident's receipts; no fabricated reply labels.
                self.draft_for(idx, heard, end_of_ingress)?
            };
            let response = self.speak_resident(idx, None, draft.display_candidate.as_bytes(), !query)?;
            if idx == 0 {
                if let Some(check) = &self.local_reply_check {
                    let mut check = check.lock()
                        .map_err(|_| ApiError::BadRequest("local reply check interrupted".into()))?;
                    *check = Some(LocalReplyCheck::observe(emitted_tokens.len(), heard.len(), &draft, &response));
                }
            }
            let reply_disposition = Some(VisitorReplyDisposition::from_decoded_pulses(response.visitor_tokens.len()));
            resident_outcomes.push(ResidentTalkOutcomeDto {
                resident_id: idx as u32,
                resident_name: RESIDENT_NAMES[idx].to_string(),
                acoustic_arrival: arrival,
                pointing_los: None,
                response_tokens: response.visitor_tokens,
                reply_disposition,
                response_transcript: String::from_utf8_lossy(&response.visitor_bytes).into_owned(),
                response_energy_cost_mj: response.cost_mj,
                response_energy_rejected: response.rejected,
                response_pointing_hit: None,
                resident_energy_ledger: self.resident_ledger_dto(idx),
            });
        }
        for (idx, outcome) in resident_outcomes.iter_mut().enumerate() {
            outcome.resident_energy_ledger = self.resident_ledger_dto(idx);
        }
        let speaker_energy_ledger = self.human_ledger_dto();
        Ok(TalkResponse {
            ok: true,
            error: None,
            tick: self.current_tick(),
            emitted_transcript: String::from_utf8_lossy(&emitted_bytes).into_owned(),
            emitted_tokens,
            speaker_energy_cost_mj: speaker_energy_ledger.total_spent_mj - speaker_spent_before,
            speaker_energy_ledger,
            pointing_hit: PointingHitDto::none(),
            resident_outcomes,
        })
    }

    fn sleep(&mut self, req: SleepRequest) -> Result<SleepResponse, ApiError> {
        let ticks = req.ticks.unwrap_or(2).clamp(1, 16);
        let target_res = req.resident_id.map(|id| id as usize);
        if target_res.is_some_and(|id| id >= self.lived_ring.len()) {
            return Err(ApiError::BadRequest("invalid sleep resident".into()));
        }
        let mut reports = Vec::with_capacity(3);
        // A request holds the session lock. Even the last optimizer plane
        // can fail after earlier owners have trained. Keep one private copy
        // per nonempty target and publish only after all dispatches succeed.
        let mut staged = Vec::with_capacity(3);
        for idx in 0..3 {
            if let Some(only) = target_res {
                if only != idx {
                    continue;
                }
            }
            let eps = &self.lived_ring[idx];
            if eps.is_empty() {
                reports.push(SleepReportDto {
                    resident_id: idx as u32,
                    sleep_ticks: ticks,
                    episodes_replayed: 0,
                    associations_consolidated: 0,
                    trainer_batches_completed: 0,
                    prototype_clusters: 0,
                });
                continue;
            }
            let cycles = self.wmind_sleep_cycles[idx].checked_add(1)
                .ok_or_else(|| ApiError::BadRequest("sleep cycle count exhausted".into()))?;
            let mut weights = self.wmind_residents[idx].clone();
            let mut momentum = self.wmind_momenta[idx].clone();
            let mut next = self.lived_next[idx];
            let mut steps_done = 0usize;
            let mut episodes_used = vec![false; eps.len()];
            for _ in 0..ticks {
                // Replay exactly one real episode per batch. All active
                // clock bands see its reset. No padding, repetition to fill,
                // hard cut at 32 bytes, or host-generated reply labels.
                let episode = next % eps.len();
                let (token_meta, tgt_sal_meta) = frame_heard_episode(&eps[episode].bytes);
                let seq_len = token_meta.len();
                let _rec = run_compiled_mup_sleep_step(
                    &mut self.compute_backend,
                    &mut weights,
                    &mut momentum,
                    &token_meta,
                    &tgt_sal_meta,
                    1,
                    seq_len,
                    1024,
                )
                .map_err(|e| ApiError::BadRequest(format!("compiled sleep step: {e}")))?;
                // Advance only after the full compiled batch succeeded.
                next = episode + 1;
                episodes_used[episode] = true;
                steps_done += 1;
            }
            staged.push((idx, weights, momentum, next, cycles));
            reports.push(SleepReportDto {
                resident_id: idx as u32,
                sleep_ticks: ticks,
                episodes_replayed: episodes_used.into_iter().filter(|used| *used).count(),
                associations_consolidated: steps_done,
                trainer_batches_completed: steps_done,
                prototype_clusters: 0,
            });
        }
        // No further fallible I/O or dispatch between owner publications.
        for (idx, weights, momentum, next, cycles) in staged {
            self.wmind_residents[idx] = weights;
            self.wmind_momenta[idx] = momentum;
            self.lived_next[idx] = next;
            self.wmind_sleep_cycles[idx] = cycles;
        }
        Ok(SleepResponse {
            ok: true,
            tick: self.current_tick(),
            reports,
        })
    }

    fn get_village_info(&self) -> VillageInfoDto {
        let zones = RESIDENT_ZONES
            .iter()
            .enumerate()
            .map(|(idx, (zid, label))| VillageZoneDto {
                id: (*zid).to_string(),
                label: (*label).to_string(),
                center_mm: [0, 8_000, (idx as i32) * 2_000],
                resident_id: Some(idx as u32),
                resident_name: Some(RESIDENT_NAMES[idx].to_string()),
            })
            .collect();
        VillageInfoDto {
            ok: true,
            mode: "northlight_living_wrela".to_string(),
            cartridge: "NorthlightLiving.Wrela + ParAD/WMIND04".to_string(),
            tick: self.current_tick(),
            human_zone: if self.human_pos_mm[0] <= -4_900 {
                "alcove".to_string()
            } else {
                "study_courtyard".to_string()
            },
            zones,
            checkpoint_dir: self.checkpoint_dir.as_ref().map(|p| p.display().to_string()),
            checkpoints: self.resident_summaries(),
            recent_exchanges: self.recent_exchanges.clone(),
            scroll_shelf: self.scroll_summary().ok(),
        }
    }

    fn chatter(&mut self, req: ChatterRequest) -> Result<ChatterResponse, ApiError> {
        let speaker = req.speaker_resident_id.unwrap_or(0) as usize;
        if speaker >= RESIDENT_NAMES.len() {
            return Err(ApiError::BadRequest("unknown resident speaker".into()));
        }
        let listener = (speaker + 1) % RESIDENT_NAMES.len();
        let rounds = req.rounds.unwrap_or(1).clamp(1, 4);
        let mut exchanges = Vec::new();
        for _ in 0..rounds {
            let Some(context) = self.lived_ring[speaker].iter().rev()
                .find(|e| e.chatter_cue).map(|e| e.bytes.clone()) else { break };
            let draft = self.draft_for(speaker, &context, self.current_tick())?.display_candidate;
            if draft.is_empty() {
                break;
            }
            let sent = self.speak_resident(speaker, Some(listener), draft.as_bytes(), true)?;
            let reply = if sent.peer_bytes.is_empty() {
                ResidentSpeechReceipt::default()
            } else {
                let draft = self.draft_for(listener, &sent.peer_bytes, self.current_tick())?.display_candidate;
                self.speak_resident(listener, Some(speaker), draft.as_bytes(), true)?
            };
            if sent.visitor_bytes.is_empty() && reply.visitor_bytes.is_empty() {
                // The visitor did not decode any part of this exchange.
                continue;
            }
            let ex = ResidentExchangeDto {
                tick: self.current_tick(),
                speaker_resident_id: speaker as u32,
                speaker_name: RESIDENT_NAMES[speaker].to_string(),
                listener_resident_id: listener as u32,
                listener_name: RESIDENT_NAMES[listener].to_string(),
                emitted_transcript: String::from_utf8_lossy(&sent.visitor_bytes).into_owned(),
                received_transcript: String::from_utf8_lossy(&sent.jointly_heard_bytes).into_owned(),
                distance_mm: sent.peer_distance_mm,
                wall_transmission_permille: sent.peer_wall_permille,
                received_energy_uj: sent.peer_energy_uj,
                heard: !sent.jointly_heard_bytes.is_empty(),
                listener_reply_transcript: String::from_utf8_lossy(&reply.visitor_bytes).into_owned(),
            };
            if self.recent_exchanges.len() >= 64 {
                self.recent_exchanges.remove(0);
            }
            self.recent_exchanges.push(ex.clone());
            exchanges.push(ex);
        }
        Ok(ChatterResponse {
            ok: true,
            tick: self.current_tick(),
            rounds_executed: exchanges.len() as u32,
            exchanges,
            residents: self.get_state().residents,
        })
    }

    fn save_checkpoints(&mut self, req: CheckpointRequest) -> Result<CheckpointResponse, ApiError> {
        let dir = req
            .dir
            .map(PathBuf::from)
            .or_else(|| self.checkpoint_dir.clone())
            .ok_or_else(|| {
                ApiError::BadRequest("checkpoint save requires --checkpoint-dir or dir".to_string())
            })?;
        fs::create_dir_all(&dir)
            .map_err(|e| ApiError::BadRequest(format!("create {}: {e}", dir.display())))?;
        for idx in 0..3 {
            let path = dir.join(RESIDENT_FILENAMES[idx]);
            let (written, _hash) = save_wmind04_slabs_atomic(&self.wmind_residents[idx], &path)
                .map_err(|e| ApiError::BadRequest(format!("save WMIND04 {}: {e}", path.display())))?;
            self.wmind_last_bytes[idx] = written;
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
                ApiError::BadRequest("checkpoint load requires --checkpoint-dir or dir".to_string())
            })?;
        // Complete every fallible read and identity check before replacing
        // any live slab, momentum, provenance flag or default directory.
        let mut residents = Vec::with_capacity(RESIDENT_FILENAMES.len());
        let mut sizes = Vec::with_capacity(RESIDENT_FILENAMES.len());
        for idx in 0..RESIDENT_FILENAMES.len() {
            let path = find_resident_wmind_in_dir(&dir, idx).ok_or_else(|| {
                ApiError::BadRequest(format!(
                    "missing WMIND04 checkpoint for slot {idx} in {}", dir.display()
                ))
            })?;
            let (loaded, bytes) = read_resident_file(&path, idx).map_err(ApiError::BadRequest)?;
            residents.push(loaded);
            sizes.push(bytes);
        }
        // WMIND04 contains weights, not live optimizer state. The successful
        // import remains a cold-optimizer load, never a world/session restore.
        self.wmind_momenta = residents.iter().map(WrelaTrunkMomenta::zeros_for).collect();
        self.wmind_residents = residents;
        self.wmind_last_bytes = sizes;
        self.wmind_loaded_from_disk.fill(true);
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
        let action = req.action.trim().to_ascii_lowercase();
        let actor = req.resident_id.unwrap_or(2) as usize;
        if req.slot.unwrap_or(0) != 0 || actor >= RESIDENT_NAMES.len() {
            return Err(ApiError::BadRequest("unknown scroll slot or resident".into()));
        }
        let (cmd, word, receipt) = match (action.as_str(), req.payload.as_deref().unwrap_or_default()) {
            ("list", []) => return Ok(ScrollResponse {
                ok: true,
                tick: self.current_tick(),
                action,
                slot: Some(0),
                payload: Vec::new(),
                shelf: self.scroll_summary()?,
            }),
            ("write" | "inscribe", [word]) => (14, *word, "agent_scroll_wr_ok"),
            ("read", []) => (15, 0, "agent_scroll_rd_ok"),
            _ => return Err(ApiError::BadRequest(
                "expected list/read without a payload or write with exactly one scroll word".into(),
            )),
        };
        let mut cmds = [0; 3];
        cmds[actor] = cmd;
        self.step_world(cmds, word, 0, 0, 0).map_err(ApiError::BadRequest)?;
        let ok = self.world_receipt(receipt, actor)? == 1;
        // This is only the selected body's legacy preview. A successful
        // command does not attest mounted-ink custody or optical recognition.
        let payload = if ok && action == "read" {
            vec![self.world_receipt("obs_scroll_out", actor)?]
        } else {
            Vec::new()
        };
        Ok(ScrollResponse {
            ok,
            tick: self.current_tick(),
            action,
            slot: Some(0),
            payload,
            shelf: self.scroll_summary()?,
        })
    }

    fn get_chess_state(&self) -> Result<ChessStateDto, ApiError> {
        Ok(self.build_chess_state_dto())
    }

    fn chess_action(&mut self, req: ChessRequest) -> Result<ChessActionResponse, ApiError> {
        let action = req.action.trim().to_ascii_lowercase();
        let in_reach = self.human_pos_mm[0] > -4_900;
        match action.as_str() {
            "" | "state" | "show" => Ok(ChessActionResponse {
                ok: true,
                executed: false,
                action: "state".to_string(),
                actor: "observer".to_string(),
                from_square: None,
                to_square: None,
                captured_piece: None,
                reason: None,
                resident_mind_energy_mj: None,
                state: self.build_chess_state_dto(),
            }),
            "move" => {
                let from_s = req.from.as_deref().ok_or_else(|| {
                    ApiError::BadRequest("chess move requires 'from' square".to_string())
                })?;
                let to_s = req.to.as_deref().ok_or_else(|| {
                    ApiError::BadRequest("chess move requires 'to' square".to_string())
                })?;
                let src_sq = parse_chess_square(from_s)
                    .ok_or_else(|| ApiError::BadRequest(format!("invalid square '{from_s}'")))?;
                let dst_sq = parse_chess_square(to_s)
                    .ok_or_else(|| ApiError::BadRequest(format!("invalid square '{to_s}'")))?;
                let moves_before = self
                    .world_vm
                    .read_field::<i32>("chess_moves_applied", 0)
                    .unwrap_or(0);
                let ccmd = if in_reach {
                    pack_chess_cmd(1, src_sq, dst_sq, 0)
                } else {
                    0
                };
                self.step_world([0, 0, 0], 0, ccmd, 0, 0)
                    .map_err(ApiError::BadRequest)?;
                let moves_after = self
                    .world_vm
                    .read_field::<i32>("chess_moves_applied", 0)
                    .unwrap_or(0);
                let executed = moves_after > moves_before;
                if executed {
                    self.last_chess_move_notation = Some(format!("{from_s} -> {to_s}"));
                }
                Ok(ChessActionResponse {
                    ok: true,
                    executed,
                    action: "move".to_string(),
                    actor: "human".to_string(),
                    from_square: Some(from_s.to_string()),
                    to_square: Some(to_s.to_string()),
                    captured_piece: None,
                    reason: if executed {
                        None
                    } else if !in_reach {
                        Some("human_out_of_reach_or_blocked_by_wall".to_string())
                    } else {
                        Some("physical_precondition_failed".to_string())
                    },
                    resident_mind_energy_mj: None,
                    state: self.build_chess_state_dto(),
                })
            }
            "reset" => {
                let moves_before = self
                    .world_vm
                    .read_field::<i32>("chess_moves_applied", 0)
                    .unwrap_or(0);
                let ccmd = if in_reach { pack_chess_cmd(2, 0, 0, 0) } else { 0 };
                self.step_world([0, 0, 0], 0, ccmd, 0, 0)
                    .map_err(ApiError::BadRequest)?;
                let executed = self
                    .world_vm
                    .read_field::<i32>("chess_moves_applied", 0)
                    .unwrap_or(0)
                    > moves_before;
                Ok(ChessActionResponse {
                    ok: true,
                    executed,
                    action: "reset".to_string(),
                    actor: "human".to_string(),
                    from_square: None,
                    to_square: None,
                    captured_piece: None,
                    reason: None,
                    resident_mind_energy_mj: None,
                    state: self.build_chess_state_dto(),
                })
            }
            other => Err(ApiError::BadRequest(format!("unsupported chess action '{other}'"))),
        }
    }

    fn get_library_catalog(&self) -> Result<LibraryCatalogDto, ApiError> {
        let e4 = &self.library_manifest.e4_receipt;
        let volumes = self
            .library_manifest
            .entries
            .iter()
            .filter(|v| v.address.zone != SEALED_EVAL_ZONE)
            .map(|v| LibraryVolumeDto {
                volume_id: v.volume_id,
                vm_shelf_vol_id: v.volume_id.min(9599),
                title: v.title.clone(),
                stage: stage_u8(v.stage),
                stage_label: format!("{:?}", v.stage),
                zone: v.address.zone,
                sealed: v.address.zone == SEALED_EVAL_ZONE,
                license_spdx: format!("{:?}", v.license),
                source_collection: v.source_collection.clone(),
                page_count: v.page_count,
                glyph_word: v.glyph_word,
                content_sha256: v.content_sha256.clone(),
            })
            .collect();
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
        let is_rulebook = req.rulebook.unwrap_or(false);
        let vol_id = if is_rulebook { 2 } else { req.volume_id };
        let page = req.page.unwrap_or(0);
        let catalog_is_zone15 = self
            .library_manifest
            .find(vol_id)
            .is_some_and(|e| e.address.zone == SEALED_EVAL_ZONE);
        if vol_id >= 9600 || catalog_is_zone15 {
            return Err(ApiError::Forbidden(format!(
                "Zone 15 sealed evaluation wing denied fail-closed for volume {vol_id}"
            )));
        }
        let entry = self
            .library_manifest
            .find(vol_id)
            .cloned()
            .ok_or_else(|| ApiError::BadRequest(format!("unknown volume_id {vol_id}")))?;
        if req.read_aloud == Some(true) {
            return Err(ApiError::BadRequest("no checked read-aloud route".into()));
        }
        if page >= entry.page_count || page > 7 {
            return Err(ApiError::BadRequest("page unavailable in this volume or shelf ABI".into()));
        }
        let text = self
            .library_pager
            .read_page(vol_id, page, &self.library_store)
            .map_err(|e| ApiError::BadRequest(format!("read_page: {e:?}")))?;
        let lib_op = if is_rulebook { 2 } else { 1 };
        let vm_shelf_vol_id = vol_id;
        let lcmd = pack_library_cmd(lib_op, vm_shelf_vol_id, page, true, false);
        self.step_world(
            [0, 0, 0],
            (fnv1a64(text.as_bytes()) & 0x3FFF_FFFF) as i32,
            0,
            lcmd,
            0,
        )
        .map_err(ApiError::BadRequest)?;
        if self.world_receipt("lib_paid_ok", 0)? != 1 {
            return Err(ApiError::Forbidden("no paid shelf read".into()));
        }
        let glyph = self.world_receipt("lib_glyph_word", 0)?;
        // Public body previews are not resident sensorium or speech receipts.
        let resident_reads = (0..3)
            .map(|idx| {
                Ok(LibraryResidentReadDto {
                    resident_id: idx as u32,
                    resident_name: RESIDENT_NAMES[idx].to_string(),
                    obs_library_glyph: self.world_receipt("obs_library_glyph", idx)?,
                    obs_library_zone: self.world_receipt("obs_library_zone", idx)?,
                    shelf_visible: false,
                    mind_draft_grounded: false,
                    mind_socratic_chord: 0,
                    heard_words: Vec::new(),
                    response_transcript: String::new(),
                })
            })
            .collect::<Result<_, ApiError>>()?;
        Ok(LibraryReadResponse {
            ok: true,
            tick: self.current_tick(),
            volume_id: vol_id,
            vm_shelf_vol_id,
            title: entry.title,
            stage: stage_u8(entry.stage),
            zone: entry.address.zone,
            license_spdx: format!("{:?}", entry.license),
            page,
            page_count: entry.page_count,
            glyph_word: glyph,
            content_sha256: entry.content_sha256,
            text,
            tokens_read_aloud: Vec::new(),
            resident_reads,
            human_energy_ledger: self.human_ledger_dto(),
        })
    }

    fn get_valley_snapshot(&self) -> Result<NorthlightLiveSnapshotDto, ApiError> {
        Ok(self.build_valley_snapshot())
    }

    fn valley_action(&mut self, req: ValleyActionRequest) -> Result<ValleyActionResponse, ApiError> {
        let action = req.action.trim().to_ascii_lowercase();
        let res_id = req.resident_id.unwrap_or(0);
        let idx = res_id as usize;
        let resident_name = RESIDENT_NAMES.get(idx)
            .ok_or_else(|| ApiError::BadRequest("unknown resident".into()))?.to_string();

        if action.is_empty() || action == "state" || action == "show" {
            return Ok(ValleyActionResponse {
                ok: true,
                executed: false,
                action: "state".to_string(),
                resident_id: res_id,
                resident_name,
                site_id: None,
                steps_taken: 0,
                reason: None,
                mined_mineral: None,
                snapshot: self.build_valley_snapshot(),
            });
        }

        if action == "walk" {
            let (tx, tz) = if let Some(s) = req.site_id {
                if s >= 16 {
                    return Err(ApiError::BadRequest(format!("site_id {s} out of range 0..15")));
                }
                (2 + i32::from(s % 4), 3 + i32::from(s / 4))
            } else {
                (
                    req.target_x.ok_or_else(|| ApiError::BadRequest("walk requires target_x".into()))?,
                    req.target_z.ok_or_else(|| ApiError::BadRequest("walk requires target_z".into()))?,
                )
            };
            let (steps, location, reached) = self
                .walk_resident_to_cell(idx, tx, tz)
                .map_err(ApiError::BadRequest)?;
            return Ok(ValleyActionResponse {
                ok: true,
                executed: reached,
                action,
                resident_id: res_id,
                resident_name,
                site_id: location.site,
                steps_taken: steps,
                reason: (!reached).then(|| "resident_did_not_reach_target".to_string()),
                mined_mineral: None,
                snapshot: self.build_valley_snapshot(),
            });
        }

        let (mut total_steps, location) = if let Some(s) = req.site_id {
            if s >= 16 {
                return Err(ApiError::BadRequest(format!("site_id {s} out of range 0..15")));
            }
            let (steps, location, reached) = self
                .walk_resident_to_cell(idx, 2 + i32::from(s % 4), 3 + i32::from(s / 4))
                .map_err(ApiError::BadRequest)?;
            if !reached || location.site != Some(s) {
                return Ok(ValleyActionResponse {
                    ok: true,
                    executed: false,
                    action,
                    resident_id: res_id,
                    resident_name,
                    site_id: location.site,
                    steps_taken: steps,
                    reason: Some("requested_site_not_reached".to_string()),
                    mined_mineral: None,
                    snapshot: self.build_valley_snapshot(),
                });
            }
            (steps, location)
        } else {
            (0, ResidentLocation::read(&self.world_vm, idx).map_err(ApiError::BadRequest)?)
        };

        let cur_site = location.site;
        let count = req.count.unwrap_or(1).clamp(1, 16);
        let auto_stoke = req.auto_stoke.unwrap_or(false);
        let mut executed = false;
        let mut mined_mineral = None;

        for _ in 0..count {
            let Some(s) = cur_site else {
                let mut cmds = [0i32; 3];
                cmds[idx] = match action.as_str() {
                    "chop" => 5,
                    "stoke" => 7,
                    "kiln" => 8,
                    "mine" => 9,
                    "smelt" => 10,
                    "carburize" => 11,
                    "fire_clay" => 12,
                    "build_weir" => 13,
                    "kindle" => 16,
                    _ => return Err(ApiError::BadRequest(format!("unknown valley action '{action}'"))),
                };
                self.step_world(cmds, 0, 0, 0, 0)
                    .map_err(ApiError::BadRequest)?;
                total_steps += 1;
                break;
            };
            let su = usize::from(s);
            let mut cmds = [0i32; 3];

            match action.as_str() {
                "chop" => {
                    let before = self.world_vm.read_field::<i32>("site_felled", su).unwrap_or(0);
                    cmds[idx] = 5;
                    self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    if self.world_vm.read_field::<i32>("site_felled", su).unwrap_or(0) > before {
                        executed = true;
                    }
                }
                "mine" => {
                    let before = self.world_vm.read_field::<i32>("mine_depth", su).unwrap_or(0);
                    cmds[idx] = 9;
                    self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    let after = self.world_vm.read_field::<i32>("mine_depth", su).unwrap_or(0);
                    if after > before {
                        executed = true;
                        mined_mineral = self
                            .sync_chunk_pager_mine(s, after)
                            .map_err(ApiError::BadRequest)?;
                    }
                }
                "stoke" => {
                    let damper = i32::from(req.damper_open.unwrap_or(false));
                    let before = self.world_vm.read_field::<i32>("air_damper", su)
                        .map_err(ApiError::BadRequest)?;
                    let frame = self.step_resident_command(idx, 7, damper)
                        .map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    executed |= frame.stoked(s, before).map_err(ApiError::BadRequest)?;
                }
                "kindle" => {
                    if auto_stoke {
                        for _ in 0..4 {
                            let tk = self.world_vm.read_field::<i32>("temp_k", su).unwrap_or(0);
                            let dm = self.world_vm.read_field::<i32>("air_damper", su).unwrap_or(0);
                            if tk >= 573 && dm == 1 {
                                break;
                            }
                            cmds[idx] = 7;
                            self.step_world(cmds, 1, 0, 0, 0).map_err(ApiError::BadRequest)?;
                            total_steps += 1;
                        }
                    }
                    let before = self.world_vm.read_field::<i32>("gas", su).unwrap_or(0);
                    cmds[idx] = 16;
                    self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    if self.world_vm.read_field::<i32>("gas", su).unwrap_or(0) > before {
                        executed = true;
                    }
                }
                "kiln" => {
                    if auto_stoke {
                        for _ in 0..4 {
                            let tk = self.world_vm.read_field::<i32>("temp_k", su).unwrap_or(0);
                            let dm = self.world_vm.read_field::<i32>("air_damper", su).unwrap_or(0);
                            if tk >= 623 && dm == 0 {
                                break;
                            }
                            cmds[idx] = 7;
                            self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                            total_steps += 1;
                        }
                    }
                    let before = self.world_vm.read_field::<i32>("coke", su).unwrap_or(0);
                    cmds[idx] = 8;
                    self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    if self.world_vm.read_field::<i32>("coke", su).unwrap_or(0) > before {
                        executed = true;
                    }
                }
                "smelt" => {
                    if auto_stoke {
                        for _ in 0..6 {
                            let tk = self.world_vm.read_field::<i32>("temp_k", su).unwrap_or(0);
                            let hm = self.world_vm.read_field::<i32>("heat_mj", su).unwrap_or(0);
                            let dm = self.world_vm.read_field::<i32>("air_damper", su).unwrap_or(0);
                            if tk >= 1450 && hm >= 47820 && dm == 0 {
                                break;
                            }
                            cmds[idx] = 7;
                            self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                            total_steps += 1;
                        }
                    }
                    let before = self.world_vm.read_field::<i32>("iron", su).unwrap_or(0);
                    cmds[idx] = 10;
                    self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    if self.world_vm.read_field::<i32>("iron", su).unwrap_or(0) > before {
                        executed = true;
                    }
                }
                "carburize" => {
                    if auto_stoke {
                        for _ in 0..4 {
                            if self.world_vm.read_field::<i32>("temp_k", su).unwrap_or(0) >= 1100 {
                                break;
                            }
                            cmds[idx] = 7;
                            self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                            total_steps += 1;
                        }
                    }
                    let before = self.world_vm.read_field::<i32>("alloy", su).unwrap_or(0);
                    cmds[idx] = 11;
                    self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    if self.world_vm.read_field::<i32>("alloy", su).unwrap_or(0) > before {
                        executed = true;
                    }
                }
                "fire_clay" => {
                    if auto_stoke {
                        for _ in 0..4 {
                            if self.world_vm.read_field::<i32>("temp_k", su).unwrap_or(0) >= 1300 {
                                break;
                            }
                            cmds[idx] = 7;
                            self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                            total_steps += 1;
                        }
                    }
                    let before = self.world_vm.read_field::<i32>("ceramic_si", su).unwrap_or(0);
                    cmds[idx] = 12;
                    self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    if self.world_vm.read_field::<i32>("ceramic_si", su).unwrap_or(0) > before {
                        executed = true;
                    }
                }
                "build_weir" => {
                    let frame = self.step_resident_command(idx, 13, 0)
                        .map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    executed |= frame.placed_weir(s).map_err(ApiError::BadRequest)?;
                }
                other => {
                    return Err(ApiError::BadRequest(format!("unknown valley action '{other}'")));
                }
            }
        }

        Ok(ValleyActionResponse {
            ok: true,
            executed,
            action,
            resident_id: res_id,
            resident_name,
            site_id: cur_site,
            steps_taken: total_steps,
            reason: if executed {
                None
            } else if cur_site.is_none() {
                Some("resident_must_stand_on_outdoor_site".to_string())
            } else {
                Some("physical_precondition_not_met".to_string())
            },
            mined_mineral,
            snapshot: self.build_valley_snapshot(),
        })
    }
}

pub fn verify_northlight_conservation(vm: &WrelaInstance) -> Result<(), String> {
    let water = [
        "reach_water_0",
        "reach_water_1",
        "reach_water_2",
        "reach_water_3",
        "reach_water_4",
        "basin_vapour",
        "basin_pore",
        "reach_seam_flight_v1",
    ]
    .into_iter()
    .try_fold(0i64, |sum, field| {
        let units = vm.read_field::<i32>(field, 0)?;
        if units < 0 {
            return Err(format!("water_closed negative stock: {field}={units}"));
        }
        Ok(sum + i64::from(units))
    })?;
    if water != 320 {
        return Err(format!("water_closed drift: {water} != 320"));
    }
    let flight = vm.read_field::<i32>("reach_seam_flight_v1", 0)?;
    let released = vm.read_field::<i32>("reach_seam_released_v1", 0)?;
    let offered = vm.read_field::<i32>("pending_q23", 0)?;
    let donor = vm.read_field::<i32>("cell_outflow", 28)?;
    let recipient = vm.read_field::<i32>("cell_inflow", 29)?;
    if flight != 0 || released < 0 || released != offered || released != donor || released != recipient {
        return Err(format!(
            "river seam receipt disagrees with committed state: flight={flight}, offered={offered}, released={released}, donor={donor}, recipient={recipient}"
        ));
    }
    let mut sheet = 0i64;
    let mut soil = 0i64;
    for c in 0..64 {
        sheet += vm.read_field::<i32>("sheet_water", c).unwrap_or(0) as i64;
        soil += (vm.read_field::<i32>("soil", c).unwrap_or(0)
            + vm.read_field::<i32>("wrack_load", c).unwrap_or(0)) as i64;
    }
    if sheet != 1024 || soil != 12_288 {
        return Err(format!("cell conservation drift: sheet={sheet} soil={soil}"));
    }
    let (mut carbon, mut iron, mut ceramic, mut thermal) = (0i64, 0i64, 0i64, 0i64);
    for s in 0..16 {
        carbon += (vm.read_field::<i32>("site_alder", s).unwrap_or(0)
            + vm.read_field::<i32>("site_fir", s).unwrap_or(0)
            + vm.read_field::<i32>("wood", s).unwrap_or(0)
            + vm.read_field::<i32>("coke", s).unwrap_or(0)
            + vm.read_field::<i32>("gas", s).unwrap_or(0)
            + vm.read_field::<i32>("alloy", s).unwrap_or(0)) as i64;
        iron += (vm.read_field::<i32>("crust_fe", s).unwrap_or(0)
            + vm.read_field::<i32>("oxide_fe", s).unwrap_or(0)
            + vm.read_field::<i32>("iron", s).unwrap_or(0)) as i64;
        ceramic += (vm.read_field::<i32>("rock", s).unwrap_or(0)
            + vm.read_field::<i32>("weir_stone", s).unwrap_or(0)
            + vm.read_field::<i32>("clay_si", s).unwrap_or(0)
            + vm.read_field::<i32>("ceramic_si", s).unwrap_or(0)) as i64;
        thermal += (vm.read_field::<i32>("heat_mj", s).unwrap_or(0)
            + vm.read_field::<i32>("firebox_mj", s).unwrap_or(0)
            + vm.read_field::<i32>("ambient_sink_mj", s).unwrap_or(0)
            + vm.read_field::<i32>("chem_form_mj", s).unwrap_or(0)) as i64;
    }
    if carbon != 320 || iron != 256 || ceramic != 384 || thermal != 3_369_600 {
        return Err(format!(
            "site conservation drift: c={carbon} fe={iron} si={ceramic} th={thermal}"
        ));
    }
    let mut pieces = 0i64;
    for p in 0..32 {
        pieces += (vm.read_field::<i32>("piece_on_board", p).unwrap_or(0)
            + vm.read_field::<i32>("piece_in_tray", p).unwrap_or(0)) as i64;
    }
    if pieces != 32 {
        return Err(format!("chess_pieces_closed drift: {pieces} != 32"));
    }
    let h_e = vm.read_field::<i32>("human_energy_mj", 0).unwrap_or(0)
        + vm.read_field::<i32>("human_reserve_mj", 0).unwrap_or(0)
        + vm.read_field::<i32>("human_heat_mj", 0).unwrap_or(0)
        + vm.read_field::<i32>("human_acoustic_mj", 0).unwrap_or(0);
    if h_e != 20_000 {
        return Err(format!("human_energy_closed drift: {h_e} != 20000"));
    }
    let mut r_e = 0i64;
    for a in 0..3 {
        r_e += (vm.read_field::<i32>("res_energy_mj", a).unwrap_or(0)
            + vm.read_field::<i32>("res_reserve_mj", a).unwrap_or(0)
            + vm.read_field::<i32>("res_heat_mj", a).unwrap_or(0)
            + vm.read_field::<i32>("res_acoustic_mj", a).unwrap_or(0)) as i64;
    }
    if r_e != 60_000 {
        return Err(format!("residents_energy_closed drift: {r_e} != 60000"));
    }
    Ok(())
}

pub fn verify_mind_conservation(vm: &WrelaInstance) -> Result<(), String> {
    let (mut bf, mut lyap) = (0i64, 0i64);
    for s in 0..16 {
        bf += (vm.read_field::<i32>("bf_s0", s).unwrap_or(0)
            + vm.read_field::<i32>("bf_s1", s).unwrap_or(0)
            + vm.read_field::<i32>("bf_s2", s).unwrap_or(0)
            + vm.read_field::<i32>("bf_s3", s).unwrap_or(0)
            + vm.read_field::<i32>("bf_pool", s).unwrap_or(0)) as i64;
        lyap += (vm.read_field::<i32>("lyap_pos", s).unwrap_or(0)
            + vm.read_field::<i32>("lyap_neg", s).unwrap_or(0)) as i64;
    }
    if bf != 327_680 || lyap != 131_072 {
        return Err(format!("mind conservation drift: bf={bf} lyap={lyap}"));
    }
    let mut energy = 0i64;
    for a in 0..2 {
        energy += (vm.read_field::<i32>("res_energy_mj", a).unwrap_or(0)
            + vm.read_field::<i32>("res_heat_mj", a).unwrap_or(0)
            + vm.read_field::<i32>("res_acoustic_mj", a).unwrap_or(0)) as i64;
    }
    if energy != 40_000 {
        return Err(format!("mind_energy_closed drift: {energy} != 40000"));
    }
    Ok(())
}

#[test]
fn unobserved_point_is_not_a_visibility_receipt_or_event() {
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let backend = NorthlightWrelaBackend::new(&bundle, false, None).unwrap();
    let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(backend)).unwrap();
    let addr = server.local_addr();
    let get = |path| http_json_request(addr, "GET", path, None).unwrap();
    let before = get("/api/state");
    let events = get("/api/events?since=0");
    assert_eq!((before.0, events.0), (200, 200));
    for body in [
        "{}",
        r#"{"dir_q14":[0,0,16384]}"#,
        r#"{"origin_mm":[0,0,0],"target_mm":[12000,0,0]}"#,
    ] {
        let (status, body) = http_json_request(addr, "POST", "/api/point", Some(body)).unwrap();
        assert_eq!(status, 400);
        let value: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(value["ok"], false);
        assert!(value["detail"].as_str().unwrap().contains("no checked visitor pointing receipt"));
        assert!(value.get("resident_los").is_none());
    }
    assert!(before == get("/api/state"));
    assert!(events == get("/api/events?since=0"));
    server.shutdown();
}

#[test]
fn visitor_motion_publishes_only_committed_poses_and_forwards_them_to_speech() {
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let mut w = NorthlightWrelaBackend::new(&bundle, false, None).unwrap();
    let snapshot = |b: &NorthlightWrelaBackend| (
        b.world_vm.state().to_vec(), b.world_vm.input().to_vec(), b.world_vm.output().to_vec(),
        b.get_state().human_position_mm, b.gpu_steps_verified_0lsb,
    );
    let absolute = |p| MoveRequest { position_mm: Some(p), delta_mm: None };
    let relative = |d| MoveRequest { position_mm: None, delta_mm: Some(d) };
    let before = snapshot(&w);
    let start = w.current_tick();
    for req in [
        MoveRequest::default(),
        MoveRequest { delta_mm: Some([0; 3]), ..absolute([0, 8000, 0]) },
        relative([i32::MAX, 0, 0]),
    ] {
        assert!(matches!(w.move_human(req), Err(ApiError::BadRequest(_))));
    }
    for req in [
        absolute([-5500, 8000, 0]), // inside the partition
        relative([-6400, 0, 0]), // clear destination behind the partition
        relative([6500, 0, 0]), // above the checked work envelope
        absolute([0, 0, 0]), // floor
    ] {
        assert!(matches!(w.move_human(req), Err(ApiError::Collision(_))));
        assert_eq!(snapshot(&w), before);
    }
    let saved = w.world_vm.input().to_vec();
    for _ in 0..8 {
        assert!(w.world_vm.push_channel("visitor_motion_z_mm_v1", &1_i32.to_le_bytes()).unwrap());
    }
    let full = snapshot(&w);
    assert!(matches!(w.move_human(relative([1, 0, 0])), Err(ApiError::BadRequest(_))));
    assert_eq!(snapshot(&w), full);
    w.world_vm.input_mut().copy_from_slice(&saved);
    let next = w.move_human(absolute([-99, 7000, -1])).unwrap();
    assert_eq!((next.tick, next.position_mm), (start + 1, [-99, 7000, -1]));
    let moved = w.move_human(relative([-100, -100, 0])).unwrap();
    assert_eq!((moved.tick, moved.position_mm), (start + 2, [-199, 6900, -1]));
    assert_eq!(w.committed_visitor_position().unwrap(), moved.position_mm);
    assert_eq!(w.get_state().human_position_mm, moved.position_mm);
    let energy = w.world_receipt("human_energy_mj", 0).unwrap();
    w.step_world_with_visitor([0; 3], 0, 0, 0, 0, 66).unwrap();
    assert_eq!(w.world_receipt("visitor_motion_receipt_v1", 0).unwrap(), 0);
    assert_eq!(w.world_receipt("human_energy_mj", 0).unwrap(), energy - 8);
    assert_eq!(w.world_receipt("visitor_speech_x_dm_v1", 0).unwrap(), 118);
    assert_eq!(w.world_receipt("visitor_speech_y_dm_v1", 0).unwrap(), 69);
    assert_eq!(w.world_receipt("visitor_speech_z_dm_v1", 0).unwrap(), 59);
    assert_eq!(w.world_receipt("obs_visitor_byte_v1", 0).unwrap(), 66);
}

#[test]
fn northlight_shelf_commands_require_explicit_payload_and_paid_owner() {
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let mut world = NorthlightWrelaBackend::new(&bundle, false, None).unwrap();
    let scroll = |action: &str, resident_id, payload| ScrollRequest {
        action: action.to_string(), resident_id, payload, ..Default::default()
    };
    let snapshot = |b: &NorthlightWrelaBackend| (
        b.world_vm.state().to_vec(), b.world_vm.input().to_vec(), b.world_vm.output().to_vec(),
        b.library_pager.slab_reads, b.library_pager.cache_hits,
    );
    let ink = 23100;
    let before = snapshot(&world);
    for invalid in [
        scroll("write", None, None),
        scroll("write", None, Some(vec![ink, ink])),
        scroll("write", Some(3), Some(vec![ink])),
        scroll("read", None, Some(vec![ink])),
        scroll("corrupt", None, None),
        scroll("restore", None, None),
        scroll("unknown", None, None),
        ScrollRequest { slot: Some(1), ..scroll("read", None, None) },
    ] {
        assert!(matches!(world.scroll_shelf(invalid), Err(ApiError::BadRequest(_))));
    }
    for id in [1500, 9600] {
        let req = LibraryReadRequest { volume_id: id, ..Default::default() };
        assert!(matches!(world.read_library(req), Err(ApiError::Forbidden(_))));
    }
    let open = LibraryReadRequest { volume_id: 2, ..Default::default() };
    for req in [
        LibraryReadRequest { read_aloud: Some(true), ..open.clone() },
        LibraryReadRequest { page: Some(8), ..open.clone() },
    ] {
        assert!(matches!(world.read_library(req), Err(ApiError::BadRequest(_))));
    }
    assert_eq!(snapshot(&world), before);
    let declined = world.scroll_shelf(scroll("write", Some(1), Some(vec![ink]))).unwrap();
    assert!(!declined.ok && declined.payload.is_empty());
    assert_eq!(declined.shelf.occupied_slots, 0);
    let written = world.scroll_shelf(scroll("inscribe", Some(0), Some(vec![ink]))).unwrap();
    assert!(written.ok && written.payload.is_empty());
    assert_eq!(world.world_receipt("agent_scroll_wr_ok", 0).unwrap(), 1);
    assert_eq!(world.world_receipt("agent_scroll_wr_ok", 2).unwrap(), 0);
    assert_eq!(world.world_receipt("scroll_word", 0).unwrap(), ink);
    let after_write = snapshot(&world);
    let list = world.scroll_shelf(scroll("list", None, None)).unwrap();
    assert!(list.ok && list.payload.is_empty());
    assert_eq!(list.shelf.occupied_slots, 1);
    assert_eq!(world.get_village_info().scroll_shelf.unwrap(), list.shelf);
    assert!(!list.shelf.last_event.contains(&ink.to_string()));
    assert_eq!(snapshot(&world), after_write);
    let read = world.scroll_shelf(scroll("read", None, None)).unwrap();
    assert!(read.ok);
    assert_eq!(world.world_receipt("agent_scroll_rd_ok", 2).unwrap(), 1);
    assert_eq!(read.payload, [world.world_receipt("obs_scroll_out", 2).unwrap()]);
    let page = world.read_library(open).unwrap();
    assert!(page.ok && page.tokens_read_aloud.is_empty());
    assert_eq!(world.world_receipt("lib_paid_ok", 0).unwrap(), 1);
    assert!(page.resident_reads.iter().all(|r| !r.shelf_visible && r.heard_words.is_empty()));
    assert!(world.lived_ring.iter().all(Vec::is_empty));
}

#[test]
fn local_reply_check_distinguishes_no_draft_from_paid_but_unheard() {
    let empty = ResidentSpeechReceipt::default();
    let cold = CompiledReplyObservation {
        evaluated_drafts: 4,
        stopped_drafts: 3,
        ..CompiledReplyObservation::default()
    };
    assert_eq!(LocalReplyCheck::observe(2, 0, &cold, &empty).status, "visitor_input_not_decoded");
    let check = LocalReplyCheck::observe(2, 2, &cold, &empty);
    assert_eq!(check.status, "no_displayable_draft");
    assert_eq!(check.evaluated_drafts, 4);
    assert_eq!(check.displayable_drafts, 0);
    let warm = CompiledReplyObservation {
        displayable_drafts: 1,
        ..cold
    };
    let unpaid = ResidentSpeechReceipt { rejected: true, ..ResidentSpeechReceipt::default() };
    assert_eq!(LocalReplyCheck::observe(2, 2, &warm, &unpaid).status, "no_affordable_reply_pulse");
    let missed = ResidentSpeechReceipt { paid_pulses: 1, ..ResidentSpeechReceipt::default() };
    assert_eq!(LocalReplyCheck::observe(2, 2, &warm, &missed).status, "paid_reply_not_decoded");
    assert_eq!(VisitorReplyDisposition::from_decoded_pulses(missed.visitor_tokens.len()), VisitorReplyDisposition::NoAudibleReply);
    let decoded = ResidentSpeechReceipt {
        paid_pulses: 1,
        visitor_tokens: vec![speech_byte_token(1, b'A', 4)],
        ..ResidentSpeechReceipt::default()
    };
    assert_eq!(LocalReplyCheck::observe(2, 2, &warm, &decoded).status, "reply_received");
    assert_eq!(VisitorReplyDisposition::from_decoded_pulses(decoded.visitor_tokens.len()), VisitorReplyDisposition::ReplyReceived);
}

#[test]
fn northlight_external_work_requires_a_paid_body_at_the_requested_site() {
    let bundle = CompiledNorthlightBundle::compile(None).expect("Northlight checked bundle");
    let mut world = NorthlightWrelaBackend::new(&bundle, false, None).expect("Northlight");
    let prepare = |world: &mut NorthlightWrelaBackend, available_mj| {
        // Exercise the cartridge's existing first-tick reserve control.
        // Terrace starts at (4,2); one paid south step brings it to site 2.
        world.world_vm = bundle.world.spawn_vm().unwrap();
        world.step_world([0, 3, 0], 0, 0, 0, (available_mj + 1) << 2).unwrap();
        let location = ResidentLocation::read(&world.world_vm, 1).unwrap();
        assert_eq!(location.cell, [4, 3]);
        assert_eq!(location.site, Some(2));
        assert_eq!(world.world_receipt("res_energy_mj", 1).unwrap(), available_mj - 2);
    };
    let act = |name: &str, site_id| ValleyActionRequest {
        action: name.to_string(), resident_id: Some(1), site_id: Some(site_id),
        target_x: None, target_z: None, damper_open: Some(true), auto_stoke: None, count: Some(1),
    };

    prepare(&mut world, 7);
    let old_tick = world.current_tick();
    let denied = world.valley_action(act("stoke", 3)).unwrap();
    assert!(!denied.executed);
    assert_eq!(denied.site_id, Some(2));
    assert_eq!(denied.reason.as_deref(), Some("requested_site_not_reached"));
    assert_eq!(denied.steps_taken, 0, "denied movement is not locomotion");
    assert_eq!(world.current_tick(), old_tick + 1, "send only the denied move, not stale-site work");
    assert_eq!(world.world_receipt("Teleop__paid", 1).unwrap(), 0);

    let at_site_but_unfunded = world.valley_action(act("stoke", 2)).unwrap();
    assert!(!at_site_but_unfunded.executed, "a local unpaid stoke is not work");
    assert_eq!(world.world_receipt("air_damper", 2).unwrap(), 0);

    prepare(&mut world, 50);
    let placed = world.valley_action(act("build_weir", 3)).unwrap();
    assert!(placed.executed);
    assert_eq!(placed.site_id, Some(3));
    assert_eq!(placed.steps_taken, 2);
    assert_eq!(world.world_receipt("weir_applied_actor_v1", 3).unwrap(), 2);
    assert_eq!(world.world_receipt("weir_applied_rock_v1", 3).unwrap(), 1);
    assert_eq!(world.world_receipt("weir_stone", 2).unwrap(), 0);
    assert_eq!(world.world_receipt("weir_stone", 3).unwrap(), 1);
    assert_eq!(world.world_receipt("res_energy_mj", 1).unwrap(), 41);
    let stoked = world.valley_action(act("stoke", 3)).unwrap();
    assert!(stoked.executed);
    assert_eq!(world.world_receipt("air_damper", 3).unwrap(), 1);

    let mut unknown = act("build_weir", 3);
    unknown.resident_id = Some(3);
    let before = world.current_tick();
    assert!(matches!(world.valley_action(unknown), Err(ApiError::BadRequest(_))));
    assert_eq!(world.current_tick(), before);

    for _ in 0..8 {
        assert!(world.world_vm.push_channel("agent_cmd0", &0_i32.to_le_bytes()).unwrap());
    }
    let before = (world.world_vm.state().to_vec(), world.world_vm.input().to_vec(),
        world.world_vm.output().to_vec());
    match world.step_resident_command(1, 13, 0) {
        Err(error) => assert!(error.contains("agent_cmd0 full"), "{error}"),
        Ok(_) => panic!("a failed transaction issued an accepted-frame borrow"),
    }
    assert_eq!(world.world_vm.state(), before.0);
    assert_eq!(world.world_vm.input(), before.1);
    assert_eq!(world.world_vm.output(), before.2);
}

#[test]
fn northlight_rejects_full_speech_input_without_partial_frame() {
    let bundle = CompiledNorthlightBundle::compile(None).expect("Northlight checked bundle");
    let mut backend = NorthlightWrelaBackend::new(&bundle, false, None).expect("northlight");
    let empty_input = backend.world_vm.input().to_vec();
    let channel = "visitor_speech_z_mm_v1";
    for _ in 0..8 {
        assert!(backend.world_vm.push_channel(channel, &0_i32.to_le_bytes()).unwrap());
    }
    let before = (
        backend.world_vm.state().to_vec(),
        backend.world_vm.input().to_vec(),
        backend.world_vm.output().to_vec(),
    );
    let err = backend.step_world_with_visitor([0; 3], 0, 0, 0, 0, 66).unwrap_err();
    assert!(err.contains("visitor_speech_z_mm_v1 full"), "{err}");
    assert_eq!(backend.world_vm.state(), before.0.as_slice());
    assert_eq!(backend.world_vm.input(), before.1.as_slice());
    assert_eq!(backend.world_vm.output(), before.2.as_slice());
    backend.world_vm.input_mut().copy_from_slice(&empty_input);
    backend.step_world_with_visitor([0; 3], 0, 0, 0, 0, 66).unwrap();
    assert_eq!(backend.world_receipt("obs_visitor_byte_v1", 0).unwrap(), 66);
    // The cold HTTP chatter transport has no scripted text or source context.
    let cold = backend.chatter(ChatterRequest::default()).unwrap();
    assert_eq!(cold.rounds_executed, 0);
    assert!(cold.exchanges.is_empty());
    let audible = backend.speak_resident(0, Some(1), &[0, b'B'], true).unwrap();
    assert_eq!(audible.peer_bytes, [0, b'B']);
    assert_eq!(audible.visitor_bytes, [0, b'B']);
    assert_eq!(audible.jointly_heard_bytes, [0, b'B']);
    assert_eq!(audible.cost_mj, 16);

    for _ in 0..4 {
        backend.move_human(MoveRequest { position_mm: None, delta_mm: Some([5000, 0, 6000]) }).unwrap();
    }
    let private = backend.speak_resident(0, Some(1), b"C", true).unwrap();
    assert_eq!(private.peer_bytes, b"C");
    assert!(private.visitor_bytes.is_empty());
    assert!(private.jointly_heard_bytes.is_empty());
    assert_eq!(private.peer_energy_uj, 0);
    assert!(backend.lived_ring[0].is_empty());
    assert_eq!(backend.lived_ring[1], [
        HeardEpisode { bytes: vec![0, b'B'], chatter_cue: true },
        HeardEpisode { bytes: vec![b'C'], chatter_cue: true },
    ]);
    assert_eq!(backend.lived_ring[2], [
        HeardEpisode { bytes: vec![0, b'B'], chatter_cue: false },
        HeardEpisode { bytes: vec![b'C'], chatter_cue: false },
    ]);
    let unheard = backend.chatter(ChatterRequest {
        speaker_resident_id: Some(2), ..Default::default()
    }).unwrap();
    assert_eq!(unheard.rounds_executed, 0);
}

#[test]
fn paid_peer_arrivals_replay_only_in_the_receivers_own_session() {
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let run = |tail: u8, soundproof: bool| {
        let mut session = NorthlightWrelaBackend::new(&bundle, false, None).unwrap()
            .with_soundproof_wall(soundproof);
        let before = session.wmind_residents.clone();
        let bytes = [0, b'Q', 255, tail];
        let sent = session.speak_resident(0, None, &bytes, true).unwrap();
        assert_eq!((sent.paid_pulses, sent.cost_mj), (4,32));
        assert!(sent.peer_bytes.is_empty() && sent.jointly_heard_bytes.is_empty());
        assert!(session.lived_ring[0].is_empty());
        assert_eq!(session.lived_ring[1], [
            HeardEpisode { bytes: bytes.to_vec(), chatter_cue: false },
        ]);
        if soundproof {
            assert!(session.lived_ring[2].is_empty());
        } else {
            assert_eq!(session.lived_ring[2], session.lived_ring[1]);
        }
        assert!(session.wmind_residents == before);
        let report = session.sleep(SleepRequest { resident_id: Some(2), ticks: Some(1) }).unwrap();
        assert_eq!(report.reports[0].trainer_batches_completed, usize::from(!soundproof));
        assert!(session.wmind_residents[..2] == before[..2]);
        assert_eq!(session.wmind_residents[2] == before[2], soundproof);
        assert_eq!(session.wmind_teach_turns, [0; 3]);
        session.wmind_residents.remove(2)
    };
    assert!(run(b'A', false) != run(b'B', false));
    assert!(run(b'A', true) == run(b'B', true));
}

#[test]
fn paid_reply_replay_respects_query_boundary_and_acoustic_order() {
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let mut session = NorthlightWrelaBackend::new(&bundle, false, None).unwrap();
    let say = |text: &str| TalkRequest { text: Some(text.into()), ..Default::default() };
    // Warm a single owner only through physical receipts and compiled replay.
    session.talk(say("aaabaaabaaa")).unwrap();
    session.sleep(SleepRequest { resident_id: Some(0), ticks: Some(4) }).unwrap();
    let rings = session.lived_ring.clone();
    let cursors = session.lived_next;
    let turns = session.wmind_teach_turns.clone();
    let query = session.talk(say("?aaa")).unwrap();
    assert!(!query.resident_outcomes[0].response_tokens.is_empty());
    assert!(session.lived_ring == rings);
    assert_eq!(session.lived_next, cursors);
    assert_eq!(session.wmind_teach_turns, turns);
    let turn = session.talk(say("aaa")).unwrap();
    let reply = &turn.resident_outcomes[0].response_tokens;
    assert!(!reply.is_empty());
    for i in [1, 2] {
        let fresh = &session.lived_ring[i][rings[i].len()..];
        assert_eq!(fresh.len(), 2);
        assert_eq!(fresh[0].bytes, b"aaa");
        assert!(fresh[0].chatter_cue);
        assert_eq!(fresh[1].bytes.len(), reply.len());
        assert_eq!(fresh[1].bytes.as_slice(), turn.resident_outcomes[0].response_transcript.as_bytes());
        assert!(!fresh[1].chatter_cue);
        assert_eq!(session.wmind_teach_turns[i], turns[i]+1);
    }
}

fn resident_reply_seed(tick: u64, slot: usize) -> u64 {
    tick.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (slot as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)
}

#[test]
fn resident_reply_seed_wraps_for_all_slots() {
    // At tick 2 the tick product and both nonzero slots' products exceed u64.
    assert_eq!(resident_reply_seed(2, 0), 0x8336_B41F_E270_1D93);
    assert_eq!(resident_reply_seed(2, 1), 0x42DE_7DA8_C75D_3358);
    assert_eq!(resident_reply_seed(2, 2), 0x0266_2535_A83A_4901);
}

fn stage_u8(stage: CurriculumStage) -> u8 {
    match stage {
        CurriculumStage::Stage1PrimersLexicon => 1,
        CurriculumStage::Stage2SimpleWikiOpenTextbooks => 2,
        CurriculumStage::Stage3FullKnowledgeClassics => 3,
        CurriculumStage::SealedEvalZone15 => 15,
    }
}

fn pack_chess_cmd(op: u8, src_sq: u8, dst_sq: u8, actor: u8) -> i32 {
    (i32::from(op) & 3)
        | ((i32::from(src_sq) & 63) << 2)
        | ((i32::from(dst_sq) & 63) << 8)
        | ((i32::from(actor) & 3) << 14)
}

fn pack_library_cmd(op: u8, vol_id: u32, page: u16, lic: bool, eval_unlocked: bool) -> i32 {
    (i32::from(op) & 3)
        | (((vol_id as i32) & 16_383) << 2)
        | (((page as i32) & 7) << 16)
        | (i32::from(lic) << 19)
        | (i32::from(eval_unlocked) << 20)
}

fn parse_chess_square(s: &str) -> Option<u8> {
    let b = s.trim().as_bytes();
    if b.len() != 2 {
        return None;
    }
    let f = b[0].to_ascii_lowercase().checked_sub(b'a')?;
    let r = b[1].checked_sub(b'1')?;
    if f < 8 && r < 8 {
        Some(r * 8 + f)
    } else {
        None
    }
}

fn chess_piece_symbol(kind: i32) -> &'static str {
    match kind {
        1 => "P", 2 => "N", 3 => "B", 4 => "R", 5 => "Q", 6 => "K",
        9 => "p", 10 => "n", 11 => "b", 12 => "r", 13 => "q", 14 => "k",
        _ => ".",
    }
}

fn chess_piece_color(kind: i32) -> &'static str {
    if kind >= 9 { "black" } else if kind >= 1 { "white" } else { "none" }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn read_resident_file(path: &Path, slot: usize) -> Result<(Wmind04Checkpoint, usize), String> {
    let bytes = fs::read(path).map_err(|e| format!("read WMIND04 {}: {e}", path.display()))?;
    let loaded = decode_wmind04_slabs(&bytes)
        .map_err(|e| format!("load WMIND04 {}: {e}", path.display()))?;
    if loaded.resident_id != slot as u32 {
        return Err(format!(
            "WMIND04 {} belongs to resident {}, expected slot {slot}",
            path.display(), loaded.resident_id
        ));
    }
    Ok((loaded, bytes.len()))
}

#[test]
fn resident_import_rejects_a_late_missing_torn_or_swapped_file_before_swap() {
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let mut session = NorthlightWrelaBackend::new(&bundle, false, None).unwrap();
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("wrela-slots-{}-{stamp}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let request = CheckpointRequest { dir: Some(dir.display().to_string()) };
    let before = session.wmind_residents.clone();
    let mut incoming = before.clone();
    incoming[0].days_lived += 1;
    incoming[1].days_lived += 2;
    session.wmind_momenta[0].byte_head[0] = 19;
    for slot in 0..2 {
        save_wmind04_slabs_atomic(&incoming[slot], &dir.join(RESIDENT_FILENAMES[slot])).unwrap();
    }
    let last = dir.join(RESIDENT_FILENAMES[2]);
    for condition in ["missing", "torn", "swapped"] {
        match condition {
            "missing" => assert!(!last.exists()),
            "torn" => fs::write(&last, b"WMIND04").unwrap(),
            _ => { save_wmind04_slabs_atomic(&incoming[1], &last).unwrap(); }
        }
        assert!(session.load_checkpoints(request.clone()).is_err(), "{condition}");
        assert!(session.wmind_residents == before, "partial resident load: {condition}");
        assert_eq!(session.wmind_momenta[0].byte_head[0], 19);
        assert_eq!(session.wmind_loaded_from_disk, [false; 3]);
        assert_eq!(session.wmind_last_bytes, [0; 3]);
        assert!(session.checkpoint_dir.is_none());
    }
    // A legacy filename for the correct slot is accepted by identity.
    fs::remove_file(&last).unwrap();
    let alt = dir.join(RESIDENT_ALT_FILENAMES[2]);
    save_wmind04_slabs_atomic(&incoming[2], &alt).unwrap();
    session.load_checkpoints(request).unwrap();
    assert!(session.wmind_residents == incoming);
    assert_eq!(session.wmind_momenta[0].byte_head[0], 0);
    assert_eq!(session.wmind_loaded_from_disk, [true; 3]);
    assert_eq!(session.wmind_last_bytes[2], fs::metadata(&alt).unwrap().len() as usize);
    assert_eq!(session.checkpoint_dir.as_ref(), Some(&dir));
    fs::remove_dir_all(&dir).unwrap();
}

fn find_resident_wmind_in_dir(dir: &Path, slot: usize) -> Option<PathBuf> {
    let p1 = dir.join(RESIDENT_FILENAMES[slot]);
    if p1.is_file() {
        return Some(p1);
    }
    let p2 = dir.join(RESIDENT_ALT_FILENAMES[slot]);
    if p2.is_file() {
        return Some(p2);
    }
    None
}

fn speech_byte_token(token_id: u32, byte: u8, intensity_mj: i32) -> TokenDto {
    TokenDto {
        token_id,
        // One pulse transports one byte. Hex keeps partial UTF-8 reversible;
        // transcript is a lossy display view only.
        symbol: format!("{byte:02x}"),
        intensity_mj: intensity_mj as u32,
        duration_ms: (wrela_host::time_bridge::BASE_US / 1000) as u16,
        pitch_q8: 0,
    }
}

fn speech_receipt_byte(word: i32) -> Result<Option<u8>, ApiError> {
    match word {
        0 => Ok(None),
        1..=256 => Ok(Some((word - 1) as u8)),
        _ => Err(ApiError::BadRequest("invalid compiled speech receipt".into())),
    }
}

/// One physical receive episode, framed for the existing WMIND04 ABI.
/// The reset bit is separate from all eight signal bits. STX and ETX
/// are model delimiters, never extra sensor receipts or salience labels.
fn frame_heard_episode(heard: &[u8]) -> (Vec<i32>, Vec<i32>) {
    let tokens = std::iter::once(0x02 | 256)
        .chain(heard.iter().copied().map(i32::from))
        .collect();
    let targets = heard.iter().copied().map(i32::from)
        .chain(std::iter::once(0x03))
        .collect();
    (tokens, targets)
}

#[test]
fn heard_episode_framing_keeps_every_byte_and_eos_once() {
    for size in [1, 2, 30, 31, 32, 33, 127, 128] {
        let raw: Vec<_> = (0..size).map(|i| [0u8, 2, 3, 255, 64][i % 5]).collect();
        let (tokens, targets) = frame_heard_episode(&raw);
        assert_eq!(tokens.len(), size + 1);
        assert_eq!(targets.len(), size + 1);
        assert_eq!(tokens[0], 0x102);
        assert_eq!(targets[size], 0x03);
        for (i, b) in raw.iter().enumerate() {
            assert_eq!(tokens[i + 1], i32::from(*b));
            assert_eq!(targets[i], i32::from(*b));
        }
    }
}

#[test]
fn failed_final_optimizer_plane_publishes_no_owner_or_replay_cursor() {
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let mut session = NorthlightWrelaBackend::new(&bundle, false, None).unwrap();
    session.talk(TalkRequest { text: Some("Rain?".into()), ..Default::default() }).unwrap();
    let listeners: Vec<_> = session.lived_ring.iter().enumerate()
        .filter_map(|(i, ring)| (!ring.is_empty()).then_some(i)).collect();
    assert!(listeners.len() > 1, "need distinct owners of real acoustic receipts");
    let last = *listeners.last().unwrap();
    // The last owner has a torn twelfth plane. Even if this short
    // exposure produces no deep events, its transport must be validated.
    let tail = session.wmind_momenta[last].deep_to_slow.pop().unwrap();
    let weights = session.wmind_residents.clone();
    let moments = session.wmind_momenta.clone();
    let before_world = session.world_vm.state().to_vec();
    let cursors = session.lived_next;
    let cycles = session.wmind_sleep_cycles.clone();
    let request = || SleepRequest { resident_id: None, ticks: Some(1) };
    let error = session.sleep(request()).unwrap_err();
    assert!(matches!(error, ApiError::BadRequest(msg) if msg.contains("cascade plane lengths")));
    assert!(session.wmind_residents == weights && session.wmind_momenta == moments);
    assert!(session.world_vm.state() == before_world.as_slice());
    assert_eq!(session.lived_next, cursors);
    assert_eq!(session.wmind_sleep_cycles, cycles);

    session.wmind_momenta[last].deep_to_slow.push(tail);
    let retry = session.sleep(request()).unwrap();
    // A retry cannot inherit scratch left by the interrupted trainer.
    let mut clean = NorthlightWrelaBackend::new(&bundle, false, None).unwrap();
    clean.talk(TalkRequest { text: Some("Rain?".into()), ..Default::default() }).unwrap();
    let control = clean.sleep(request()).unwrap();
    assert!(session.wmind_residents == clean.wmind_residents);
    assert!(session.wmind_momenta == clean.wmind_momenta);
    assert_eq!(session.lived_next, clean.lived_next);
    assert_eq!(session.wmind_sleep_cycles, clean.wmind_sleep_cycles);
    assert_eq!(serde_json::to_value(&retry).unwrap(), serde_json::to_value(control).unwrap());
    for i in 0..3 {
        let expected = usize::from(listeners.contains(&i));
        assert_eq!(retry.reports[i].trainer_batches_completed, expected);
        assert_eq!(session.lived_next[i], expected);
        assert_eq!(session.wmind_sleep_cycles[i], expected as u64);
        assert_eq!(session.wmind_residents[i] != weights[i], expected != 0);
    }
}

#[test]
fn heard_episode_tail_reaches_only_the_audible_residents_compiled_sleep() {
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let run = |tail: char| {
        let mut session = NorthlightWrelaBackend::new(&bundle, false, None).unwrap()
            .with_soundproof_wall(true);
        let utterance = format!("{}{}", "01234567".repeat(5), tail);
        let response = session.talk(TalkRequest {
            text: Some(utterance.clone()),
            ..Default::default()
        }).unwrap();
        assert_eq!(response.resident_outcomes[0].acoustic_arrival.received_transcript, utterance);
        assert!(response.resident_outcomes[2].acoustic_arrival.received_tokens.is_empty());
        let closed = session.wmind_residents[2].clone();
        let first = session.sleep(SleepRequest {
            resident_id: Some(0), ticks: Some(1),
        }).unwrap();
        assert_eq!(first.reports[0].episodes_replayed, 1);
        assert_eq!(session.lived_next, [1, 0, 0]);
        let trained = session.wmind_residents[0].clone();

        // A second complete, short episode must not be starved by
        // repeatedly starting a one-batch sleep request at index zero.
        session.talk(TalkRequest { text: Some("x".into()), ..Default::default() }).unwrap();
        session.sleep(SleepRequest { resident_id: Some(0), ticks: Some(1) }).unwrap();
        assert_eq!(session.lived_next, [2, 0, 0]);
        assert!(session.sleep(SleepRequest { resident_id: Some(3), ticks: Some(1) }).is_err());
        assert_eq!(session.lived_next, [2, 0, 0]);
        let silent = session.sleep(SleepRequest { resident_id: Some(2), ticks: Some(1) }).unwrap();
        assert_eq!(silent.reports[0].trainer_batches_completed, 0);
        assert!(closed == session.wmind_residents[2]);
        trained
    };
    // The previous fixed 32-position packing produced identical batches.
    // This is learning sensitivity, not language quality or generalization.
    assert!(run('A') != run('B'), "lost the only differing audible byte");
}

fn resolve_cartridge_path(rel: &str) -> PathBuf {
    let p = PathBuf::from(rel);
    if p.exists() {
        return p;
    }
    let up = PathBuf::from("../..").join(rel);
    if up.exists() {
        return up;
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").join(rel)
}

fn spawn_oracle_worker(oracle_bin: Option<&Path>) -> Result<OracleWorker, String> {
    let default_oracle =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let client = if let Some(p) = oracle_bin {
        OracleClient::discover(Some(p))
    } else {
        OracleClient::discover(None).or_else(|_| OracleClient::discover(Some(&default_oracle)))
    }
    .map_err(|e| format!("discover wrela-oracle: {e}"))?;
    client
        .spawn_worker()
        .map_err(|e| format!("spawn wrela-oracle: {e}"))
}

pub fn http_json_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String), String> {
    let mut stream = TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    let payload = body.unwrap_or("");
    let req = if body.is_some() {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
            payload.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
    };
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write {method} {path}: {e}"))?;
    let mut raw = String::new();
    stream
        .read_to_string(&mut raw)
        .map_err(|e| format!("read {method} {path}: {e}"))?;
    let (head, resp_body) = raw
        .split_once("\r\n\r\n")
        .ok_or_else(|| format!("malformed HTTP response for {method} {path}"))?;
    let status = head
        .lines()
        .next()
        .unwrap_or("")
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| "invalid HTTP status line".to_string())?;
    Ok((status, resp_body.to_string()))
}

fn run_self_check(
    bundle: &CompiledNorthlightBundle,
    use_gpu: bool,
) -> Result<serde_json::Value, String> {
    let tmp_dir = std::env::temp_dir().join(format!("wrela_dialogue_check_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_dir);
    fs::create_dir_all(&tmp_dir).map_err(|e| format!("mkdir {}: {e}", tmp_dir.display()))?;

    let reply_observation = Arc::new(Mutex::new(None));
    let mut backend = NorthlightWrelaBackend::new(bundle, use_gpu, Some(tmp_dir.clone()))?
        .with_soundproof_wall(true);
    backend.local_reply_check = Some(Arc::clone(&reply_observation));
    let adapter = backend.gpu_adapter_name().unwrap_or("wasmtime-cpu").to_string();
    let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(backend))
        .map_err(|e| format!("start server: {e}"))?;
    let addr = server.local_addr();

    let res = (|| -> Result<serde_json::Value, String> {
        let (st, _) = http_json_request(addr, "GET", "/api/health", None)?;
        if st != 200 {
            return Err(format!("GET /api/health failed: {st}"));
        }
        let (st, v0_raw) = http_json_request(addr, "GET", "/api/valley", None)?;
        if st != 200 {
            return Err(format!("GET /api/valley failed: {st}"));
        }
        let v0: NorthlightLiveSnapshotDto =
            serde_json::from_str(&v0_raw).map_err(|e| format!("parse /api/valley: {e}"))?;
        if !v0.conservation_laws_verified || v0.conservation_laws_count != 10
            || bundle.world.certified_integer_laws != 10 || bundle.mind.certified_integer_laws != 3
        {
            return Err("NorthlightLiving 10/10 conservation laws failed".into());
        }

        // Negative control: indoor chop fails closed.
        let (_, ic_raw) = http_json_request(
            addr,
            "POST",
            "/api/valley",
            Some(r#"{"action":"chop","resident_id":0}"#),
        )?;
        let ic: ValleyActionResponse =
            serde_json::from_str(&ic_raw).map_err(|e| format!("parse indoor chop: {e}"))?;
        if ic.executed {
            return Err("indoor chop must fail closed".into());
        }

        // Positive causal actions: walk -> chop -> mine -> build_weir.
        let (_, chop_raw) = http_json_request(
            addr,
            "POST",
            "/api/valley",
            Some(r#"{"action":"chop","resident_id":0,"site_id":1}"#),
        )?;
        let chop: ValleyActionResponse =
            serde_json::from_str(&chop_raw).map_err(|e| format!("parse chop: {e}"))?;
        if !chop.executed || (chop.snapshot.valley_tree_felled_bits & (1 << 1)) == 0 {
            return Err("outdoor chop failed".into());
        }
        let (_, mine_raw) = http_json_request(
            addr,
            "POST",
            "/api/valley",
            Some(r#"{"action":"mine","resident_id":0,"site_id":5,"count":2}"#),
        )?;
        let mine: ValleyActionResponse =
            serde_json::from_str(&mine_raw).map_err(|e| format!("parse mine: {e}"))?;
        if !mine.executed
            || mine.snapshot.mine_depth[5] != 2
            || mine.snapshot.chunk_pager.mass_conservation_drift != 0
        {
            return Err("outdoor mine + ChunkPager conservation failed".into());
        }
        let (_, weir_raw) = http_json_request(
            addr,
            "POST",
            "/api/valley",
            Some(r#"{"action":"build_weir","resident_id":1,"site_id":1,"count":2}"#),
        )?;
        let weir: ValleyActionResponse =
            serde_json::from_str(&weir_raw).map_err(|e| format!("parse weir: {e}"))?;
        if !weir.executed || weir.snapshot.weir_height[1] != 2 {
            return Err("weir construction failed".into());
        }

        // Study 3D chess + Zone 15 403 fail-closed + talk + sleep + WNLD01 checkpoint roundtrip.
        let (st, ch_raw) = http_json_request(
            addr,
            "POST",
            "/api/chess",
            Some(r#"{"action":"move","from":"e2","to":"e4"}"#),
        )?;
        let ch: ChessActionResponse =
            serde_json::from_str(&ch_raw).map_err(|e| format!("parse chess: {e}"))?;
        if st != 200 || !ch.executed || ch.state.pieces_closed_total != 32 {
            return Err("Study 3D chess move failed".into());
        }
        let (st_z15, _) = http_json_request(
            addr,
            "POST",
            "/api/library/read",
            Some(r#"{"volume_id":1500,"page":0}"#),
        )?;
        if st_z15 != 403 {
            return Err(format!("Zone 15 must fail closed with 403, got {st_z15}"));
        }
        let (st_t, tk_raw) = http_json_request(
            addr,
            "POST",
            "/api/talk",
            Some(r#"{"text":"?river stone"}"#),
        )?;
        let tk: TalkResponse =
            serde_json::from_str(&tk_raw).map_err(|e| format!("parse talk: {e}"))?;
        if st_t != 200
            || tk.resident_outcomes[0].response_transcript.starts_with("wrela:h=")
            || !tk.resident_outcomes[2].acoustic_arrival.received_tokens.is_empty()
            || !tk.resident_outcomes[2].response_transcript.is_empty()
            || tk.resident_outcomes[0].acoustic_arrival.received_transcript != "river stone"
        {
            return Err("BlanketScope behind-wall silence or compiled reply check failed".into());
        }
        let reply_observation = reply_observation.lock()
            .map_err(|_| "local reply check interrupted".to_string())?.take()
            .ok_or_else(|| "missing local reply check receipt".to_string())?;
        let hearth = &tk.resident_outcomes[0];
        if reply_observation.visitor_emitted_pulses != tk.emitted_tokens.len()
            || reply_observation.resident_decoded_pulses != hearth.acoustic_arrival.received_tokens.len()
            || reply_observation.visitor_decoded_reply_pulses != hearth.response_tokens.len()
            || hearth.reply_disposition != Some(VisitorReplyDisposition::from_decoded_pulses(hearth.response_tokens.len()))
        {
            return Err("reply observation did not match checked transport receipts".into());
        }
        // Awake teaching turn populates non-occluded lived ring buffers for compiled /api/sleep!
        let (st_aw, _) = http_json_request(
            addr,
            "POST",
            "/api/talk",
            Some(r#"{"text":"water flows downhill through stone"}"#),
        )?;
        if st_aw != 200 {
            return Err(format!("awake /api/talk failed: {st_aw}"));
        }
        let (st_s, _) = http_json_request(addr, "POST", "/api/sleep", Some(r#"{"ticks":2}"#))?;
        if st_s != 200 {
            return Err(format!("POST /api/sleep failed: {st_s}"));
        }
        let (st_sv, _) = http_json_request(addr, "POST", "/api/checkpoint/save", Some("{}"))?;
        let (st_ld, _) = http_json_request(addr, "POST", "/api/checkpoint/load", Some("{}"))?;
        if st_sv != 200 || st_ld != 200 {
            return Err(format!("WMIND04 checkpoint roundtrip failed: save={st_sv} load={st_ld}"));
        }

        Ok(serde_json::json!({
            "ok": true,
            "check_passed": true,
            "service": "wrela-tcb-dialogue",
            "world_cartridge": bundle.world.name,
            "mind_cartridge": bundle.mind.name,
            "world_sram_bytes": bundle.world.wgsl_sram_bytes,
            "mind_sram_bytes": bundle.mind.wgsl_sram_bytes,
            "gpu": use_gpu,
            "adapter": adapter,
            "wmind04_params_per_resident": Wmind04Config::scale_default(2026, DEFAULT_THETA_CHUNK_Q12).total_params(),
            "compiled_reply_hearth": tk.resident_outcomes[0].response_transcript,
            "reply_check": reply_observation,
            "check_scope": "development smoke: receipts, ledger and persistence; not learned language",
            "world_laws_proved": bundle.world.certified_integer_laws,
            "mind_laws_proved": bundle.mind.certified_integer_laws,
            "mind_laws_subject": "standalone ByteLatentMindWorld fixture, not live WMIND04",
            "felled_bits": chop.snapshot.valley_tree_felled_bits,
            "mine_depth_site5": mine.snapshot.mine_depth[5],
            "chunk_pager_drift": mine.snapshot.chunk_pager.mass_conservation_drift,
            "weir_height_site1": weir.snapshot.weir_height[1],
            "chess_pieces_closed": ch.state.pieces_closed_total,
            "zone15_denied_403": true,
            "soundproof_alcove_silent": true,
            "checkpoint_roundtrip_ok": true
        }))
    })();

    server.shutdown();
    let _ = fs::remove_dir_all(&tmp_dir);
    res
}

struct ReplAlcoveFrame {
    session: u64,
    tick: u64,
    header_tick: u32,
    position: [i32; 3],
    look: [i32; 3],
    bmp: Vec<u8>,
}

fn wait_repl_alcove_frame(addr: SocketAddr, extent: AlcoveExtent) -> Result<ReplAlcoveFrame, String> {
    let expected_bmp = extent.bmp_len();
    let response_limit = expected_bmp + 4096;
    if !addr.ip().is_loopback() {
        return Err("the checked Alcove observer requires loopback".into());
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("the checked frame did not finish in ten seconds".into());
        }
        let timeout = remaining.min(Duration::from_millis(750));
        let mut stream = TcpStream::connect_timeout(&addr, timeout).map_err(|e| e.to_string())?;
        stream.set_read_timeout(Some(timeout)).map_err(|e| e.to_string())?;
        stream.set_write_timeout(Some(timeout)).map_err(|e| e.to_string())?;
        write!(stream, "GET /api/alcove.bmp HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
            .map_err(|e| e.to_string())?;
        let mut response = Vec::new();
        stream.take(response_limit as u64 + 1)
            .read_to_end(&mut response).map_err(|e| e.to_string())?;
        if response.len() > response_limit {
            return Err("the Alcove response exceeded its fixed transport limit".into());
        }
        let split = response.windows(4).position(|part| part == b"\r\n\r\n")
            .filter(|pos| *pos <= 4096)
            .ok_or("missing Alcove frame headers")?;
        let head = std::str::from_utf8(&response[..split]).map_err(|e| e.to_string())?;
        let status = head.lines().next().and_then(|line| line.split_ascii_whitespace().nth(1));
        match status {
            Some("202") if response.len() == split + 4 => {
                thread::sleep(Duration::from_millis(80));
                continue;
            }
            Some("503") => return Err("no checked frame at this pose; confirm --alcove-observer and move or try again".into()),
            Some("200") => {}
            Some(code) => return Err(format!("Alcove observer returned HTTP {code}")),
            None => return Err("missing Alcove HTTP status".into()),
        }
        let get = |name: &str| {
            head.lines()
                .filter_map(|line| line.split_once(':'))
                .find_map(|(key, val)| key.eq_ignore_ascii_case(name).then_some(val.trim()))
        };
        let bmp = &response[split + 4..];
        if !matches!(get("Content-Type"), Some("image/bmp"))
            || get("Content-Length").and_then(|n| n.parse::<usize>().ok()) != Some(expected_bmp)
            || bmp.len() != expected_bmp
            || &bmp[..2] != b"BM"
            || &bmp[10..14] != 54u32.to_le_bytes().as_slice()
            || &bmp[18..22] != (extent.width() as i32).to_le_bytes().as_slice()
            || &bmp[22..26] != (-(extent.height() as i32)).to_le_bytes().as_slice()
            || &bmp[28..30] != 24u16.to_le_bytes().as_slice()
        {
            return Err("not the expected lossless checked Alcove frame".into());
        }
        let session = get("X-Wrela-Session")
            .filter(|s| s.len() == 16)
            .and_then(|s| u64::from_str_radix(s, 16).ok())
            .ok_or("missing local session identity")?;
        let tick = get("X-Wrela-World-Tick").and_then(|n| n.parse().ok()).ok_or("missing world tick")?;
        let header_tick = get("X-Wrela-Header-Tick").and_then(|n| n.parse().ok()).ok_or("missing frame tick")?;
        let position = parse_repl_triplet(get("X-Wrela-Position-MM").ok_or("missing committed position")?.split(','))
            .ok_or("invalid committed position")?;
        let look = parse_repl_triplet(get("X-Wrela-Look-Q14").ok_or("missing committed look")?.split(','))
            .ok_or("invalid committed look")?;
        return Ok(ReplAlcoveFrame { session, tick, header_tick, position, look, bmp: bmp.to_vec() });
    }
}

fn parse_repl_triplet<'a>(mut words: impl Iterator<Item = &'a str>) -> Option<[i32; 3]> {
    let result = [
        words.next()?.parse().ok()?,
        words.next()?.parse().ok()?,
        words.next()?.parse().ok()?,
    ];
    words.next().is_none().then_some(result)
}

fn save_repl_alcove_frame(addr: SocketAddr, name: &str, extent: AlcoveExtent) -> Result<(u16, String), String> {
    let path = Path::new(name);
    if !path.extension().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("bmp")) {
        return Err("use /frame <new-file.bmp>".into());
    }
    if path.try_exists().map_err(|e| e.to_string())? {
        return Err("frame destination already exists; choose a new name".into());
    }
    let frame = wait_repl_alcove_frame(addr, extent)?;
    let file = fs::OpenOptions::new().write(true).create_new(true).open(path);
    let mut file = file.map_err(|e| format!("create {}: {e}", path.display()))?;
    file.write_all(&frame.bmp).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok((200, format!("Saved {} · session {:016x} · world {} / frame {} · position {:?} mm · look {:?} Q14",
        path.display(), frame.session, frame.tick, frame.header_tick, frame.position, frame.look)))
}

// Terminal I/O only. The server still decides every delivery, charge
// and replay. Never prompt from a response DTO or expose private drafts.
fn repl_voice_request(cmd: &str, rest: &str) -> Result<(&'static str, String), String> {
    let fields: Vec<_> = rest.split_ascii_whitespace().take(3).collect();
    let number = |v: &str, lo: u32, hi: u32| {
        v.parse::<u32>()
            .ok()
            .filter(|&n| (lo..=hi).contains(&n))
            .ok_or_else(|| format!("expected an integer in {lo}..{hi}"))
    };
    let owner = |v: &str| number(v, 0, RESIDENT_NAMES.len() as u32 - 1);
    match cmd {
        "say" if !rest.trim().is_empty() && rest.trim() != "?" => Ok((
            "/api/talk",
            serde_json::json!({"text":rest.trim()}).to_string(),
        )),
        "say" => Err("use /say <text>".into()),
        "sleep" if fields.len() <= 2 => {
            let ticks = fields
                .first()
                .map(|n| number(n, 1, 16))
                .transpose()?
                .unwrap_or(4);
            let mut req = serde_json::json!({"ticks":ticks});
            if let Some(id) = fields.get(1) {
                req["resident_id"] = owner(id)?.into();
            }
            Ok(("/api/sleep", req.to_string()))
        }
        "sleep" => Err("use /sleep [ticks] [resident]".into()),
        "chatter" if (1..=2).contains(&fields.len()) => {
            let speaker = owner(fields[0])?;
            let rounds = fields
                .get(1)
                .map(|n| number(n, 1, 4))
                .transpose()?
                .unwrap_or(1);
            Ok((
                "/api/chatter",
                serde_json::json!({"speaker_resident_id":speaker,"rounds":rounds}).to_string(),
            ))
        }
        _ => Err("use /chatter <speaker> [rounds]".into()),
    }
}

fn repl_visitor_transcripts(ex: &ResidentExchangeDto) -> [(&str, &str); 2] {
    [
        (&ex.speaker_name, &ex.emitted_transcript),
        (&ex.listener_name, &ex.listener_reply_transcript),
    ]
}

#[test]
fn repl_chatter_does_not_disclose_a_listener_receipt() {
    let ex = ResidentExchangeDto {
        speaker_name: "a".into(),
        listener_name: "b".into(),
        emitted_transcript: String::new(),
        received_transcript: "only the listener heard this".into(),
        listener_reply_transcript: "audible".into(),
        tick: 1,
        speaker_resident_id: 0,
        listener_resident_id: 1,
        distance_mm: 1000,
        wall_transmission_permille: 1000,
        received_energy_uj: 1,
        heard: true,
    };
    assert_eq!(repl_visitor_transcripts(&ex), [("a", ""), ("b", "audible")]);
}

fn repl_voice(addr: SocketAddr, cmd: &str, rest: &str) -> Result<(u16, String), String> {
    let (path, request) = repl_voice_request(cmd, rest)?;
    let (status, body) = http_json_request(addr, "POST", path, Some(&request))?;
    if status != 200 || cmd == "sleep" {
        return Ok((status, body));
    }
    let mut lines = Vec::new();
    let header = if cmd == "say" {
        let talk: TalkResponse = serde_json::from_str(&body).map_err(|e| e.to_string())?;
        for outcome in talk.resident_outcomes {
            if !outcome.response_tokens.is_empty() {
                lines.push(format!(
                    "{}: {}",
                    outcome.resident_name.escape_debug(),
                    outcome.response_transcript.escape_debug()
                ));
            }
        }
        format!(
            "tick {} | visitor emitted {} bytes, spent {} mJ",
            talk.tick,
            talk.emitted_tokens.len(),
            talk.speaker_energy_cost_mj
        )
    } else {
        let heard: ChatterResponse = serde_json::from_str(&body).map_err(|e| e.to_string())?;
        for ex in heard.exchanges {
            // The visitor may hear only one side. Do not infer a reply
            // or read the listener's separate receipt.
            for (name, text) in repl_visitor_transcripts(&ex) {
                if !text.is_empty() {
                    lines.push(format!("{}: {}", name.escape_debug(), text.escape_debug()));
                }
            }
        }
        format!("tick {} | requested peer exchange", heard.tick)
    };
    if lines.is_empty() {
        lines.push("No resident speech reached you.".to_string());
    }
    Ok((status, format!("{header}\n{}", lines.join("\n"))))
}

#[test]
fn repl_voice_keeps_owner_and_query_explicit_and_rejects_bad_controls() {
    let parse = |command, tail| {
        let (route, body) = repl_voice_request(command, tail).unwrap();
        (
            route,
            serde_json::from_str::<serde_json::Value>(&body).unwrap(),
        )
    };
    assert_eq!(
        parse("sleep", ""),
        ("/api/sleep", serde_json::json!({"ticks":4}))
    );
    assert_eq!(
        parse("sleep", "2 1"),
        ("/api/sleep", serde_json::json!({"ticks":2,"resident_id":1}))
    );
    assert_eq!(
        parse("say", "?Is it raining?"),
        ("/api/talk", serde_json::json!({"text":"?Is it raining?"}))
    );
    assert_eq!(
        parse("chatter", "2"),
        (
            "/api/chatter",
            serde_json::json!({"speaker_resident_id":2,"rounds":1})
        )
    );
    for (cmd, input) in [
        ("sleep", "0"),
        ("sleep", "17"),
        ("sleep", "4 3"),
        ("sleep", "x"),
        ("sleep", "1 2 3"),
        ("chatter", ""),
        ("chatter", "-1"),
        ("chatter", "1 5"),
        ("chatter", "0 1 2"),
        ("say", "?"),
        ("say", "  "),
    ] {
        assert!(repl_voice_request(cmd, input).is_err(), "{cmd} {input}");
    }
}

fn run_repl(addr: SocketAddr, extent: AlcoveExtent) {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line in stdin.lock().lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        let res = if trimmed == "/frame" || trimmed.starts_with("/frame ") {
            save_repl_alcove_frame(addr, trimmed.strip_prefix("/frame").unwrap_or("").trim(), extent)
        } else if let Some((cmd, rest)) = trimmed.split_once(' ').filter(|(name, _)|
            matches!(*name, "/move" | "/step" | "/look")) {
            match parse_repl_triplet(rest.split_ascii_whitespace()) {
                Some(v) => {
                    let (route, body) = match cmd {
                        "/move" => ("/api/move", serde_json::json!({"position_mm": v})),
                        "/step" => ("/api/move", serde_json::json!({"delta_mm": v})),
                        _ => ("/api/look", serde_json::json!({"dir_q14": v})),
                    };
                    http_json_request(addr, "POST", route, Some(&body.to_string()))
                }
                None => Err(format!("use {cmd} <x> <y> <z> (integers)")),
            }
        } else if trimmed == "/valley" {
            http_json_request(addr, "GET", "/api/valley", None)
        } else if trimmed == "/state" {
            http_json_request(addr, "GET", "/api/state", None)
        } else if trimmed == "/chess" {
            http_json_request(addr, "GET", "/api/chess", None)
        } else if trimmed == "/library" {
            http_json_request(addr, "GET", "/api/library", None)
        } else if let Some(rest) = trimmed.strip_prefix("/walk-valley ") {
            let p: Vec<&str> = rest.split_whitespace().collect();
            let tx: i32 = p.first().and_then(|s| s.parse().ok()).unwrap_or(3);
            let tz: i32 = p.get(1).and_then(|s| s.parse().ok()).unwrap_or(3);
            let rid: u32 = p.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
            let body = serde_json::json!({"action":"walk","resident_id":rid,"target_x":tx,"target_z":tz}).to_string();
            http_json_request(addr, "POST", "/api/valley", Some(&body))
        } else if let Some(rest) = trimmed.strip_prefix("/read ") {
            let p: Vec<&str> = rest.split_whitespace().collect();
            let vol: u32 = p.first().and_then(|s| s.parse().ok()).unwrap_or(0);
            let page: u16 = p.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
            let body = serde_json::json!({"volume_id":vol,"page":page}).to_string();
            http_json_request(addr, "POST", "/api/library/read", Some(&body))
        } else if let Some((cmd, rest)) = trimmed.strip_prefix('/').and_then(|s| {
            let mut it = s.splitn(2, ' ');
            Some((it.next()?, it.next().unwrap_or("")))
        }) {
            let action = match cmd {
                "chop" => Some(("chop", false)),
                "mine" => Some(("mine", false)),
                "stoke" => Some(("stoke", false)),
                "kindle" => Some(("kindle", true)),
                "kiln" => Some(("kiln", true)),
                "smelt" => Some(("smelt", true)),
                "carburize" => Some(("carburize", true)),
                "fire-clay" => Some(("fire_clay", true)),
                "build-weir" => Some(("build_weir", false)),
                _ => None,
            };
            if let Some((act, auto_stoke)) = action {
                let p: Vec<&str> = rest.split_whitespace().collect();
                let site: u8 = p.first().and_then(|s| s.parse().ok()).unwrap_or(1);
                let rid: u32 = p.get(1).and_then(|s| s.parse().ok()).unwrap_or(0);
                let body = serde_json::json!({"action":act,"site_id":site,"resident_id":rid,"auto_stoke":auto_stoke}).to_string();
                http_json_request(addr, "POST", "/api/valley", Some(&body))
            } else if matches!(cmd, "sleep" | "chatter" | "say") {
                repl_voice(addr, cmd, rest)
            } else {
                Ok((200, "commands: /frame <new-file.bmp> /move <x> <y> <z> /step <dx> <dy> <dz> /look <dx> <dy> <dz> /valley /walk-valley <x> <z> [id] /chop /mine /kindle /kiln /smelt /carburize /fire-clay /build-weir /chess /library /read <vol> [page] /say <text> /sleep [ticks] [resident] /chatter <speaker> [rounds] /quit".to_string()))
            }
        } else {
            let body = serde_json::json!({"text": trimmed}).to_string();
            http_json_request(addr, "POST", "/api/talk", Some(&body))
        };
        match res {
            Ok((st, body)) => {
                let _ = writeln!(stdout, "[{st}] {body}");
            }
            Err(e) => {
                let _ = writeln!(stdout, "error: {e}");
            }
        }
        let _ = stdout.flush();
    }
}

pub fn run_dialogue_cli(args: &[String]) -> ExitCode {
    let mut use_gpu = false;
    let mut repl = false;
    let mut check = false;
    let mut alcove_observer = false;
    let mut alcove_still = false;
    let mut bind_addr = "127.0.0.1:8787".to_string();
    let mut oracle_bin: Option<PathBuf> = None;
    let mut checkpoint_dir: Option<PathBuf> = None;
    let mut mind_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: wrela dialogue [--world northlight-living] [--gpu] [--mind PATH] [--bind ADDR] [--oracle PATH] [--checkpoint-dir DIR] [--alcove-observer | --alcove-still] [--repl] [--check]"
                );
                return ExitCode::SUCCESS;
            }
            "--gpu" => use_gpu = true,
            "--repl" => repl = true,
            "--check" => check = true,
            "--alcove-observer" => alcove_observer = true,
            "--alcove-still" => alcove_still = true,
            "--village" => {}
            "--mind" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --mind requires a WMIND04 file or directory path");
                    return ExitCode::from(2);
                };
                mind_path = Some(PathBuf::from(p));
            }
            "--world" => {
                i += 1;
                let Some(w) = args.get(i) else {
                    eprintln!("error: --world requires a value");
                    return ExitCode::from(2);
                };
                if w != "northlight-living" && w != "northlight" && w != "village" {
                    eprintln!("error: unsupported --world '{w}' (expected northlight-living)");
                    return ExitCode::from(2);
                }
            }
            "--bind" => {
                i += 1;
                let Some(a) = args.get(i) else {
                    eprintln!("error: --bind requires an address");
                    return ExitCode::from(2);
                };
                bind_addr = a.clone();
            }
            "--oracle" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --oracle requires a path");
                    return ExitCode::from(2);
                };
                oracle_bin = Some(PathBuf::from(p));
            }
            "--checkpoint-dir" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: --checkpoint-dir requires a path");
                    return ExitCode::from(2);
                };
                checkpoint_dir = Some(PathBuf::from(d));
            }
            other => {
                eprintln!("error: unrecognized dialogue argument '{other}'");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    if alcove_still && (alcove_observer || check) {
        eprintln!("error: --alcove-still is an exclusive live observer profile");
        return ExitCode::from(2);
    }
    let extent = if alcove_still { AlcoveExtent::Still } else { AlcoveExtent::Standard };
    if (alcove_observer || alcove_still) &&
        !bind_addr.parse::<SocketAddr>().is_ok_and(|addr| addr.ip().is_loopback())
    {
        eprintln!("error: the Alcove observer requires a numeric loopback bind (127.0.0.1 or [::1])");
        return ExitCode::from(2);
    }

    let bundle = match CompiledNorthlightBundle::compile(oracle_bin.as_deref()) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: compile NorthlightLiving + ByteLatentMind failed: {e}");
            return ExitCode::from(1);
        }
    };

    if check {
        return match run_self_check(&bundle, use_gpu) {
            Ok(summary) => {
                println!("{summary}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("error: dialogue self-check failed: {e}");
                ExitCode::from(1)
            }
        };
    }

    let mut backend = match NorthlightWrelaBackend::new_with_mind_path(
        &bundle,
        use_gpu,
        checkpoint_dir,
        mind_path.as_deref(),
    ) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: init NorthlightWrelaBackend failed: {e}");
            return ExitCode::from(1);
        }
    };
    if alcove_observer || alcove_still {
        if let Err(e) = backend.enable_alcove_profile(oracle_bin.as_deref(), extent) {
            eprintln!("error: init checked Alcove observer failed: {e}");
            return ExitCode::from(1);
        }
    }
    let adapter = backend.gpu_adapter_name().unwrap_or("wasmtime-cpu").to_string();
    let server = match DialogueSessionServer::start(&bind_addr, Box::new(backend)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: start DialogueSessionServer failed: {e}");
            return ExitCode::from(1);
        }
    };
    let addr = server.local_addr();
    println!(
        "{}",
        serde_json::json!({
            "service": "wrela-tcb-dialogue",
            "url": server.base_url(),
            "world_cartridge": bundle.world.name,
            "mind_cartridge": bundle.mind.name,
            "gpu": use_gpu,
            "adapter": adapter,
            "runtime_mind": "ParAD/WMIND04",
            "alcove_observer": (alcove_observer || alcove_still).then(|| format!("{}/api/alcove.bmp", server.base_url()))
        })
    );

    if repl {
        run_repl(addr, extent);
        server.shutdown();
        return ExitCode::SUCCESS;
    }

    let keep_running = Arc::new(AtomicBool::new(true));
    while keep_running.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
    }
    server.shutdown();
    ExitCode::SUCCESS
}

#[test]
fn live_alcove_follows_the_session_pose_without_mutating_its_frame() {
    use std::time::Instant;

    let bundle = CompiledNorthlightBundle::compile(None).expect("bound Northlight bundle");
    let mut backend = NorthlightWrelaBackend::new(&bundle, false, None).expect("Northlight");
    backend.enable_alcove_observer(None).expect("local read-only observer");
    let position = [-12000, 2400, -6000]; // Acoustic chart maps this to (0,24,0).
    // Explicit scene setup: enter the open room via two checked moves, then
    // close it. A normal client cannot teleport through this partition.
    backend.wall_present = false;
    for p in [[-6000, 5200, -3000], position] {
        backend.move_human(MoveRequest { position_mm: Some(p), delta_mm: None }).unwrap();
    }
    backend.wall_present = true;
    backend.step_world([0; 3], 0, 0, 0, 0).unwrap();
    let before = (backend.world_vm.state().to_vec(), backend.world_vm.input().to_vec(),
                  backend.world_vm.output().to_vec());
    let mut images = Vec::new();
    for look in [[16384,0,0],[-16384,0,0]] {
        let updated = backend.look_human(LookRequest { dir_q14: Some(look), target_mm: None }).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            match backend.poll_alcove_frame() {
                AlcoveFramePoll::Ready(frame) => {
                    assert_eq!(frame.position_mm, updated.position_mm);
                    assert_eq!(frame.look_dir_q14, updated.look_dir_q14);
                    assert_eq!(frame.tick, updated.tick);
                    assert_eq!(frame.rgb.len(), 160 * 90 * 3);
                    images.push(frame.rgb);
                    break;
                }
                AlcoveFramePoll::Unavailable => panic!("checked live frame unavailable"),
                AlcoveFramePoll::Pending => {
                    assert!(Instant::now() < deadline, "observer did not finish");
                    thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }
    assert_ne!(images[0], images[1], "the live visitor's look did not control pixels");
    assert_eq!(backend.world_vm.state(), before.0);
    assert_eq!(backend.world_vm.input(), before.1);
    assert_eq!(backend.world_vm.output(), before.2);

    // The lossless transport delivers bytes from this same live worker and pose.
    let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(backend)).unwrap();
    let addr = server.local_addr();
    let mut stream = TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
    write!(stream, "GET /api/alcove.bmp HTTP/1.1\r\nHost: {addr}\r\n\r\n").unwrap();
    let mut reply = Vec::new();
    stream.read_to_end(&mut reply).unwrap();
    let split = reply.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let header = std::str::from_utf8(&reply[..split]).unwrap();
    assert!(header.starts_with("HTTP/1.1 200 OK"));
    assert!(header.contains("X-Wrela-Position-MM: -12000,2400,-6000"));
    assert!(header.contains("X-Wrela-Look-Q14: -16384,0,0"));
    let bmp = &reply[split + 4..];
    assert_eq!(&bmp[..2], b"BM");
    assert_eq!(bmp.len(), 54 + 160 * 90 * 3);
    for (rgb, bgr) in images[1].chunks_exact(3).zip(bmp[54..].chunks_exact(3)) {
        assert_eq!(rgb, &[bgr[2], bgr[1], bgr[0]]);
    }
    let frame = wait_repl_alcove_frame(server.local_addr(), AlcoveExtent::Standard).unwrap();
    assert_eq!(frame.position, position);
    assert_eq!(frame.look, [-16384, 0, 0]);
    assert_eq!(frame.bmp, bmp);
    server.shutdown();
}

#[test]
fn live_alcove_still_uses_the_same_loopback_route_and_committed_pose() {
    let bundle = CompiledNorthlightBundle::compile(None).expect("bound Northlight bundle");
    let mut backend = NorthlightWrelaBackend::new(&bundle, false, None).expect("Northlight");
    backend.enable_alcove_profile(None, AlcoveExtent::Still).unwrap();
    let snapshot = backend.get_state();
    let before = backend.world_state_hash();
    let look = [14654, 0, 7327];
    let turn = backend.look_human(LookRequest { dir_q14: Some(look), target_mm: None }).unwrap();
    assert_eq!(backend.world_state_hash(), before, "camera selection changed the committed world");
    let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(backend)).unwrap();
    // The regular request path may not choose a size or override the pose.
    let mut reject = TcpStream::connect(server.local_addr()).unwrap();
    write!(reject, "GET /api/alcove.bmp?width=160 HTTP/1.1\r\nHost: {}\r\n\r\n",
        server.local_addr()).unwrap();
    let mut invalid = Vec::new();
    reject.read_to_end(&mut invalid).unwrap();
    assert!(invalid.starts_with(b"HTTP/1.1 400 Bad Request"));
    let frame = wait_repl_alcove_frame(server.local_addr(), AlcoveExtent::Still).unwrap();
    assert_eq!(frame.bmp.len(), 172_854);
    assert_eq!(frame.position, turn.position_mm);
    assert_eq!(frame.look, look);
    assert_eq!(frame.tick, snapshot.tick);
    assert_eq!(frame.tick, turn.tick);
    assert!(wait_repl_alcove_frame(server.local_addr(), AlcoveExtent::Standard).is_err());
    server.shutdown();
}

#[test]
fn repl_alcove_rejects_ambiguous_pose_and_existing_destination() {
    assert_eq!(parse_repl_triplet("-16384 0 1".split_ascii_whitespace()), Some([-16384, 0, 1]));
    for malformed in ["", "1 2", "1 2 3 4", "1 2 2147483648", "1 y 3"] {
        assert!(parse_repl_triplet(malformed.split_ascii_whitespace()).is_none());
    }
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("wrela-alcove-{}-{stamp}.bmp", std::process::id()));
    fs::write(&path, b"do not overwrite").unwrap();
    let addr = "127.0.0.1:1".parse().unwrap();
    let error = save_repl_alcove_frame(addr, path.to_str().unwrap(), AlcoveExtent::Standard).unwrap_err();
    assert!(error.contains("already exists"), "{error}");
    assert_eq!(fs::read(&path).unwrap(), b"do not overwrite");
    fs::remove_file(path).unwrap();
}
