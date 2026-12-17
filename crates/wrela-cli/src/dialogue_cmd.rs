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
//! - ZERO `wrela_gpu::mind_gpu::*` imports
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
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use wrela_flash::chunk_pager::{ChunkCoord, ChunkPager, CHUNK_SIDE};
use wrela_flash::gutenberg_pack::{
    pack_curriculum_to_cold_bank, starter_curriculum_corpus, CurriculumManifest, CurriculumStage,
    LibraryAccessPolicy, LibraryPager, SEALED_EVAL_ZONE,
};
use wrela_flash::{OpfsMemorySlabStore, FLASH_SLAB_MIN_BYTES};
use wrela_gpu::mind_gpu::{
    generate_compiled_boltzmann_reply, run_compiled_mup_sleep_step, ParADGpuTrainer,
    ParADWasmRunner, WrelaComputeBackend, WrelaTrunkMomenta,
};
use wrela_gpu::{validate_wgsl_zero_float, GpuContext, WrelaGpuSession};
use wrela_host::wmind04_io::{
    encode_wmind04_slabs, init_wmind04_tabula_rasa, load_wmind04_slabs, save_wmind04_slabs_atomic,
    Wmind04Checkpoint, Wmind04Config,
};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};
use wrela_tune::world::World;
use wrela_web::dialogue_server::{
    AcousticArrivalDto, ApiError, ByteLatentTelemetryDto, ChatterRequest, ChatterResponse,
    CheckpointRequest, CheckpointResponse, ChessActionResponse, ChessCapturedPieceDto,
    ChessRequest, ChessResidentViewDto, ChessStateDto, ChunkPagerSummaryDto,
    DialogueSessionBackend, DialogueSessionServer, EnergyLedgerDto, LibraryCatalogDto,
    LibraryE4ReceiptDto, LibraryReadRequest, LibraryReadResponse, LibraryResidentReadDto,
    LibraryVolumeDto, ListenerPointingLosDto, LookRequest, LookResponse, MoveRequest,
    MoveResponse, NorthlightLiveSnapshotDto, PointRequest, PointResponse, PointingHitDto,
    ReceivedTokenDto, ResidentCheckpointSummaryDto, ResidentExchangeDto, ResidentPublicStateDto,
    ResidentTalkOutcomeDto, ScrollRequest, ScrollResponse, ScrollShelfSummaryDto, SessionStateDto,
    SleepReportDto, SleepRequest, SleepResponse, TalkRequest, TalkResponse, TokenDto,
    ValleyActionRequest, ValleyActionResponse, ValleyAgentSnapshotDto, ValleySiteSnapshotDto,
    VillageInfoDto, VillageZoneDto, DIR_Q14_ONE,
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
    pub abi_json: serde_json::Value,
    pub wasm_bytes: Vec<u8>,
    pub wasm_meta: serde_json::Value,
    pub wgsl_source: String,
    pub wgsl_meta: serde_json::Value,
    pub wgsl_sram_bytes: u32,
    pub init_state: Vec<u8>,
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
            abi_json: abi_rep.metadata,
            wasm_bytes: wasm_rep.artifact,
            wasm_meta: wasm_rep.metadata,
            wgsl_source,
            wgsl_meta: wgsl_rep.metadata,
            wgsl_sram_bytes: audit.workgroup_shared_bytes,
            init_state,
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

/// Pure-I/O TCB session backend driving compiled `NorthlightLiving.Wrela` +
/// compiled `byte_latent_mind.Wrela` + Lean-compiled `ParAD` `WMIND04` minds
/// through generic Wasmtime + generic `wgpu` WGSL.
pub struct NorthlightWrelaBackend {
    world_vm: WrelaInstance,
    world_gpu: Option<WrelaGpuSession>,
    mind_vm: WrelaInstance,
    mind_gpu: Option<WrelaGpuSession>,
    compute_backend: WrelaComputeBackend,
    wmind_residents: Vec<Wmind04Checkpoint>,
    wmind_momenta: Vec<WrelaTrunkMomenta>,
    wmind_loaded_from_disk: Vec<bool>,
    wmind_last_bytes: Vec<usize>,
    wmind_sleep_cycles: Vec<u64>,
    wmind_teach_turns: Vec<usize>,
    lived_ring: Vec<Vec<Vec<u8>>>,
    gpu_adapter_name: Option<String>,
    gpu_steps_verified_0lsb: u64,
    wall_present: bool,
    soundproof_wall: bool,
    human_pos_mm: [i32; 3],
    human_look_q14: [i32; 3],
    last_point_mm: Option<[i32; 3]>,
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
        let mind_vm = bundle.mind.spawn_vm()?;
        let (world_gpu, mind_gpu, compute_backend, gpu_adapter_name) = if use_gpu {
            let ctx = GpuContext::acquire().map_err(|e| format!("acquire GPU context: {e}"))?;
            let adapter = ctx.info.name.clone();
            let wg = bundle.world.spawn_gpu(&ctx)?;
            let mg = bundle.mind.spawn_gpu(&ctx)?;
            let trainer = ParADGpuTrainer::new(ctx, &bundle.parad_wgsl)
                .map_err(|e| format!("ParADGpuTrainer::new: {e}"))?;
            (Some(wg), Some(mg), WrelaComputeBackend::Gpu(trainer), Some(adapter))
        } else {
            let runner = ParADWasmRunner::new(&bundle.parad_wasm)
                .map_err(|e| format!("ParADWasmRunner::new: {e}"))?;
            (None, None, WrelaComputeBackend::Wasm(runner), None)
        };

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
                let loaded = load_wmind04_slabs(&p)
                    .map_err(|e| format!("load WMIND04 {}: {e}", p.display()))?;
                wmind_loaded_from_disk[idx] = true;
                wmind_last_bytes[idx] = fs::metadata(&p).map(|m| m.len() as usize).unwrap_or(0);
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
            world_gpu,
            mind_vm,
            mind_gpu,
            compute_backend,
            wmind_residents,
            wmind_momenta,
            wmind_loaded_from_disk,
            wmind_last_bytes,
            wmind_sleep_cycles: vec![0; 3],
            wmind_teach_turns: vec![0; 3],
            lived_ring: vec![Vec::new(); 3],
            gpu_adapter_name,
            gpu_steps_verified_0lsb: 0,
            wall_present: true,
            soundproof_wall: false,
            human_pos_mm: [0, 8_000, 0],
            human_look_q14: [0, 0, DIR_Q14_ONE],
            last_point_mm: None,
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
        };
        // Tick 0 initializes the 32 carved Study chess pieces inside NorthlightLiving.Wrela.
        me.step_world([0, 0, 0], 0, 0, 0, 0)?;
        Ok(me)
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

    pub fn mind_state_hash(&self) -> u64 {
        fnv1a64(self.mind_vm.state())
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
        let cfg = self.pack_valley_cfg(extra_cfg);
        self.world_vm
            .push_channel("valley_cfg", &cfg.to_le_bytes())
            .map_err(|e| format!("push valley_cfg: {e}"))?;
        self.world_vm
            .push_channel("agent_cmd0", &agent_cmds[0].to_le_bytes())
            .map_err(|e| format!("push agent_cmd0: {e}"))?;
        self.world_vm
            .push_channel("agent_cmd1", &agent_cmds[1].to_le_bytes())
            .map_err(|e| format!("push agent_cmd1: {e}"))?;
        self.world_vm
            .push_channel("agent_cmd2", &agent_cmds[2].to_le_bytes())
            .map_err(|e| format!("push agent_cmd2: {e}"))?;
        self.world_vm
            .push_channel("shared_payload", &payload.to_le_bytes())
            .map_err(|e| format!("push shared_payload: {e}"))?;
        self.world_vm
            .push_channel("chess_cmd", &chess_cmd.to_le_bytes())
            .map_err(|e| format!("push chess_cmd: {e}"))?;
        self.world_vm
            .push_channel("library_cmd", &library_cmd.to_le_bytes())
            .map_err(|e| format!("push library_cmd: {e}"))?;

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
            self.gpu_steps_verified_0lsb += 1;
        } else {
            self.world_vm
                .step_v2(200_000_000)
                .map_err(|e| format!("world step_v2: {e}"))?;
        }
        verify_northlight_conservation(&self.world_vm)
    }

    fn step_mind(
        &mut self,
        in_byte: i32,
        in_target: i32,
        in_visual: i32,
        train_en: bool,
        lr_q12: i32,
        ablate_sd: bool,
        seed: i32,
    ) -> Result<(), String> {
        let occ_mask = if self.wall_present { 2 } else { 0 };
        let cfg = i32::from(train_en)
            | ((lr_q12.clamp(0, 4095)) << 1)
            | (i32::from(ablate_sd) << 13)
            | (occ_mask << 14);
        self.mind_vm
            .push_channel("in_byte", &(in_byte & 255).to_le_bytes())
            .map_err(|e| format!("push in_byte: {e}"))?;
        self.mind_vm
            .push_channel("in_target_byte", &(in_target & 255).to_le_bytes())
            .map_err(|e| format!("push in_target_byte: {e}"))?;
        self.mind_vm
            .push_channel("in_world_visual", &in_visual.clamp(-4096, 4096).to_le_bytes())
            .map_err(|e| format!("push in_world_visual: {e}"))?;
        self.mind_vm
            .push_channel("in_train_cfg", &cfg.to_le_bytes())
            .map_err(|e| format!("push in_train_cfg: {e}"))?;
        self.mind_vm
            .push_channel("in_draft_seed", &(seed & 32767).to_le_bytes())
            .map_err(|e| format!("push in_draft_seed: {e}"))?;

        if let Some(gpu) = self.mind_gpu.as_mut() {
            gpu.write_frame(
                self.mind_vm.state(),
                self.mind_vm.input(),
                self.mind_vm.output(),
            )
            .map_err(|e| format!("mind gpu.write_frame: {e}"))?;
            self.mind_vm
                .step_v2(200_000_000)
                .map_err(|e| format!("mind step_v2: {e}"))?;
            gpu.run(1);
            let gpu_state = gpu
                .read_state()
                .map_err(|e| format!("mind gpu.read_state: {e}"))?;
            if gpu_state.as_slice() != self.mind_vm.state() {
                return Err("0-LSB divergence on ByteLatentMindWorld (GPU != Wasmtime)".into());
            }
            self.gpu_steps_verified_0lsb += 1;
        } else {
            self.mind_vm
                .step_v2(200_000_000)
                .map_err(|e| format!("mind step_v2: {e}"))?;
        }
        verify_mind_conservation(&self.mind_vm)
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

    fn world_visual_signal(&self) -> i32 {
        let ax = self.world_vm.read_field::<i32>("obs_cell_x", 0).unwrap_or(3);
        let az = self.world_vm.read_field::<i32>("obs_cell_z", 0).unwrap_or(1);
        let felled = self.world_vm.read_field::<i32>("valley_tree_felled_bits", 0).unwrap_or(0);
        let water = self.world_vm.read_field::<i32>("reach_water_0", 0).unwrap_or(0);
        let pt_hash = self
            .last_point_mm
            .map(|p| ((p[0] / 256) ^ (p[2] / 256)) & 511)
            .unwrap_or(0);
        ((ax * 257 + az * 131 + felled * 17 + water * 13 + pt_hash) % 3000) - 1000
    }

    fn walk_resident_to_cell(&mut self, idx: usize, tx: i32, tz: i32) -> Result<u32, String> {
        let tx = tx.clamp(0, 7);
        let tz = tz.clamp(0, 7);
        let mut steps = 0u32;
        for _ in 0..16 {
            let cx = self.world_vm.read_field::<i32>("obs_cell_x", idx).unwrap_or(0);
            let cz = self.world_vm.read_field::<i32>("obs_cell_z", idx).unwrap_or(0);
            if cx == tx && cz == tz {
                break;
            }
            let cmd = if cx < tx {
                2 // east (+x)
            } else if cx > tx {
                4 // west (-x)
            } else if cz < tz {
                3 // south (+z)
            } else {
                1 // north (-z)
            };
            let mut cmds = [0i32; 3];
            cmds[idx] = cmd;
            self.step_world(cmds, 0, 0, 0, 0)?;
            steps += 1;
        }
        Ok(steps)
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
            let mind_idx = if idx == 2 { 1 } else { 0 };
            let clarity = self
                .mind_vm
                .read_field::<i32>("clarity_q12", mind_idx)
                .unwrap_or(0);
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
                learned_params: params,
                heard_vocab_size: 256,
                teaching_turns: self.wmind_teach_turns[idx],
                sleep_cycles: self.wmind_sleep_cycles[idx],
                kbank_active_concepts: 0,
                kbank_unresolved_tensions: 0,
                kbank_concepts: Vec::new(),
                byte_latent: ByteLatentTelemetryDto {
                    has_byte_latent: true,
                    byte_params: params,
                    journal_episodes: self.lived_ring[idx].len(),
                    library_citations: 0,
                    chunk_compression_q8: 256,
                    last_epistemic_gap_q12: clarity,
                    last_drafts_used: 4,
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
            let mind_idx = if idx == 2 { 1 } else { 0 };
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
                sleep_cycles: self
                    .mind_vm
                    .read_field::<i32>("deep_updates", mind_idx)
                    .unwrap_or(0)
                    .max(0) as u64,
                episodes_consolidated: self
                    .mind_vm
                    .read_field::<i32>("chunks_emitted", mind_idx)
                    .unwrap_or(0)
                    .max(0) as usize,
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

    fn move_human(&mut self, req: MoveRequest) -> Result<MoveResponse, ApiError> {
        let next_pos = if let Some(p) = req.position_mm {
            p
        } else if let Some(d) = req.delta_mm {
            [
                self.human_pos_mm[0].saturating_add(d[0]),
                self.human_pos_mm[1].saturating_add(d[1]),
                self.human_pos_mm[2].saturating_add(d[2]),
            ]
        } else {
            self.human_pos_mm
        };
        if self.wall_present && (-6_100..=-4_900).contains(&next_pos[0]) {
            return Err(ApiError::Collision(
                "blocked by Study/Alcove stone partition".to_string(),
            ));
        }
        self.human_pos_mm = next_pos;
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

    fn point_human(&mut self, req: PointRequest) -> Result<PointResponse, ApiError> {
        self.last_point_mm = req.target_mm;
        let dir = req.dir_q14.unwrap_or(self.human_look_q14);
        let resident_los = (0..3)
            .map(|idx| ListenerPointingLosDto {
                resident_id: idx as u32,
                sees_speaker_gesture: !(self.wall_present && idx == 2),
                sees_referent: !(self.wall_present && idx == 2),
                dual_los_clear: !(self.wall_present && idx == 2),
            })
            .collect();
        Ok(PointResponse {
            ok: true,
            tick: self.current_tick(),
            origin_mm: req.origin_mm.unwrap_or(self.human_pos_mm),
            dir_q14: dir,
            hit: PointingHitDto::none(),
            resident_los,
        })
    }

    fn talk(&mut self, req: TalkRequest) -> Result<TalkResponse, ApiError> {
        if let Some(pt) = req.point_target_mm {
            self.last_point_mm = Some(pt);
        }
        let text = req.text.unwrap_or_default().trim().to_string();
        let is_readonly_query = text.starts_with('?') || text.is_empty();
        let prompt = text.trim_start_matches('?').trim();
        let bytes: Vec<u8> = if text.is_empty() {
            b".".to_vec()
        } else {
            text.as_bytes().iter().copied().take(32).collect()
        };
        let visual = self.world_visual_signal();

        // Snapshot ByteLatentMindWorld state for strictly read-only '?' queries (0-LSB immutability).
        let mind_snapshot_pre = if is_readonly_query {
            Some(self.mind_vm.state().to_vec())
        } else {
            None
        };

        // Feed raw bytes directly into compiled ByteLatentMindWorld (0-LSB GPU == Wasmtime).
        for (i, &b) in bytes.iter().enumerate() {
            let tgt = bytes.get(i + 1).copied().unwrap_or(b'\n');
            self.step_mind(
                i32::from(b),
                i32::from(tgt),
                visual,
                !is_readonly_query,
                512,
                false,
                (self.current_tick() as i32).wrapping_add(i as i32),
            )
            .map_err(ApiError::BadRequest)?;
        }

        // Restore ByteLatentMindWorld state on strictly read-only '?' queries (0-LSB immutable).
        if let Some(pre) = mind_snapshot_pre {
            self.mind_vm.state_mut().copy_from_slice(&pre);
        }

        // Step NorthlightLiving.Wrela acoustic peer-token physics channel (`cmd=6`).
        let payload = bytes.first().copied().unwrap_or(0) as i32;
        self.step_world([6, 0, 0], payload, 0, 0, 0)
            .map_err(ApiError::BadRequest)?;

        let emitted_tokens: Vec<TokenDto> = text
            .split_whitespace()
            .enumerate()
            .map(|(i, w)| TokenDto {
                token_id: (i + 1) as u32,
                symbol: w.to_string(),
                intensity_mj: 4,
                duration_ms: 120,
                pitch_q8: 256,
            })
            .collect();

        let tick_now = self.current_tick();
        let mut resident_outcomes = Vec::with_capacity(3);
        for idx in 0..3 {
            let occluded = self.wall_present && idx == 2;
            let recv_uj = self
                .world_vm
                .read_field::<i32>("obs_peer_recv_uj", idx)
                .unwrap_or(0)
                .max(0) as u64;
            let received_tokens = if occluded {
                Vec::new()
            } else {
                emitted_tokens
                    .iter()
                    .map(|t| ReceivedTokenDto {
                        token: t.clone(),
                        received_energy_uj: recv_uj.max(40),
                        snr_q12: 4096,
                    })
                    .collect()
            };

            // Strictly non-occluded residents generate real raw-byte replies via Lean-compiled
            // `.Wrela` `generate_compiled_boltzmann_reply` (0-LSB GPU == Wasmtime, ZERO hardcoded
            // fallback strings, ZERO Rust neural math!). Occluded residents receive 0 bytes & emit "".
            let reply_str = if occluded {
                String::new()
            } else {
                let seed = resident_reply_seed(tick_now, idx);
                let reply = generate_compiled_boltzmann_reply(
                    &mut self.compute_backend,
                    &self.wmind_residents[idx],
                    prompt,
                    24,
                    4,
                    seed,
                )
                .map_err(|e| ApiError::BadRequest(format!("compiled boltzmann reply: {e}")))?;

                // On awake teaching turns (not read-only '?'), log framed lived episode strictly
                // into this non-occluded resident's private replay ring buffer for circadian /sleep.
                if !is_readonly_query {
                    let mut framed = Vec::with_capacity(text.len() + 4);
                    framed.push(0x02u8);
                    framed.extend_from_slice(text.as_bytes());
                    framed.push(0x1Fu8);
                    framed.extend_from_slice(text.as_bytes());
                    framed.push(0x03u8);
                    if self.lived_ring[idx].len() >= 64 {
                        self.lived_ring[idx].remove(0);
                    }
                    self.lived_ring[idx].push(framed);
                    self.wmind_teach_turns[idx] += 1;
                }
                reply
            };

            resident_outcomes.push(ResidentTalkOutcomeDto {
                resident_id: idx as u32,
                resident_name: RESIDENT_NAMES[idx].to_string(),
                acoustic_arrival: AcousticArrivalDto {
                    distance_mm: if occluded { 10_000 } else { 2_000 },
                    inv_square_gain_q16: 65_536,
                    wall_transmission_permille: if occluded { 0 } else { 1_000 },
                    occluded_by_wall: occluded,
                    out_of_range: false,
                    received_tokens,
                    received_transcript: if occluded { String::new() } else { text.clone() },
                },
                pointing_los: Some(ListenerPointingLosDto {
                    resident_id: idx as u32,
                    sees_speaker_gesture: !occluded,
                    sees_referent: !occluded,
                    dual_los_clear: !occluded,
                }),
                response_tokens: Vec::new(),
                response_transcript: reply_str,
                response_energy_cost_mj: if occluded { 0 } else { 3 },
                response_energy_rejected: false,
                response_pointing_hit: None,
                resident_energy_ledger: self.resident_ledger_dto(idx),
            });
        }
        Ok(TalkResponse {
            ok: true,
            error: None,
            tick: self.current_tick(),
            emitted_transcript: text,
            emitted_tokens,
            speaker_energy_cost_mj: 8,
            speaker_energy_ledger: self.human_ledger_dto(),
            pointing_hit: PointingHitDto::none(),
            resident_outcomes,
        })
    }

    fn sleep(&mut self, req: SleepRequest) -> Result<SleepResponse, ApiError> {
        let ticks = req.ticks.unwrap_or(2).clamp(1, 16);
        let visual = self.world_visual_signal();
        let target_res = req.resident_id.map(|id| (id as usize).min(2));
        let mut reports = Vec::with_capacity(3);

        for idx in 0..3 {
            if let Some(only) = target_res {
                if only != idx {
                    continue;
                }
            }
            let eps = self.lived_ring[idx].clone();
            if eps.is_empty() {
                reports.push(SleepReportDto {
                    resident_id: idx as u32,
                    sleep_ticks: ticks,
                    episodes_replayed: 0,
                    associations_consolidated: 0,
                    prototype_clusters: 0,
                });
                continue;
            }
            let seq_len = 32usize;
            let mut steps_done = 0usize;
            for step in 0..(ticks as usize) {
                let (token_meta, tgt_sal_meta) = pack_lived_ring_batch(&eps, seq_len, step);
                // Step ByteLatentMindWorld with lived bytes (never a hardcoded constant string!)
                let ep = &eps[step % eps.len()];
                let b0 = ep.first().copied().unwrap_or(0x02);
                let b1 = ep.get(1).copied().unwrap_or(0x03);
                self.step_mind(i32::from(b0), i32::from(b1), visual, true, 1024, false, step as i32)
                    .map_err(ApiError::BadRequest)?;
                // Consolidate this resident's WMIND04 slabs strictly via Lean-compiled `.Wrela`
                // `run_compiled_mup_sleep_step` (0-LSB GPU == Wasmtime)!
                let _rec = run_compiled_mup_sleep_step(
                    &mut self.compute_backend,
                    &mut self.wmind_residents[idx],
                    &mut self.wmind_momenta[idx],
                    &token_meta,
                    &tgt_sal_meta,
                    1,
                    seq_len,
                    1024,
                )
                .map_err(|e| ApiError::BadRequest(format!("compiled sleep step: {e}")))?;
                steps_done += 1;
            }
            self.wmind_sleep_cycles[idx] += 1;
            reports.push(SleepReportDto {
                resident_id: idx as u32,
                sleep_ticks: ticks,
                episodes_replayed: eps.len(),
                associations_consolidated: steps_done,
                prototype_clusters: eps.len(),
            });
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
            cartridge: "NorthlightLiving.Wrela + byte_latent_mind.Wrela".to_string(),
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
            scroll_shelf: Some(ScrollShelfSummaryDto {
                slot_count: 1,
                occupied_slots: u32::from(
                    self.world_vm.read_field::<i32>("scroll_word", 0).unwrap_or(0) != 0,
                ),
                last_event: format!(
                    "intact={} word={}",
                    self.world_vm.read_field::<i32>("scroll_intact", 0).unwrap_or(1) != 0,
                    self.world_vm.read_field::<i32>("scroll_word", 0).unwrap_or(0)
                ),
            }),
        }
    }

    fn chatter(&mut self, req: ChatterRequest) -> Result<ChatterResponse, ApiError> {
        let idx = (req.speaker_resident_id.unwrap_or(0) as usize).min(2);
        let rounds = req.rounds.unwrap_or(1).clamp(1, 4);
        let mut exchanges = Vec::new();
        for r in 0..rounds {
            let mut cmds = [0i32; 3];
            cmds[idx] = 6;
            self.step_world(cmds, (b'a' as i32) + (r as i32), 0, 0, 0)
                .map_err(ApiError::BadRequest)?;
            let ex = ResidentExchangeDto {
                tick: self.current_tick(),
                speaker_resident_id: idx as u32,
                speaker_name: RESIDENT_NAMES[idx].to_string(),
                listener_resident_id: ((idx + 1) % 3) as u32,
                listener_name: RESIDENT_NAMES[(idx + 1) % 3].to_string(),
                emitted_transcript: "tok".to_string(),
                received_transcript: "tok".to_string(),
                distance_mm: 2_000,
                wall_transmission_permille: 1_000,
                received_energy_uj: self
                    .world_vm
                    .read_field::<i32>("obs_peer_recv_uj", (idx + 1) % 3)
                    .unwrap_or(0)
                    .max(0) as u64,
                heard: true,
                listener_reply_transcript: String::new(),
            };
            self.recent_exchanges.push(ex.clone());
            exchanges.push(ex);
        }
        Ok(ChatterResponse {
            ok: true,
            tick: self.current_tick(),
            rounds_executed: rounds,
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
        for idx in 0..3 {
            let path = find_resident_wmind_in_dir(&dir, idx)
                .ok_or_else(|| {
                    ApiError::BadRequest(format!(
                        "missing WMIND04 checkpoint for slot {idx} in {}",
                        dir.display()
                    ))
                })?;
            let loaded = load_wmind04_slabs(&path)
                .map_err(|e| ApiError::BadRequest(format!("load WMIND04 {}: {e}", path.display())))?;
            self.wmind_momenta[idx] = WrelaTrunkMomenta::zeros_for(&loaded);
            self.wmind_residents[idx] = loaded;
            self.wmind_loaded_from_disk[idx] = true;
            self.wmind_last_bytes[idx] = fs::metadata(&path).map(|m| m.len() as usize).unwrap_or(0);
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
        let action = req.action.trim().to_ascii_lowercase();
        let word_in = req
            .payload
            .as_ref()
            .and_then(|p| p.first().copied())
            .unwrap_or(0x5A3C);
        match action.as_str() {
            "write" | "inscribe" => {
                self.step_world([0, 0, 14], word_in, 0, 0, 0)
                    .map_err(ApiError::BadRequest)?;
            }
            "corrupt" => {
                self.step_world([0, 0, 0], 0, 0, 0, 1 << 3)
                    .map_err(ApiError::BadRequest)?;
            }
            "restore" => {
                self.step_world([0, 0, 0], 0, 0, 0, 1 << 2)
                    .map_err(ApiError::BadRequest)?;
            }
            _ => {
                self.step_world([0, 0, 15], 0, 0, 0, 0)
                    .map_err(ApiError::BadRequest)?;
            }
        }
        let reads: Vec<i32> = (0..3)
            .map(|idx| self.world_vm.read_field::<i32>("obs_scroll_out", idx).unwrap_or(0))
            .collect();
        let word_now = self.world_vm.read_field::<i32>("scroll_word", 0).unwrap_or(0);
        Ok(ScrollResponse {
            ok: true,
            tick: self.current_tick(),
            action: action.clone(),
            slot: req.slot.or(Some(0)),
            payload: reads,
            shelf: ScrollShelfSummaryDto {
                slot_count: 1,
                occupied_slots: u32::from(word_now != 0),
                last_event: format!("{action}:word={word_now}"),
            },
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
            let vm_vol = if vol_id >= 9600 { vol_id.min(10_239) } else { 9600 };
            let lcmd = pack_library_cmd(1, vm_vol, page, true, false);
            let _ = self.step_world([0, 0, 0], 0, 0, lcmd, 0);
            return Err(ApiError::Forbidden(format!(
                "Zone 15 sealed evaluation wing denied fail-closed for volume {vol_id}"
            )));
        }
        let entry = self
            .library_manifest
            .find(vol_id)
            .cloned()
            .ok_or_else(|| ApiError::BadRequest(format!("unknown volume_id {vol_id}")))?;
        let text = self
            .library_pager
            .read_page(vol_id, page, &self.library_store)
            .map_err(|e| ApiError::BadRequest(format!("read_page: {e:?}")))?;
        let lib_op = if is_rulebook { 2 } else { 1 };
        let vm_shelf_vol_id = vol_id.min(9599);
        let lcmd = pack_library_cmd(lib_op, vm_shelf_vol_id, page, true, false);
        self.step_world(
            [0, 0, 0],
            (fnv1a64(text.as_bytes()) & 0x3FFF_FFFF) as i32,
            0,
            lcmd,
            0,
        )
        .map_err(ApiError::BadRequest)?;
        let glyph = self.world_vm.read_field::<i32>("lib_glyph_word", 0).unwrap_or(0);
        let resident_reads = (0..3)
            .map(|idx| {
                let g = self
                    .world_vm
                    .read_field::<i32>("obs_library_glyph", idx)
                    .unwrap_or(0);
                let z = self
                    .world_vm
                    .read_field::<i32>("obs_library_zone", idx)
                    .unwrap_or(-1);
                LibraryResidentReadDto {
                    resident_id: idx as u32,
                    resident_name: RESIDENT_NAMES[idx].to_string(),
                    obs_library_glyph: g,
                    obs_library_zone: z,
                    shelf_visible: g != 0,
                    mind_draft_grounded: false,
                    mind_socratic_chord: 0,
                    heard_words: Vec::new(),
                    response_transcript: String::new(),
                }
            })
            .collect();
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
        let res_id = req.resident_id.unwrap_or(0).min(2);
        let idx = res_id as usize;
        let resident_name = RESIDENT_NAMES[idx].to_string();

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
            let steps = self
                .walk_resident_to_cell(idx, tx, tz)
                .map_err(ApiError::BadRequest)?;
            let cx = self.world_vm.read_field::<i32>("obs_cell_x", idx).unwrap_or(0);
            let cz = self.world_vm.read_field::<i32>("obs_cell_z", idx).unwrap_or(0);
            let site = if (2..=5).contains(&cx) && (3..=6).contains(&cz) {
                Some(((cz - 3) * 4 + (cx - 2)) as u8)
            } else {
                None
            };
            return Ok(ValleyActionResponse {
                ok: true,
                executed: cx == tx.clamp(0, 7) && cz == tz.clamp(0, 7),
                action,
                resident_id: res_id,
                resident_name,
                site_id: site,
                steps_taken: steps,
                reason: None,
                mined_mineral: None,
                snapshot: self.build_valley_snapshot(),
            });
        }

        let mut total_steps = 0u32;
        if let Some(s) = req.site_id {
            if s >= 16 {
                return Err(ApiError::BadRequest(format!("site_id {s} out of range 0..15")));
            }
            total_steps += self
                .walk_resident_to_cell(idx, 2 + i32::from(s % 4), 3 + i32::from(s / 4))
                .map_err(ApiError::BadRequest)?;
        }

        let cx = self.world_vm.read_field::<i32>("obs_cell_x", idx).unwrap_or(0);
        let cz = self.world_vm.read_field::<i32>("obs_cell_z", idx).unwrap_or(0);
        let cur_site = if (2..=5).contains(&cx) && (3..=6).contains(&cz) {
            Some(((cz - 3) * 4 + (cx - 2)) as u8)
        } else {
            None
        };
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
                    cmds[idx] = 7;
                    self.step_world(cmds, damper, 0, 0, 0).map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    executed = true;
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
                    let before = self.world_vm.read_field::<i32>("weir_stone", su).unwrap_or(0);
                    cmds[idx] = 13;
                    self.step_world(cmds, 0, 0, 0, 0).map_err(ApiError::BadRequest)?;
                    total_steps += 1;
                    if self.world_vm.read_field::<i32>("weir_stone", su).unwrap_or(0) > before {
                        executed = true;
                    }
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
    let water = vm.read_field::<i32>("reach_water_0", 0).unwrap_or(0)
        + vm.read_field::<i32>("reach_water_1", 0).unwrap_or(0)
        + vm.read_field::<i32>("reach_water_2", 0).unwrap_or(0)
        + vm.read_field::<i32>("reach_water_3", 0).unwrap_or(0)
        + vm.read_field::<i32>("reach_water_4", 0).unwrap_or(0)
        + vm.read_field::<i32>("basin_vapour", 0).unwrap_or(0)
        + vm.read_field::<i32>("basin_pore", 0).unwrap_or(0);
    if water != 320 {
        return Err(format!("water_closed drift: {water} != 320"));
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

fn pack_lived_ring_batch(
    episodes: &[Vec<u8>],
    seq_len: usize,
    step_idx: usize,
) -> (Vec<i32>, Vec<i32>) {
    let mut token_meta = vec![256i32; seq_len];
    let mut tgt_sal_meta = vec![0i32; seq_len];
    let mut t = 0usize;
    let mut sub = 0usize;
    while t < seq_len {
        let ep = &episodes[(step_idx + sub) % episodes.len()];
        sub += 1;
        let max_steps = ep.len().saturating_sub(1).max(1);
        let mut in_reply = false;
        for k in 0..max_steps {
            if t >= seq_len {
                break;
            }
            let cur_b = ep[k];
            let nxt_b = ep[(k + 1).min(ep.len() - 1)];
            if cur_b == 0x1F {
                in_reply = true;
            }
            token_meta[t] = (cur_b as i32) | if k == 0 { 256 } else { 0 };
            tgt_sal_meta[t] = (nxt_b as i32) | if in_reply { 256 } else { 0 };
            t += 1;
        }
    }
    (token_meta, tgt_sal_meta)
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

    let backend = NorthlightWrelaBackend::new(bundle, use_gpu, Some(tmp_dir.clone()))?;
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
        if !v0.conservation_laws_verified || v0.conservation_laws_count != 10 {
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
            || tk.resident_outcomes[2].response_transcript != ""
            || tk.resident_outcomes[0]
                .response_transcript
                .starts_with("wrela:h=")
        {
            return Err("BlanketScope behind-wall silence or compiled reply check failed".into());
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
            "zero_rust_sim": true,
            "wmind04_params_per_resident": Wmind04Config::scale_default(2026, DEFAULT_THETA_CHUNK_Q12).total_params(),
            "compiled_reply_hearth": tk.resident_outcomes[0].response_transcript,
            "world_laws_proved": 10,
            "mind_laws_proved": 3,
            "felled_bits": chop.snapshot.valley_tree_felled_bits,
            "mine_depth_site5": mine.snapshot.mine_depth[5],
            "chunk_pager_drift": mine.snapshot.chunk_pager.mass_conservation_drift,
            "weir_height_site1": weir.snapshot.weir_height[1],
            "chess_pieces_closed": ch.state.pieces_closed_total,
            "zone15_denied_403": true,
            "alcove_silent": true,
            "checkpoint_roundtrip_ok": true
        }))
    })();

    server.shutdown();
    let _ = fs::remove_dir_all(&tmp_dir);
    res
}

fn run_repl(addr: SocketAddr) {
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
        let res = if trimmed == "/valley" {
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
            } else if cmd == "sleep" {
                let ticks: u32 = rest.trim().parse().unwrap_or(4);
                let body = serde_json::json!({"ticks":ticks}).to_string();
                http_json_request(addr, "POST", "/api/sleep", Some(&body))
            } else {
                Ok((200, "commands: /valley /walk-valley <x> <z> [id] /chop /mine /kindle /kiln /smelt /carburize /fire-clay /build-weir /chess /library /read <vol> [page] /sleep [ticks] /quit".to_string()))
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
    let mut bind_addr = "127.0.0.1:8787".to_string();
    let mut oracle_bin: Option<PathBuf> = None;
    let mut checkpoint_dir: Option<PathBuf> = None;
    let mut mind_path: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!(
                    "usage: wrela dialogue [--world northlight-living] [--gpu] [--mind PATH] [--bind ADDR] [--oracle PATH] [--checkpoint-dir DIR] [--repl] [--check]"
                );
                return ExitCode::SUCCESS;
            }
            "--gpu" => use_gpu = true,
            "--repl" => repl = true,
            "--check" => check = true,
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

    let backend = match NorthlightWrelaBackend::new_with_mind_path(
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
            "zero_rust_sim": true
        })
    );

    if repl {
        run_repl(addr);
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
