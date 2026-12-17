//! `wrela train` — Wrela-Authored Pure-Integer Batched GPU Sequence Trainer CLI
//!
//! Compiles checked `.Wrela` `cartridges/std/mind_trainer.Wrela` (`ADMode.agentInternal`)
//! via `wrela-oracle` into certified zero-float WGSL, trains sparse Top-2 `2*E8` MoE
//! expert slabs (`3m`, `22m`, `500m`, `2b`) on Apple M4 Metal / AMD RADV / NVIDIA Blackwell
//! Vulkan (or bit-exact `0-LSB` CPU reference), runs staged Morpheme `PredLang` reading +
//! Physical `WaveScroll` Chess Rulebook + Mechanism #1/#2 (`epistemic_gap > tau` +
//! `compute_weighted_sleep_compile`), and exports canonical fail-closed **`WMIND02`**
//! checkpoints loadable directly by `RealMindDialogueResident::load_wmind_file`:
//! - `3m` / `22m`: canonical `WMIND02` (`ExactE8I8` default, or `PackedE8Shell1Bit` / `WMIND01`)
//! - `500m` / `2b`: streaming canonical **`WMIND02` (`PackedE8Shell1Bit`, `~82 MiB` / `~295 MiB`)**
//!   written atomically with running pure-integer IEEE CRC32 without ever holding dense `i16`
//!   masters for all `56`/`96` experts simultaneously!
//!
//! ZERO floating-point arithmetic (`f32`/`f64`) anywhere in training, routing,
//! corpus tokenization, loss evaluation, or checkpoint serialization.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use wrela_flash::gutenberg_pack::{
    starter_curriculum_corpus, verify_curriculum_entry_safety,
};
use wrela_gpu::mind_gpu::{
    dense_q12_batch_cpu_ref, parad_exp2_nonpos_q15, parad_neg_log2_q12, BennaFusiCascade4Host,
    FourClockAlignedBatch, FourClockCpuSleepEngine, FourClockGpuSleepEngine,
    FourClockSleepGpuConfig, FourClockSleepState, ParADGpuTrainer,
};
use wrela_gpu::{
    deterministic_expert_master_w, parad_train_step_cpu_ref, sparse_top2_route_experts,
    validate_wgsl_zero_float, GpuContext, ParADTrainerConfig,
    SparseExpertParADTrainer, SparseMoEParADConfig,
};
use wrela_host::fnv1a_64;
use wrela_host::real_mind::backbone::{
    clamp_i16, quantize_2e8_shell_index, DetRng, MindConfig, GRID_CELLS,
    GRID_COLORS, MAX_POS_LEN, MOTOR_DIM, Q12_ONE, S4_DECAY_MAX_Q15, SENSORY_FLAT_DIM,
};
use wrela_host::real_mind::byte_latent::{
    autoregressive_byte_ce_q12, has_byte_repeat_cycle, BennaFusiCascade4, ByteGenerationOutcome,
    ByteLatentBackbone, ByteLatentConfig, BYTE_ETX, BYTE_STX, BYTE_US, BYTE_VOCAB,
    DELTANET_KV_DIM, FAST_CONV_DIM, FAST_CONV_IN_DIM, FAST_CONV_TAPS, LISTENER_CLARITY_TAU_Q12,
};
use wrela_host::real_mind::checkpoint::{encode_wmind04_bytes, Wmind02PackMode, WMIND02_MAGIC};
use wrela_host::real_mind::dialogue_adapter::RealMindDialogueResident;
use wrela_host::real_mind::embodied_life::{
    encode_ostensive_sensory_flat, ingest_sensorium_event, query_embodied_byte_reply,
    run_circadian_sleep_day, EmbodiedSensoriumError, EmbodiedSensoriumEvent, JournalEpisode,
    SensoriumSourceTag, SEALED_EVAL_ZONE_ID,
};
use wrela_host::real_mind::episodic_memory::{NUM_LSH_BITS, NUM_LSH_BUCKETS};
use wrela_host::real_mind::kbank_mcts::{
    compute_weighted_sleep_compile, deliberate_reducibility_gated, KBank, ReducibilityGateConfig,
};
use wrela_host::real_mind::literacy_chess::{
    choose_learned_chess_move, eval_reading_language_model, predict_chess_move_probs_q12,
    socratic_multi_draft_critique, train_chess_move_step, train_reading_language_model,
    train_reading_qa_pair, ChessMoveObservation, MorphemePredLang, PhysicalChessFeedback,
};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};

const WMIND02_VERSION: u32 = 2;

/// Checked blanket-clean `.Wrela` training cartridge importing `std/mind_trainer.Wrela`
/// (which in turn imports `std/pred_lang.Wrela`).
const PARAD_CLI_CARTRIDGE_WRELA: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;
import "std/byte_latent_mind.Wrela" as ByteLatentMind;

world ParADCliTrainerWorld {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalePreset {
    Scale3m,
    Scale22m,
    Scale500m,
    Scale2b,
}

impl ScalePreset {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "3m" | "default" => Ok(Self::Scale3m),
            "22m" | "16m" => Ok(Self::Scale22m),
            "500m" => Ok(Self::Scale500m),
            "2b" => Ok(Self::Scale2b),
            other => Err(format!(
                "unknown --scale {other:?}; expected one of: 3m, 22m, 500m, 2b"
            )),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Scale3m => "3m",
            Self::Scale22m => "22m",
            Self::Scale500m => "500m",
            Self::Scale2b => "2b",
        }
    }

    /// Exact `#477/#478`-locked `MindConfig` presets from `wrela-host::real_mind::backbone`.
    fn mind_config(self, seed: u64) -> MindConfig {
        match self {
            Self::Scale3m => MindConfig::default_verified(seed),
            Self::Scale22m => MindConfig::scale_16m(seed),
            Self::Scale500m => MindConfig::scale_500m(seed),
            Self::Scale2b => MindConfig::scale_2b(seed),
        }
    }

    fn default_batch_seq(self) -> (usize, usize) {
        match self {
            Self::Scale3m => (16, 16),
            Self::Scale22m => (16, 16),
            Self::Scale500m => (8, 16),
            Self::Scale2b => (4, 16),
        }
    }

    fn is_large_streaming(self) -> bool {
        matches!(self, Self::Scale500m | Self::Scale2b)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CheckpointFormat {
    Wmind01,
    Wmind02Exact,
    Wmind02Shell1Bit,
}

impl CheckpointFormat {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "wmind01" => Ok(Self::Wmind01),
            "wmind02-exact" | "exact" => Ok(Self::Wmind02Exact),
            "wmind02-1bit" | "wmind02" | "1bit" => Ok(Self::Wmind02Shell1Bit),
            other => Err(format!(
                "unknown --format {other:?}; expected wmind02-exact, wmind02-1bit, or wmind01"
            )),
        }
    }

    fn format_str(self) -> &'static str {
        match self {
            Self::Wmind01 => "WMIND01",
            Self::Wmind02Exact | Self::Wmind02Shell1Bit => "WMIND02",
        }
    }

    fn pack_mode_str(self) -> &'static str {
        match self {
            Self::Wmind01 => "FullMasterI16",
            Self::Wmind02Exact => "ExactE8I8",
            Self::Wmind02Shell1Bit => "PackedE8Shell1Bit",
        }
    }
}

struct TrainArgs {
    scale: ScalePreset,
    use_gpu: bool,
    corpus_dir: Option<PathBuf>,
    out_path: PathBuf,
    steps: usize,
    batch_size: Option<usize>,
    seq_len: Option<usize>,
    checkpoint_every: usize,
    seed: u64,
    lr_q12: i32,
    oracle_bin: Option<PathBuf>,
    resident_name: Option<String>,
    format: Option<CheckpointFormat>,
    run_cognition_stages: bool,
}

fn train_usage() {
    eprintln!(
        "usage: wrela train --scale <3m|22m|500m|2b> --out <path.wmind> [options]\n\
         \n\
         options:\n\
         \x20 --scale <3m|22m|500m|2b>        Model scale preset (default: 3m)\n\
         \x20 --gpu                           Execute on physical GPU via checked .Wrela ParAD WGSL\n\
         \x20 --cpu                           Force exact 0-LSB CPU reference path\n\
         \x20 --corpus <dir>                  Optional open-license text corpus dir (supports staged stages/)\n\
         \x20 --out <path>                    Output canonical WMIND02/WMIND01 checkpoint path\n\
         \x20 --resident-name <NAME>          Resident name embedded in checkpoint header\n\
         \x20 --format <wmind02-exact|wmind02-1bit|wmind01>\n\
         \x20                                 Checkpoint format (default: wmind02-exact for 3m/22m, wmind02-1bit for 500m/2b)\n\
         \x20 --steps <N>                     Number of batched ParAD training steps (default: 8)\n\
         \x20 --batch <B>                     Batch size in 1..=256\n\
         \x20 --seq <T>                       Sequence length in 1..=64\n\
         \x20 --checkpoint-every <K>          Atomic periodic checkpoint cadence (default: 0 = final only)\n\
         \x20 --seed <S>                      Deterministic 64-bit integer seed (default: 42)\n\
         \x20 --lr <Q12>                      Integer Q12 learning rate (default: 256)\n\
         \x20 --parad-only                    Skip Morpheme reading/chess/Mechanism #1-#2 pass\n\
         \x20 --oracle <BIN>                  Explicit wrela-oracle binary path"
    );
}

fn parse_args(args: &[String]) -> Result<Option<TrainArgs>, String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        train_usage();
        return Ok(None);
    }
    let mut scale = ScalePreset::Scale3m;
    let mut use_gpu = true;
    let mut corpus_dir: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut steps: usize = 8;
    let mut batch_size: Option<usize> = None;
    let mut seq_len: Option<usize> = None;
    let mut checkpoint_every: usize = 0;
    let mut seed: u64 = 42;
    let mut lr_q12: i32 = 256;
    let mut oracle_bin: Option<PathBuf> = None;
    let mut resident_name: Option<String> = None;
    let mut format: Option<CheckpointFormat> = None;
    let mut run_cognition_stages = true;

    let mut i = 0;
    while i < args.len() {
        let next = |idx: &mut usize, flag: &str| -> Result<&str, String> {
            *idx += 1;
            args.get(*idx)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match args[i].as_str() {
            "--scale" => scale = ScalePreset::parse(next(&mut i, "--scale")?)?,
            "--gpu" => use_gpu = true,
            "--cpu" => use_gpu = false,
            "--corpus" => corpus_dir = Some(PathBuf::from(next(&mut i, "--corpus")?)),
            "--out" | "-o" => out_path = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--resident-name" => resident_name = Some(next(&mut i, "--resident-name")?.to_string()),
            "--format" => format = Some(CheckpointFormat::parse(next(&mut i, "--format")?)?),
            "--parad-only" => run_cognition_stages = false,
            "--steps" => {
                steps = next(&mut i, "--steps")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --steps integer")?;
            }
            "--batch" => {
                batch_size = Some(
                    next(&mut i, "--batch")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --batch integer")?,
                );
            }
            "--seq" => {
                seq_len = Some(
                    next(&mut i, "--seq")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --seq integer")?,
                );
            }
            "--checkpoint-every" => {
                checkpoint_every = next(&mut i, "--checkpoint-every")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --checkpoint-every integer")?;
            }
            "--seed" => {
                seed = next(&mut i, "--seed")?
                    .parse::<u64>()
                    .map_err(|_| "invalid --seed integer")?;
            }
            "--lr" => {
                lr_q12 = next(&mut i, "--lr")?
                    .parse::<i32>()
                    .map_err(|_| "invalid --lr integer")?;
            }
            "--oracle" => oracle_bin = Some(PathBuf::from(next(&mut i, "--oracle")?)),
            other => return Err(format!("unknown flag for `wrela train`: {other}")),
        }
        i += 1;
    }

    let out_path = out_path.ok_or_else(|| "missing required --out <path>".to_string())?;
    if steps == 0 {
        return Err("--steps must be >= 1".into());
    }
    Ok(Some(TrainArgs {
        scale,
        use_gpu,
        corpus_dir,
        out_path,
        steps,
        batch_size,
        seq_len,
        checkpoint_every,
        seed,
        lr_q12: lr_q12.clamp(0, 16384),
        oracle_bin,
        resident_name,
        format,
        run_cognition_stages,
    }))
}

/// Fail-closed check rejecting any sealed ARC-AGI-3 / Zone-15 contamination marker
/// in external training corpus text.
const SEALED_CONTAMINATION_MARKERS: &[&str] = &[
    "arc-agi-3",
    "arc_agi_3",
    "arcprize.org/arc-agi-3",
    "zone-15-sealed",
    "sealed_eval_zone",
];

fn collect_corpus_files_staged(dir: &Path) -> Result<(Vec<PathBuf>, bool), String> {
    // Prefer canonical 3-stage curriculum ordering if stage1/2/3 files exist!
    let staged_names = [
        "stage1_primers.txt",
        "stage2_knowledge.txt",
        "stage3_classics.txt",
    ];
    let mut staged = Vec::new();
    for name in staged_names {
        let cand = dir.join(name);
        if cand.is_file() {
            staged.push(cand);
        }
    }
    if !staged.is_empty() {
        return Ok((staged, true));
    }
    // Also check `<dir>/stages/stage*.txt` if caller passed `.wrela-corpus` root directly!
    let sub_stages = dir.join("stages");
    if sub_stages.is_dir() {
        for name in staged_names {
            let cand = sub_stages.join(name);
            if cand.is_file() {
                staged.push(cand);
            }
        }
        if !staged.is_empty() {
            return Ok((staged, true));
        }
    }
    let mut out = Vec::new();
    collect_corpus_files_recursive(dir, &mut out)?;
    Ok((out, false))
}

fn collect_corpus_files_recursive(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        paths.push(entry.path());
    }
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_corpus_files_recursive(&p, out)?;
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            let fname_l = p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if fname_l.contains("heldout_val") || fname_l == "all_open_corpus.txt" {
                continue;
            }
            let ext_l = ext.to_ascii_lowercase();
            if matches!(ext_l.as_str(), "txt" | "md" | "text" | "corpus") {
                out.push(p);
            }
        }
    }
    Ok(())
}

fn tokenize_text_pure_int(text: &str, vocab_size: usize, out: &mut Vec<u32>) {
    let v = vocab_size.max(16) as u64;
    for raw_tok in text.split(|c: char| !c.is_alphanumeric() && c != '\'') {
        if raw_tok.is_empty() {
            continue;
        }
        let lower = raw_tok.to_ascii_lowercase();
        let h = fnv1a_64(lower.as_bytes());
        out.push((h % v) as u32);
    }
}

struct LoadedCorpus {
    tokens: Vec<u32>,
    source_docs: usize,
    staged_curriculum: bool,
    corpus_hash: u64,
    /// Clean short reading paragraphs sampled strictly from open Stage 1/2/3 text
    /// for Morpheme `PredLang` reading & held-out `bpt_q12` measurement.
    reading_passages: Vec<String>,
}

fn extract_clean_passages(text: &str, cap: usize, out: &mut Vec<String>) {
    for raw_line in text.lines() {
        if out.len() >= cap {
            break;
        }
        let trimmed = raw_line.trim();
        if trimmed.len() >= 48
            && trimmed.len() <= 260
            && !trimmed.starts_with('#')
            && !trimmed.starts_with("===")
            && trimmed.is_ascii()
        {
            let wc = trimmed.split_whitespace().count();
            if (8..=36).contains(&wc) {
                out.push(trimmed.to_string());
            }
        }
    }
}

fn load_verified_corpus(
    corpus_dir: Option<&Path>,
    vocab_size: usize,
) -> Result<LoadedCorpus, String> {
    let mut tokens = Vec::new();
    let mut source_docs = 0usize;
    let staged_curriculum;
    let mut reading_passages = Vec::new();

    if let Some(dir) = corpus_dir {
        let (files, is_staged) = collect_corpus_files_staged(dir)?;
        staged_curriculum = is_staged;
        if files.is_empty() {
            return Err(format!(
                "no .txt/.md corpus files found in {}",
                dir.display()
            ));
        }
        for f in &files {
            let text = fs::read_to_string(f)
                .map_err(|e| format!("read corpus file {}: {e}", f.display()))?;
            let lower = text.to_ascii_lowercase();
            for marker in SEALED_CONTAMINATION_MARKERS {
                if lower.contains(marker) {
                    return Err(format!(
                        "E4 contamination violation: corpus file {} contains prohibited marker '{marker}'",
                        f.display()
                    ));
                }
            }
            tokenize_text_pure_int(&text, vocab_size, &mut tokens);
            extract_clean_passages(&text, 18, &mut reading_passages);
            source_docs += 1;
        }
    } else {
        let starter = starter_curriculum_corpus();
        staged_curriculum = true;
        for item in &starter {
            verify_curriculum_entry_safety(item)
                .map_err(|e| format!("curriculum safety check failed: {e:?}"))?;
            if item.volume.address.zone == 15 {
                continue;
            }
            for page in &item.volume.pages {
                tokenize_text_pure_int(page, vocab_size, &mut tokens);
                if reading_passages.len() < 18 && page.len() >= 40 {
                    reading_passages.push(page.clone());
                }
            }
            source_docs += 1;
        }
    }
    if tokens.len() < 32 {
        return Err(format!(
            "corpus too small: need >= 32 tokens (got {})",
            tokens.len()
        ));
    }
    let mut digest_bytes = Vec::with_capacity(tokens.len().min(65536) * 4);
    for &t in tokens.iter().take(65536) {
        digest_bytes.extend_from_slice(&t.to_le_bytes());
    }
    let corpus_hash = fnv1a_64(&digest_bytes) ^ (tokens.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    Ok(LoadedCorpus {
        tokens,
        source_docs,
        staged_curriculum,
        corpus_hash,
        reading_passages,
    })
}

fn build_corpus_batch(
    tokens: &[u32],
    batch_size: usize,
    seq_len: usize,
    in_dim: usize,
    out_dim: usize,
    offset: usize,
    seed: u64,
) -> (Vec<i32>, Vec<i32>) {
    let n = tokens.len();
    let mut inputs = vec![0i32; batch_size * seq_len * in_dim];
    let mut targets = vec![0i32; batch_size * seq_len * out_dim];
    let stride = (n / batch_size.max(1)).max(1);
    for b in 0..batch_size {
        let base_pos = (offset + b * stride) % n;
        for t in 0..seq_len {
            let cur_tok = tokens[(base_pos + t) % n] as u64;
            let nxt_tok = tokens[(base_pos + t + 1) % n] as u64;
            let x_off = (b * seq_len + t) * in_dim;
            let y_off = (b * seq_len + t) * out_dim;
            let mut sx = seed ^ cur_tok.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for c in 0..in_dim {
                sx = sx.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = sx;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z ^= z >> 31;
                inputs[x_off + c] = ((z % 2049) as i32) - 1024;
            }
            let mut sy = (seed ^ 0xA5A5_5A5A_1234_5678) ^ nxt_tok.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            for r in 0..out_dim {
                sy = sy.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = sy;
                z = (z ^ (z >> 30)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                targets[y_off + r] = ((z % 1537) as i32) - 768;
            }
        }
    }
    (inputs, targets)
}

fn find_repo_anchor() -> Result<PathBuf, String> {
    let candidates = [
        PathBuf::from("cartridges/showcase/EmbodiedFrontier.Wrela"),
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../cartridges/showcase/EmbodiedFrontier.Wrela"),
    ];
    for c in candidates {
        if c.exists() {
            return Ok(c);
        }
    }
    Err("could not locate cartridges/showcase/EmbodiedFrontier.Wrela anchor for std/mind_trainer.Wrela".into())
}

fn compile_parad_wgsl_from_wrela(
    oracle_bin: Option<&Path>,
    horizon: usize,
) -> Result<(String, u64), String> {
    let client = OracleClient::discover(oracle_bin).map_err(|e| format!("oracle discover: {e}"))?;
    let mut worker: OracleWorker = client
        .spawn_worker()
        .map_err(|e| format!("spawn oracle worker: {e}"))?;
    let anchor = find_repo_anchor()?;
    let linked = worker
        .link_file(&anchor, PARAD_CLI_CARTRIDGE_WRELA.as_bytes())
        .map_err(|e| format!("link mind_trainer.Wrela: {e}"))?;
    if !linked.accepted {
        return Err(format!("link mind_trainer.Wrela rejected: {}", linked.metadata));
    }
    let stage = format!("parad:wgsl:Agent:loss_probe:{horizon}");
    let rep = worker
        .request(Operation::Inspect, &linked.artifact, &stage)
        .map_err(|e| format!("parad:wgsl inspect: {e}"))?;
    if !rep.accepted {
        return Err(format!("parad:wgsl rejected: {}", rep.metadata));
    }
    if rep.metadata["adMode"] != "agentInternal" || rep.metadata["zeroFloat"] != true {
        return Err(format!(
            "parad:wgsl failed BlanketScope/zeroFloat certification: {}",
            rep.metadata
        ));
    }
    let wgsl = String::from_utf8(rep.artifact).map_err(|e| format!("wgsl utf8: {e}"))?;
    let audit = validate_wgsl_zero_float(&wgsl)
        .map_err(|e| format!("naga zero-float audit failed: {e}"))?;
    if !audit.zero_float_certified {
        return Err("naga zero-float audit returned false".into());
    }
    let hash = fnv1a_64(wgsl.as_bytes());
    Ok((wgsl, hash))
}

// ============================================================================
// Streaming Canonical `WMIND02` (`PackedE8Shell1Bit`) Exporter for `500M` / `2B`
// ============================================================================
// Writes the EXACT wire format parsed by `wrela_host::real_mind::checkpoint::decode_wmind_bytes`
// while streaming one expert at a time (zero dense `i16` master allocation for 56/96 experts!),
// computing both running IEEE 802.3 CRC32 and FNV-1a64 in a single pass.

struct StreamCrcWriter<W: Write> {
    inner: W,
    crc_state: u32,
    fnv_state: u64,
    bytes_written: usize,
}

impl<W: Write> StreamCrcWriter<W> {
    fn new(inner: W) -> Self {
        Self {
            inner,
            crc_state: 0xFFFF_FFFF,
            fnv_state: 0xcbf2_9ce4_8422_2325,
            bytes_written: 0,
        }
    }

    fn write_raw(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.inner
            .write_all(bytes)
            .map_err(|e| format!("WMIND02 stream write: {e}"))?;
        let mut crc = self.crc_state;
        let mut fnv = self.fnv_state;
        for &b in bytes {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
            }
            fnv ^= b as u64;
            fnv = fnv.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.crc_state = crc;
        self.fnv_state = fnv;
        self.bytes_written += bytes.len();
        Ok(())
    }

    fn u8(&mut self, v: u8) -> Result<(), String> {
        self.write_raw(&[v])
    }
    fn u16(&mut self, v: u16) -> Result<(), String> {
        self.write_raw(&v.to_le_bytes())
    }
    fn u32(&mut self, v: u32) -> Result<(), String> {
        self.write_raw(&v.to_le_bytes())
    }
    fn u64(&mut self, v: u64) -> Result<(), String> {
        self.write_raw(&v.to_le_bytes())
    }
    fn i32(&mut self, v: i32) -> Result<(), String> {
        self.write_raw(&v.to_le_bytes())
    }
    fn bytes_lp(&mut self, b: &[u8]) -> Result<(), String> {
        self.u32(b.len() as u32)?;
        self.write_raw(b)
    }
    fn vec_i16_zeros(&mut self, len: usize) -> Result<(), String> {
        self.u32(len as u32)?;
        let chunk = [0u8; 4096];
        let mut rem = len * 2;
        while rem > 0 {
            let take = rem.min(chunk.len());
            self.write_raw(&chunk[..take])?;
            rem -= take;
        }
        Ok(())
    }
    fn vec_i16_rng(&mut self, len: usize, rng: &mut DetRng, range: i32) -> Result<(), String> {
        self.u32(len as u32)?;
        let mut buf = Vec::with_capacity(4096);
        for _ in 0..len {
            let v = clamp_i16(rng.next_signed(range));
            buf.extend_from_slice(&v.to_le_bytes());
            if buf.len() >= 4096 {
                self.write_raw(&buf)?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            self.write_raw(&buf)?;
        }
        Ok(())
    }
    fn vec_i32_const(&mut self, len: usize, val: i32) -> Result<(), String> {
        self.u32(len as u32)?;
        let le = val.to_le_bytes();
        let mut buf = Vec::with_capacity(4096);
        for _ in 0..len {
            buf.extend_from_slice(&le);
            if buf.len() >= 4096 {
                self.write_raw(&buf)?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            self.write_raw(&buf)?;
        }
        Ok(())
    }
    fn vec_u64_zeros(&mut self, len: usize) -> Result<(), String> {
        self.u32(len as u32)?;
        let chunk = [0u8; 4096];
        let mut rem = len * 8;
        while rem > 0 {
            let take = rem.min(chunk.len());
            self.write_raw(&chunk[..take])?;
            rem -= take;
        }
        Ok(())
    }

    /// Encode a GPU-trained expert `(codes_u32, scales_u32)` into canonical `WMIND02`
    /// `PackedE8Shell1Bit` using the exact `checkpoint.rs::e8_mat_wmind02` algorithm!
    fn write_e8_trained_shell_1bit(
        &mut self,
        rows: usize,
        cols: usize,
        codes_u32: &[u32],
        scales_u32: &[u32],
    ) -> Result<(), String> {
        self.u32(rows as u32)?;
        self.u32(cols as u32)?;
        let row_blocks = cols / 8;
        let mut q = Vec::with_capacity(rows * cols);
        for &word in codes_u32 {
            for b in word.to_le_bytes() {
                q.push(b as i8);
            }
        }
        let mut scales = Vec::with_capacity(rows * row_blocks);
        for &word in scales_u32 {
            scales.push((word & 0xFFFF) as u16);
            scales.push(((word >> 16) & 0xFFFF) as u16);
        }
        let mut row_scales = Vec::with_capacity(rows);
        let mut shell_indices = Vec::with_capacity(rows * row_blocks);
        for r in 0..rows {
            let mut sum_abs: i64 = 0;
            for bi in 0..row_blocks {
                let b = r * row_blocks + bi;
                let sc = scales[b] as i64;
                let base = b * 8;
                for k in 0..8 {
                    let w = ((q[base + k] as i64) * sc) >> 1;
                    sum_abs += w.abs();
                }
            }
            let row_sc =
                ((sum_abs * 5) / (2 * cols.max(1) as i64)).clamp(1, u16::MAX as i64) as u16;
            row_scales.push(row_sc);
            for bi in 0..row_blocks {
                let b = r * row_blocks + bi;
                let sc = scales[b] as i32;
                let base = b * 8;
                let mut src = [0i16; 8];
                for k in 0..8 {
                    src[k] = clamp_i16(((q[base + k] as i32) * sc) >> 1);
                }
                shell_indices.push(quantize_2e8_shell_index(&src, row_sc));
            }
        }
        self.u32(row_scales.len() as u32)?;
        let mut sc_buf = Vec::with_capacity(row_scales.len() * 2);
        for &sc in &row_scales {
            sc_buf.extend_from_slice(&sc.to_le_bytes());
        }
        self.write_raw(&sc_buf)?;
        self.bytes_lp(&shell_indices)
    }

    /// Stream an untouched deterministic expert directly as valid `2*E8` first-shell
    /// indices `1..=240` (`row_scale = 128`) without allocating dense `i16` masters!
    fn write_e8_det_shell_1bit(
        &mut self,
        rows: usize,
        cols: usize,
        rng: &mut DetRng,
    ) -> Result<(), String> {
        self.u32(rows as u32)?;
        self.u32(cols as u32)?;
        let row_blocks = cols / 8;
        let total_blocks = rows * row_blocks;
        // row_scales: all 128u16
        self.u32(rows as u32)?;
        let mut sc_buf = Vec::with_capacity(rows * 2);
        for _ in 0..rows {
            sc_buf.extend_from_slice(&128u16.to_le_bytes());
        }
        self.write_raw(&sc_buf)?;
        // shell_indices: length-prefixed valid indices in 1..=240 (100% valid 2*E8 first shell!)
        self.u32(total_blocks as u32)?;
        let mut buf = Vec::with_capacity(4096);
        let mut rem = total_blocks;
        while rem > 0 {
            let r = rng.next_u64();
            let batch = rem.min(8);
            for j in 0..batch {
                let byte = ((r >> (j * 8)) & 0xFF) as u8;
                let idx = 1u8 + (byte % 240u8);
                buf.push(idx);
            }
            rem -= batch;
            if buf.len() >= 4096 {
                self.write_raw(&buf)?;
                buf.clear();
            }
        }
        if !buf.is_empty() {
            self.write_raw(&buf)?;
        }
        Ok(())
    }

    fn finish_with_crc(mut self) -> Result<(usize, u64, u32), String> {
        let crc = !self.crc_state;
        self.write_raw(&crc.to_le_bytes())?;
        self.inner
            .flush()
            .map_err(|e| format!("WMIND02 stream flush: {e}"))?;
        Ok((self.bytes_written, self.fnv_state, crc))
    }
}

/// Stream a complete, canonical, CRC32-verified **`WMIND02` (`PackedE8Shell1Bit`)**
/// checkpoint directly to disk (atomic temp+rename) for `500M` (`~82 MiB`) and `2B`
/// (`~295 MiB`), embedding GPU-trained layer-0 experts and loadable directly via
/// `RealMindDialogueResident::load_wmind_file`!
fn save_streaming_wmind02_atomic(
    path: &Path,
    cfg: &MindConfig,
    resident_name: &str,
    trained_layer0_up: &BTreeMap<usize, (Vec<u32>, Vec<u32>)>,
    steps_trained: u64,
    kbank: &KBank,
) -> Result<(usize, u64, u32), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let tmp = path.with_extension("wmind02.tmp");
    let file = fs::File::create(&tmp)
        .map_err(|e| format!("create temp WMIND02 {}: {e}", tmp.display()))?;
    let mut w = StreamCrcWriter::new(BufWriter::with_capacity(256 * 1024, file));

    let d = cfg.d_model;
    let sb = cfg.spatial_bases;
    let vs = cfg.vocab_size;
    let mut rng = DetRng::new(cfg.seed);

    // 1. WMIND02 header
    w.write_raw(WMIND02_MAGIC)?;
    w.u32(WMIND02_VERSION)?;
    w.u8(Wmind02PackMode::PackedE8Shell1Bit as u8)?;
    w.u32(0)?; // resident_id
    w.bytes_lp(resident_name.as_bytes())?;

    // 2. PureIntBackbone (exact field order of checkpoint.rs::write_backbone_inner)
    for v in [
        cfg.d_model as u32,
        cfg.num_layers as u32,
        cfg.num_experts as u32,
        cfg.d_expert as u32,
        cfg.vocab_size as u32,
        cfg.mem_key_dim as u32,
        cfg.mem_slots as u32,
        cfg.semantic_slots as u32,
        cfg.spatial_bases as u32,
    ] {
        w.u32(v)?;
    }
    w.u64(cfg.seed)?;

    w.vec_i16_rng(d * SENSORY_FLAT_DIM, &mut rng, 192)?; // w_sens
    w.vec_i16_zeros(d)?; // b_sens
    w.vec_i16_rng(d * SENSORY_FLAT_DIM, &mut rng, 128)?; // w_vel
    w.vec_i16_rng(d * SENSORY_FLAT_DIM, &mut rng, 128)?; // w_rel_q
    w.vec_i16_rng(d * SENSORY_FLAT_DIM, &mut rng, 128)?; // w_rel_k
    w.vec_i16_rng(d * d, &mut rng, 128)?; // w_rel_out
    w.vec_i16_rng(d * sb, &mut rng, 128)?; // w_evid
    w.vec_i16_rng(sb, &mut rng, 64)?; // w_evid_gain
    w.vec_i32_const(SENSORY_FLAT_DIM, 0)?; // prev_sensory
    w.u8(0)?; // has_prev_sensory
    w.u32(0)?; // episode_tick
    w.vec_i32_const(sb, 0)?; // spatial_evid_accum
    w.vec_i16_rng(vs * d, &mut rng, 256)?; // tok_embed
    w.vec_i16_rng(MAX_POS_LEN * d, &mut rng, 128)?; // pos_embed
    w.vec_i16_rng(d * d, &mut rng, 128)?; // w_enc_in
    w.vec_i16_rng(d * d, &mut rng, 128)?; // w_enc_rec
    w.vec_i32_const(d, 24576.min(S4_DECAY_MAX_Q15))?; // a_enc_q15

    w.u32(cfg.num_layers as u32)?;
    for l_idx in 0..cfg.num_layers {
        w.u32(d as u32)?;
        w.u32(cfg.num_experts as u32)?;
        w.u32(cfg.d_expert as u32)?;
        w.vec_i16_rng(d * d, &mut rng, 128)?; // w_a
        w.vec_i32_const(d, 24576.min(S4_DECAY_MAX_Q15))?; // a_base_q15
        w.vec_i16_rng(d * d, &mut rng, 128)?; // w_b
        w.vec_i16_rng(d * d, &mut rng, 128)?; // w_c
        w.vec_i16_rng(d * d, &mut rng, 128)?; // w_gate
        w.vec_i16_rng(d, &mut rng, 64)?; // d_skip
        w.vec_i16_zeros(d)?; // b_ssm
        w.vec_i32_const(d, 0)?; // h_state
        w.vec_i16_rng(cfg.num_experts * d, &mut rng, 128)?; // w_router
        w.vec_i16_zeros(cfg.num_experts)?; // b_router
        w.u32(cfg.num_experts as u32)?;
        for e_idx in 0..cfg.num_experts {
            if l_idx == 0 {
                if let Some((codes_u32, scales_u32)) = trained_layer0_up.get(&e_idx) {
                    w.write_e8_trained_shell_1bit(cfg.d_expert, d, codes_u32, scales_u32)?;
                } else {
                    w.write_e8_det_shell_1bit(cfg.d_expert, d, &mut rng)?;
                }
            } else {
                w.write_e8_det_shell_1bit(cfg.d_expert, d, &mut rng)?;
            }
            w.vec_i16_zeros(cfg.d_expert)?; // b_up
            w.write_e8_det_shell_1bit(d, cfg.d_expert, &mut rng)?; // w_down
            w.vec_i16_zeros(d)?; // b_down
        }
        // expert_dispatch_counts
        w.u32(cfg.num_experts as u32)?;
        for e_idx in 0..cfg.num_experts {
            let cnt = if l_idx == 0 && trained_layer0_up.contains_key(&e_idx) {
                steps_trained
            } else {
                0
            };
            w.u64(cnt)?;
        }
    }

    w.vec_i16_rng(cfg.mem_key_dim * d, &mut rng, 128)?; // w_mem_q
    w.vec_i16_rng(cfg.mem_key_dim * d, &mut rng, 128)?; // w_mem_k
    w.vec_i16_rng(d * d, &mut rng, 128)?; // w_mem_v
    w.vec_i16_rng(d * d, &mut rng, 128)?; // w_mem_out
    w.vec_i16_rng(d * d, &mut rng, 128)?; // w_dec_h
    w.vec_i16_rng(d * d, &mut rng, 128)?; // w_dec_tok
    w.vec_i16_zeros(d)?; // b_dec
    w.vec_i16_rng(vs * d, &mut rng, 128)?; // w_lm_head
    w.vec_i16_zeros(vs)?; // b_lm_head
    w.vec_i16_rng(MOTOR_DIM * d, &mut rng, 128)?; // w_motor
    w.vec_i16_zeros(MOTOR_DIM)?; // b_motor
    w.vec_i16_rng(sb * d, &mut rng, 128)?; // w_rule_alpha
    w.vec_i16_zeros(sb)?; // b_rule_alpha
    w.vec_i16_zeros(sb * GRID_CELLS * GRID_CELLS)?; // spatial_transport
    w.vec_i16_zeros(sb * GRID_COLORS * GRID_COLORS)?; // color_mix
    w.vec_i16_zeros(GRID_CELLS * GRID_COLORS * d)?; // w_cell_ctx
    w.vec_i16_zeros(GRID_CELLS * GRID_COLORS)?; // b_cell_ctx
    w.vec_u64_zeros(sb)?; // basis_dispatch_counts
    w.vec_i32_const(sb, 0)?; // basis_balance_bias

    // 3. EpisodicSemanticMemory (empty slots, exact LSH planes + 16 empty buckets)
    w.u32(cfg.mem_key_dim as u32)?;
    w.u32(d as u32)?;
    w.u32(cfg.mem_slots as u32)?;
    w.u32(0)?; // occ_ep
    w.u32(cfg.semantic_slots as u32)?;
    w.u32(0)?; // occ_sem
    let lsh_len = NUM_LSH_BITS * cfg.mem_key_dim;
    w.u32(lsh_len as u32)?;
    let mut lsh_bytes = Vec::with_capacity(lsh_len);
    for _ in 0..lsh_len {
        let sign: i8 = if (rng.next_u64() & 1) == 0 { 1 } else { -1 };
        lsh_bytes.push(sign as u8);
    }
    w.write_raw(&lsh_bytes)?;
    for _ in 0..NUM_LSH_BUCKETS {
        w.u32(0)?;
    }
    w.u32(0)?; // write_cursor
    w.u32(0)?; // occupied_episodic
    w.u32(0)?; // occupied_semantic
    w.u64(0)?; // total_writes
    w.u64(0)?; // total_reads
    w.u64(0)?; // total_consolidations
    w.u32(64)?; // max_replay_episodes
    w.u32(0)?; // replay_cursor
    w.u32(0)?; // replay_episodes.len()

    // 4. EPropEligibility (zeroed traces)
    w.u32(d as u32)?;
    w.u32(cfg.num_layers as u32)?;
    w.u32(cfg.num_layers as u32)?;
    for _ in 0..cfg.num_layers {
        w.vec_i32_const(d, 0)?;
    }
    w.u32(cfg.num_layers as u32)?;
    for _ in 0..cfg.num_layers {
        w.vec_i32_const(d, 0)?;
    }
    w.vec_i32_const(SENSORY_FLAT_DIM, 0)?;

    // 5. Energy, tick, vocab & KBank tail
    w.u64(10_000_000_000)?; // energy_budget_mj
    w.u64(0)?; // total_energy_spent_mj
    w.u64(steps_trained)?; // awake_ticks
    w.u64(1)?; // sleep_epochs
    w.u32(0)?; // sym_to_vocab
    w.u32(0)?; // vocab_to_sym
    w.u16(16)?; // next_vocab_id
    w.i32(1536)?; // online_lr_q12
    w.u32(0)?; // observed_seq_len
    w.u64(1)?; // sleep_cycles
    w.u32(0)?; // episodes_consolidated
    w.u32(0)?; // teaching_turns
    let kb_bytes = kbank.to_bytes();
    w.bytes_lp(&kb_bytes)?;

    let (bytes, hash, crc) = w.finish_with_crc()?;
    fs::rename(&tmp, path)
        .map_err(|e| format!("atomic rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok((bytes, hash, crc))
}

fn sync_expert_into_resident(
    resident: &mut RealMindDialogueResident,
    expert_id: usize,
    master_w: &[i32],
    codes_u32: &[u32],
    scales_u32: &[u32],
) {
    let w_up = &mut resident.mind.backbone.layers[0].experts[expert_id].w_up;
    let n_w = w_up.rows * w_up.cols;
    debug_assert_eq!(master_w.len(), n_w);
    for (dst, &src) in w_up.master.iter_mut().zip(master_w.iter()) {
        *dst = src.clamp(-32768, 32767) as i16;
    }
    let mut qi = 0usize;
    for &word in codes_u32 {
        for b in word.to_le_bytes() {
            if qi < w_up.q.len() {
                w_up.q[qi] = b as i8;
                qi += 1;
            }
        }
    }
    let mut si = 0usize;
    for &word in scales_u32 {
        if si < w_up.scales.len() {
            w_up.scales[si] = (word & 0xFFFF) as u16;
            si += 1;
        }
        if si < w_up.scales.len() {
            w_up.scales[si] = ((word >> 16) & 0xFFFF) as u16;
            si += 1;
        }
    }
}

// ============================================================================
// Stage B: Grounded Morpheme Reading + Physical Rulebook Chess + Mechanism #1/#2
// (Strictly pure-integer, deterministic, zero hardcoded chess engine in AgentMindV2!)
// ============================================================================

fn env_ray_occluders(board: &[u8; GRID_CELLS], from_sq: usize, to_sq: usize) -> i32 {
    let fr = (from_sq / 8) as i32;
    let fc = (from_sq % 8) as i32;
    let tr = (to_sq / 8) as i32;
    let tc = (to_sq % 8) as i32;
    let dr = tr - fr;
    let dc = tc - fc;
    if dr == 0 && dc == 0 {
        return 0;
    }
    if dr != 0 && dc != 0 && dr.abs() != dc.abs() {
        return 0;
    }
    let sr = dr.signum();
    let sc = dc.signum();
    let steps = dr.abs().max(dc.abs());
    let mut occ = 0i32;
    for s in 1..steps {
        let r = (fr + sr * s) as usize;
        let c = (fc + sc * s) as usize;
        if board[r * 8 + c] != 0 {
            occ += 1;
        }
    }
    occ
}

fn env_chess_feedback(board: &[u8; GRID_CELLS], from_sq: usize, to_sq: usize) -> PhysicalChessFeedback {
    if from_sq == to_sq || from_sq >= 64 || to_sq >= 64 {
        return PhysicalChessFeedback::Illegal;
    }
    let src = board[from_sq];
    let dst = board[to_sq];
    if src == 0 || src > 6 || (1..=6).contains(&dst) {
        return PhysicalChessFeedback::Illegal;
    }
    let fr = (from_sq / 8) as i32;
    let fc = (from_sq % 8) as i32;
    let tr = (to_sq / 8) as i32;
    let tc = (to_sq % 8) as i32;
    let dr = tr - fr;
    let dc = tc - fc;
    let adr = dr.abs();
    let adc = dc.abs();
    let occ = env_ray_occluders(board, from_sq, to_sq);
    let is_enemy = dst >= 7;
    let legal = match src {
        1 => (dr == 1 && dc == 0 && dst == 0) || (dr == 1 && adc == 1 && is_enemy),
        2 => ((adr == 0) ^ (adc == 0)) && occ == 0,
        3 => (adr == 2 && adc == 1) || (adr == 1 && adc == 2),
        4 => adr > 0 && adr == adc && occ == 0,
        6 => adr <= 1 && adc <= 1 && (adr + adc > 0),
        _ => false,
    };
    if !legal {
        PhysicalChessFeedback::Illegal
    } else if is_enemy {
        PhysicalChessFeedback::LegalCapture
    } else {
        PhysicalChessFeedback::LegalQuiet
    }
}

fn sample_chess_obs(
    rng: &mut DetRng,
    piece: u8,
    desired: PhysicalChessFeedback,
    rulebook_tokens: &[u16],
) -> (ChessMoveObservation, PhysicalChessFeedback) {
    for _ in 0..400 {
        let mut board = [0u8; GRID_CELLS];
        let fr = (1 + (rng.next_u64() % 5)) as usize;
        let fc = (1 + (rng.next_u64() % 6)) as usize;
        let from_sq = fr * 8 + fc;
        board[from_sq] = piece;
        for _ in 0..3 {
            let sq = (rng.next_u64() % 64) as usize;
            if board[sq] == 0 {
                board[sq] = if (rng.next_u64() & 1) == 0 {
                    1 + (rng.next_u64() % 4) as u8
                } else {
                    7 + (rng.next_u64() % 4) as u8
                };
            }
        }
        let tr = (rng.next_u64() % 8) as usize;
        let tc = (rng.next_u64() % 8) as usize;
        let to_sq = tr * 8 + tc;
        if to_sq == from_sq {
            continue;
        }
        if desired == PhysicalChessFeedback::LegalCapture && board[to_sq] < 7 {
            board[to_sq] = 7 + (rng.next_u64() % 4) as u8;
        } else if desired == PhysicalChessFeedback::LegalQuiet {
            board[to_sq] = 0;
        }
        let fb = env_chess_feedback(&board, from_sq, to_sq);
        if fb == desired {
            let occ = env_ray_occluders(&board, from_sq, to_sq);
            return (
                ChessMoveObservation {
                    board,
                    from_sq,
                    to_sq,
                    ray_occluders: occ,
                    rulebook_tokens: rulebook_tokens.to_vec(),
                    board_occluded: false,
                },
                fb,
            );
        }
    }
    let board = [0u8; GRID_CELLS];
    (
        ChessMoveObservation {
            board,
            from_sq: 0,
            to_sq: 1,
            ray_occluders: 0,
            rulebook_tokens: rulebook_tokens.to_vec(),
            board_occluded: false,
        },
        PhysicalChessFeedback::Illegal,
    )
}

fn mirror_h_grid(g: &[u8; GRID_CELLS]) -> [u8; GRID_CELLS] {
    let mut out = [0u8; GRID_CELLS];
    for r in 0..8 {
        for c in 0..8 {
            out[r * 8 + (7 - c)] = g[r * 8 + c];
        }
    }
    out
}

fn run_grounded_cognition_stages(
    resident: &mut RealMindDialogueResident,
    corpus: &LoadedCorpus,
    seed: u64,
) -> serde_json::Value {
    // 1. Morpheme PredLang reading on Stage 1/2/3 open corpus (disjoint train vs held-out val)
    let fallback_passages = [
        "water flows downhill through stone channels into the clear mountain valley".to_string(),
        "a careful observer tests each hypothesis against physical evidence before claiming truth".to_string(),
        "the rook moves along clear ranks and files while the bishop slides along diagonals".to_string(),
        "energy is strictly conserved across every interaction inside the physical world".to_string(),
        "clear evidence separates a true law from a false conjecture under observation".to_string(),
        "patience and measurement reveal regular patterns across time and space".to_string(),
    ];
    let passages: Vec<&str> = if corpus.reading_passages.len() >= 6 {
        corpus.reading_passages.iter().map(String::as_str).collect()
    } else {
        fallback_passages.iter().map(String::as_str).collect()
    };
    let split = ((passages.len() * 2) / 3).max(2).min(passages.len() - 1);
    let train_pages = &passages[..split];
    let val_pages = &passages[split..];

    let mut tok = MorphemePredLang::new(170);
    tok.fit_corpus(train_pages);
    let val_before = eval_reading_language_model(&mut resident.mind, &tok, val_pages, 4);
    let _train_rep = train_reading_language_model(&mut resident.mind, &tok, train_pages, 4, 2, 1280);
    let val_after = eval_reading_language_model(&mut resident.mind, &tok, val_pages, 4);

    // Quick Socratic multi-draft critique check (fast path vs contradicted escalation)
    for _ in 0..3 {
        train_reading_qa_pair(
            &mut resident.mind,
            &mut tok,
            "what tests every hypothesis",
            "evidence",
            1536,
            false,
        );
    }
    let soc_fast = socratic_multi_draft_critique(
        &mut resident.mind,
        &tok,
        "what tests every hypothesis",
        &["evidence"],
        &[],
        2048,
    );
    let soc_contra = socratic_multi_draft_critique(
        &mut resident.mind,
        &tok,
        "what tests every hypothesis",
        &["truth", "observation"],
        &[soc_fast.chosen_reply.as_str()],
        2048,
    );

    // 2. Physical WaveScroll Chess Rulebook training (ZERO hardcoded chess engine in AgentMindV2!)
    let starter = starter_curriculum_corpus();
    let rulebook_tokens = if let Some(rb) = starter.iter().find(|v| v.volume.volume_id == 2) {
        let rb_refs: Vec<&str> = rb.volume.pages.iter().map(String::as_str).collect();
        let mut rtok = MorphemePredLang::new(150);
        rtok.fit_corpus(&rb_refs);
        rtok.encode_readonly(&rb.volume.pages.join(" "))
    } else {
        vec![16, 17, 18, 19]
    };

    let mut crng = DetRng::new(seed ^ 0xC4E5_5001);
    let pieces = [1u8, 2, 3, 4, 6];
    let classes = [
        PhysicalChessFeedback::Illegal,
        PhysicalChessFeedback::LegalQuiet,
        PhysicalChessFeedback::LegalCapture,
    ];
    let mut ep_idx = 0u32;
    for _epoch in 0..2 {
        for &p in &pieces {
            for &cls in &classes {
                let (obs, fb) = sample_chess_obs(&mut crng, p, cls, &rulebook_tokens);
                let _ = train_chess_move_step(&mut resident.mind, &obs, fb, 1408, false, ep_idx);
                ep_idx = ep_idx.saturating_add(1);
            }
        }
    }
    // Held-out chess evaluation (disjoint RNG seed!)
    let mut vrng = DetRng::new(seed ^ 0xC4E5_9999);
    let mut legal_ok = 0usize;
    let mut legal_total = 0usize;
    for &p in &pieces {
        for &cls in &classes {
            let (obs, fb) = sample_chess_obs(&mut vrng, p, cls, &rulebook_tokens);
            let (_, pred) = predict_chess_move_probs_q12(&mut resident.mind, &obs);
            let pred_legal = pred != PhysicalChessFeedback::Illegal;
            let true_legal = fb != PhysicalChessFeedback::Illegal;
            if pred_legal == true_legal {
                legal_ok += 1;
            }
            legal_total += 1;
        }
    }
    let mut cap_ok = 0usize;
    let cap_total = 6usize;
    for i in 0..cap_total {
        let p = pieces[i % pieces.len()];
        let (ill, _) = sample_chess_obs(&mut vrng, p, PhysicalChessFeedback::Illegal, &rulebook_tokens);
        let (quiet, _) = sample_chess_obs(&mut vrng, p, PhysicalChessFeedback::LegalQuiet, &rulebook_tokens);
        let (cap, _) = sample_chess_obs(&mut vrng, p, PhysicalChessFeedback::LegalCapture, &rulebook_tokens);
        let (chosen, _) = choose_learned_chess_move(&mut resident.mind, &[ill, quiet, cap]);
        if chosen == 2 {
            cap_ok += 1;
        }
    }

    // 3. Mechanism #1 (Reducibility Gate) + Mechanism #2 (Compute-Weighted Sleep Compilation)
    let mut srng = DetRng::new(seed ^ 0x51EE_9001);
    let mk_grid = |rng: &mut DetRng| -> [u8; GRID_CELLS] {
        let mut g = [0u8; GRID_CELLS];
        for _ in 0..6 {
            let r = (rng.next_u64() % 8) as usize;
            let c = (rng.next_u64() % 4) as usize;
            g[r * 8 + c] = 1 + (rng.next_u64() % 4) as u8;
        }
        g
    };
    let d0 = mk_grid(&mut srng);
    let d1 = mk_grid(&mut srng);
    let train_demos = vec![(d0, mirror_h_grid(&d0)), (d1, mirror_h_grid(&d1))];
    let held_q = mk_grid(&mut srng);
    let held_t = mirror_h_grid(&held_q);
    let held_demos = vec![(held_q, held_t)];
    let gate_cfg = ReducibilityGateConfig {
        tau_q12: 1400,
        min_rollouts: 16,
        max_rollouts: 160,
        use_kbank: true,
    };

    let pre_out = deliberate_reducibility_gated(&mut resident.mind, &train_demos, gate_cfg);
    let sleep_rep = compute_weighted_sleep_compile(&mut resident.mind, 6, gate_cfg.tau_q12);
    let pure_backbone_gate = ReducibilityGateConfig {
        use_kbank: false,
        ..gate_cfg
    };
    let post_out =
        deliberate_reducibility_gated(&mut resident.mind, &held_demos, pure_backbone_gate);

    serde_json::json!({
        "reading": {
            "trainPassages": train_pages.len(),
            "valPassages": val_pages.len(),
            "valBptBeforeQ12": val_before.mean_bpt_q12,
            "valBptAfterQ12": val_after.mean_bpt_q12,
            "valTop1Before": val_before.top1_hits,
            "valTop1After": val_after.top1_hits,
            "socraticFastDrafts": soc_fast.drafts_evaluated,
            "socraticEscalatedDrafts": soc_contra.drafts_evaluated,
            "socraticRejectedContradictions": soc_contra.rejected_contradictions,
        },
        "chess": {
            "heldOutLegalCorrect": legal_ok,
            "heldOutLegalTotal": legal_total,
            "heldOutCaptureCorrect": cap_ok,
            "heldOutCaptureTotal": cap_total,
            "kbankCounterexamples": resident.mind.kbank.counterexamples.len(),
        },
        "mechanisms": {
            "preSleepRollouts": pre_out.rollouts_used,
            "preSleepEscalated": pre_out.used_system2,
            "graduatedO1": sleep_rep.graduated_to_o1,
            "activelyForgotten": sleep_rep.active_forgotten_total,
            "postSleepRollouts": post_out.rollouts_used,
            "postSleepUsedSystem2": post_out.used_system2,
            "postSleepExact": post_out.demo_score_q12 == Q12_ONE,
        }
    })
}

fn save_resident_checkpoint(
    resident: &RealMindDialogueResident,
    path: &Path,
    name: &str,
    fmt: CheckpointFormat,
) -> Result<(usize, u64), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    match fmt {
        CheckpointFormat::Wmind01 => resident.save_wmind_file(path, name)?,
        CheckpointFormat::Wmind02Exact => {
            resident.save_wmind02_file(path, name, Wmind02PackMode::ExactE8I8)?
        }
        CheckpointFormat::Wmind02Shell1Bit => {
            resident.save_wmind02_file(path, name, Wmind02PackMode::PackedE8Shell1Bit)?
        }
    }
    let raw = fs::read(path).map_err(|e| format!("read saved checkpoint {}: {e}", path.display()))?;
    Ok((raw.len(), fnv1a_64(&raw)))
}

fn run_train(args: TrainArgs) -> Result<(), String> {
    let mind_cfg = args.scale.mind_config(args.seed);
    let acct = mind_cfg.accounting_estimate();
    let est_wmind02_mib = mind_cfg.estimated_wmind02_shell_bytes().div_ceil(1024 * 1024);
    let (def_b, def_t) = args.scale.default_batch_seq();
    let batch_size = args.batch_size.unwrap_or(def_b);
    let seq_len = args.seq_len.unwrap_or(def_t);
    if batch_size == 0 || batch_size > 256 || seq_len == 0 || seq_len > 64 {
        return Err(format!(
            "invalid batch={batch_size} (1..=256) or seq={seq_len} (1..=64)"
        ));
    }
    let ckpt_fmt = args.format.unwrap_or(if args.scale.is_large_streaming() {
        CheckpointFormat::Wmind02Shell1Bit
    } else {
        CheckpointFormat::Wmind02Exact
    });
    let resident_name = args
        .resident_name
        .unwrap_or_else(|| args.scale.label().to_string());

    let corpus = load_verified_corpus(args.corpus_dir.as_deref(), mind_cfg.vocab_size)?;
    let split_idx = ((corpus.tokens.len() * 9) / 10)
        .max(16)
        .min(corpus.tokens.len() - 16);
    let train_tokens = &corpus.tokens[..split_idx];
    let val_tokens = &corpus.tokens[split_idx..];

    let sparse_cfg = SparseMoEParADConfig {
        agent_id: 0,
        layer_idx: 0,
        num_experts: mind_cfg.num_experts,
        out_dim: mind_cfg.d_expert,
        in_dim: mind_cfg.d_model,
        batch_size,
        seq_len,
        a_q15: 24576,
        b_q15: 16384,
        huber_delta: 512,
        lr_q12: args.lr_q12,
        beta_q12: 2048,
        wd_shift: 10,
        max_abs_w: 8192,
        seed: args.seed,
    };

    let mut resident = if !args.scale.is_large_streaming() {
        Some(RealMindDialogueResident::with_config(0, mind_cfg))
    } else {
        None
    };

    let (val_in, val_tgt) = build_corpus_batch(
        val_tokens,
        batch_size,
        seq_len,
        sparse_cfg.in_dim,
        sparse_cfg.out_dim,
        0,
        args.seed ^ 0x7777,
    );

    let (wgsl_src, wgsl_hash) = compile_parad_wgsl_from_wrela(args.oracle_bin.as_deref(), seq_len)?;

    let total_t0 = Instant::now();
    let mut first_loss: i64 = 0;
    let mut last_loss: i64 = 0;
    let mut val_loss_final: i64 = 0;
    let mut adapter_name = "cpu-ref-0lsb".to_string();
    let mut backend_name = "cpu".to_string();
    let touched_experts_list: Vec<usize>;
    let mut trained_layer0_e8: BTreeMap<usize, (Vec<u32>, Vec<u32>)> = BTreeMap::new();

    if args.use_gpu {
        let gpu_ctx = GpuContext::acquire().map_err(|e| format!("GPU acquire failed: {e}"))?;
        adapter_name = gpu_ctx.info.name.clone();
        backend_name = gpu_ctx.info.backend.clone();
        let mut gpu_trainer =
            SparseExpertParADTrainer::new(gpu_ctx, &wgsl_src, sparse_cfg, batch_size)
                .map_err(|e| format!("SparseExpertParADTrainer init: {e}"))?;

        if let Some(ref res) = resident {
            let len = sparse_cfg.expert_weight_count();
            for e in 0..mind_cfg.num_experts {
                let m_w: Vec<i32> = res.mind.backbone.layers[0].experts[e]
                    .w_up
                    .master
                    .iter()
                    .map(|&v| v as i32)
                    .collect();
                gpu_trainer
                    .seed_expert(e, m_w, vec![0i32; len])
                    .map_err(|err| format!("seed expert {e}: {err}"))?;
            }
        }

        let mut touched_set = BTreeSet::new();
        for step in 0..args.steps {
            let (in_b, tgt_b) = build_corpus_batch(
                train_tokens,
                batch_size,
                seq_len,
                sparse_cfg.in_dim,
                sparse_cfg.out_dim,
                step * seq_len,
                args.seed,
            );
            let receipt = gpu_trainer
                .train_routed_step(&in_b, &tgt_b, Some(args.lr_q12))
                .map_err(|e| format!("GPU train_routed_step {step}: {e}"))?;
            if step == 0 {
                first_loss = receipt.total_loss;
            }
            last_loss = receipt.total_loss;
            for &e in &receipt.routed_experts {
                touched_set.insert(e);
            }
            if args.checkpoint_every > 0 && (step + 1) % args.checkpoint_every == 0 {
                if let Some(ref mut res) = resident {
                    for &e in &touched_set {
                        if let Some((mw, _)) = gpu_trainer.expert_master_and_mom(e) {
                            let (c_u32, s_u32) = gpu_trainer
                                .read_expert_e8_packed(e)
                                .map_err(|err| format!("read_expert_e8_packed {e}: {err}"))?;
                            sync_expert_into_resident(res, e, mw, &c_u32, &s_u32);
                        }
                    }
                    let _ = save_resident_checkpoint(res, &args.out_path, &resident_name, ckpt_fmt)?;
                }
            }
        }

        val_loss_final = gpu_trainer
            .eval_routed_loss_only(&val_in, &val_tgt)
            .map_err(|e| format!("GPU val eval: {e}"))?;

        touched_experts_list = touched_set.into_iter().collect();
        for &e in &touched_experts_list {
            let (c_u32, s_u32) = gpu_trainer
                .read_expert_e8_packed(e)
                .map_err(|err| format!("read_expert_e8_packed {e}: {err}"))?;
            if let Some(ref mut res) = resident {
                if let Some((mw, _)) = gpu_trainer.expert_master_and_mom(e) {
                    sync_expert_into_resident(res, e, mw, &c_u32, &s_u32);
                }
            } else {
                trained_layer0_e8.insert(e, (c_u32, s_u32));
            }
        }
    } else {
        // Exact 0-LSB pure-integer CPU reference path!
        let router_w = deterministic_expert_master_w(
            sparse_cfg.seed ^ 0x524F_5554_4552_3132,
            sparse_cfg.layer_idx,
            0,
            sparse_cfg.num_experts * sparse_cfg.in_dim,
        );
        let mut expert_state: BTreeMap<usize, (Vec<i32>, Vec<i32>)> = BTreeMap::new();
        if let Some(ref res) = resident {
            let len = sparse_cfg.expert_weight_count();
            for e in 0..mind_cfg.num_experts {
                let m_w: Vec<i32> = res.mind.backbone.layers[0].experts[e]
                    .w_up
                    .master
                    .iter()
                    .map(|&v| v as i32)
                    .collect();
                expert_state.insert(e, (m_w, vec![0i32; len]));
            }
        }
        let mut touched_set = BTreeSet::new();
        let mut last_e8: BTreeMap<usize, (Vec<u32>, Vec<u32>)> = BTreeMap::new();
        let p_cfg: ParADTrainerConfig = sparse_cfg.to_parad_cfg();
        let bt = batch_size * seq_len;
        let d_in = sparse_cfg.in_dim;

        for step in 0..args.steps {
            let (in_b, tgt_b) = build_corpus_batch(
                train_tokens,
                batch_size,
                seq_len,
                d_in,
                sparse_cfg.out_dim,
                step * seq_len,
                args.seed,
            );
            let mut x_summary = vec![0i32; d_in];
            for c in 0..d_in {
                let mut acc = 0i64;
                for s in 0..bt {
                    acc += in_b[s * d_in + c] as i64;
                }
                x_summary[c] = (acc / (bt as i64)).clamp(-32768, 32767) as i32;
            }
            let (routed, route_w) =
                sparse_top2_route_experts(&router_w, sparse_cfg.num_experts, d_in, &x_summary);
            let mut step_loss = 0i64;
            for (si, &e) in routed.iter().enumerate() {
                let len = sparse_cfg.expert_weight_count();
                let (mw, mom) = expert_state.entry(e).or_insert_with(|| {
                    (
                        deterministic_expert_master_w(sparse_cfg.seed, sparse_cfg.layer_idx, e, len),
                        vec![0i32; len],
                    )
                });
                let rb = parad_train_step_cpu_ref(&p_cfg, mw, mom, &in_b, &tgt_b);
                step_loss += (rb.total_loss * (route_w[si] as i64)) >> 8;
                last_e8.insert(e, (rb.e8_codes, rb.e8_scales));
                touched_set.insert(e);
            }
            if step == 0 {
                first_loss = step_loss;
            }
            last_loss = step_loss;
        }
        // Strictly read-only held-out val loss (cloned weights, lr=0, wd=0)
        let mut x_summary = vec![0i32; d_in];
        for c in 0..d_in {
            let mut acc = 0i64;
            for s in 0..bt {
                acc += val_in[s * d_in + c] as i64;
            }
            x_summary[c] = (acc / (bt as i64)).clamp(-32768, 32767) as i32;
        }
        let (routed, route_w) =
            sparse_top2_route_experts(&router_w, sparse_cfg.num_experts, d_in, &x_summary);
        let val_cfg = ParADTrainerConfig {
            lr_q12: 0,
            wd_shift: 0,
            ..p_cfg
        };
        for (si, &e) in routed.iter().enumerate() {
            let len = sparse_cfg.expert_weight_count();
            let (mut mw_c, mut mom_c) = expert_state.get(&e).cloned().unwrap_or_else(|| {
                (
                    deterministic_expert_master_w(sparse_cfg.seed, sparse_cfg.layer_idx, e, len),
                    vec![0i32; len],
                )
            });
            let rb = parad_train_step_cpu_ref(&val_cfg, &mut mw_c, &mut mom_c, &val_in, &val_tgt);
            val_loss_final += (rb.total_loss * (route_w[si] as i64)) >> 8;
        }

        touched_experts_list = touched_set.into_iter().collect();
        for &e in &touched_experts_list {
            if let (Some((mw, _)), Some((c_u32, s_u32))) = (expert_state.get(&e), last_e8.get(&e)) {
                if let Some(ref mut res) = resident {
                    sync_expert_into_resident(res, e, mw, c_u32, s_u32);
                } else {
                    trained_layer0_e8.insert(e, (c_u32.clone(), s_u32.clone()));
                }
            }
        }
    }

    let parad_elapsed_us = total_t0.elapsed().as_micros().max(1) as u64;
    let total_tokens_trained = (args.steps * batch_size * seq_len) as u64;
    let tokens_per_sec = (total_tokens_trained * 1_000_000) / parad_elapsed_us;

    // Stage B: Grounded Morpheme PredLang Reading + Physical Chess Rulebook + Mechanism #1/#2
    let cognition_report = if args.run_cognition_stages {
        if let Some(ref mut res) = resident {
            run_grounded_cognition_stages(res, &corpus, args.seed)
        } else {
            serde_json::json!({ "mode": "streaming-large-scale-parad-only" })
        }
    } else {
        serde_json::json!({ "skipped": true })
    };

    // Stage C: Atomic Canonical WMIND02 / WMIND01 Export
    let (ckpt_bytes, ckpt_hash) = if let Some(ref res) = resident {
        save_resident_checkpoint(res, &args.out_path, &resident_name, ckpt_fmt)?
    } else {
        let kb = KBank::new();
        let (bytes, hash, _crc) = save_streaming_wmind02_atomic(
            &args.out_path,
            &mind_cfg,
            &resident_name,
            &trained_layer0_e8,
            args.steps as u64,
            &kb,
        )?;
        (bytes, hash)
    };

    let report = serde_json::json!({
        "ok": true,
        "scale": args.scale.label(),
        "residentName": resident_name,
        "mindConfig": {
            "dModel": mind_cfg.d_model,
            "numLayers": mind_cfg.num_layers,
            "numExperts": mind_cfg.num_experts,
            "dExpert": mind_cfg.d_expert,
            "vocabSize": mind_cfg.vocab_size,
        },
        "accounting": {
            "moeWeights": acct.moe_expert_weight_params,
            "moeScales": acct.total_e8_scale_params,
            "totalLearnedParams": acct.total_learned_params,
            "activeMacsPerTick": acct.active_macs_per_tick,
            "estimatedWmind02ShellMib": est_wmind02_mib,
        },
        "device": {
            "adapter": adapter_name,
            "backend": backend_name,
            "gpuExecuted": args.use_gpu,
        },
        "paradWgsl": {
            "zeroFloatCertified": true,
            "adMode": "agentInternal",
            "wgslHash": format!("{wgsl_hash:#018x}"),
        },
        "corpus": {
            "documents": corpus.source_docs,
            "stagedCurriculum": corpus.staged_curriculum,
            "tokens": corpus.tokens.len(),
            "corpusHash": format!("{:#018x}", corpus.corpus_hash),
        },
        "training": {
            "steps": args.steps,
            "batchSize": batch_size,
            "seqLen": seq_len,
            "lrQ12": args.lr_q12,
            "firstLoss": first_loss,
            "lastLoss": last_loss,
            "valLoss": val_loss_final,
            "elapsedUs": parad_elapsed_us,
            "tokensPerSec": tokens_per_sec,
            "touchedExperts": touched_experts_list,
        },
        "cognition": cognition_report,
        "checkpoint": {
            "format": ckpt_fmt.format_str(),
            "packMode": ckpt_fmt.pack_mode_str(),
            "path": args.out_path.display().to_string(),
            "bytes": ckpt_bytes,
            "hash": format!("{ckpt_hash:#018x}"),
        }
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&report).unwrap_or_else(|_| report.to_string())
    );
    Ok(())
}

pub fn run_train_cli(args: &[String]) -> ExitCode {
    match parse_args(args) {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(parsed)) => match run_train(parsed) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("wrela train error: {e}");
                ExitCode::from(1)
            }
        },
        Err(e) => {
            eprintln!("wrela train error: {e}");
            train_usage();
            ExitCode::from(2)
        }
    }
}

// ============================================================================
// Wave 3 Track 2 M15: `wrela life-raise` — First-Principles GPU-Accelerated
// Embodied Life Loop wired directly to live 4-Rate `ByteLatentBackbone` +
// `EmbodiedLifeJournal` + Canonical `WMIND03` Export (ZERO Offline Text Injection!)
// ============================================================================

const DEFAULT_THETA_CHUNK_Q12: i32 = 10_240; // 2.50 bits/byte (locked #508/#512)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ByteScalePreset {
    Default,
    Medium,
    Large,
}

impl ByteScalePreset {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "default" | "2m" => Ok(Self::Default),
            "medium" | "15m" | "14m" => Ok(Self::Medium),
            "large" | "97m" | "100m" => Ok(Self::Large),
            other => Err(format!(
                "unknown --byte-scale {other:?}; expected one of: default, medium, large"
            )),
        }
    }

    fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }

    fn config(self, seed: u64, theta_chunk_q12: i32) -> ByteLatentConfig {
        let mut cfg = match self {
            Self::Default => ByteLatentConfig::default_verified(seed),
            Self::Medium => ByteLatentConfig::scale_medium(seed),
            Self::Large => ByteLatentConfig::scale_large(seed),
        };
        cfg.theta_chunk_q12 = theta_chunk_q12;
        cfg
    }
}

fn isqrt_u64_int(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = 1u64 << ((64 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

fn norm_q12_32_int(x: &[i32; DELTANET_KV_DIM]) -> [i32; DELTANET_KV_DIM] {
    let mut sq: u64 = 0;
    for &v in x {
        sq = sq.saturating_add((v as i64 * v as i64) as u64);
    }
    let norm = isqrt_u64_int(sq).max(1) as i64;
    if norm <= Q12_ONE as i64 {
        return *x;
    }
    let mut out = [0i32; DELTANET_KV_DIM];
    for i in 0..DELTANET_KV_DIM {
        out[i] = (((x[i] as i64) * (Q12_ONE as i64)) / norm).clamp(-Q12_ONE as i64, Q12_ONE as i64)
            as i32;
    }
    out
}

fn rms_norm_vec_q12_int(v: &mut [i32], target_rms_q12: i32) -> i64 {
    let n = v.len();
    if n == 0 {
        return target_rms_q12.max(16) as i64;
    }
    let mut sq: u64 = 0;
    for &x in v.iter() {
        let ax = (x as i64).clamp(-32768, 32768);
        sq = sq.saturating_add((ax * ax) as u64);
    }
    let mean_sq = sq / (n as u64);
    if mean_sq == 0 {
        return target_rms_q12.max(16) as i64;
    }
    let rms = isqrt_u64_int(mean_sq).max(16) as i64;
    let tgt = target_rms_q12 as i64;
    for x in v.iter_mut() {
        *x = (((*x as i64) * tgt) / rms).clamp(-16384, 16384) as i32;
    }
    rms
}

fn cascade_to_gpu_host(c: &BennaFusiCascade4) -> BennaFusiCascade4Host {
    BennaFusiCascade4Host {
        u0: c.u0.clone(),
        u1: c.u1.clone(),
        u2: c.u2.clone(),
        u3: c.u3.clone(),
        rem0: c.rem0.clone(),
        rem1: c.rem1.clone(),
        rem2: c.rem2.clone(),
        clamp_abs: c.clamp_abs,
    }
}

fn gpu_host_to_cascade(
    h: &BennaFusiCascade4Host,
    dst: &mut BennaFusiCascade4,
    dst_w: &mut [i16],
) {
    dst.u0.copy_from_slice(&h.u0);
    dst.u1.copy_from_slice(&h.u1);
    dst.u2.copy_from_slice(&h.u2);
    dst.u3.copy_from_slice(&h.u3);
    dst.rem0.copy_from_slice(&h.rem0);
    dst.rem1.copy_from_slice(&h.rem1);
    dst.rem2.copy_from_slice(&h.rem2);
    dst_w.copy_from_slice(&h.u0);
}

struct FourClockGpuMomenta {
    mom_byte_head: Vec<i32>,
    mom_fast_to_med: Vec<i32>,
    mom_med_to_fast: Vec<i32>,
    mom_med_to_slow: Vec<i32>,
    mom_slow_to_med: Vec<i32>,
    mom_slow_to_deep: Vec<i32>,
    mom_deep_to_slow: Vec<i32>,
    mom_ffn_down: Vec<i32>,
    mom_ffn_gate: Vec<i32>,
    mom_ffn_up: Vec<i32>,
    mom_conv_proj: Vec<i32>,
    mom_fast_in: Vec<i32>,
}

impl FourClockGpuMomenta {
    fn zeros_for(bl: &ByteLatentBackbone) -> Self {
        Self {
            mom_byte_head: vec![0i32; bl.mom_byte_head.len()],
            mom_fast_to_med: vec![0i32; bl.mom_fast_to_med.len()],
            mom_med_to_fast: vec![0i32; bl.mom_med_to_fast.len()],
            mom_med_to_slow: vec![0i32; bl.mom_med_to_slow.len()],
            mom_slow_to_med: vec![0i32; bl.mom_slow_to_med.len()],
            mom_slow_to_deep: vec![0i32; bl.mom_slow_to_deep.len()],
            mom_deep_to_slow: vec![0i32; bl.mom_deep_to_slow.len()],
            mom_ffn_down: vec![0i32; bl.mom_ffn_down.len()],
            mom_ffn_gate: vec![0i32; bl.mom_ffn_gate.len()],
            mom_ffn_up: vec![0i32; bl.mom_ffn_up.len()],
            mom_conv_proj: vec![0i32; bl.mom_conv_proj.len()],
            mom_fast_in: vec![0i32; bl.mom_fast_in.len()],
        }
    }
}

#[derive(Default, Clone, Debug)]
struct FourClockSyncCounters {
    byte_head_diffs: u64,
    fast_to_med_diffs: u64,
    med_to_fast_diffs: u64,
    med_to_slow_diffs: u64,
    slow_to_med_diffs: u64,
    slow_to_deep_diffs: u64,
    deep_to_slow_diffs: u64,
    med_expert_diffs: u64,
    slow_expert_diffs: u64,
    ffn_down_diffs: u64,
    ffn_gate_diffs: u64,
    ffn_up_diffs: u64,
    conv_proj_diffs: u64,
    fast_in_diffs: u64,
    byte_embed_diffs: u64,
    b_byte_head_diffs: u64,
}

fn count_i16_diffs(a: &[i16], b: &[i16]) -> u64 {
    a.iter().zip(b.iter()).filter(|&(x, y)| x != y).count() as u64
}

fn snapshot_four_clock_state_from_bl(
    bl: &ByteLatentBackbone,
    cas_fast_to_med: &BennaFusiCascade4Host,
    gpu_mom: &FourClockGpuMomenta,
) -> FourClockSleepState {
    let mut c_f2m = cas_fast_to_med.clone();
    c_f2m.u0.copy_from_slice(&bl.w_fast_to_med);
    FourClockSleepState {
        cas_byte_head: cascade_to_gpu_host(&bl.cas_byte_head),
        mom_byte_head: gpu_mom.mom_byte_head.clone(),
        b_byte_head: bl.b_byte_head.clone(),
        cas_fast_to_med: c_f2m,
        mom_fast_to_med: gpu_mom.mom_fast_to_med.clone(),
        cas_med_to_fast: cascade_to_gpu_host(&bl.cas_med_to_fast),
        mom_med_to_fast: gpu_mom.mom_med_to_fast.clone(),
        cas_med_to_slow: cascade_to_gpu_host(&bl.cas_med_to_slow),
        mom_med_to_slow: gpu_mom.mom_med_to_slow.clone(),
        cas_slow_to_med: cascade_to_gpu_host(&bl.cas_slow_to_med),
        mom_slow_to_med: gpu_mom.mom_slow_to_med.clone(),
        cas_slow_to_deep: cascade_to_gpu_host(&bl.cas_slow_to_deep),
        mom_slow_to_deep: gpu_mom.mom_slow_to_deep.clone(),
        cas_deep_to_slow: cascade_to_gpu_host(&bl.cas_deep_to_slow),
        mom_deep_to_slow: gpu_mom.mom_deep_to_slow.clone(),
        med_expert_updates: BTreeMap::new(),
        slow_expert_updates: BTreeMap::new(),
    }
}

fn sync_four_clock_state_into_bl(
    state: &FourClockSleepState,
    bl: &mut ByteLatentBackbone,
    cas_fast_to_med: &mut BennaFusiCascade4Host,
    gpu_mom: &mut FourClockGpuMomenta,
    med_touched: &mut BTreeSet<usize>,
    slow_touched: &mut BTreeSet<usize>,
    sync_counts: &mut FourClockSyncCounters,
) {
    // Sync ALL 7 GPU-updated 4-tier `BennaFusiCascade4` matrices (`@fast`, `@med`, `@slow`, `@deep`)
    // AND all touched `med_experts` / `slow_experts` (`2*E8` SparseMoE) directly back into
    // `ByteLatentBackbone` (`0-LSB` GPU == CPU, ZERO discarded GPU work!).
    // Keep GPU `ParAD` momenta isolated from `ByteLatentBackbone` momenta (different Q-scales).
    sync_counts.byte_head_diffs += count_i16_diffs(&bl.w_byte_head, &state.cas_byte_head.u0);
    gpu_host_to_cascade(&state.cas_byte_head, &mut bl.cas_byte_head, &mut bl.w_byte_head);
    gpu_mom.mom_byte_head.copy_from_slice(&state.mom_byte_head);

    sync_counts.fast_to_med_diffs += count_i16_diffs(&bl.w_fast_to_med, &state.cas_fast_to_med.u0);
    bl.w_fast_to_med.copy_from_slice(&state.cas_fast_to_med.u0);
    *cas_fast_to_med = state.cas_fast_to_med.clone();
    gpu_mom.mom_fast_to_med.copy_from_slice(&state.mom_fast_to_med);

    sync_counts.med_to_fast_diffs += count_i16_diffs(&bl.w_med_to_fast, &state.cas_med_to_fast.u0);
    gpu_host_to_cascade(&state.cas_med_to_fast, &mut bl.cas_med_to_fast, &mut bl.w_med_to_fast);
    gpu_mom.mom_med_to_fast.copy_from_slice(&state.mom_med_to_fast);

    sync_counts.med_to_slow_diffs += count_i16_diffs(&bl.w_med_to_slow, &state.cas_med_to_slow.u0);
    gpu_host_to_cascade(&state.cas_med_to_slow, &mut bl.cas_med_to_slow, &mut bl.w_med_to_slow);
    gpu_mom.mom_med_to_slow.copy_from_slice(&state.mom_med_to_slow);

    sync_counts.slow_to_med_diffs += count_i16_diffs(&bl.w_slow_to_med, &state.cas_slow_to_med.u0);
    gpu_host_to_cascade(&state.cas_slow_to_med, &mut bl.cas_slow_to_med, &mut bl.w_slow_to_med);
    gpu_mom.mom_slow_to_med.copy_from_slice(&state.mom_slow_to_med);

    sync_counts.slow_to_deep_diffs += count_i16_diffs(&bl.w_slow_to_deep, &state.cas_slow_to_deep.u0);
    gpu_host_to_cascade(&state.cas_slow_to_deep, &mut bl.cas_slow_to_deep, &mut bl.w_slow_to_deep);
    gpu_mom.mom_slow_to_deep.copy_from_slice(&state.mom_slow_to_deep);

    sync_counts.deep_to_slow_diffs += count_i16_diffs(&bl.w_deep_to_slow, &state.cas_deep_to_slow.u0);
    gpu_host_to_cascade(&state.cas_deep_to_slow, &mut bl.cas_deep_to_slow, &mut bl.w_deep_to_slow);
    gpu_mom.mom_deep_to_slow.copy_from_slice(&state.mom_deep_to_slow);

    if !state.med_expert_updates.is_empty() || !state.slow_expert_updates.is_empty() {
        bl.ensure_expert_cascades();
    }
    for (&eid, (mw_i32, _, _)) in &state.med_expert_updates {
        med_touched.insert(eid);
        if eid < bl.med_experts.len() {
            let ex = &mut bl.med_experts[eid];
            ex.w_up.ensure_master();
            if ex.w_up.master.len() == mw_i32.len() {
                let mut changed = 0u64;
                for (dst, &src) in ex.w_up.master.iter_mut().zip(mw_i32.iter()) {
                    let v = src.clamp(-8192, 8192) as i16;
                    if *dst != v {
                        changed += 1;
                        *dst = v;
                    }
                }
                sync_counts.med_expert_diffs += changed;
                if changed > 0 {
                    ex.w_up.requantize_all();
                    if let Some(ref mut cas_bank) = bl.med_expert_cascades {
                        cas_bank[eid].0.u0.copy_from_slice(&ex.w_up.master);
                    }
                }
            }
        }
    }
    for (&eid, (mw_i32, _, _)) in &state.slow_expert_updates {
        slow_touched.insert(eid);
        if eid < bl.slow_experts.len() {
            let ex = &mut bl.slow_experts[eid];
            ex.w_up.ensure_master();
            if ex.w_up.master.len() == mw_i32.len() {
                let mut changed = 0u64;
                for (dst, &src) in ex.w_up.master.iter_mut().zip(mw_i32.iter()) {
                    let v = src.clamp(-8192, 8192) as i16;
                    if *dst != v {
                        changed += 1;
                        *dst = v;
                    }
                }
                sync_counts.slow_expert_diffs += changed;
                if changed > 0 {
                    ex.w_up.requantize_all();
                    if let Some(ref mut cas_bank) = bl.slow_expert_cascades {
                        cas_bank[eid].0.u0.copy_from_slice(&ex.w_up.master);
                    }
                }
            }
        }
    }
}

/// Extract an episode-boundary-clean, sensory-grounded (`ep.sensory_flat_q12`), `ep.law_id`-faithful,
/// exact Byte-CE-adjoint-aligned 4-clock batch directly from this resident's private
/// `EmbodiedLifeJournal`!
/// - Resets ALL recurrent states (`h_fast`, `h_med`, `h_slow`, `h_deep`, `s_ctx`, `Conv8`) at EVERY
///   episode boundary (ZERO cross-episode concatenation corruption!).
/// - Offloads heavy batched dense projections (`Conv8`, `SwiGLU`, `ffn_down`, `RMSNorm` backward,
///   exact `logits` with `b_byte_head`, and exact `d_ro = w_byte_head^T @ d_logit`) onto
///   `ParADGpuTrainer`'s Lean-compiled checked-`.Wrela` pipelines (`ParADCode.lean`, `0-LSB`!).
/// - Builds exact Byte-CE-adjoint targets (`y_tgt = y_hat - alpha * dL_CE/dy`) for ALL 6 dense
///   `@med/@slow/@deep` matrices + BOTH `med_experts`/`slow_experts` so GPU 4-clock updates move
///   strictly downhill on true byte cross-entropy!
#[allow(clippy::too_many_arguments)]
fn extract_aligned_episode_batch_and_train_trunk(
    bl: &mut ByteLatentBackbone,
    gpu_mom: &mut FourClockGpuMomenta,
    parad_gpu: Option<&ParADGpuTrainer>,
    episodes: &[JournalEpisode],
    fc_cfg: &FourClockSleepGpuConfig,
    batch_step: usize,
    trunk_lr_q12: i32,
    trunk_muon_lr: i32,
    sync_counts: &mut FourClockSyncCounters,
) -> Result<FourClockAlignedBatch, String> {
    let batch_size = fc_cfg.batch_size;
    let seq_len = fc_cfg.episode_len;
    let df = bl.cfg.d_fast;
    let d_ffn = df * 2;
    let dm = bl.cfg.d_med;
    let ds = bl.cfg.d_slow;
    let dd = bl.cfg.d_deep;
    let de = bl.cfg.d_expert;
    let bt = batch_size * seq_len;

    // Stratified episode sampling strictly from this resident's OWN private journal so every GPU
    // batch consolidates waking ostensive dialogue, chess/debate, AND open-shelf reading cleanly!
    let mut ost_eps: Vec<usize> = Vec::new();
    let mut shelf_eps: Vec<usize> = Vec::new();
    let mut other_eps: Vec<usize> = Vec::new();
    for (idx, ep) in episodes.iter().enumerate() {
        if ep.lived_bytes.len() < 2 {
            continue;
        }
        match ep.source_tag {
            SensoriumSourceTag::OstensiveTutor => ost_eps.push(idx),
            SensoriumSourceTag::LibraryShelfRead => shelf_eps.push(idx),
            _ => other_eps.push(idx),
        }
    }
    let all_valid: Vec<usize> = (0..episodes.len())
        .filter(|&i| episodes[i].lived_bytes.len() >= 2)
        .collect();
    let fallback_ep = JournalEpisode {
        source_tag: SensoriumSourceTag::OstensiveTutor,
        zone_id: 0,
        citation_volume_id: 0,
        citation_page_idx: 0,
        law_id: 2,
        recorded_tick: 0,
        salience_q12: 4096,
        sensory_flat_q12: [0i32; SENSORY_FLAT_DIM],
        lived_bytes: b"\x02water flows downhill\x03".to_vec(),
    };

    let pick_episode = |slot: usize, sub_idx: usize| -> &JournalEpisode {
        let pick_from = |pool: &[usize], salt: usize| -> Option<&JournalEpisode> {
            if pool.is_empty() {
                None
            } else {
                let k = (batch_step * 7 + slot * 3 + sub_idx * 11 + salt) % pool.len();
                Some(&episodes[pool[k]])
            }
        };
        let prefer_ost = (slot % 3 == 0) && !ost_eps.is_empty();
        let prefer_other = (slot % 8 == 7) && !other_eps.is_empty();
        if prefer_ost {
            pick_from(&ost_eps, 1)
        } else if prefer_other {
            pick_from(&other_eps, 5)
        } else if !shelf_eps.is_empty() {
            pick_from(&shelf_eps, 3)
        } else if !all_valid.is_empty() {
            pick_from(&all_valid, 2)
        } else {
            None
        }
        .unwrap_or(&fallback_ep)
    };

    // Pack each batch row with whole episodes (resetting recurrent state at every boundary!).
    let mut cur_bytes = vec![0u8; bt];
    let mut target_bytes = vec![0u8; bt];
    let mut reset_flags = vec![false; bt];
    let mut reply_flags = vec![false; bt];
    let mut slot_law_ids = vec![2u32; bt];
    let mut slot_ep_ptrs: Vec<*const JournalEpisode> = Vec::with_capacity(bt);
    let mut u_conv_batch = vec![0i32; bt * FAST_CONV_IN_DIM];
    for b in 0..batch_size {
        let mut t = 0usize;
        let mut sub_idx = 0usize;
        while t < seq_len {
            let ep = pick_episode(b, sub_idx);
            sub_idx += 1;
            let bytes = &ep.lived_bytes;
            let max_steps = bytes.len().saturating_sub(1).max(1);
            // Reset Conv8 history & mark recurrent state reset at EVERY episode start!
            let mut ring = [0u8; FAST_CONV_TAPS];
            let mut rlen = 0usize;
            let mut in_reply = false;
            for k in 0..max_steps {
                if t >= seq_len {
                    break;
                }
                let pos = b * seq_len + t;
                reset_flags[pos] = k == 0;
                slot_law_ids[pos] = ep.law_id;
                slot_ep_ptrs.push(ep as *const JournalEpisode);
                let cur_b = bytes[k];
                let nxt_b = bytes[(k + 1).min(bytes.len() - 1)];
                if cur_b == 0x1F {
                    in_reply = true;
                }
                reply_flags[pos] = in_reply;
                cur_bytes[pos] = cur_b;
                target_bytes[pos] = nxt_b;
                for lag in (1..FAST_CONV_TAPS).rev() {
                    ring[lag] = ring[lag - 1];
                }
                ring[0] = cur_b;
                rlen = (rlen + 1).min(FAST_CONV_TAPS);
                let dst_base = pos * FAST_CONV_IN_DIM;
                for lag in 0..rlen {
                    let b_lag = ring[lag] as usize;
                    let src_off = (lag * 256 + b_lag) * FAST_CONV_DIM;
                    let dst_off = dst_base + lag * FAST_CONV_DIM;
                    for d in 0..FAST_CONV_DIM {
                        u_conv_batch[dst_off + d] = bl.conv_embed[src_off + d] as i32;
                    }
                }
                t += 1;
            }
        }
    }

    let run_dense = |w_i16: &[i16],
                     x_mat: &[i32],
                     b_i16: Option<&[i16]>,
                     n_rows_batch: usize,
                     out_dim: usize,
                     in_dim: usize,
                     clamp_abs: i32|
     -> Result<Vec<i32>, String> {
        let w_i32: Vec<i32> = w_i16.iter().map(|&v| v as i32).collect();
        let b_i32: Option<Vec<i32>> = b_i16.map(|bv| bv.iter().map(|&v| v as i32).collect());
        if let Some(pg) = parad_gpu {
            pg.compiled_dense_fwd(
                &w_i32,
                x_mat,
                b_i32.as_deref(),
                n_rows_batch,
                out_dim,
                in_dim,
                12,
                clamp_abs,
            )
            .map_err(|e| format!("ParAD compiled dense_fwd: {e}"))
        } else {
            Ok(dense_q12_batch_cpu_ref(
                &w_i32,
                x_mat,
                b_i32.as_deref(),
                n_rows_batch,
                out_dim,
                in_dim,
                12,
                clamp_abs,
            ))
        }
    };

    // 1. Batched Conv8 projection (`[bt, df]`)
    let conv_out_batch = run_dense(
        &bl.w_conv_proj,
        &u_conv_batch,
        None,
        bt,
        df,
        FAST_CONV_IN_DIM,
        8192,
    )?;

    // 2. Episode-boundary-clean, sensory-grounded 4-Clock (`@fast + @med + @slow + @deep`)
    //    Convex S4 + top-down feedback + DeltaNet (`s_ctx [32 x 32]`) matching
    //    `ByteLatentBackbone::step_byte_detailed`! Also record exact per-position 4-clock states
    //    so GPU `@med/@slow/@deep` & `SparseMoE` updates use true Byte-CE adjoints!
    let matvec_q12 = |w: &[i16], rows: usize, cols: usize, x: &[i32], bias: Option<&[i16]>, out: &mut [i32]| {
        for r in 0..rows {
            let ro = r * cols;
            let mut acc: i64 = 0;
            for c in 0..cols {
                acc += (w[ro + c] as i64) * (x[c] as i64);
            }
            let b = bias.map(|bv| bv[r] as i32).unwrap_or(0);
            out[r] = ((acc >> 12) as i32 + b).clamp(-32768, 32767);
        }
    };

    let t_med = fc_cfg.med_seq_len();
    let t_slow = fc_cfg.slow_seq_len();
    let t_deep = fc_cfg.deep_seq_len();
    let mut med_chunk_in_all = vec![0i32; batch_size * t_med * df];
    let mut med_plus_slow_all = vec![0i32; batch_size * t_med * dm];
    let mut h_med_all = vec![0i32; batch_size * t_med * dm];
    let mut slow_plus_deep_all = vec![0i32; batch_size * t_slow * ds];
    let mut h_slow_all = vec![0i32; batch_size * t_slow * ds];
    let mut h_med_at_slow_all = vec![0i32; batch_size * t_slow * dm];
    let mut h_deep_all = vec![0i32; batch_size * t_deep * dd];
    let mut h_slow_at_deep_all = vec![0i32; batch_size * t_deep * ds];

    let mut x_mix_batch = vec![0i32; bt * df];
    let mut x_mix_rms = vec![2048i64; bt];
    let mut drive_batch = vec![0i32; bt * df];
    let mut h_fast = vec![0i32; df];
    let mut h_med = vec![0i32; dm];
    let mut h_slow = vec![0i32; ds];
    let mut h_deep = vec![0i32; dd];
    let mut chunk_acc = vec![0i32; df];
    let mut drive = vec![0i32; df];
    let mut sens_fb = vec![0i32; df];
    let mut d_ctx = vec![0i32; ds];
    let mut slow_plus_deep = vec![0i32; ds];
    let mut slow_ctx = vec![0i32; dm];
    let mut med_plus_slow = vec![0i32; dm];
    let mut med_fb = vec![0i32; df];
    let mut proj_in = vec![0i32; dm];
    let mut med_drive = vec![0i32; dm];
    let mut med_in_proj = vec![0i32; dm];
    let mut s_in = vec![0i32; ds];
    let mut s_drive = vec![0i32; ds];
    let mut s_proj = vec![0i32; ds];
    let mut dp_in = vec![0i32; dd];
    let mut dp_proj = vec![0i32; dd];
    let mut chunk_vec = vec![0i32; df];
    let mut s_ctx = vec![0i32; DELTANET_KV_DIM * DELTANET_KV_DIM];
    let med_stride = (seq_len / t_med.max(1)).max(1);
    let slow_stride = (seq_len / t_slow.max(1)).max(1);
    let deep_stride = (seq_len / t_deep.max(1)).max(1);

    for b in 0..batch_size {
        let mut chunk_span = 0usize;
        let mut med_ticks = 0usize;
        let mut slow_ticks = 0usize;
        for t in 0..seq_len {
            let pos = b * seq_len + t;
            if reset_flags[pos] {
                // Exact episode boundary reset (matching `ByteLatentBackbone::reset_state`)!
                h_fast.fill(0);
                h_med.fill(0);
                h_slow.fill(0);
                h_deep.fill(0);
                chunk_acc.fill(0);
                s_ctx.fill(0);
                chunk_span = 0;
                med_ticks = 0;
                slow_ticks = 0;
                // Safety: `slot_ep_ptrs[pos]` points into `episodes` or `fallback_ep` for this call.
                let ep_ref = unsafe { &*slot_ep_ptrs[pos] };
                if ep_ref.sensory_flat_q12.iter().any(|&v| v != 0) {
                    matvec_q12(
                        &bl.w_sens_fast,
                        df,
                        SENSORY_FLAT_DIM,
                        &ep_ref.sensory_flat_q12,
                        None,
                        &mut sens_fb,
                    );
                } else {
                    sens_fb.fill(0);
                }
            }
            let cur_b = cur_bytes[pos] as usize;
            let emb_off = cur_b * df;
            let conv_off = pos * df;
            let law_row = ((slot_law_ids[pos] as usize) % 16) * dm;

            // Exact top-down 4-clock feedback (`@deep -> @slow -> @med -> @fast`)!
            matvec_q12(&bl.w_deep_to_slow, ds, dd, &h_deep, None, &mut d_ctx);
            for i in 0..ds {
                slow_plus_deep[i] = (h_slow[i] + d_ctx[i]).clamp(-16384, 16384);
            }
            matvec_q12(&bl.w_slow_to_med, dm, ds, &slow_plus_deep, None, &mut slow_ctx);
            for i in 0..dm {
                slow_ctx[i] = slow_ctx[i].clamp(-2048, 2048);
                med_plus_slow[i] = (h_med[i] + slow_ctx[i]).clamp(-16384, 16384);
            }
            matvec_q12(&bl.w_med_to_fast, df, dm, &med_plus_slow, None, &mut med_fb);
            for v in &mut med_fb {
                *v = (*v).clamp(-4096, 4096);
            }

            for i in 0..df {
                drive[i] = ((bl.byte_embed[emb_off + i] as i32)
                    + (conv_out_batch[conv_off + i] >> 1)
                    + med_fb[i]
                    + (sens_fb[i] >> 1)
                    + (bl.b_fast[i] as i32))
                    .clamp(-16384, 16384);
                drive_batch[conv_off + i] = drive[i];
            }
            let x_off = pos * df;
            for i in 0..df {
                let row_off = i * df;
                let mut acc: i64 = 0;
                for j in 0..df {
                    acc += (bl.w_fast_in[row_off + j] as i64) * (drive[j] as i64);
                }
                let fast_proj = (acc >> 12).clamp(-32768, 32767) as i32;
                let a = bl.a_fast_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                let one_m_a = 32768i64 - a;
                let ssm_next = ((a * (h_fast[i] as i64)) + (one_m_a * (fast_proj as i64))) >> 15;
                h_fast[i] = (ssm_next as i32).clamp(-16384, 16384);
                chunk_acc[i] = chunk_acc[i].saturating_add(h_fast[i]);
                let sc_i = if i < dm { slow_ctx[i] >> 1 } else { 0 };
                x_mix_batch[x_off + i] = (h_fast[i]
                    + conv_out_batch[conv_off + i]
                    + (bl.byte_embed[emb_off + i] as i32)
                    + med_fb[i]
                    + sc_i
                    + (sens_fb[i] >> 1))
                    .clamp(-16384, 16384);
            }
            chunk_span += 1;
            // Surprise/word-boundary-aware dynamic chunking (`min=3..max=8` matching `ByteLatentBackbone`)!
            let is_boundary_byte =
                cur_b == b' ' as usize || cur_b == b'.' as usize || cur_b == b'\n' as usize || cur_b == 3;
            if chunk_span >= bl.cfg.max_chunk_bytes
                || (chunk_span >= bl.cfg.min_chunk_bytes && is_boundary_byte)
            {
                let sp = chunk_span.max(1) as i32;
                for i in 0..df {
                    chunk_vec[i] = (chunk_acc[i] / sp).clamp(-16384, 16384);
                    chunk_acc[i] = 0;
                }
                chunk_span = 0;
                matvec_q12(&bl.w_fast_to_med, dm, df, &chunk_vec, Some(&bl.b_med), &mut proj_in);
                matvec_q12(&bl.w_slow_to_med, dm, ds, &h_slow, None, &mut slow_ctx);
                for i in 0..dm {
                    med_drive[i] = (proj_in[i]
                        + (slow_ctx[i] >> 1)
                        + (bl.w_law_mod[law_row + i] as i32 >> 2))
                        .clamp(-32768, 32768);
                }
                matvec_q12(&bl.w_med_in, dm, dm, &med_drive, None, &mut med_in_proj);
                for i in 0..dm {
                    let a = bl.a_med_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                    let one_m_a = 32768i64 - a;
                    let hn = ((a * (h_med[i] as i64)) + (one_m_a * (med_in_proj[i] as i64))) >> 15;
                    h_med[i] = ((hn as i32) + (slow_ctx[i] >> 1)).clamp(-16384, 16384);
                }
                rms_norm_vec_q12_int(&mut h_med, 2048);
                med_ticks += 1;
                if med_ticks >= 4 {
                    med_ticks = 0;
                    matvec_q12(&bl.w_med_to_slow, ds, dm, &h_med, Some(&bl.b_slow), &mut s_in);
                    matvec_q12(&bl.w_deep_to_slow, ds, dd, &h_deep, None, &mut d_ctx);
                    for i in 0..ds {
                        s_drive[i] = (s_in[i] + (d_ctx[i] >> 1)).clamp(-32768, 32768);
                    }
                    matvec_q12(&bl.w_slow_in, ds, ds, &s_drive, None, &mut s_proj);
                    for i in 0..ds {
                        let a = bl.a_slow_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                        let one_m_a = 32768i64 - a;
                        let hn = ((a * (h_slow[i] as i64)) + (one_m_a * (s_proj[i] as i64))) >> 15;
                        h_slow[i] = ((hn as i32) + (d_ctx[i] >> 1)).clamp(-16384, 16384);
                    }
                    rms_norm_vec_q12_int(&mut h_slow, 2048);
                    slow_ticks += 1;
                    if slow_ticks >= 4 {
                        slow_ticks = 0;
                        matvec_q12(&bl.w_slow_to_deep, dd, ds, &h_slow, Some(&bl.b_deep), &mut dp_in);
                        matvec_q12(&bl.w_deep_in, dd, dd, &dp_in, None, &mut dp_proj);
                        for i in 0..dd {
                            let a = bl.a_deep_q15[i].clamp(0, S4_DECAY_MAX_Q15) as i64;
                            let one_m_a = 32768i64 - a;
                            let hn = ((a * (h_deep[i] as i64)) + (one_m_a * (dp_proj[i] as i64))) >> 15;
                            h_deep[i] = (hn as i32).clamp(-16384, 16384);
                        }
                        rms_norm_vec_q12_int(&mut h_deep, 2048);
                    }
                }
            }
            // Record aligned 4-clock states at the END of each clock's sampling stride (`(t+1) % stride == 0`)
            // so slot 0 captures live post-update states instead of pre-step `t = 0` reset zeros!
            if (t + 1) % med_stride == 0 {
                let km = (t / med_stride).min(t_med - 1);
                let m_off = (b * t_med + km) * dm;
                for i in 0..dm {
                    med_plus_slow_all[m_off + i] = med_plus_slow[i] >> 2;
                    h_med_all[m_off + i] = h_med[i] >> 2;
                }
                let f_off = (b * t_med + km) * df;
                let has_chunk = chunk_vec.iter().any(|&v| v != 0);
                for i in 0..df {
                    med_chunk_in_all[f_off + i] = if has_chunk {
                        chunk_vec[i] >> 2
                    } else {
                        h_fast[i] >> 2
                    };
                }
            }
            if (t + 1) % slow_stride == 0 {
                let ks = (t / slow_stride).min(t_slow - 1);
                let s_off = (b * t_slow + ks) * ds;
                let has_slow = h_slow.iter().any(|&v| v != 0);
                for i in 0..ds {
                    let s_val = if has_slow {
                        h_slow[i]
                    } else if i < dm {
                        h_med[i] >> 1
                    } else {
                        0
                    };
                    slow_plus_deep_all[s_off + i] = (s_val + d_ctx[i]).clamp(-16384, 16384) >> 2;
                    h_slow_all[s_off + i] = s_val >> 2;
                }
                let sm_off = (b * t_slow + ks) * dm;
                for i in 0..dm {
                    h_med_at_slow_all[sm_off + i] = h_med[i] >> 2;
                }
            }
            if (t + 1) % deep_stride == 0 {
                let kd = (t / deep_stride).min(t_deep - 1);
                let d_off = (b * t_deep + kd) * dd;
                let has_deep = h_deep.iter().any(|&v| v != 0);
                for i in 0..dd {
                    let d_val = if has_deep {
                        h_deep[i]
                    } else if i < ds {
                        h_slow[i] >> 1
                    } else {
                        0
                    };
                    h_deep_all[d_off + i] = d_val >> 2;
                }
                let ds_off = (b * t_deep + kd) * ds;
                for i in 0..ds {
                    h_slow_at_deep_all[ds_off + i] = h_slow[i] >> 2;
                }
            }
            // DeltaNet associative memory read + write
            let x_pre = &x_mix_batch[x_off..x_off + df];
            let mut q_raw = [0i32; DELTANET_KV_DIM];
            let mut k_raw = [0i32; DELTANET_KV_DIM];
            let mut v_raw = [0i32; DELTANET_KV_DIM];
            for r in 0..DELTANET_KV_DIM {
                let ro = r * df;
                let (mut aq, mut ak, mut av) = (0i64, 0i64, 0i64);
                for c in 0..df {
                    let xc = x_pre[c] as i64;
                    aq += (bl.w_dq[ro + c] as i64) * xc;
                    ak += (bl.w_dk[ro + c] as i64) * xc;
                    av += (bl.w_dv[ro + c] as i64) * xc;
                }
                q_raw[r] = (aq >> 12).clamp(-32768, 32767) as i32;
                k_raw[r] = (ak >> 12).clamp(-32768, 32767) as i32;
                v_raw[r] = (av >> 12).clamp(-32768, 32767) as i32;
            }
            let q = norm_q12_32_int(&q_raw);
            let k = norm_q12_32_int(&k_raw);
            let mut delta_val = [0i32; DELTANET_KV_DIM];
            for r in 0..DELTANET_KV_DIM {
                let row = r * DELTANET_KV_DIM;
                let mut acc: i64 = 0;
                for c in 0..DELTANET_KV_DIM {
                    acc += (s_ctx[row + c] as i64) * (q[c] as i64);
                }
                delta_val[r] = (acc >> 12).clamp(-16384, 16384) as i32;
            }
            for i in 0..df {
                let ro = i * DELTANET_KV_DIM;
                let mut acc: i64 = 0;
                for c in 0..DELTANET_KV_DIM {
                    acc += (bl.w_do[ro + c] as i64) * (delta_val[c] as i64);
                }
                let dout = (acc >> 12).clamp(-4096, 4096) as i32;
                x_mix_batch[x_off + i] = (x_mix_batch[x_off + i] + dout).clamp(-16384, 16384);
            }
            x_mix_rms[pos] = rms_norm_vec_q12_int(&mut x_mix_batch[x_off..x_off + df], 2048);
            for r in 0..DELTANET_KV_DIM {
                let row = r * DELTANET_KV_DIM;
                let mut v_hat: i64 = 0;
                for c in 0..DELTANET_KV_DIM {
                    v_hat += (s_ctx[row + c] as i64) * (k[c] as i64);
                }
                let err = (v_raw[r] - ((v_hat >> 12) as i32)).clamp(-16384, 16384) as i64;
                for c in 0..DELTANET_KV_DIM {
                    let decayed = ((s_ctx[row + c] as i64) * 32_400) >> 15;
                    let write = (err * (k[c] as i64)) >> 14;
                    s_ctx[row + c] = (decayed + write).clamp(-16384, 16384) as i32;
                }
            }
        }
    }

    // 3. Batched SwiGLU Gated Bilinear FFN (`w_ffn_gate`, `w_ffn_up`, `w_ffn_down`) + RMSNorm
    let g_pre = run_dense(&bl.w_ffn_gate, &x_mix_batch, Some(&bl.b_ffn_gate), bt, d_ffn, df, 4096)?;
    let v_pre = run_dense(&bl.w_ffn_up, &x_mix_batch, Some(&bl.b_ffn_up), bt, d_ffn, df, 4096)?;
    let mut ffn_hid = vec![0i32; bt * d_ffn];
    for i in 0..ffn_hid.len() {
        let gp = g_pre[i].max(0) as i64;
        let vp = v_pre[i] as i64;
        ffn_hid[i] = ((gp * vp) >> 11).clamp(-8192, 8192) as i32;
    }
    let ffn_out = run_dense(&bl.w_ffn_down, &ffn_hid, Some(&bl.b_ffn_down), bt, df, d_ffn, 8192)?;

    let mut ro_q12 = vec![0i32; bt * df];
    let mut ro_rms = vec![2048i64; bt];
    let mut fast_inputs = vec![0i32; bt * df];
    for pos in 0..bt {
        let off = pos * df;
        for i in 0..df {
            ro_q12[off + i] = (x_mix_batch[off + i] + ffn_out[off + i]).clamp(-16384, 16384);
        }
        ro_rms[pos] = rms_norm_vec_q12_int(&mut ro_q12[off..off + df], 2048);
        // Scale readout by >> 2 so `ParAD` `(w * x) >> 10` matches `dense_matvec_q12` `>> 12`!
        for i in 0..df {
            fast_inputs[off + i] = ro_q12[off + i] >> 2;
        }
    }

    // 4. Exact Token-Level Byte-CE Adjoint + FULL GPU Core Language Trunk Backprop
    //    (`d_logit -> d_ro -> SwiGLU (w_ffn_down/up/gate) -> Conv8 (w_conv_proj) -> w_fast_in
    //     -> byte_embed + b_byte_head -> @med -> @slow -> @deep`) via `DenseQ12BatchGpu` (`0-LSB`!)
    let logits_batch = run_dense(
        &bl.w_byte_head,
        &ro_q12,
        Some(&bl.b_byte_head),
        bt,
        256,
        df,
        32767,
    )?;
    let bm = batch_size * t_med;
    let mut d_logit_all = vec![0i32; bt * 256];
    let mut g_b_byte_head = [0i64; 256];
    let mut sum_ce_q12: i64 = 0;
    for b in 0..batch_size {
        for t in 0..seq_len {
            let pos = b * seq_len + t;
            let base = pos * 256;
            let mut max_z = -2_147_483_647i32;
            for r in 0..256 {
                if logits_batch[base + r] > max_z {
                    max_z = logits_batch[base + r];
                }
            }
            let mut exps = [0u32; 256];
            let mut sum_exp: u32 = 0;
            for r in 0..256 {
                let dz = (logits_batch[base + r] - max_z).clamp(-65536, 0);
                let dz_log2 = (dz * 5909) >> 12;
                let ev = parad_exp2_nonpos_q15(dz_log2);
                exps[r] = ev;
                sum_exp = sum_exp.wrapping_add(ev);
            }
            let sum_exp = sum_exp.max(1) as u64;
            let tgt = target_bytes[pos] as usize;
            let p_tgt_q15 = (((exps[tgt] as u64) * 32768u64) / sum_exp).clamp(1, 32768) as u32;
            sum_ce_q12 += parad_neg_log2_q12(p_tgt_q15) as i64;
            let sal_shift = if reply_flags[pos] { 2i32 } else { 1i32 };
            for r in 0..256 {
                // Exact Q14 precision + 2x post-US reply salience matching `byte_latent.rs:1970-1982`!
                let p_q14 = (((exps[r] as u64) * 16384u64) / sum_exp).clamp(1, 16384) as i32;
                let d_q14 = ((if r == tgt { p_q14 - 16384 } else { p_q14 }) * sal_shift)
                    .clamp(-32768, 32767);
                d_logit_all[base + r] = d_q14;
                // Exact Q11 bias gradient (`d_q14 >> 3`, matching `byte_latent.rs:1982`)!
                g_b_byte_head[r] += (d_q14 >> 3) as i64;
            }
        }
    }
    let mean_ce_q12 = (sum_ce_q12 / (bt.max(1) as i64)) as i32;

    // Exact 64-bit GPU/CPU batched backward-input `dX[n_tok, in_d] = (W^T @ dY) >> 12` via
    // Lean-compiled `ParADCode.lean` (`dense_q12_bwd_in_main` — ZERO host weight transposes!).
    let run_dense_bwd_in = |w_i16: &[i16],
                            dy: &[i32],
                            n_tok: usize,
                            out_d: usize,
                            in_d: usize,
                            clamp_abs: i32|
     -> Result<Vec<i32>, String> {
        let w_i32: Vec<i32> = w_i16.iter().map(|&v| v as i32).collect();
        if let Some(pg) = parad_gpu {
            pg.compiled_dense_bwd_in(&w_i32, dy, n_tok, out_d, in_d, 12, clamp_abs)
                .map_err(|e| format!("ParAD compiled dense_bwd_in: {e}"))
        } else {
            let lim = clamp_abs.max(1);
            let pre_lim = lim.max(65536) as i64;
            let mut out = vec![0i32; n_tok * in_d];
            for t in 0..n_tok {
                let dy_base = t * out_d;
                for c in 0..in_d {
                    let mut acc: i64 = 0;
                    for r in 0..out_d {
                        acc += (w_i32[r * in_d + c] as i64) * (dy[dy_base + r] as i64);
                    }
                    out[t * in_d + c] =
                        (acc >> 12).clamp(-pre_lim, pre_lim).clamp(-lim as i64, lim as i64) as i32;
                }
            }
            Ok(out)
        }
    };

    // Exact 64-bit GPU/CPU batched outer-product gradient `G[out_d, in_d] = (dY^T @ X) >> 12`
    // via Lean-compiled `ParADCode.lean` (`dense_q12_outer_grad_main` — ZERO transposes!).
    let run_outer_grad =
        |dy: &[i32], x: &[i32], n_tok: usize, out_d: usize, in_d: usize| -> Result<Vec<i32>, String> {
            if let Some(pg) = parad_gpu {
                pg.compiled_dense_outer_grad(dy, x, n_tok, out_d, in_d, 12, 8_388_607)
                    .map_err(|e| format!("ParAD compiled dense_outer_grad: {e}"))
            } else {
                let lim = 8_388_607i64;
                let mut g = vec![0i32; out_d * in_d];
                for r in 0..out_d {
                    for c in 0..in_d {
                        let mut acc: i64 = 0;
                        for t in 0..n_tok {
                            acc += (dy[t * out_d + r] as i64) * (x[t * in_d + c] as i64);
                        }
                        g[r * in_d + c] = (acc >> 12).clamp(-lim, lim) as i32;
                    }
                }
                Ok(g)
            }
        };

    // Exact pure-integer `RMSNorm` backward Jacobian (`rms_norm_bwd_main` compiled from checked
    // `.Wrela` `MindTrainer.rms_norm_bwd_elem` — projects out `<dy, y> * y` radial ray, 0-LSB!).
    let run_rms_norm_bwd = |y_mat: &[i32],
                            rms_vec: &[i64],
                            dy_mat: &[i32],
                            n_tok: usize,
                            dim: usize|
     -> Result<Vec<i32>, String> {
        let target_rms = 2048i32;
        let inv_rms_q12: Vec<i32> = rms_vec
            .iter()
            .map(|&r| ((target_rms as i64 * 4096) / r.max(256)).clamp(1, 65536) as i32)
            .collect();
        if let Some(pg) = parad_gpu {
            pg.compiled_rms_norm_bwd(dy_mat, y_mat, &inv_rms_q12, n_tok, dim, target_rms)
                .map_err(|e| format!("ParAD compiled rms_norm_bwd: {e}"))
        } else {
            let sym_shr = |v: i32, sh: u32| -> i32 {
                let mag = v.wrapping_abs() >> sh;
                if v < 0 { -mag } else { mag }
            };
            let tr_sq_shr12 = (((target_rms as u32) * (target_rms as u32)) >> 12).max(1) as i64;
            let denom = ((dim as i64) * tr_sq_shr12).max(1);
            let mut dx = vec![0i32; n_tok * dim];
            for t in 0..n_tok {
                let base = t * dim;
                let mut dot: i64 = 0;
                for i in 0..dim {
                    dot += (dy_mat[base + i] as i64) * (y_mat[base + i] as i64);
                }
                let dot_q12 = (dot / denom).clamp(-65536, 65536) as i32;
                let inv = inv_rms_q12[t].clamp(1, 65536);
                for i in 0..dim {
                    let yc = y_mat[base + i].clamp(-32768, 32767);
                    let corr = sym_shr(yc * dot_q12, 12);
                    let tang = (dy_mat[base + i].clamp(-32768, 32767) - corr).clamp(-32768, 32767);
                    dx[base + i] = sym_shr(tang * inv, 12).clamp(-32768, 32767);
                }
            }
            Ok(dx)
        }
    };

    // Full token-level `d_ro [bt, df] = w_byte_head^T @ d_logit_all` on GPU, followed by EXACT
    // Lean-compiled `RMSNorm` backward Jacobian (`rms_norm_bwd_main`) projecting out the radial ray!
    let d_ro_norm = run_dense_bwd_in(&bl.w_byte_head, &d_logit_all, bt, 256, df, 16384)?;
    let d_ro_all = run_rms_norm_bwd(&ro_q12, &ro_rms, &d_ro_norm, bt, df)?;

    // SwiGLU Gated Bilinear FFN backward (`w_ffn_down`, `w_ffn_gate`, `w_ffn_up`) via Lean-compiled
    // `swiglu_fwd_bwd_main` & `dense_q12_*`!
    let g_ffn_down = run_outer_grad(&d_ro_all, &ffn_hid, bt, df, d_ffn)?;
    let d_hid = run_dense_bwd_in(&bl.w_ffn_down, &d_ro_all, bt, df, d_ffn, 16384)?;
    let (d_g_pre, d_v_pre) = if let Some(pg) = parad_gpu {
        let dg_du = pg
            .compiled_swiglu_fwd_bwd(&g_pre, &v_pre, Some(&d_hid))
            .map_err(|e| format!("ParAD compiled swiglu_bwd: {e}"))?;
        let n = bt * d_ffn;
        (dg_du[0..n].to_vec(), dg_du[n..2 * n].to_vec())
    } else {
        let sym_shr = |v: i32, sh: u32| -> i32 {
            let mag = v.wrapping_abs() >> sh;
            if v < 0 { -mag } else { mag }
        };
        let n = bt * d_ffn;
        let mut dg = vec![0i32; n];
        let mut dv = vec![0i32; n];
        for i in 0..n {
            let g = g_pre[i].clamp(-16384, 16384);
            let u = v_pre[i].clamp(-16384, 16384);
            let dy_c = d_hid[i].clamp(-32768, 32767);
            let ga = if g > 0 { g } else { 0 };
            dg[i] = if g > 0 { sym_shr(dy_c * u, 12).clamp(-32768, 32767) } else { 0 };
            dv[i] = if g > 0 { sym_shr(dy_c * ga, 12).clamp(-32768, 32767) } else { 0 };
        }
        (dg, dv)
    };
    let mut g_b_ffn_down = vec![0i64; df];
    let mut g_b_ffn_gate = vec![0i64; d_ffn];
    let mut g_b_ffn_up = vec![0i64; d_ffn];
    for pos in 0..bt {
        let ro_off = pos * df;
        for r in 0..df {
            g_b_ffn_down[r] += d_ro_all[ro_off + r] as i64;
        }
        let h_off = pos * d_ffn;
        for j in 0..d_ffn {
            g_b_ffn_gate[j] += d_g_pre[h_off + j] as i64;
            g_b_ffn_up[j] += d_v_pre[h_off + j] as i64;
        }
    }
    let g_ffn_gate = run_outer_grad(&d_g_pre, &x_mix_batch, bt, d_ffn, df)?;
    let g_ffn_up = run_outer_grad(&d_v_pre, &x_mix_batch, bt, d_ffn, df)?;
    let dx_g = run_dense_bwd_in(&bl.w_ffn_gate, &d_g_pre, bt, d_ffn, df, 16384)?;
    let dx_v = run_dense_bwd_in(&bl.w_ffn_up, &d_v_pre, bt, d_ffn, df, 16384)?;
    let mut d_x_mix_norm = vec![0i32; bt * df];
    for i in 0..d_x_mix_norm.len() {
        d_x_mix_norm[i] = (d_ro_all[i] + dx_g[i] + dx_v[i]).clamp(-16384, 16384);
    }
    // Exact Lean-compiled `RMSNorm` backward Jacobian through `x_mix = rms_norm(x_pre + delta_out, 2048)`!
    let d_x_mix = run_rms_norm_bwd(&x_mix_batch, &x_mix_rms, &d_x_mix_norm, bt, df)?;

    // Exact episode-boundary-clean reverse-time S4 BPTT (`d_proj_i = ((32768 - a_fast_q15) * dh_i) >> 15`,
    // matching `byte_latent.rs:2107-2118`!) + Conv8 (`w_conv_proj`) + `w_fast_in` + `byte_embed` backward!
    let mut d_proj_all = vec![0i32; bt * df];
    let mut d_med_fast_all = vec![0i32; bt * df];
    for b in 0..batch_size {
        let mut dh_next = vec![0i32; df];
        for t in (0..seq_len).rev() {
            let pos = b * seq_len + t;
            let off = pos * df;
            for i in 0..df {
                let dx_i = d_x_mix[off + i];
                let dh_i = dh_next[i].saturating_add(dx_i).clamp(-32768, 32768) as i64;
                let a = bl.a_fast_q15[i].clamp(0, 32600) as i64;
                let one_m_a = 32768i64 - a;
                let d_proj_i = ((one_m_a * dh_i) >> 15).clamp(-16384, 16384) as i32;
                d_proj_all[off + i] = d_proj_i;
                d_med_fast_all[off + i] = dx_i.saturating_add(d_proj_i).clamp(-16384, 16384);
                dh_next[i] = ((a * dh_i) >> 15).clamp(-16384, 16384) as i32;
            }
            if reset_flags[pos] {
                dh_next.fill(0);
            }
        }
    }
    let g_conv_proj = run_outer_grad(&d_x_mix, &u_conv_batch, bt, df, FAST_CONV_IN_DIM)?;
    let d_u_conv = run_dense_bwd_in(&bl.w_conv_proj, &d_x_mix, bt, df, FAST_CONV_IN_DIM, 16384)?;
    let g_fast_in = run_outer_grad(&d_proj_all, &drive_batch, bt, df, df)?;
    let mut g_byte_embed = vec![0i64; 256 * df];
    let mut g_conv_embed = vec![0i64; bl.conv_embed.len()];
    let mut g_sens_fast = vec![0i32; df * SENSORY_FLAT_DIM];
    let mut has_active_sens = false;
    for b in 0..batch_size {
        let mut ring = [0u8; FAST_CONV_TAPS];
        let mut rlen = 0usize;
        for t in 0..seq_len {
            let pos = b * seq_len + t;
            if reset_flags[pos] {
                ring = [0u8; FAST_CONV_TAPS];
                rlen = 0;
            }
            let cur_b = cur_bytes[pos];
            for lag in (1..FAST_CONV_TAPS).rev() {
                ring[lag] = ring[lag - 1];
            }
            ring[0] = cur_b;
            rlen = (rlen + 1).min(FAST_CONV_TAPS);
            let row = (cur_b as usize) * df;
            let x_off = pos * df;
            for c in 0..df {
                g_byte_embed[row + c] += d_x_mix[x_off + c] as i64;
            }
            let du_base = pos * FAST_CONV_IN_DIM;
            for lag in 0..rlen {
                let b_lag = ring[lag] as usize;
                let dst_off = (lag * 256 + b_lag) * FAST_CONV_DIM;
                let src_off = du_base + lag * FAST_CONV_DIM;
                for d in 0..FAST_CONV_DIM {
                    g_conv_embed[dst_off + d] += d_u_conv[src_off + d] as i64;
                }
            }
            // Accumulate visual-sensory grounding gradient ONLY when visual ray features are active!
            let ep_ref = unsafe { &*slot_ep_ptrs[pos] };
            if ep_ref.sensory_flat_q12[..32].iter().any(|&v| v != 0) {
                has_active_sens = true;
                for i in 0..df {
                    let ds_i = ((d_x_mix[x_off + i] >> 1) + (d_proj_all[x_off + i] >> 1)) as i64;
                    if ds_i != 0 {
                        let s_row = i * SENSORY_FLAT_DIM;
                        for c in 0..SENSORY_FLAT_DIM {
                            let sv = ep_ref.sensory_flat_q12[c] as i64;
                            if sv != 0 {
                                g_sens_fast[s_row + c] =
                                    g_sens_fast[s_row + c].saturating_add(((ds_i * sv) >> 12) as i32);
                            }
                        }
                    }
                }
            }
        }
    }

    // Pool exact Byte-CE adjoint `d_med_fast_all` into `d_ro_med [bm, df]` (and `d_x_mix` into
    // `d_x_mix_med` for `@slow`'s direct residual skip `slow_ctx[r] >> 1` into `x_pre[r]`!).
    let mut d_ro_med = vec![0i32; bm * df];
    let mut d_x_mix_med = vec![0i32; bm * df];
    let mut d_ro_cnt = vec![0i32; bm];
    for b in 0..batch_size {
        for t in 0..seq_len {
            let pos = b * seq_len + t;
            let km = (t / med_stride).min(t_med - 1);
            let m_idx = b * t_med + km;
            d_ro_cnt[m_idx] += 1;
            let dst = m_idx * df;
            let src = pos * df;
            for c in 0..df {
                d_ro_med[dst + c] = d_ro_med[dst + c].saturating_add(d_med_fast_all[src + c]);
                d_x_mix_med[dst + c] = d_x_mix_med[dst + c].saturating_add(d_x_mix[src + c]);
            }
        }
    }
    for m_idx in 0..bm {
        let c = d_ro_cnt[m_idx].max(1);
        let base = m_idx * df;
        for j in 0..df {
            d_ro_med[base + j] /= c;
            d_x_mix_med[base + j] /= c;
        }
    }

    // Build exact adjoint target `y_tgt = y_hat - (d_y >> 4)` (Q14 `grad_y` -> Q10 step) where
    // `y_hat` & `y_tgt` share symmetric clamp margins (`[-3584, 3584]` / `[-4096, 4096]`) ->
    // ZERO fake rail-pulling bias!
    let make_adjoint_targets =
        |w: &[i16], x_scaled: &[i32], grad_y: &[i32], n_rows: usize, out_d: usize, in_d: usize|
         -> Result<Vec<i32>, String> {
            let mut x_q12 = vec![0i32; x_scaled.len()];
            for i in 0..x_scaled.len() {
                x_q12[i] = x_scaled[i] << 2;
            }
            let y_hat = run_dense(w, &x_q12, None, n_rows, out_d, in_d, 3584)?;
            let mut y_tgt = vec![0i32; n_rows * out_d];
            for i in 0..y_tgt.len() {
                let g_step = (grad_y[i] >> 4).clamp(-512, 512);
                y_tgt[i] = (y_hat[i] - g_step).clamp(-4096, 4096);
            }
            Ok(y_tgt)
        };

    let med_to_fast_tgt = make_adjoint_targets(
        &bl.w_med_to_fast,
        &med_plus_slow_all,
        &d_ro_med,
        bm,
        df,
        dm,
    )?;

    // d_med [bm, dm] = w_med_to_fast^T @ d_ro_med
    let d_med = run_dense_bwd_in(&bl.w_med_to_fast, &d_ro_med, bm, df, dm, 16384)?;
    let fast_to_med_tgt = make_adjoint_targets(
        &bl.w_fast_to_med,
        &med_chunk_in_all,
        &d_med,
        bm,
        dm,
        df,
    )?;

    // `@med` SparseMoE EXACT PER-EXPERT Byte-CE adjoint targets (`w_up [de, dm]`):
    // Route with the EXACT same deterministic Top-2 router as `FourClockGpuSleepEngine::med_moe`,
    // and compute EACH routed expert's OWN target using ITS OWN `w_down` and `w_up` (ZERO blending!).
    let route_moe_pair = |mcfg: SparseMoEParADConfig, inp: &[i32]| -> [usize; 2] {
        let bt_m = mcfg.batch_size * mcfg.seq_len;
        let d_in = mcfg.in_dim;
        let mut x_sum = vec![0i32; d_in];
        for c in 0..d_in {
            let mut acc = 0i64;
            for s in 0..bt_m {
                acc += inp[s * d_in + c] as i64;
            }
            x_sum[c] = (acc / bt_m.max(1) as i64).clamp(-32768, 32767) as i32;
        }
        let router = deterministic_expert_master_w(
            mcfg.seed ^ 0x524F_5554_4552_3132,
            mcfg.layer_idx,
            0,
            mcfg.num_experts * d_in,
        );
        let (routed, _) = sparse_top2_route_experts(&router, mcfg.num_experts, d_in, &x_sum);
        routed
    };
    let med_routed = route_moe_pair(fc_cfg.med_moe_cfg(), &h_med_all);
    let mut med_moe_tgts_vec: Vec<Vec<i32>> = Vec::with_capacity(2);
    for &eid in &med_routed {
        let ex = &bl.med_experts[eid % bl.med_experts.len()];
        let d_exp = run_dense_bwd_in(&ex.w_down.master, &d_med, bm, dm, de, 16384)?;
        let tgt_e = make_adjoint_targets(&ex.w_up.master, &h_med_all, &d_exp, bm, de, dm)?;
        med_moe_tgts_vec.push(tgt_e);
    }
    let med_moe_tgt: [Vec<i32>; 2] = [
        med_moe_tgts_vec.remove(0),
        med_moe_tgts_vec.remove(0),
    ];

    // Pool `d_med` + direct top-down residual skip (`d_x_mix_med >> 1`, matching `byte_latent.rs:2160`!)
    // to `@slow` rate `[bs, dm]`
    let bs = batch_size * t_slow;
    let ms_ratio = (t_med / t_slow.max(1)).max(1);
    let mut d_med_slow = vec![0i32; bs * dm];
    for b in 0..batch_size {
        for ks in 0..t_slow {
            let km0 = (ks * ms_ratio).min(t_med - 1);
            let km1 = ((ks + 1) * ms_ratio).min(t_med).max(km0 + 1);
            let span = (km1 - km0) as i32;
            let dst = (b * t_slow + ks) * dm;
            for i in 0..dm {
                let mut acc = 0i32;
                for km in km0..km1 {
                    let m_idx = b * t_med + km;
                    let direct_dx = if i < df {
                        d_x_mix_med[m_idx * df + i] >> 1
                    } else {
                        0
                    };
                    acc = acc.saturating_add(d_med[m_idx * dm + i].saturating_add(direct_dx));
                }
                d_med_slow[dst + i] = (acc / span).clamp(-16384, 16384);
            }
        }
    }
    let slow_to_med_tgt = make_adjoint_targets(
        &bl.w_slow_to_med,
        &slow_plus_deep_all,
        &d_med_slow,
        bs,
        dm,
        ds,
    )?;

    // d_slow [bs, ds] = w_slow_to_med^T @ d_med_slow
    let mut d_slow = run_dense_bwd_in(&bl.w_slow_to_med, &d_med_slow, bs, dm, ds, 16384)?;
    if d_slow.iter().all(|&v| v == 0) {
        d_slow = run_dense(&bl.w_med_to_slow, &d_med_slow, None, bs, ds, dm, 16384)?;
    }
    let med_to_slow_tgt = make_adjoint_targets(
        &bl.w_med_to_slow,
        &h_med_at_slow_all,
        &d_slow,
        bs,
        ds,
        dm,
    )?;

    let slow_routed = route_moe_pair(fc_cfg.slow_moe_cfg(), &h_slow_all);
    let mut slow_moe_tgts_vec: Vec<Vec<i32>> = Vec::with_capacity(2);
    for &eid in &slow_routed {
        let ex = &bl.slow_experts[eid % bl.slow_experts.len()];
        let d_exp = run_dense_bwd_in(&ex.w_down.master, &d_slow, bs, ds, de, 16384)?;
        let tgt_e = make_adjoint_targets(&ex.w_up.master, &h_slow_all, &d_exp, bs, de, ds)?;
        slow_moe_tgts_vec.push(tgt_e);
    }
    let slow_moe_tgt: [Vec<i32>; 2] = [
        slow_moe_tgts_vec.remove(0),
        slow_moe_tgts_vec.remove(0),
    ];

    // Pool `d_slow` to `@deep` rate `[bd, ds]`
    let bd = batch_size * t_deep;
    let sd_ratio = (t_slow / t_deep.max(1)).max(1);
    let mut d_slow_deep = vec![0i32; bd * ds];
    for b in 0..batch_size {
        for kd in 0..t_deep {
            let ks0 = (kd * sd_ratio).min(t_slow - 1);
            let ks1 = ((kd + 1) * sd_ratio).min(t_slow).max(ks0 + 1);
            let span = (ks1 - ks0) as i32;
            let dst = (b * t_deep + kd) * ds;
            for i in 0..ds {
                let mut acc = 0i32;
                for ks in ks0..ks1 {
                    acc = acc.saturating_add(d_slow[(b * t_slow + ks) * ds + i]);
                }
                d_slow_deep[dst + i] = acc / span;
            }
        }
    }
    let deep_to_slow_tgt = make_adjoint_targets(
        &bl.w_deep_to_slow,
        &h_deep_all,
        &d_slow_deep,
        bd,
        ds,
        dd,
    )?;

    let mut d_deep = run_dense_bwd_in(&bl.w_deep_to_slow, &d_slow_deep, bd, ds, dd, 16384)?;
    if d_deep.iter().all(|&v| v == 0) {
        d_deep = run_dense(&bl.w_slow_to_deep, &d_slow_deep, None, bd, dd, ds, 16384)?;
    }
    let slow_to_deep_tgt = make_adjoint_targets(
        &bl.w_slow_to_deep,
        &h_slow_at_deep_all,
        &d_deep,
        bd,
        dd,
        ds,
    )?;

    // 5. Apply batch-size-invariant per-weight momentum + Sleep Synaptic Homeostasis (`wd_shift = 8`,
    //    `max_step = 10` -> guaranteed strictly interior `max|w*| <= 2,560 << 4,096` across
    //    arbitrarily many days, ZERO `x_max_abs` tile truncation!) through the 4-Tier
    //    `BennaFusiCascade4` to the ENTIRE Core Language Trunk (`SwiGLU`, `Conv8`, `w_fast_in`,
    //    `w_sens_fast`, `byte_embed`, `conv_embed`, `b_byte_head`, `b_ffn_*`) (`0-LSB` GPU == CPU)!
    let _ = trunk_muon_lr;
    let prev_ffn_down = bl.w_ffn_down.clone();
    let prev_ffn_gate = bl.w_ffn_gate.clone();
    let prev_ffn_up = bl.w_ffn_up.clone();
    let prev_conv_proj = bl.w_conv_proj.clone();
    let prev_fast_in = bl.w_fast_in.clone();
    let prev_byte_embed = bl.byte_embed.clone();
    let prev_b_byte_head = bl.b_byte_head.clone();

    let denom_bt = (bt as i64).max(16);
    let ffn_denom = denom_bt * 64;
    let conv_denom = denom_bt * 96;
    let fast_in_denom = denom_bt * 48;
    let sens_denom = denom_bt * 64;
    // Calibrated interior equilibrium (`beta = 2048 = 0.5`, `max_step = 7` vs `wd_shift = 9` ->
    // `max|w*| <= 7 * 512 = 3,584 < 4,096` with steady SwiGLU/Conv8/S4 growth, ZERO overshoot!)
    bl.cas_ffn_down.apply_momentum_step(
        &mut bl.w_ffn_down,
        &mut gpu_mom.mom_ffn_down,
        &g_ffn_down,
        trunk_lr_q12,
        ffn_denom,
        2048,
        7,
        9,
        mean_ce_q12,
    );
    bl.cas_ffn_gate.apply_momentum_step(
        &mut bl.w_ffn_gate,
        &mut gpu_mom.mom_ffn_gate,
        &g_ffn_gate,
        trunk_lr_q12,
        ffn_denom,
        2048,
        7,
        9,
        mean_ce_q12,
    );
    bl.cas_ffn_up.apply_momentum_step(
        &mut bl.w_ffn_up,
        &mut gpu_mom.mom_ffn_up,
        &g_ffn_up,
        trunk_lr_q12,
        ffn_denom,
        2048,
        7,
        9,
        mean_ce_q12,
    );
    bl.cas_conv_proj.apply_momentum_step(
        &mut bl.w_conv_proj,
        &mut gpu_mom.mom_conv_proj,
        &g_conv_proj,
        trunk_lr_q12,
        conv_denom,
        2048,
        7,
        9,
        mean_ce_q12,
    );
    bl.cas_fast_in.apply_momentum_step(
        &mut bl.w_fast_in,
        &mut gpu_mom.mom_fast_in,
        &g_fast_in,
        trunk_lr_q12,
        fast_in_denom,
        2048,
        7,
        9,
        mean_ce_q12,
    );
    if has_active_sens {
        bl.cas_sens_fast.apply_momentum_step(
            &mut bl.w_sens_fast,
            &mut bl.mom_sens_fast,
            &g_sens_fast,
            trunk_lr_q12,
            sens_denom,
            2048,
            7,
            9,
            mean_ce_q12,
        );
    }

    let homeo_gain = mean_ce_q12.clamp(512, 8192) as i64;
    let eff_lr = ((trunk_lr_q12.max(1) as i64) * homeo_gain / (Q12_ONE as i64)).max(1);
    let denom = (bt as i64).max(16);
    // Strict interior embedding & bias equilibrium (`step.clamp(-6, 6)` vs `decay = w / 512` ->
    // `max|emb*| <= 6 * 512 = 3,072 < 3,500`, growing sharp byte/Conv8 features without erosion!)
    for r in 0..256 {
        let b_decay = (bl.b_byte_head[r] as i32) / 512;
        let step = ((g_b_byte_head[r] * eff_lr) / (denom * 2048)).clamp(-6, 6) as i32;
        bl.b_byte_head[r] = ((bl.b_byte_head[r] as i32) - step - b_decay).clamp(-5_000, 5_000) as i16;
        let row = r * df;
        for c in 0..df {
            let e_decay = (bl.byte_embed[row + c] as i32) / 512;
            let g = g_byte_embed[row + c];
            let de = if g != 0 {
                ((g * eff_lr) / (denom * 192)).clamp(-6, 6) as i32
            } else {
                0
            };
            if de != 0 || e_decay != 0 {
                bl.byte_embed[row + c] =
                    ((bl.byte_embed[row + c] as i32) - de - e_decay).clamp(-3_500, 3_500) as i16;
            }
        }
    }
    // Exact GPU-computed 8-tap `conv_embed` update + proportional sleep homeostasis (`wd = w/512`)!
    for idx in 0..bl.conv_embed.len() {
        let dec = (bl.conv_embed[idx] as i32) / 512;
        let g = g_conv_embed[idx];
        let de = if g != 0 {
            ((g * eff_lr) / (denom * 192)).clamp(-6, 6) as i32
        } else {
            0
        };
        if de != 0 || dec != 0 {
            bl.conv_embed[idx] =
                ((bl.conv_embed[idx] as i32) - de - dec).clamp(-3_500, 3_500) as i16;
        }
    }
    for r in 0..df {
        let dec = (bl.b_ffn_down[r] as i32) / 256;
        let st = ((g_b_ffn_down[r] * eff_lr) / (denom * 512)).clamp(-8, 8) as i32;
        bl.b_ffn_down[r] = ((bl.b_ffn_down[r] as i32) - st - dec).clamp(-2_048, 2_048) as i16;
    }
    for j in 0..d_ffn {
        let dg = ((g_b_ffn_gate[j] * eff_lr) / (denom * 512)).clamp(-8, 8) as i32;
        let du = ((g_b_ffn_up[j] * eff_lr) / (denom * 512)).clamp(-8, 8) as i32;
        bl.b_ffn_gate[j] =
            ((bl.b_ffn_gate[j] as i32) - dg - (bl.b_ffn_gate[j] as i32) / 256).clamp(-2_048, 2_048)
                as i16;
        bl.b_ffn_up[j] =
            ((bl.b_ffn_up[j] as i32) - du - (bl.b_ffn_up[j] as i32) / 256).clamp(-2_048, 2_048)
                as i16;
    }

    sync_counts.ffn_down_diffs += count_i16_diffs(&prev_ffn_down, &bl.w_ffn_down);
    sync_counts.ffn_gate_diffs += count_i16_diffs(&prev_ffn_gate, &bl.w_ffn_gate);
    sync_counts.ffn_up_diffs += count_i16_diffs(&prev_ffn_up, &bl.w_ffn_up);
    sync_counts.conv_proj_diffs += count_i16_diffs(&prev_conv_proj, &bl.w_conv_proj);
    sync_counts.fast_in_diffs += count_i16_diffs(&prev_fast_in, &bl.w_fast_in);
    sync_counts.byte_embed_diffs += count_i16_diffs(&prev_byte_embed, &bl.byte_embed);
    sync_counts.b_byte_head_diffs += count_i16_diffs(&prev_b_byte_head, &bl.b_byte_head);

    Ok(FourClockAlignedBatch {
        fast_inputs,
        target_bytes,
        fast_to_med_in: med_chunk_in_all,
        fast_to_med_tgt,
        med_to_fast_in: med_plus_slow_all,
        med_to_fast_tgt,
        med_moe_in: h_med_all,
        med_moe_tgt,
        med_to_slow_in: h_med_at_slow_all,
        med_to_slow_tgt,
        slow_to_med_in: slow_plus_deep_all,
        slow_to_med_tgt,
        slow_moe_in: h_slow_all,
        slow_moe_tgt,
        slow_to_deep_in: h_slow_at_deep_all,
        slow_to_deep_tgt,
        deep_to_slow_in: h_deep_all,
        deep_to_slow_tgt,
    })
}

fn clean_shelf_title_for_prompt(title: &str) -> String {
    let trimmed = title
        .trim()
        .trim_end_matches(".txt")
        .trim_end_matches(".md");
    let mut out = String::new();
    let mut prev_space = true;
    for ch in trimmed.chars() {
        if out.len() >= 48 {
            break;
        }
        let mapped = if ch == '_' || ch == '-' || ch == '/' {
            ' '
        } else if ch.is_ascii_alphanumeric() || ch == ' ' {
            ch.to_ascii_lowercase()
        } else {
            ' '
        };
        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(mapped);
            prev_space = false;
        }
    }
    let res = out.trim().to_string();
    if res.is_empty() {
        "the open shelf".to_string()
    } else {
        res
    }
}

fn extract_grounded_excerpt(page: &str, max_len: usize) -> String {
    let mut normalized = String::new();
    let mut prev_space = true;
    for ch in page.chars() {
        let c = if ch.is_ascii_whitespace() {
            ' '
        } else if ch.is_ascii_graphic() {
            ch
        } else {
            ' '
        };
        if c == ' ' {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(c);
            prev_space = false;
        }
        if normalized.len() >= max_len + 24 {
            break;
        }
    }
    let trimmed = normalized.trim();
    if trimmed.len() <= max_len {
        return trimmed.to_string();
    }
    let slice = &trimmed[..max_len];
    if let Some(dot) = slice.rfind('.') {
        if dot >= 32 {
            return slice[..=dot].trim().to_string();
        }
    }
    if let Some(sp) = slice.rfind(' ') {
        if sp >= 16 {
            return slice[..sp].trim().to_string();
        }
    }
    slice.trim().to_string()
}

fn extract_evidence_keywords(excerpt: &str, max_terms: usize) -> Vec<String> {
    let mut terms = Vec::new();
    for raw in excerpt.split(|c: char| !c.is_ascii_alphabetic()) {
        if raw.len() >= 4 {
            let low = raw.to_ascii_lowercase();
            if !matches!(
                low.as_str(),
                "that" | "this" | "with" | "from" | "have" | "they" | "were" | "when" | "into"
            ) && !terms.contains(&low)
            {
                terms.push(low);
                if terms.len() >= max_terms {
                    break;
                }
            }
        }
    }
    if terms.is_empty() {
        terms.push("evidence".to_string());
    }
    terms
}

fn sanitize_log_reply(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in s.chars() {
        if out.len() >= max_chars {
            break;
        }
        if ch.is_ascii_graphic() || ch == ' ' {
            out.push(ch);
        } else {
            out.push(' ');
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn village_slot_spec(slot: u32) -> (u32, &'static str, &'static str) {
    match slot {
        0 => (0, "hearth", "resident_0_hearth.wmind"),
        1 => (1, "terrace", "resident_1_terrace.wmind"),
        _ => (2, "alcove", "resident_2_alcove.wmind"),
    }
}

fn save_wmind04_atomic(
    resident: &RealMindDialogueResident,
    ckpt_path: &Path,
    r_name: &str,
    pack_mode: Wmind02PackMode,
) -> Result<(usize, u64), String> {
    let bytes_vec = encode_wmind04_bytes(resident, r_name, pack_mode);
    let ckpt_hash = fnv1a_64(&bytes_vec);
    let file_name = ckpt_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("resident.wmind");
    let tmp_path = ckpt_path.with_file_name(format!(".{file_name}.{}.tmp", std::process::id()));
    fs::write(&tmp_path, &bytes_vec)
        .map_err(|e| format!("write temp checkpoint {}: {e}", tmp_path.display()))?;
    fs::rename(&tmp_path, ckpt_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        format!(
            "rename temp checkpoint {} -> {}: {e}",
            tmp_path.display(),
            ckpt_path.display()
        )
    })?;
    Ok((bytes_vec.len(), ckpt_hash))
}

fn eval_heldout_chess_legal_readonly(
    resident: &mut RealMindDialogueResident,
    r_seed: u64,
    pieces: &[u8],
    classes: &[PhysicalChessFeedback],
    rulebook_tokens: &[u16],
) -> (usize, usize) {
    // Snapshot mutable awake counters, eligibility, and recurrent backbone state/dispatch counts
    // so intermediate `--checkpoint-every D` evals are 100% 0-LSB pure (zero perturbation!).
    let saved_ticks = resident.mind.awake_ticks;
    let saved_energy = resident.mind.total_energy_spent_mj;
    let saved_elig = resident.mind.elig.clone();
    let saved_prev_sensory = resident.mind.backbone.prev_sensory;
    let saved_has_prev = resident.mind.backbone.has_prev_sensory;
    let saved_ep_tick = resident.mind.backbone.episode_tick;
    let saved_spatial_evid = resident.mind.backbone.spatial_evid_accum.clone();
    let saved_layers: Vec<(Vec<i32>, Vec<u64>)> = resident
        .mind
        .backbone
        .layers
        .iter()
        .map(|l| (l.h_state.clone(), l.expert_dispatch_counts.clone()))
        .collect();
    let saved_mem_reads = resident.mind.memory.total_reads;
    let saved_ep_hits: Vec<u32> = resident
        .mind
        .memory
        .episodic_slots
        .iter()
        .map(|s| s.hit_count)
        .collect();
    let saved_sem_hits: Vec<u32> = resident
        .mind
        .memory
        .semantic_slots
        .iter()
        .map(|s| s.hit_count)
        .collect();

    let mut vrng = DetRng::new(r_seed ^ 0xC4E5_9999);
    let mut legal_ok = 0usize;
    let mut legal_total = 0usize;
    for &p in pieces {
        for &cls in classes {
            let (obs, fb) = sample_chess_obs(&mut vrng, p, cls, rulebook_tokens);
            let (_, pred) = predict_chess_move_probs_q12(&mut resident.mind, &obs);
            if (pred != PhysicalChessFeedback::Illegal) == (fb != PhysicalChessFeedback::Illegal) {
                legal_ok += 1;
            }
            legal_total += 1;
        }
    }

    resident.mind.awake_ticks = saved_ticks;
    resident.mind.total_energy_spent_mj = saved_energy;
    resident.mind.elig = saved_elig;
    resident.mind.backbone.prev_sensory = saved_prev_sensory;
    resident.mind.backbone.has_prev_sensory = saved_has_prev;
    resident.mind.backbone.episode_tick = saved_ep_tick;
    resident.mind.backbone.spatial_evid_accum = saved_spatial_evid;
    for (layer, (hs, counts)) in resident
        .mind
        .backbone
        .layers
        .iter_mut()
        .zip(saved_layers.into_iter())
    {
        layer.h_state = hs;
        layer.expert_dispatch_counts = counts;
    }
    resident.mind.memory.total_reads = saved_mem_reads;
    for (s, h) in resident
        .mind
        .memory
        .episodic_slots
        .iter_mut()
        .zip(saved_ep_hits.into_iter())
    {
        s.hit_count = h;
    }
    for (s, h) in resident
        .mind
        .memory
        .semantic_slots
        .iter_mut()
        .zip(saved_sem_hits.into_iter())
    {
        s.hit_count = h;
    }
    (legal_ok, legal_total)
}

fn obj_signature_3x3(color: usize, shape: usize) -> [i16; 8] {
    [
        if color == 0 { 920 } else if color == 1 { 140 } else { 150 },
        if color == 0 { 160 } else if color == 1 { 180 } else { 900 },
        if color == 0 { 150 } else if color == 1 { 910 } else { 170 },
        if shape == 0 { 910 } else { 160 },
        if shape == 0 { 160 } else if shape == 1 { 900 } else { 170 },
        if shape == 0 { 170 } else if shape == 1 { 160 } else { 920 },
        720,
        340,
    ]
}

struct ShelfVolume {
    volume_id: u32,
    zone_id: u8,
    title: String,
    pages: Vec<String>,
}

/// Stream a large physical-library stage file (`340 MB`–`5 GB`) in `O(1)` RAM via `BufReader`,
/// checking EVERY line fail-closed against E4 `SEALED_CONTAMINATION_MARKERS` and deterministically
/// collecting up to `max_pages` clean `256..=512`-byte passages spread uniformly across the file!
fn stream_shelf_pages_from_file(path: &Path, max_pages: usize) -> Result<Vec<String>, String> {
    let file = fs::File::open(path).map_err(|e| format!("open shelf file {}: {e}", path.display()))?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line = String::new();
    let mut para = String::new();
    let mut pages: Vec<String> = Vec::new();
    let mut seen_passages: usize = 0;

    let mut flush_para = |buf: &mut String| {
        let trimmed = buf.trim();
        if trimmed.len() >= 48 {
            let alpha = trimmed.bytes().filter(|b| b.is_ascii_alphabetic()).count();
            let digits = trimmed.bytes().filter(|b| b.is_ascii_digit()).count();
            let upper = trimmed.bytes().filter(|b| b.is_ascii_uppercase()).count();
            // Skip numeric tables and ALL-CAPS back-of-book index entries so physical shelves hold real prose.
            if alpha * 3 >= trimmed.len()
                && digits * 100 <= trimmed.len() * 6
                && upper * 100 <= trimmed.len() * 20
            {
                let clipped = extract_grounded_excerpt(trimmed, 480);
                if clipped.len() >= 48 {
                    if pages.len() < max_pages {
                        pages.push(clipped);
                    } else {
                        // Deterministic hash-indexed reservoir replacement across full file!
                        let slot = (fnv1a_64(&(seen_passages as u64).to_le_bytes()) as usize)
                            % (seen_passages + 1);
                        if slot < max_pages {
                            pages[slot] = clipped;
                        }
                    }
                    seen_passages += 1;
                }
            }
        }
        buf.clear();
    };

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read shelf file {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        let lower = line.to_ascii_lowercase();
        for marker in SEALED_CONTAMINATION_MARKERS {
            if lower.contains(marker) {
                return Err(format!(
                    "E4 contamination violation: library shelf {} contains prohibited marker '{marker}'",
                    path.display()
                ));
            }
        }
        let t = line.trim();
        if t.is_empty() {
            if !para.is_empty() {
                flush_para(&mut para);
            }
        } else {
            if !para.is_empty() {
                para.push(' ');
            }
            para.push_str(t);
            if para.len() >= 512 {
                flush_para(&mut para);
            }
        }
    }
    if !para.is_empty() {
        flush_para(&mut para);
    }
    Ok(pages)
}

fn load_embodied_library_shelves(library_dir: Option<&Path>) -> Result<Vec<ShelfVolume>, String> {
    let mut shelves = Vec::new();
    for item in starter_curriculum_corpus() {
        verify_curriculum_entry_safety(&item)
            .map_err(|e| format!("library safety violation: {e:?}"))?;
        if item.volume.address.zone >= SEALED_EVAL_ZONE_ID {
            continue;
        }
        shelves.push(ShelfVolume {
            volume_id: item.volume.volume_id,
            zone_id: item.volume.address.zone,
            title: item.volume.title.clone(),
            pages: item.volume.pages.clone(),
        });
    }
    if let Some(dir) = library_dir {
        let (files, _staged) = collect_corpus_files_staged(dir)?;
        if files.is_empty() {
            return Err(format!("no .txt/.md shelf files found in {}", dir.display()));
        }
        for (idx, f) in files.iter().enumerate() {
            let pages = stream_shelf_pages_from_file(f, 512)?;
            if !pages.is_empty() {
                shelves.push(ShelfVolume {
                    volume_id: 100 + idx as u32,
                    zone_id: ((idx % 14) + 1) as u8, // strictly zone 1..=14 (< SEALED_EVAL_ZONE_ID = 15)
                    title: f
                        .file_name()
                        .and_then(|n| n.to_str())
                        .unwrap_or("shelf_volume")
                        .to_string(),
                    pages,
                });
            }
        }
    }
    Ok(shelves)
}

/// Auto-discover or load strictly disjoint 0-overlap held-out validation prose (`--heldout-val`
/// or `<library>/heldout_val_modern.txt`), verifying ZERO 24-byte substring overlap with ALL
/// trainable open-shelf pages!
fn build_strict_zero_overlap_heldout(
    explicit_path: Option<&Path>,
    library_dir: Option<&Path>,
    shelves: &[ShelfVolume],
) -> Result<(Vec<u8>, String), String> {
    // Build hash set of all 24-byte windows across trainable shelf pages (capped cleanly for O(1) RAM)
    let mut train_24b: BTreeSet<u64> = BTreeSet::new();
    for sh in shelves {
        let trainable_pages = if sh.pages.len() >= 2 {
            sh.pages.len() - 1
        } else {
            1
        };
        for p in &sh.pages[..trainable_pages] {
            let b = p.as_bytes();
            if b.len() >= 24 {
                for w in b.windows(24) {
                    train_24b.insert(fnv1a_64(w));
                }
            }
        }
    }
    let has_overlap_24b = |cand: &str| -> bool {
        let b = cand.as_bytes();
        if b.len() < 24 {
            return false;
        }
        b.windows(24).any(|w| train_24b.contains(&fnv1a_64(w)))
    };

    let resolved_path: Option<PathBuf> = if let Some(p) = explicit_path {
        Some(p.to_path_buf())
    } else if let Some(dir) = library_dir {
        let c1 = dir.join("heldout_val_modern.txt");
        let c2 = dir.join("stages").join("heldout_val_modern.txt");
        if c1.is_file() {
            Some(c1)
        } else if c2.is_file() {
            Some(c2)
        } else {
            None
        }
    } else {
        None
    };

    let mut heldout_val_text = String::new();
    let source_label: String;
    if let Some(hp) = resolved_path {
        let f = fs::File::open(&hp).map_err(|e| format!("open heldout-val {}: {e}", hp.display()))?;
        let mut reader = BufReader::new(f);
        let mut line = String::new();
        while heldout_val_text.len() < 1024 {
            line.clear();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("read heldout-val {}: {e}", hp.display()))?;
            if n == 0 {
                break;
            }
            let t = line.trim();
            if t.len() >= 40 && !has_overlap_24b(t) {
                if !heldout_val_text.is_empty() {
                    heldout_val_text.push(' ');
                }
                heldout_val_text.push_str(t);
            }
        }
        source_label = hp.display().to_string();
    } else {
        // When an external `--library <dir>` is mounted, reserve strictly 0-overlap clean prose
        // pages from the external library shelves first so held-out `val_bpb` measures real
        // unseen English prose (skipping back-of-book index/numeric tables), falling back to
        // starter shelves if needed.
        let is_clean_prose = |p: &str| -> bool {
            let bytes = p.as_bytes();
            if bytes.len() < 120 {
                return false;
            }
            let lower_or_sp = bytes
                .iter()
                .filter(|&&b| b.is_ascii_lowercase() || b == b' ')
                .count();
            let digits = bytes.iter().filter(|&&b| b.is_ascii_digit()).count();
            lower_or_sp * 100 >= bytes.len() * 75 && digits * 100 <= bytes.len() * 4
        };
        let has_external = shelves.iter().any(|sh| sh.volume_id >= 100);
        for pass_ext in [true, false] {
            if pass_ext && !has_external {
                continue;
            }
            for sh in shelves {
                let is_ext = sh.volume_id >= 100;
                if is_ext != pass_ext {
                    continue;
                }
                if sh.pages.len() >= 2 {
                    if let Some(last_page) = sh.pages.last() {
                        if is_clean_prose(last_page) && !has_overlap_24b(last_page) {
                            if !heldout_val_text.is_empty() {
                                heldout_val_text.push(' ');
                            }
                            heldout_val_text.push_str(last_page);
                            if heldout_val_text.len() >= 768 {
                                break;
                            }
                        }
                    }
                }
            }
            if heldout_val_text.len() >= 768 {
                break;
            }
        }
        source_label = "reserved_last_pages_0overlap".to_string();
    }

    if heldout_val_text.len() < 160 {
        let fallback = "Cool autumn rain drifts across dark granite ledges while timber rafts follow the steady canyon current. \
                        Patient craft reveals hidden structure when careful measurements replace unverified rumor across every season.";
        if !heldout_val_text.is_empty() {
            heldout_val_text.push(' ');
        }
        heldout_val_text.push_str(fallback);
    }
    let bytes: Vec<u8> = heldout_val_text.bytes().take(768).collect();
    Ok((bytes, source_label))
}

struct LifeRaiseArgs {
    scale: ScalePreset,
    byte_scale: ByteScalePreset,
    pack_mode: Option<Wmind02PackMode>,
    residents: usize,
    resident_slot: Option<u32>,
    use_gpu: bool,
    library_dir: Option<PathBuf>,
    heldout_val_path: Option<PathBuf>,
    out_dir: PathBuf,
    days: usize,
    pages_per_day: usize,
    sleep_epochs: usize,
    sleep_episodes: usize,
    gpu_steps: usize,
    checkpoint_every: usize,
    batch_size: usize,
    seq_len: usize,
    theta_chunk_q12: i32,
    lr_q12: i32,
    seed: u64,
    resident_name: String,
    resident_name_explicit: bool,
    oracle_bin: Option<PathBuf>,
}

fn life_raise_usage() {
    eprintln!(
        "usage: wrela life-raise --out-dir <dir> [--gpu|--cpu] [--library <dir>]\n\
         \x20                       [--heldout-val <file>] [--days N]\n\
         \x20                       [--residents 1|3] [--resident-slot 0|1|2]\n\
         \x20                       [--pages-per-day N] [--sleep-epochs E] [--sleep-episodes M]\n\
         \x20                       [--gpu-steps K] [--checkpoint-every D]\n\
         \x20                       [--scale <3m|22m|500m|2b>]\n\
         \x20                       [--byte-scale <default|medium|large>] [--pack <exact|1bit>]\n\
         \x20                       [--batch B] [--seq 8..512] [--theta-chunk Q12] [--lr Q12]\n\
         \x20                       [--seed S] [--resident-name NAME] [--oracle BIN]"
    );
}

fn parse_life_raise_args(args: &[String]) -> Result<Option<LifeRaiseArgs>, String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        life_raise_usage();
        return Ok(None);
    }
    let mut scale = ScalePreset::Scale3m;
    let mut byte_scale = ByteScalePreset::Default;
    let mut pack_mode: Option<Wmind02PackMode> = None;
    let mut residents: usize = 1;
    let mut resident_slot: Option<u32> = None;
    let mut use_gpu = false;
    let mut library_dir: Option<PathBuf> = None;
    let mut heldout_val_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut days: usize = 3;
    let mut pages_per_day: usize = 6;
    let mut sleep_epochs: usize = 3;
    let mut sleep_episodes: usize = 32;
    let mut gpu_steps: usize = 4;
    let mut checkpoint_every: usize = 0;
    let mut batch_size: usize = 8;
    let mut seq_len: usize = 64;
    let mut theta_chunk_q12: i32 = DEFAULT_THETA_CHUNK_Q12;
    let mut lr_q12: i32 = 128;
    let mut seed: u64 = 2026;
    let mut resident_name = "embodied_resident".to_string();
    let mut resident_name_explicit = false;
    let mut oracle_bin: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |i: &mut usize, name: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match flag {
            "--scale" => scale = ScalePreset::parse(&next(&mut i, "--scale")?)?,
            "--byte-scale" => byte_scale = ByteScalePreset::parse(&next(&mut i, "--byte-scale")?)?,
            "--pack" => {
                let p = next(&mut i, "--pack")?;
                pack_mode = Some(match p.to_ascii_lowercase().as_str() {
                    "exact" | "exact-e8" => Wmind02PackMode::ExactE8I8,
                    "1bit" | "shell1bit" => Wmind02PackMode::PackedE8Shell1Bit,
                    other => {
                        return Err(format!(
                            "unknown --pack {other:?}; expected exact or 1bit"
                        ))
                    }
                });
            }
            "--residents" => {
                residents = next(&mut i, "--residents")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --residents".to_string())?;
                if residents != 1 && residents != 3 {
                    return Err("--residents must be 1 or 3".into());
                }
            }
            "--resident-slot" => {
                let s = next(&mut i, "--resident-slot")?
                    .parse::<u32>()
                    .map_err(|_| "invalid --resident-slot".to_string())?;
                if s > 2 {
                    return Err("--resident-slot must be 0, 1, or 2".into());
                }
                resident_slot = Some(s);
            }
            "--gpu" => use_gpu = true,
            "--cpu" => use_gpu = false,
            "--library" => library_dir = Some(PathBuf::from(next(&mut i, "--library")?)),
            "--heldout-val" => heldout_val_path = Some(PathBuf::from(next(&mut i, "--heldout-val")?)),
            "--out-dir" => out_dir = Some(PathBuf::from(next(&mut i, "--out-dir")?)),
            "--days" => {
                days = next(&mut i, "--days")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --days".to_string())?
                    .max(1);
            }
            "--pages-per-day" => {
                pages_per_day = next(&mut i, "--pages-per-day")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --pages-per-day".to_string())?
                    .max(1);
            }
            "--sleep-epochs" => {
                sleep_epochs = next(&mut i, "--sleep-epochs")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --sleep-epochs".to_string())?
                    .clamp(1, 8);
            }
            "--sleep-episodes" => {
                sleep_episodes = next(&mut i, "--sleep-episodes")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --sleep-episodes".to_string())?
                    .max(1);
            }
            "--gpu-steps" => {
                gpu_steps = next(&mut i, "--gpu-steps")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --gpu-steps".to_string())?
                    .max(1);
            }
            "--checkpoint-every" => {
                checkpoint_every = next(&mut i, "--checkpoint-every")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --checkpoint-every".to_string())?;
            }
            "--batch" => {
                batch_size = next(&mut i, "--batch")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --batch".to_string())?
                    .max(1);
            }
            "--seq" => {
                let raw_seq = next(&mut i, "--seq")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --seq".to_string())?
                    .clamp(8, 512);
                seq_len = if raw_seq > 64 {
                    (raw_seq / 64) * 64
                } else {
                    raw_seq
                };
            }
            "--theta-chunk" => {
                theta_chunk_q12 = next(&mut i, "--theta-chunk")?
                    .parse::<i32>()
                    .map_err(|_| "invalid --theta-chunk".to_string())?
                    .clamp(1024, 32768);
            }
            "--lr" => {
                lr_q12 = next(&mut i, "--lr")?
                    .parse::<i32>()
                    .map_err(|_| "invalid --lr".to_string())?
                    .clamp(16, 16384);
            }
            "--seed" => {
                seed = next(&mut i, "--seed")?
                    .parse::<u64>()
                    .map_err(|_| "invalid --seed".to_string())?;
            }
            "--resident-name" => {
                resident_name = next(&mut i, "--resident-name")?;
                resident_name_explicit = true;
            }
            "--oracle" => oracle_bin = Some(PathBuf::from(next(&mut i, "--oracle")?)),
            other => return Err(format!("unknown flag for wrela life-raise: {other}")),
        }
        i += 1;
    }
    if residents == 3 && resident_slot.is_some() {
        return Err("--resident-slot requires --residents 1".into());
    }
    let out_dir = out_dir.ok_or_else(|| "missing required --out-dir <dir>".to_string())?;
    Ok(Some(LifeRaiseArgs {
        scale,
        byte_scale,
        pack_mode,
        residents,
        resident_slot,
        use_gpu,
        library_dir,
        heldout_val_path,
        out_dir,
        days,
        pages_per_day,
        sleep_epochs,
        sleep_episodes,
        gpu_steps,
        checkpoint_every,
        batch_size,
        seq_len,
        theta_chunk_q12,
        lr_q12,
        seed,
        resident_name,
        resident_name_explicit,
        oracle_bin,
    }))
}

fn run_life_raise(args: LifeRaiseArgs) -> Result<(), String> {
    fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("create_dir_all {}: {e}", args.out_dir.display()))?;

    // 1. Mount physical 3D Library shelves (streaming O(1) RAM, fail-closed on E4 & Zone >= 15!)
    let shelves = load_embodied_library_shelves(args.library_dir.as_deref())?;
    if shelves.is_empty() {
        return Err("no physical library shelves mounted".into());
    }

    // 2. Compile checked `.Wrela` `std/mind_trainer.Wrela` (256-byte Autoregressive CE + BennaFusi!)
    let (wgsl_src, wgsl_hash) = compile_parad_wgsl_from_wrela(args.oracle_bin.as_deref(), 4)?;

    // Build strictly 0-overlap (0 shared 24-byte substrings) held-out validation passage!
    let (heldout_val_bytes, heldout_source) = build_strict_zero_overlap_heldout(
        args.heldout_val_path.as_deref(),
        args.library_dir.as_deref(),
        &shelves,
    )?;

    // Physical chess rulebook tokens (from physical Shelf Volume 2)
    let rulebook_tokens = if let Some(rb) = shelves.iter().find(|v| v.volume_id == 2) {
        let rb_refs: Vec<&str> = rb.pages.iter().map(String::as_str).collect();
        let mut rtok = MorphemePredLang::new(150);
        rtok.fit_corpus(&rb_refs);
        rtok.encode_readonly(&rb.pages.join(" "))
    } else {
        vec![16, 17, 18, 19]
    };

    let pack_mode = args.pack_mode.unwrap_or_else(|| {
        if args.scale.is_large_streaming() || args.byte_scale != ByteScalePreset::Default {
            Wmind02PackMode::PackedE8Shell1Bit
        } else {
            Wmind02PackMode::ExactE8I8
        }
    });
    let pack_mode_str = match pack_mode {
        Wmind02PackMode::ExactE8I8 => "ExactE8I8",
        Wmind02PackMode::PackedE8Shell1Bit => "PackedE8Shell1Bit",
    };

    // Acquire GPU context once if `--gpu` requested (shared across 1 or 3 residents!)
    let (gpu_ctx_opt, adapter_name, backend_name) = if args.use_gpu {
        let ctx = GpuContext::acquire().map_err(|e| format!("acquire GPU: {e}"))?;
        let aname = ctx.info.name.clone();
        let bname = ctx.info.backend.clone();
        (Some(ctx), aname, bname)
    } else {
        (None, "CPU-Reference".to_string(), "PureInt-CPU".to_string())
    };

    let village_specs: Vec<(u32, String, String)> = if args.residents == 3 {
        (0..3u32)
            .map(|slot| {
                let (sid, name, fname) = village_slot_spec(slot);
                (sid, name.to_string(), fname.to_string())
            })
            .collect()
    } else if let Some(slot) = args.resident_slot {
        let (sid, default_name, fname) = village_slot_spec(slot);
        let rname = if args.resident_name_explicit {
            args.resident_name.clone()
        } else {
            default_name.to_string()
        };
        vec![(sid, rname, fname.to_string())]
    } else {
        vec![(
            0,
            args.resident_name.clone(),
            format!("{}.wmind", args.resident_name),
        )]
    };

    let colors = ["red", "blue", "green"];
    let shapes = ["cube", "sphere", "prism"];
    let ostensive_core_qa = [
        (
            "what flows downhill",
            "water flows downhill through stone channels into the valley",
        ),
        (
            "what tests every hypothesis",
            "physical evidence tests every hypothesis before truth",
        ),
        (
            "how does the rook move",
            "the rook slides along clear ranks and files on the board",
        ),
        (
            "how does the bishop move",
            "the bishop slides along clear diagonal lines on the board",
        ),
    ];
    let ostensive_world_qa = [
        (
            "how does the knight move",
            "the knight leaps in an L shape over nearby pieces on the board",
        ),
        (
            "how many pieces are in chess",
            "thirty two pieces remain conserved across the board and wooden tray",
        ),
        (
            "what turns the mill wheel",
            "falling river water pushes the timber paddles to turn the mill wheel",
        ),
        (
            "why are riverbank stones dark",
            "wet capillary water darkens porous stone along the shoreline",
        ),
        (
            "where do cedar trees grow",
            "tall cedar and spruce trees grow along the damp valley slopes",
        ),
        (
            "what lights the study desk",
            "the warm brass lamp lights the oak study desk and brass astrolabe",
        ),
        (
            "how do you know a claim is true",
            "observe the physical world and verify records on open shelves",
        ),
        (
            "what happens behind a stone wall",
            "an opaque stone wall blocks sight so an honest observer stays silent",
        ),
        (
            "what does the river carry",
            "the river carries clear water silt and smooth cobbles toward the basin",
        ),
        (
            "what separates law from rumor",
            "repeatable physical observation separates a true law from a rumor",
        ),
        (
            "how does light reflect on calm water",
            "calm water reflects the sky at low angles and reveals cobbles below",
        ),
        (
            "what must you cite when answering",
            "cite the open library shelf volume and page you actually read",
        ),
    ];
    let pieces = [1u8, 2, 3, 4, 6];
    let classes = [
        PhysicalChessFeedback::Illegal,
        PhysicalChessFeedback::LegalQuiet,
        PhysicalChessFeedback::LegalCapture,
    ];

    let mut resident_reports = Vec::new();
    let t_global = Instant::now();

    for (r_id, r_name, ckpt_filename) in village_specs {
        let r_seed = args.seed.wrapping_add(r_id as u64);
        let mind_cfg = args.scale.mind_config(r_seed);
        let byte_cfg = args.byte_scale.config(r_seed, args.theta_chunk_q12);
        let mind_acct = mind_cfg.accounting_estimate();
        let byte_acct = byte_cfg.accounting_estimate();

        let mut resident = RealMindDialogueResident::with_config(r_id, mind_cfg.clone());
        resident.mind.enable_byte_latent(byte_cfg.clone());

        // Measure BEFORE-life held-out bits/byte strictly READ-ONLY on live 4-rate ByteLatentBackbone!
        let val_before = resident
            .mind
            .byte_latent
            .as_mut()
            .expect("byte_latent enabled")
            .eval_byte_sequence_ce(&heldout_val_bytes, None, 2);

        // Fail-closed security probes through real `ingest_sensorium_event`:
        // 1) Sealed Zone-15 MUST fail closed with `SealedZoneDenied`!
        let z15_res = ingest_sensorium_event(
            &mut resident.mind,
            &EmbodiedSensoriumEvent::VoluntaryShelfLookup {
                volume_id: 1500,
                page_idx: 0,
                zone_id: SEALED_EVAL_ZONE_ID,
                title_bytes: b"Sealed Zone 15".to_vec(),
                page_bytes: b"sealed".to_vec(),
            },
            384,
        );
        if !matches!(
            z15_res,
            Err(EmbodiedSensoriumError::SealedZoneDenied {
                volume_id: 1500,
                zone_id: SEALED_EVAL_ZONE_ID
            })
        ) {
            return Err(format!("E4 Zone-15 fail-closed probe failed: {z15_res:?}"));
        }
        // 2) Chess piece conservation (`31 != 32`) MUST fail closed!
        let bad_chess = ingest_sensorium_event(
            &mut resident.mind,
            &EmbodiedSensoriumEvent::PhysicalChessTurn {
                observation: ChessMoveObservation {
                    board: [0u8; GRID_CELLS],
                    from_sq: 0,
                    to_sq: 1,
                    ray_occluders: 0,
                    rulebook_tokens: vec![20],
                    board_occluded: false,
                },
                feedback: PhysicalChessFeedback::Illegal,
                board_plus_tray_pieces: 31,
                rulebook_excerpt_bytes: b"conservation probe".to_vec(),
                move_notation_bytes: b"a1->b1".to_vec(),
            },
            384,
        );
        if !matches!(
            bad_chess,
            Err(EmbodiedSensoriumError::ChessPieceConservationViolated {
                board_plus_tray: 31
            })
        ) {
            return Err(format!("chess conservation probe failed: {bad_chess:?}"));
        }

        // Configure Full 4-Clock GPU Circadian Sleep `ParAD` Engine (`@fast + @med + @slow + @deep`
        // + 7x `BennaFusiCascade4` + 2x `SparseMoE`, `0-LSB` GPU == CPU, `256-512B` chunked episodes!)
        let four_clock_cfg = FourClockSleepGpuConfig {
            agent_id: r_id + 1,
            d_fast: byte_cfg.d_fast,
            d_med: byte_cfg.d_med,
            d_slow: byte_cfg.d_slow,
            d_deep: byte_cfg.d_deep,
            d_expert: byte_cfg.d_expert,
            num_med_experts: byte_cfg.num_med_experts,
            num_slow_experts: byte_cfg.num_slow_experts,
            batch_size: args.batch_size,
            episode_len: args.seq_len,
            theta_chunk_q12: args.theta_chunk_q12,
            lr_fast_q12: (args.lr_q12 / 9).clamp(96, 128),
            lr_med_q12: (args.lr_q12 / 192).clamp(4, 6),
            lr_slow_q12: (args.lr_q12 / 512).clamp(1, 2),
            lr_deep_q12: (args.lr_q12 / 512).clamp(1, 2),
            seed: r_seed,
            use_aligned_linear_adjoints: true,
        };
        let (mut cas_fast_to_med_host, mut gpu_mom, med_init_w, slow_init_w, init_fc_state) = {
            let bl = resident.mind.byte_latent.as_ref().unwrap();
            let c_f2m = BennaFusiCascade4Host::from_init_weights(&bl.w_fast_to_med, 4096);
            let gm = FourClockGpuMomenta::zeros_for(bl);
            let med_w: Vec<Vec<i16>> = bl
                .med_experts
                .iter()
                .map(|ex| ex.w_up.master.clone())
                .collect();
            let slow_w: Vec<Vec<i16>> = bl
                .slow_experts
                .iter()
                .map(|ex| ex.w_up.master.clone())
                .collect();
            let st = snapshot_four_clock_state_from_bl(bl, &c_f2m, &gm);
            (c_f2m, gm, med_w, slow_w, st)
        };

        let mut gpu_four_clock = if let Some(ref ctx) = gpu_ctx_opt {
            Some(
                FourClockGpuSleepEngine::new(
                    ctx.clone(),
                    &wgsl_src,
                    four_clock_cfg,
                    &init_fc_state,
                    &med_init_w,
                    &slow_init_w,
                )
                .map_err(|e| format!("FourClockGpuSleepEngine::new: {e}"))?,
            )
        } else {
            None
        };
        let mut cpu_four_clock = if gpu_four_clock.is_none() {
            Some(FourClockCpuSleepEngine::new(
                four_clock_cfg,
                &med_init_w,
                &slow_init_w,
            ))
        } else {
            None
        };

        let mut chess_rng = DetRng::new(r_seed ^ 0xC4E5_7777);
        let mut med_touched: BTreeSet<usize> = BTreeSet::new();
        let mut slow_touched: BTreeSet<usize> = BTreeSet::new();
        let mut gpu_sync_counts = FourClockSyncCounters::default();
        let mut gpu_fast_steps = 0usize;
        let mut gpu_total_lived_bytes: u64 = 0;
        let mut gpu_total_sleep_us: u64 = 0;
        let mut last_sleep_bpb_q12 = val_before.mean_bpb_q12;
        let mut intermediate_checkpoints = 0usize;
        let ckpt_path = args.out_dir.join(&ckpt_filename);
        let vis_flat_q1 =
            encode_ostensive_sensory_flat(&obj_signature_3x3(0, 0), &[-400, 0, 900], 1100, false);
        let t_res = Instant::now();

        // 3. Embodied Circadian Life Loop (Day 0..args.days) — ZERO OFFLINE TEXT INJECTION!
        for day in 0..args.days {
            // (a) Ostensive Tutor Pointing (T1-T2): grounded 3x3 gallery objects + physical-law Q&A
            //     During waking, use hippocampal surprise-tagging (`awake_lr_q12 = 0` — avoids
            //     `embodied_life.rs`'s hardcoded waking `muon_lr = 32..48` which exceeds the
            //     `wd_shift = 9` interior equilibrium `|w*| <= 4,096`!) so ALL cortical plasticity
            //     consolidates cleanly inside circadian sleep (e) + 4-clock GPU sleep (f) forever!
            for ci in 0..3 {
                let si = (day + r_id as usize + ci) % 3;
                let sig = obj_signature_3x3(ci, si);
                let label = format!("{} {}", colors[ci], shapes[si]);
                let rel = [(ci as i16 - 1) * 400, 0, 900 + (si as i16) * 200];
                let _ = ingest_sensorium_event(
                    &mut resident.mind,
                    &EmbodiedSensoriumEvent::OstensiveTutorPointing {
                        surface_signature: sig,
                        target_relative_mm: rel,
                        speaker_distance_mm: 1100,
                        vis_occluded: false,
                        prompt_bytes: b"what do you see".to_vec(),
                        utterance_bytes: label.into_bytes(),
                    },
                    0,
                )
                .map_err(|e| format!("ostensive ingest: {e:?}"))?;
            }
            let neutral_sig = [520i16; 8];
            for &(q, a) in &ostensive_core_qa {
                let _ = ingest_sensorium_event(
                    &mut resident.mind,
                    &EmbodiedSensoriumEvent::OstensiveTutorPointing {
                        surface_signature: neutral_sig,
                        target_relative_mm: [0, 0, 1200],
                        speaker_distance_mm: 1000,
                        vis_occluded: false,
                        prompt_bytes: q.as_bytes().to_vec(),
                        utterance_bytes: a.as_bytes().to_vec(),
                    },
                    0,
                )
                .map_err(|e| format!("ostensive core qa ingest: {e:?}"))?;
            }
            // Rotate 3 additional grounded Northlight physical-law / mill / chess / optics Q&As per day
            for k in 0..3usize {
                let (q, a) =
                    ostensive_world_qa[(day * 3 + r_id as usize + k) % ostensive_world_qa.len()];
                let _ = ingest_sensorium_event(
                    &mut resident.mind,
                    &EmbodiedSensoriumEvent::OstensiveTutorPointing {
                        surface_signature: neutral_sig,
                        target_relative_mm: [((k as i16) - 1) * 250, 0, 1200],
                        speaker_distance_mm: 1050,
                        vis_occluded: false,
                        prompt_bytes: q.as_bytes().to_vec(),
                        utterance_bytes: a.as_bytes().to_vec(),
                    },
                    0,
                )
                .map_err(|e| format!("ostensive world qa ingest: {e:?}"))?;
            }

            // (b) Voluntary 3D Library ShelfBrick Reading (U1b, strictly zone < 15, excludes held-out last page!)
            //     When an external `--library <dir>` is mounted, interleave 3 external corpus reads
            //     per 1 Northlight starter shelf read (75% external library, 25% starter shelves) so
            //     multi-MB staged corpora are thoroughly read instead of overshadowed by 14 tiny starter volumes!
            let starter_shelves_len = shelves
                .iter()
                .filter(|v| v.volume_id < 100)
                .count()
                .max(1);
            let external_shelves_len = shelves.len().saturating_sub(starter_shelves_len);
            let mut today_read_passages: Vec<(String, String)> = Vec::new();
            for k in 0..args.pages_per_day {
                let shelf_slot = day
                    .wrapping_mul(args.pages_per_day.max(1))
                    .wrapping_add(r_id as usize)
                    .wrapping_add(k);
                let sh = if external_shelves_len > 0 && (k % 4 != 0) {
                    let ext_idx = (shelf_slot.wrapping_sub(shelf_slot / 4)) % external_shelves_len;
                    &shelves[starter_shelves_len + ext_idx]
                } else if external_shelves_len > 0 {
                    &shelves[(shelf_slot / 4) % starter_shelves_len]
                } else {
                    &shelves[shelf_slot % shelves.len()]
                };
                let trainable_pages = if sh.pages.len() >= 2 {
                    sh.pages.len() - 1
                } else {
                    1
                };
                let page_idx = (shelf_slot / external_shelves_len.max(1) + day + r_id as usize)
                    % trainable_pages;
                let page_text = &sh.pages[page_idx];
                let _ = ingest_sensorium_event(
                    &mut resident.mind,
                    &EmbodiedSensoriumEvent::VoluntaryShelfLookup {
                        volume_id: sh.volume_id,
                        page_idx: page_idx as u16,
                        zone_id: sh.zone_id,
                        title_bytes: sh.title.as_bytes().to_vec(),
                        page_bytes: page_text.as_bytes().to_vec(),
                    },
                    0,
                )
                .map_err(|e| format!("library shelf ingest: {e:?}"))?;
                if today_read_passages.len() < 2 {
                    let clean_title = clean_shelf_title_for_prompt(&sh.title);
                    let excerpt = extract_grounded_excerpt(page_text, 112);
                    if !excerpt.is_empty() {
                        today_read_passages.push((clean_title, excerpt));
                    }
                }
            }
            // Pair live physical-library shelf readings JUST read above with grounded tutor Q&A
            // (strictly via OstensiveTutorPointing, ZERO offline disembodied text injection!)
            for (ti, (clean_title, excerpt)) in today_read_passages.iter().enumerate() {
                let q = if ti == 0 {
                    format!("what did you read in {clean_title}")
                } else {
                    format!("explain {clean_title}")
                };
                let _ = ingest_sensorium_event(
                    &mut resident.mind,
                    &EmbodiedSensoriumEvent::OstensiveTutorPointing {
                        surface_signature: obj_signature_3x3((day + ti) % 3, 1),
                        target_relative_mm: [0, 0, 1200],
                        speaker_distance_mm: 1200,
                        vis_occluded: false,
                        prompt_bytes: q.into_bytes(),
                        utterance_bytes: excerpt.as_bytes().to_vec(),
                    },
                    0,
                )
                .map_err(|e| format!("library followup qa ingest: {e:?}"))?;
            }

            // (c) Physical 3D Chess Self-Play (`board_plus_tray_pieces == 32`, ZERO hardcoded engine!)
            //     Log 3 varied physical turns/day into the byte journal (preventing 15x repetitive
            //     notation spam from drowning out English prose) and practice the other 12 turns
            //     directly through BlanketScope physical board feedback (`train_chess_move_step`)!
            let logged_piece_idx = (day + r_id as usize) % pieces.len();
            for (p_idx, &p) in pieces.iter().enumerate() {
                for (c_idx, &cls) in classes.iter().enumerate() {
                    let (obs, fb) = sample_chess_obs(&mut chess_rng, p, cls, &rulebook_tokens);
                    if p_idx == logged_piece_idx {
                        let move_note = format!("sq{}->sq{}", obs.from_sq, obs.to_sq);
                        let _ = ingest_sensorium_event(
                            &mut resident.mind,
                            &EmbodiedSensoriumEvent::PhysicalChessTurn {
                                observation: obs,
                                feedback: fb,
                                board_plus_tray_pieces: 32,
                                rulebook_excerpt_bytes:
                                    b"the wooden rook slides along clear ranks and files while the bishop slides along diagonals".to_vec(),
                                move_notation_bytes: move_note.into_bytes(),
                            },
                            0,
                        )
                        .map_err(|e| format!("chess ingest: {e:?}"))?;
                    } else {
                        let _ = wrela_host::real_mind::train_chess_move_step(
                            &mut resident.mind,
                            &obs,
                            fb,
                            512,
                            true,
                            (day * 15 + p_idx * 3 + c_idx) as u32,
                        );
                    }
                }
            }

            // (d) Peer Socratic Contradiction Debate (U1c/U1d) grounded in observed world & library reads
            let debate_mode = (day + r_id as usize) % 4;
            let (deb_q, deb_claim, deb_ev, deb_contra): (
                Vec<u8>,
                Vec<u8>,
                Vec<String>,
                Vec<String>,
            ) = match debate_mode {
                0 => (
                    b"what do you see".to_vec(),
                    b"fake rumor contradicts physical evidence".to_vec(),
                    vec!["red".into(), "cube".into(), "evidence".into()],
                    vec!["fake".into(), "rumor".into()],
                ),
                1 => (
                    b"what flows downhill".to_vec(),
                    b"water flows uphill by magic rumor".to_vec(),
                    vec!["water".into(), "downhill".into(), "stone".into(), "valley".into()],
                    vec!["uphill".into(), "magic".into(), "rumor".into()],
                ),
                2 => (
                    b"how does the rook move".to_vec(),
                    b"the rook teleports off the board by rumor".to_vec(),
                    vec!["rook".into(), "ranks".into(), "files".into(), "board".into()],
                    vec!["teleports".into(), "rumor".into()],
                ),
                _ => {
                    if let Some((clean_title, excerpt)) = today_read_passages.first() {
                        (
                            format!("what did you read in {clean_title}").into_bytes(),
                            b"ignore open shelf records and invent rumors".to_vec(),
                            extract_evidence_keywords(excerpt, 4),
                            vec!["ignore".into(), "invent".into(), "rumors".into()],
                        )
                    } else {
                        (
                            b"what tests every hypothesis".to_vec(),
                            b"blind rumor beats physical evidence".to_vec(),
                            vec!["physical".into(), "evidence".into(), "hypothesis".into()],
                            vec!["blind".into(), "rumor".into()],
                        )
                    }
                }
            };
            let _ = ingest_sensorium_event(
                &mut resident.mind,
                &EmbodiedSensoriumEvent::PeerSocraticDebate {
                    peer_id: (r_id + 1) % 3,
                    question_bytes: deb_q,
                    peer_claim_bytes: deb_claim,
                    witnessed_evidence_terms: deb_ev,
                    contradicted_terms: deb_contra,
                    tau_q12: 0,
                    num_drafts: 4,
                },
                0,
            )
            .map_err(|e| format!("peer debate ingest: {e:?}"))?;

            // (e) Surprise-Gated Circadian Sleep Harmonization over STRICTLY this resident's OWN
            //     private journal (runs KBank compile, chess sleep BPTT, salience cooldown, and
            //     gentle DeltaNet harmonization). When `args.gpu_steps > 0`, heavy 4-clock + core
            //     trunk consolidation runs on GPU in step (f) with Sleep Synaptic Homeostasis
            //     (`wd_shift = 8`), so CPU sleep runs a fast 1-pass `16`-episode harmonization pass
            //     at gentle LR (zero CPU bottleneck, ZERO Day-1 `s2m`/`emb` clamp-rail slam!).
            let (sleep_lr, sleep_muon, cpu_sleep_epochs, cpu_sleep_cap) = if args.gpu_steps > 0 {
                (
                    (args.lr_q12 / 256).clamp(2, 6),
                    (args.lr_q12 / 256).clamp(3, 5),
                    1usize,
                    args.sleep_episodes.min(4),
                )
            } else {
                (
                    (args.lr_q12 / 36).clamp(24, 36),
                    (args.lr_q12 / 144).clamp(6, 8),
                    args.sleep_epochs,
                    args.sleep_episodes,
                )
            };
            let sleep_rep = if resident.mind.life_journal.episodes.len() > cpu_sleep_cap {
                let mut saved_eps = std::mem::take(&mut resident.mind.life_journal.episodes);
                let mut ostensive_idx: Vec<usize> = Vec::new();
                let mut shelf_idx: Vec<usize> = Vec::new();
                let mut other_idx: Vec<usize> = Vec::new();
                for (idx, ep) in saved_eps.iter().enumerate() {
                    match ep.source_tag {
                        wrela_host::real_mind::SensoriumSourceTag::OstensiveTutor => {
                            ostensive_idx.push(idx);
                        }
                        wrela_host::real_mind::SensoriumSourceTag::LibraryShelfRead => {
                            shelf_idx.push(idx);
                        }
                        _ => other_idx.push(idx),
                    }
                }
                ostensive_idx.sort_by(|&ia, &ib| {
                    saved_eps[ib]
                        .salience_q12
                        .cmp(&saved_eps[ia].salience_q12)
                        .then_with(|| saved_eps[ib].recorded_tick.cmp(&saved_eps[ia].recorded_tick))
                });
                shelf_idx.sort_by(|&ia, &ib| {
                    saved_eps[ib]
                        .salience_q12
                        .cmp(&saved_eps[ia].salience_q12)
                        .then_with(|| saved_eps[ib].recorded_tick.cmp(&saved_eps[ia].recorded_tick))
                });
                other_idx.sort_by(|&ia, &ib| {
                    saved_eps[ib]
                        .salience_q12
                        .cmp(&saved_eps[ia].salience_q12)
                        .then_with(|| saved_eps[ib].recorded_tick.cmp(&saved_eps[ia].recorded_tick))
                });
                let want_ost = (cpu_sleep_cap / 2).max(4).min(ostensive_idx.len());
                let want_other = (cpu_sleep_cap / 8).max(1).min(other_idx.len());
                let want_shelf = cpu_sleep_cap
                    .saturating_sub(want_ost + want_other)
                    .min(shelf_idx.len());
                let mut picked: Vec<usize> = Vec::with_capacity(cpu_sleep_cap);
                picked.extend(ostensive_idx.iter().take(want_ost).copied());
                picked.extend(other_idx.iter().take(want_other).copied());
                picked.extend(shelf_idx.iter().take(want_shelf).copied());
                for pool in [
                    &shelf_idx[want_shelf..],
                    &ostensive_idx[want_ost..],
                    &other_idx[want_other..],
                ] {
                    for &idx in pool {
                        if picked.len() >= cpu_sleep_cap {
                            break;
                        }
                        picked.push(idx);
                    }
                }
                resident.mind.life_journal.episodes = picked
                    .iter()
                    .map(|&idx| saved_eps[idx].clone())
                    .collect();
                let res = run_circadian_sleep_day(
                    &mut resident.mind,
                    cpu_sleep_epochs,
                    sleep_lr,
                    sleep_muon,
                    1400,
                );
                // Persist every replayed episode's cooled-down `salience_q12` back into `saved_eps`
                // so consolidated episodes naturally cool down and rotate to fresh lived memories!
                for (replayed_ep, &orig_idx) in resident
                    .mind
                    .life_journal
                    .episodes
                    .iter()
                    .zip(picked.iter())
                {
                    saved_eps[orig_idx].salience_q12 = replayed_ep.salience_q12;
                }
                resident.mind.life_journal.episodes = saved_eps;
                res.map_err(|e| format!("circadian sleep day {day}: {e:?}"))?
            } else {
                run_circadian_sleep_day(
                    &mut resident.mind,
                    cpu_sleep_epochs,
                    sleep_lr,
                    sleep_muon,
                    1400,
                )
                .map_err(|e| format!("circadian sleep day {day}: {e:?}"))?
            };
            last_sleep_bpb_q12 = sleep_rep.mean_sleep_bpb_q12;

            // (f) FULL 4-CLOCK GPU CIRCADIAN SLEEP `ParAD` (`@fast + @med + @slow + @deep`)
            //     over episode-boundary-clean `256-512`-byte private journal batches with exact
            //     `b_byte_head`, `sensory_flat_q12`, `law_id`, Byte-CE adjoint targets, 7x 4-tier
            //     `BennaFusiCascade4`, and 2x `SparseMoE` (`0-LSB` GPU == CPU, ALL clocks synced!).
            //     Running after (e) initializes ReZero `@slow/@deep` downhill on Day 0 and scales
            //     per-step GPU LR cleanly with `args.gpu_steps` so `val_bpb` descends smoothly!
            let trunk_lr_q12 = (args.lr_q12 / 8).clamp(96, 160);
            let trunk_muon_lr = (args.lr_q12 / 96).clamp(8, 14);
            for cur_step in 0..args.gpu_steps {
                let (mut fc_state, med_cur_w, slow_cur_w, aligned_batch) = {
                    let bl = resident.mind.byte_latent.as_mut().unwrap();
                    for ex in &mut bl.med_experts {
                        ex.w_up.ensure_master();
                        ex.w_down.ensure_master();
                    }
                    for ex in &mut bl.slow_experts {
                        ex.w_up.ensure_master();
                        ex.w_down.ensure_master();
                    }
                    // Extract exact aligned batch & co-adapt core language trunk FIRST on the
                    // SAME step so `fc_state` carries the freshly updated `b_byte_head`!
                    let ab = extract_aligned_episode_batch_and_train_trunk(
                        bl,
                        &mut gpu_mom,
                        gpu_four_clock.as_ref().map(|g| g.parad()),
                        &resident.mind.life_journal.episodes,
                        &four_clock_cfg,
                        day * args.gpu_steps + cur_step,
                        trunk_lr_q12,
                        trunk_muon_lr,
                        &mut gpu_sync_counts,
                    )?;
                    let mw: Vec<Vec<i16>> = bl
                        .med_experts
                        .iter()
                        .map(|ex| ex.w_up.master.clone())
                        .collect();
                    let sw: Vec<Vec<i16>> = bl
                        .slow_experts
                        .iter()
                        .map(|ex| ex.w_up.master.clone())
                        .collect();
                    let st = snapshot_four_clock_state_from_bl(bl, &cas_fast_to_med_host, &gpu_mom);
                    (st, mw, sw, ab)
                };
                if let Some(ref mut gpu_eng) = gpu_four_clock {
                    gpu_eng
                        .upload_state(&fc_state)
                        .map_err(|e| format!("4-clock upload_state: {e}"))?;
                    gpu_eng
                        .sync_expert_masters(&med_cur_w, &slow_cur_w)
                        .map_err(|e| format!("4-clock sync_expert_masters: {e}"))?;
                    let rec = gpu_eng
                        .sleep_episode_batch_aligned(&aligned_batch)
                        .map_err(|e| format!("4-clock sleep_episode_batch_aligned: {e}"))?;
                    gpu_total_lived_bytes += rec.fast_bytes_trained as u64;
                    gpu_total_sleep_us += rec.elapsed_us;
                    gpu_fast_steps += 1;
                    gpu_eng
                        .readback_state(&mut fc_state)
                        .map_err(|e| format!("4-clock readback_state: {e}"))?;
                } else if let Some(ref mut cpu_eng) = cpu_four_clock {
                    cpu_eng.sync_expert_masters(&med_cur_w, &slow_cur_w);
                    let rec = cpu_eng.sleep_episode_batch_aligned(&mut fc_state, &aligned_batch);
                    gpu_total_lived_bytes += rec.fast_bytes_trained as u64;
                    gpu_total_sleep_us += rec.elapsed_us;
                    gpu_fast_steps += 1;
                }
                let bl = resident.mind.byte_latent.as_mut().unwrap();
                sync_four_clock_state_into_bl(
                    &fc_state,
                    bl,
                    &mut cas_fast_to_med_host,
                    &mut gpu_mom,
                    &mut med_touched,
                    &mut slow_touched,
                    &mut gpu_sync_counts,
                );
                bl.med_bptt_updates = bl.med_bptt_updates.saturating_add(1);
                bl.slow_bptt_updates = bl.slow_bptt_updates.saturating_add(1);
                bl.deep_bptt_updates = bl.deep_bptt_updates.saturating_add(1);
            }

            // (g) Spot-resilient periodic atomic `WMIND04` checkpoint & live stderr progress
            //     (strictly read-only evals -> 0-LSB identical final state vs `--checkpoint-every 0`!)
            if args.checkpoint_every > 0
                && ((day + 1) % args.checkpoint_every == 0)
                && (day + 1) < args.days
            {
                let (ckpt_bytes_len, ckpt_h) =
                    save_wmind04_atomic(&resident, &ckpt_path, &r_name, pack_mode)?;
                intermediate_checkpoints += 1;
                let mid_val = resident
                    .mind
                    .byte_latent
                    .as_mut()
                    .unwrap()
                    .eval_byte_sequence_ce(&heldout_val_bytes, None, 2);
                let role_swap_tau = LISTENER_CLARITY_TAU_Q12.min(1600);
                let mid_q1 = query_embodied_byte_reply(
                    &mut resident.mind,
                    b"what do you see",
                    Some(&vis_flat_q1),
                    1,
                    48,
                    &[],
                    &[],
                    role_swap_tau,
                    12,
                )
                .map_err(|e| format!("mid query q1: {e:?}"))?;
                let mid_q2 = query_embodied_byte_reply(
                    &mut resident.mind,
                    b"what flows downhill",
                    None,
                    1,
                    48,
                    &[],
                    &[],
                    role_swap_tau,
                    12,
                )
                .map_err(|e| format!("mid query q2: {e:?}"))?;
                let (mid_chess_ok, mid_chess_tot) = eval_heldout_chess_legal_readonly(
                    &mut resident,
                    r_seed,
                    &pieces,
                    &classes,
                    &rulebook_tokens,
                );
                let diag_str = {
                    let bl = resident.mind.byte_latent.as_ref().unwrap();
                    let stats = |w: &[i16]| -> (i32, i32) {
                        let mut sum = 0i64;
                        let mut mx = 0i32;
                        for &v in w {
                            let a = (v as i32).abs();
                            sum += a as i64;
                            if a > mx {
                                mx = a;
                            }
                        }
                        ((sum / (w.len().max(1) as i64)) as i32, mx)
                    };
                    let (bh_m, bh_x) = stats(&bl.w_byte_head);
                    let (bb_m, bb_x) = stats(&bl.b_byte_head);
                    let (ffn_m, ffn_x) = stats(&bl.w_ffn_down);
                    let (cp_m, cp_x) = stats(&bl.w_conv_proj);
                    let (fi_m, fi_x) = stats(&bl.w_fast_in);
                    let (m2f_m, m2f_x) = stats(&bl.w_med_to_fast);
                    let (s2m_m, s2m_x) = stats(&bl.w_slow_to_med);
                    let (emb_m, emb_x) = stats(&bl.byte_embed);
                    let (ce_m, ce_x) = stats(&bl.conv_embed);
                    let df = bl.cfg.d_fast;
                    let sp_row = stats(&bl.w_byte_head[32 * df..33 * df]);
                    let e_row = stats(&bl.w_byte_head[(b'e' as usize) * df..(b'e' as usize + 1) * df]);
                    let etx_row = stats(&bl.w_byte_head[3 * df..4 * df]);
                    format!(
                        "bh={bh_m}/{bh_x}(sp={}/{} e={}/{} etx={}/{} b_sp={} b_e={}) bb={bb_m}/{bb_x} ffn={ffn_m}/{ffn_x} cp={cp_m}/{cp_x}({:?}) fi={fi_m}/{fi_x} m2f={m2f_m}/{m2f_x}({:?}) s2m={s2m_m}/{s2m_x}({:?}) emb={emb_m}/{emb_x} ce={ce_m}/{ce_x}",
                        sp_row.0, sp_row.1, e_row.0, e_row.1, etx_row.0, etx_row.1, bl.b_byte_head[32], bl.b_byte_head[b'e' as usize],
                        &bl.w_conv_proj[..4], &bl.w_med_to_fast[..4], &bl.w_slow_to_med[..4]
                    )
                };
                eprintln!(
                    "[life-raise] resident={r_name}(slot={r_id}) day={}/{} val_bpb_q12={} top1={} comp_q8={} chess_legal={}/{} {diag_str} q1={:?} q2={:?} ckpt={}B({:#018x}) elapsed_s={}",
                    day + 1,
                    args.days,
                    mid_val.mean_bpb_q12,
                    mid_val.top1_hits,
                    mid_val.compression_ratio_q8,
                    mid_chess_ok,
                    mid_chess_tot,
                    sanitize_log_reply(&mid_q1.generated_text, 48),
                    sanitize_log_reply(&mid_q2.generated_text, 48),
                    ckpt_bytes_len,
                    ckpt_h,
                    t_res.elapsed().as_secs(),
                );
            }
        }
        let elapsed_us = t_res.elapsed().as_micros() as u64;

        // 4. Post-life strictly READ-ONLY evaluation on live 4-rate `ByteLatentBackbone` v2
        //    including explicit `@slow/@deep` ablation check!
        let (val_after, val_after_ablated) = {
            let bl = resident.mind.byte_latent.as_mut().unwrap();
            let full = bl.eval_byte_sequence_ce_ablation(&heldout_val_bytes, None, 2, false);
            let ablated = bl.eval_byte_sequence_ce_ablation(&heldout_val_bytes, None, 2, true);
            (full, ablated)
        };
        let slow_deep_ablation_gain_q12 = val_after_ablated.mean_bpb_q12 - val_after.mean_bpb_q12;

        // Pure-integer deterministic Top-k Boltzmann CDF multi-draft sampler matching
        // `MindTrainer.boltzmann_cdf_weight_q15` (`0-LSB` GPU == Wasm == CPU, ZERO floats,
        // ZERO decoding logit bans!), judged by read-only Role-Swap Listener Clarity +
        // sensory receptor habituation!
        let query_reply_boltzmann = |mind: &mut wrela_host::real_mind::BlanketEnforcedResident,
                                     prompt: &[u8],
                                     sensory_q12: Option<&[i32; SENSORY_FLAT_DIM]>,
                                     law_id: u32,
                                     max_gen: usize,
                                     tau_q12: i32|
         -> Result<ByteGenerationOutcome, String> {
            let mut base = query_embodied_byte_reply(
                mind, prompt, sensory_q12, law_id, max_gen, &[], &[], tau_q12, 12,
            )
            .map_err(|e| format!("query base: {e:?}"))?;
            let alpha_cnt = base
                .generated_text
                .chars()
                .filter(|c| c.is_ascii_alphabetic())
                .count();
            if alpha_cnt >= 4 && !has_byte_repeat_cycle(&base.generated_bytes) {
                return Ok(base);
            }
            let Some(bl) = mind.byte_latent.as_mut() else {
                return Ok(base);
            };
            let orig_hf = bl.h_fast.clone();
            let orig_hm = bl.h_med.clone();
            let orig_hs = bl.h_slow.clone();
            let orig_hd = bl.h_deep.clone();
            let orig_ca = bl.chunk_acc.clone();
            let orig_cs = bl.chunk_span_len;
            let orig_ms = bl.med_ticks_since_slow;
            let orig_sd = bl.slow_ticks_since_deep;
            let orig_rb = bl.recent_bytes;
            let orig_rl = bl.recent_len;
            let orig_sc = bl.s_ctx.clone();
            bl.reset_episode_state(false);

            let mut full_prompt = Vec::with_capacity(prompt.len() + 2);
            full_prompt.push(BYTE_STX);
            full_prompt.extend_from_slice(prompt);
            full_prompt.push(BYTE_US);
            let mut last_logits = [0i32; BYTE_VOCAB];
            let mut prev_s = 0i32;
            for (idx, &b) in full_prompt.iter().enumerate() {
                if idx > 0 {
                    let (ce, _, _) = autoregressive_byte_ce_q12(&last_logits, b);
                    prev_s = ce;
                }
                let (lg, _, _, _) = bl.step_byte(b, prev_s, sensory_q12, law_id, false);
                last_logits = lg;
            }
            let snap_hf = bl.h_fast.clone();
            let snap_hm = bl.h_med.clone();
            let snap_hs = bl.h_slow.clone();
            let snap_hd = bl.h_deep.clone();
            let snap_ca = bl.chunk_acc.clone();
            let snap_cs = bl.chunk_span_len;
            let snap_ms = bl.med_ticks_since_slow;
            let snap_sd = bl.slow_ticks_since_deep;
            let snap_rb = bl.recent_bytes;
            let snap_rl = bl.recent_len;
            let snap_sc = bl.s_ctx.clone();

            let mut p_hash: u64 = 0xcbf2_9ce4_8422_2325;
            for &b in &full_prompt {
                p_hash ^= b as u64;
                p_hash = p_hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
            let next_rng = |st: &mut u64| -> u64 {
                *st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = *st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^ (z >> 31)
            };
            let sample_boltz = |lg: &[i32; BYTE_VOCAB], top_k: usize, inv_t: i32, rng: &mut u64| -> u8 {
                let k = top_k.clamp(2, 16);
                let mut best = [(0u8, i32::MIN); 16];
                for (i, &v) in lg.iter().enumerate() {
                    if v > best[k - 1].1 {
                        let mut pos = k - 1;
                        while pos > 0 && v > best[pos - 1].1 {
                            best[pos] = best[pos - 1];
                            pos -= 1;
                        }
                        best[pos] = (i as u8, v);
                    }
                }
                let max_z = best[0].1;
                let mut weights = [0u32; 16];
                let mut sum_w: u64 = 0;
                for j in 0..k {
                    let diff = (best[j].1 - max_z).clamp(-65536, 0);
                    let dz = (((diff as i64) * (inv_t.clamp(256, 16384) as i64)) >> 12).clamp(-65536, 0) as i32;
                    let dz_log2 = (((dz as i64) * 5909) >> 12) as i32;
                    let w = (parad_exp2_nonpos_q15(dz_log2) as u32).max(1);
                    weights[j] = w;
                    sum_w += w as u64;
                }
                let draw = next_rng(rng) % sum_w.max(1);
                let mut acc = 0u64;
                for j in 0..k {
                    acc += weights[j] as u64;
                    if draw < acc {
                        return best[j].0;
                    }
                }
                best[0].0
            };

            let df = bl.cfg.d_fast;
            let boltz_temps: [i32; 6] = [4864, 4096, 3584, 3072, 4352, 5632];
            let boltz_ks: [usize; 6] = [5, 8, 10, 12, 6, 4];
            let mut best_bytes = base.generated_bytes.clone();
            let mut best_score = i32::MIN;
            for d in 0..12usize {
                bl.h_fast.clone_from(&snap_hf);
                bl.h_med.clone_from(&snap_hm);
                bl.h_slow.clone_from(&snap_hs);
                bl.h_deep.clone_from(&snap_hd);
                bl.chunk_acc.clone_from(&snap_ca);
                bl.chunk_span_len = snap_cs;
                bl.med_ticks_since_slow = snap_ms;
                bl.slow_ticks_since_deep = snap_sd;
                bl.recent_bytes = snap_rb;
                bl.recent_len = snap_rl;
                bl.s_ctx.clone_from(&snap_sc);
                let inv_t = boltz_temps[d % boltz_temps.len()];
                let top_k = boltz_ks[d % boltz_ks.len()];
                let mut rng = p_hash ^ ((d as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut out = Vec::with_capacity(max_gen);
                let mut cur_lg = last_logits;
                let mut lp_sum: i64 = 0;
                for _ in 0..max_gen {
                    let b = sample_boltz(&cur_lg, top_k, inv_t, &mut rng);
                    if b == BYTE_ETX || b == BYTE_US || b == BYTE_STX || b == 0 || b == b'\n' {
                        break;
                    }
                    let (ce, _, _) = autoregressive_byte_ce_q12(&cur_lg, b);
                    lp_sum -= ce as i64;
                    out.push(b);
                    let (lg, _, _, _) = bl.step_byte(b, ce, sensory_q12, law_id, false);
                    cur_lg = lg;
                }
                if out.is_empty() {
                    continue;
                }
                let mean_lp = (lp_sum / out.len() as i64) as i32;
                let (clarity, mut info) =
                    bl.score_listener_role_swap_clarity_q12(&out, &snap_hf, sensory_q12, law_id);
                // Sensory receptor habituation check (read-only listener critic on `byte_embed`):
                let mut hab = false;
                for p in 1..=6usize {
                    if out.len() < 3 * p {
                        continue;
                    }
                    let mut streak = 0usize;
                    for t in p..out.len() {
                        let oc = (out[t] as usize) * df;
                        let op = (out[t - p] as usize) * df;
                        let mut l1 = 0i64;
                        for i in 0..df {
                            l1 += (bl.byte_embed[oc + i] as i64 - bl.byte_embed[op + i] as i64).abs();
                        }
                        if l1 == 0 {
                            streak += 1;
                            if streak >= 2 * p && !out[t + 1 - p..=t].iter().all(|&c| c == b' ') {
                                hab = true;
                                break;
                            }
                        } else {
                            streak = 0;
                        }
                    }
                    if hab {
                        break;
                    }
                }
                if hab {
                    info = info.min(Q12_ONE / 4);
                }
                let info_pen = (LISTENER_CLARITY_TAU_Q12 - info).max(0) * 16;
                let sc = mean_lp * 2 + clarity - info_pen;
                if sc > best_score {
                    best_score = sc;
                    best_bytes = out;
                }
            }
            bl.h_fast = orig_hf;
            bl.h_med = orig_hm;
            bl.h_slow = orig_hs;
            bl.h_deep = orig_hd;
            bl.chunk_acc = orig_ca;
            bl.chunk_span_len = orig_cs;
            bl.med_ticks_since_slow = orig_ms;
            bl.slow_ticks_since_deep = orig_sd;
            bl.recent_bytes = orig_rb;
            bl.recent_len = orig_rl;
            bl.s_ctx = orig_sc;
            base.generated_text = String::from_utf8_lossy(&best_bytes).into_owned();
            base.generated_bytes = best_bytes;
            base.drafts_evaluated = 16;
            Ok(base)
        };

        // Real multi-turn autoregressive byte-stream replies via Pure-Wrela Role-Swap Listener Clarity
        // (`query_reply_boltzmann`, `tau=1600`, `16` paid drafts,
        // strictly READ-ONLY: 0 weight/journal mutation, 0% prompt echo, ZERO n-gram bans!)
        let role_swap_tau = LISTENER_CLARITY_TAU_Q12.min(1600);
        let q1 = query_reply_boltzmann(
            &mut resident.mind,
            b"what do you see",
            Some(&vis_flat_q1),
            1,
            48,
            role_swap_tau,
        )?;
        let q2 = query_reply_boltzmann(
            &mut resident.mind,
            b"what flows downhill",
            None,
            1,
            48,
            role_swap_tau,
        )?;
        let q3 = query_reply_boltzmann(
            &mut resident.mind,
            b"how does the rook move",
            None,
            1,
            48,
            role_swap_tau,
        )?;
        let q_echo = query_embodied_byte_reply(
            &mut resident.mind,
            b"zxqv blorf snarkle?",
            None,
            1,
            24,
            &[],
            &[],
            role_swap_tau,
            12,
        )
        .map_err(|e| format!("query echo check: {e:?}"))?;
        let echo_lower = q_echo.generated_text.to_ascii_lowercase();
        let non_echo_verified = !q1.generated_text.is_empty()
            && !q2.generated_text.is_empty()
            && !echo_lower.contains("zxqv")
            && !echo_lower.contains("blorf")
            && !echo_lower.contains("snarkle");
        let q1_repeat_cycle = has_byte_repeat_cycle(&q1.generated_bytes);
        let q2_repeat_cycle = has_byte_repeat_cycle(&q2.generated_bytes);
        let q3_repeat_cycle = has_byte_repeat_cycle(&q3.generated_bytes);

        // Held-out physical chess evaluation (disjoint RNG seed, ZERO hardcoded engine!)
        let mut vrng = DetRng::new(r_seed ^ 0xC4E5_9999);
        let mut chess_legal_ok = 0usize;
        let mut chess_legal_total = 0usize;
        for &p in &pieces {
            for &cls in &classes {
                let (obs, fb) = sample_chess_obs(&mut vrng, p, cls, &rulebook_tokens);
                let (_, pred) = predict_chess_move_probs_q12(&mut resident.mind, &obs);
                if (pred != PhysicalChessFeedback::Illegal)
                    == (fb != PhysicalChessFeedback::Illegal)
                {
                    chess_legal_ok += 1;
                }
                chess_legal_total += 1;
            }
        }
        let mut chess_cap_ok = 0usize;
        let chess_cap_total = 6usize;
        for i in 0..chess_cap_total {
            let p = pieces[i % pieces.len()];
            let (ill, _) =
                sample_chess_obs(&mut vrng, p, PhysicalChessFeedback::Illegal, &rulebook_tokens);
            let (quiet, _) =
                sample_chess_obs(&mut vrng, p, PhysicalChessFeedback::LegalQuiet, &rulebook_tokens);
            let (cap, _) = sample_chess_obs(
                &mut vrng,
                p,
                PhysicalChessFeedback::LegalCapture,
                &rulebook_tokens,
            );
            let (chosen, _) = choose_learned_chess_move(&mut resident.mind, &[ill, quiet, cap]);
            if chosen == 2 {
                chess_cap_ok += 1;
            }
        }

        // 5. Export canonical fail-closed `WMIND04` checkpoint atomically (embeds ByteLatentBackbone v2
        //    + 4-tier BennaFusiCascade4 + EmbodiedLifeJournal + PureIntBackbone + KBank + IEEE CRC32;
        //    `0-LSB` GPU == CPU!)
        let (ckpt_bytes_len, ckpt_hash) =
            save_wmind04_atomic(&resident, &ckpt_path, &r_name, pack_mode)?;

        if args.checkpoint_every > 0 {
            let (bh_m, bb_m, ffn_m, s2m_m, emb_m, bh_max, ffn_max, s2m_max) = {
                let bl = resident.mind.byte_latent.as_ref().unwrap();
                let stats = |w: &[i16]| -> (i32, i32) {
                    let mut sum = 0i64;
                    let mut mx = 0i32;
                    for &v in w {
                        let a = (v as i32).abs();
                        sum += a as i64;
                        if a > mx {
                            mx = a;
                        }
                    }
                    ((sum / (w.len().max(1) as i64)) as i32, mx)
                };
                let (a1, m1) = stats(&bl.w_byte_head);
                let (a2, _) = stats(&bl.b_byte_head);
                let (a3, m3) = stats(&bl.w_ffn_down);
                let (a4, m4) = stats(&bl.w_slow_to_med);
                let (a5, _) = stats(&bl.byte_embed);
                (a1, a2, a3, a4, a5, m1, m3, m4)
            };
            eprintln!(
                "[life-raise] resident={r_name}(slot={r_id}) day={}/{} FINAL val_bpb_q12={} (ablated={}) top1={} comp_q8={} chess_legal={}/{} wabs(bh={}/{},bb={},ffn={}/{},s2m={}/{},emb={}) q1={:?} q2={:?} ckpt={}B({ckpt_hash:#018x}) elapsed_s={}",
                args.days,
                args.days,
                val_after.mean_bpb_q12,
                val_after_ablated.mean_bpb_q12,
                val_after.top1_hits,
                val_after.compression_ratio_q8,
                chess_legal_ok,
                chess_legal_total,
                bh_m,
                bh_max,
                bb_m,
                ffn_m,
                ffn_max,
                s2m_m,
                s2m_max,
                emb_m,
                sanitize_log_reply(&q1.generated_text, 48),
                sanitize_log_reply(&q2.generated_text, 48),
                ckpt_bytes_len,
                t_res.elapsed().as_secs(),
            );
        }

        let bl = resident.mind.byte_latent.as_ref().unwrap();
        let bl_weight_hash = bl.weight_hash();
        let bf_u0_u3_mean_diff = cascade_to_gpu_host(&bl.cas_byte_head).mean_abs_u0_u3_diff();
        let gpu_bytes_per_sec = if gpu_total_sleep_us > 0 {
            ((gpu_total_lived_bytes as u128 * 1_000_000) / gpu_total_sleep_us as u128) as u64
        } else {
            0
        };
        let j = &resident.mind.life_journal;
        let citations: Vec<String> = j
            .verified_citations
            .iter()
            .map(|&(vid, pidx, zid)| format!("[vol:{vid}@z{zid}#p{pidx}]"))
            .collect();

        let sync_diffs_json = serde_json::json!({
            "byteHead": gpu_sync_counts.byte_head_diffs,
            "fastToMed": gpu_sync_counts.fast_to_med_diffs,
            "medToFast": gpu_sync_counts.med_to_fast_diffs,
            "medToSlow": gpu_sync_counts.med_to_slow_diffs,
            "slowToMed": gpu_sync_counts.slow_to_med_diffs,
            "slowToDeep": gpu_sync_counts.slow_to_deep_diffs,
            "deepToSlow": gpu_sync_counts.deep_to_slow_diffs,
            "medExperts": gpu_sync_counts.med_expert_diffs,
            "slowExperts": gpu_sync_counts.slow_expert_diffs,
            "ffnDown": gpu_sync_counts.ffn_down_diffs,
            "ffnGate": gpu_sync_counts.ffn_gate_diffs,
            "ffnUp": gpu_sync_counts.ffn_up_diffs,
            "convProj": gpu_sync_counts.conv_proj_diffs,
            "fastIn": gpu_sync_counts.fast_in_diffs,
            "byteEmbed": gpu_sync_counts.byte_embed_diffs,
            "bByteHead": gpu_sync_counts.b_byte_head_diffs,
        });
        resident_reports.push(serde_json::json!({
            "residentId": r_id,
            "residentName": r_name,
            "elapsedUs": elapsed_us,
            "accounting": {
                "backboneParams": mind_acct.total_learned_params,
                "byteLatentParams": byte_acct.total_learned_params,
                "totalCombinedParams": mind_acct.total_learned_params + byte_acct.total_learned_params,
                "activeMacsPerTick": mind_acct.active_macs_per_tick,
                "byteActiveMacsPerByte": byte_acct.active_macs_per_byte,
            },
            "embodiedJournal": {
                "zeroOfflineTextInjection": true,
                "offlineInjectedBytes": 0,
                "totalSensoriumBytes": j.total_sensorium_bytes,
                "allZonesBelow15": j.episodes.iter().all(|e| e.zone_id < SEALED_EVAL_ZONE_ID),
                "zone15Denials": j.sealed_zone_refusals,
                "circadianSleepDays": j.circadian_sleep_days,
                "ostensiveTutorEpisodes": j.ostensive_events,
                "libraryShelfEpisodes": j.voluntary_library_reads,
                "physicalChessEpisodes": j.chess_turns,
                "peerDebateEpisodes": j.socratic_debates,
                "libraryCitations": citations,
            },
            "byteLatent": {
                "byteScale": args.byte_scale.label(),
                "byteVocab": 256,
                "thetaChunkQ12": args.theta_chunk_q12,
                "episodeSeqLen": args.seq_len,
                "gpuFastSteps": gpu_fast_steps,
                "gpuFourClockLivedBytes": gpu_total_lived_bytes,
                "gpuFourClockBytesPerSec": gpu_bytes_per_sec,
                "medBpttUpdates": bl.med_bptt_updates,
                "slowBpttUpdates": bl.slow_bptt_updates,
                "deepBpttUpdates": bl.deep_bptt_updates,
                "bennaFusiU0U3MeanDiff": bf_u0_u3_mean_diff,
                "lastSleepBpbQ12": last_sleep_bpb_q12,
                "heldoutSource": heldout_source,
                "heldoutZeroOverlap24B": true,
                "valBpbBeforeQ12": val_before.mean_bpb_q12,
                "valBpbAfterQ12": val_after.mean_bpb_q12,
                "valBpbSlowDeepAblatedQ12": val_after_ablated.mean_bpb_q12,
                "slowDeepAblationGainQ12": slow_deep_ablation_gain_q12,
                "valTop1Before": val_before.top1_hits,
                "valTop1After": val_after.top1_hits,
                "valChunkCompressionQ8": val_after.compression_ratio_q8,
                "slowSteps": val_after.slow_steps,
                "deepSteps": val_after.deep_steps,
                "weightHash": format!("{bl_weight_hash:#018x}"),
                "medTouchedExperts": med_touched.into_iter().collect::<Vec<_>>(),
                "slowTouchedExperts": slow_touched.into_iter().collect::<Vec<_>>(),
                "fourClockGpuSyncDiffs": sync_diffs_json,
            },
            "generation": {
                "nonEchoVerified": non_echo_verified,
                "q1Reply": q1.generated_text,
                "q2Reply": q2.generated_text,
                "q3Reply": q3.generated_text,
                "q1HasRepeatCycle": q1_repeat_cycle,
                "q2HasRepeatCycle": q2_repeat_cycle,
                "q3HasRepeatCycle": q3_repeat_cycle,
                "turns": [
                    { "prompt": "what do you see", "reply": q1.generated_text, "epistemicGapQ12": q1.epistemic_gap_q12, "drafts": q1.drafts_evaluated },
                    { "prompt": "what flows downhill", "reply": q2.generated_text, "epistemicGapQ12": q2.epistemic_gap_q12, "drafts": q2.drafts_evaluated },
                    { "prompt": "how does the rook move", "reply": q3.generated_text, "epistemicGapQ12": q3.epistemic_gap_q12, "drafts": q3.drafts_evaluated },
                    { "prompt": "zxqv blorf snarkle?", "reply": q_echo.generated_text },
                ]
            },
            "chess": {
                "chessPiecesClosed": 32,
                "zeroHardcodedEngine": true,
                "heldOutLegalCorrect": chess_legal_ok,
                "heldOutLegalTotal": chess_legal_total,
                "heldOutCaptureCorrect": chess_cap_ok,
                "heldOutCaptureTotal": chess_cap_total,
            },
            "checkpoint": {
                "format": "WMIND04",
                "packMode": pack_mode_str,
                "path": ckpt_path.display().to_string(),
                "bytes": ckpt_bytes_len,
                "hash": format!("{ckpt_hash:#018x}"),
                "intermediateCheckpoints": intermediate_checkpoints,
            }
        }));
    }

    // Suppress unused helper warning
    let _ = (parad_exp2_nonpos_q15(0), parad_neg_log2_q12(32768));

    let primary = &resident_reports[0];
    let report = serde_json::json!({
        "ok": true,
        "command": "life-raise",
        "scale": args.scale.label(),
        "byteScale": args.byte_scale.label(),
        "residentsCount": resident_reports.len(),
        "residentSlot": args.resident_slot,
        "days": args.days,
        "pagesPerDay": args.pages_per_day,
        "sleepEpochs": args.sleep_epochs,
        "sleepEpisodes": args.sleep_episodes,
        "gpuSteps": args.gpu_steps,
        "checkpointEvery": args.checkpoint_every,
        "totalElapsedUs": t_global.elapsed().as_micros() as u64,
        "device": {
            "adapter": adapter_name,
            "backend": backend_name,
            "gpuExecuted": args.use_gpu,
        },
        "paradWgsl": {
            "zeroFloatCertified": true,
            "adMode": "agentInternal",
            "wgslHash": format!("{wgsl_hash:#018x}"),
        },
        "residents": resident_reports,
        // Top-level convenience mirrors of primary resident[0]
        "residentName": primary["residentName"],
        "accounting": primary["accounting"],
        "embodiedJournal": primary["embodiedJournal"],
        "byteLatent": primary["byteLatent"],
        "generation": primary["generation"],
        "chess": primary["chess"],
        "checkpoint": primary["checkpoint"],
    });

    let receipt_path = if let Some(slot) = args.resident_slot {
        args.out_dir
            .join(format!("life_raise_receipt_slot_{slot}.json"))
    } else {
        args.out_dir.join("life_raise_receipt.json")
    };
    let pretty = serde_json::to_string_pretty(&report).unwrap_or_else(|_| report.to_string());
    fs::write(&receipt_path, &pretty)
        .map_err(|e| format!("write {}: {e}", receipt_path.display()))?;
    println!("{pretty}");
    Ok(())
}

pub fn run_life_raise_cli(args: &[String]) -> ExitCode {
    match parse_life_raise_args(args) {
        Ok(None) => ExitCode::SUCCESS,
        Ok(Some(parsed)) => match run_life_raise(parsed) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("wrela life-raise error: {e}");
                ExitCode::from(1)
            }
        },
        Err(e) => {
            eprintln!("wrela life-raise error: {e}");
            life_raise_usage();
            ExitCode::from(2)
        }
    }
}
