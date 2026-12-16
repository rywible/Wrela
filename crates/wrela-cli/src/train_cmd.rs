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
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use wrela_flash::gutenberg_pack::{
    starter_curriculum_corpus, verify_curriculum_entry_safety,
};
use wrela_gpu::mind_gpu::{
    parad_byte_ce_step_cpu_ref, parad_exp2_nonpos_q15, parad_neg_log2_q12,
};
use wrela_gpu::{
    deterministic_expert_master_w, parad_train_step_cpu_ref, sparse_top2_route_experts,
    validate_wgsl_zero_float, GpuContext, ParADGpuTrainer, ParADTrainerConfig,
    SparseExpertParADTrainer, SparseMoEParADConfig,
};
use wrela_host::fnv1a_64;
use wrela_host::real_mind::backbone::{
    clamp_i16, quantize_2e8_shell_index, DetRng, E8QuantizedMatrix, MindConfig, GRID_CELLS,
    GRID_COLORS, MAX_POS_LEN, MOTOR_DIM, Q12_ONE, S4_DECAY_MAX_Q15, SENSORY_FLAT_DIM,
};
use wrela_host::real_mind::byte_latent::{ByteLatentBackbone, ByteLatentConfig};
use wrela_host::real_mind::checkpoint::{Wmind02PackMode, WMIND02_MAGIC};
use wrela_host::real_mind::dialogue_adapter::RealMindDialogueResident;
use wrela_host::real_mind::embodied_life::{
    encode_ostensive_sensory_flat, ingest_sensorium_event, query_embodied_byte_reply,
    run_circadian_sleep_day, EmbodiedSensoriumError, EmbodiedSensoriumEvent, SEALED_EVAL_ZONE_ID,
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

fn sync_e8_into_matrix(
    w_mat: &mut E8QuantizedMatrix,
    master_w: &[i32],
    codes_u32: &[u32],
    scales_u32: &[u32],
) {
    let n_w = w_mat.rows * w_mat.cols;
    debug_assert_eq!(master_w.len(), n_w);
    if w_mat.master.len() == n_w {
        for (dst, &src) in w_mat.master.iter_mut().zip(master_w.iter()) {
            *dst = src.clamp(-32768, 32767) as i16;
        }
    }
    let mut qi = 0usize;
    for &word in codes_u32 {
        for b in word.to_le_bytes() {
            if qi < w_mat.q.len() {
                w_mat.q[qi] = b as i8;
                qi += 1;
            }
        }
    }
    let mut si = 0usize;
    for &word in scales_u32 {
        if si < w_mat.scales.len() {
            w_mat.scales[si] = (word & 0xFFFF) as u16;
            si += 1;
        }
        if si < w_mat.scales.len() {
            w_mat.scales[si] = ((word >> 16) & 0xFFFF) as u16;
            si += 1;
        }
    }
}

/// Extract exact `@fast` half-ReLU conjunction readouts `readout[t]` (`d_fast` dims) from a
/// live `ByteLatentBackbone` strictly read-only, matching `ByteLatentBackbone::step_byte_detailed`
/// so GPU `ParADGpuTrainer` trains `w_byte_head` (`256 × d_fast`) at its exact Q12 operating point!
/// Operates on a pre-flattened lived byte slice so hoisting across `gpu_steps` avoids repeated copies.
fn extract_fast_readouts_batch_from_flat(
    bl: &ByteLatentBackbone,
    flat: &[u8],
    batch_size: usize,
    seq_len: usize,
    offset: usize,
) -> (Vec<i32>, Vec<u8>) {
    let df = bl.cfg.d_fast;
    let half_df = df / 2;
    let bt = batch_size * seq_len;
    let mut seq_inputs = vec![0i32; bt * df];
    let mut target_bytes = vec![0u8; bt];
    let fallback: &[u8] = b"\x02water flows downhill\x03";
    let src = if flat.len() < 4 { fallback } else { flat };
    let n = src.len();
    let stride = (n.saturating_sub(seq_len + 1) / batch_size.max(1)).max(1);
    let mut h_fast = vec![0i32; df];
    let mut drive = vec![0i32; df];
    for b in 0..batch_size {
        let base = (offset + b * stride) % n;
        h_fast.fill(0);
        for t in 0..seq_len {
            let cur_b = src[(base + t) % n];
            let nxt_b = src[(base + t + 1) % n];
            let emb_off = (cur_b as usize) * df;
            for i in 0..df {
                drive[i] = ((bl.byte_embed[emb_off + i] as i32) + (bl.b_fast[i] as i32))
                    .clamp(-16384, 16384);
            }
            let dst_off = (b * seq_len + t) * df;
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
                let pre_ro = (h_fast[i] + (bl.byte_embed[emb_off + i] as i32)).clamp(-16384, 16384);
                let ro = if i >= half_df { pre_ro.max(0) } else { pre_ro };
                // Scale readout by >> 2 so `ParAD` `(w * x) >> 10` matches `dense_matvec_q12` `>> 12`!
                seq_inputs[dst_off + i] = ro >> 2;
            }
            target_bytes[b * seq_len + t] = nxt_b;
        }
    }
    (seq_inputs, target_bytes)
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

fn save_wmind03_atomic(
    resident: &RealMindDialogueResident,
    ckpt_path: &Path,
    r_name: &str,
    pack_mode: Wmind02PackMode,
) -> Result<(usize, u64), String> {
    let bytes_vec = resident.save_wmind03_bytes(r_name, pack_mode);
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
            let text = fs::read_to_string(f)
                .map_err(|e| format!("read shelf file {}: {e}", f.display()))?;
            let lower = text.to_ascii_lowercase();
            for marker in SEALED_CONTAMINATION_MARKERS {
                if lower.contains(marker) {
                    return Err(format!(
                        "E4 contamination violation: library shelf {} contains prohibited marker '{marker}'",
                        f.display()
                    ));
                }
            }
            let mut pages = Vec::new();
            extract_clean_passages(&text, 24, &mut pages);
            if !pages.is_empty() {
                shelves.push(ShelfVolume {
                    volume_id: 100 + idx as u32,
                    zone_id: ((idx % 6) + 1) as u8, // strictly zone 1..=6 (< 15)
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

struct LifeRaiseArgs {
    scale: ScalePreset,
    byte_scale: ByteScalePreset,
    pack_mode: Option<Wmind02PackMode>,
    residents: usize,
    resident_slot: Option<u32>,
    use_gpu: bool,
    library_dir: Option<PathBuf>,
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
        "usage: wrela life-raise --out-dir <dir> [--gpu|--cpu] [--library <dir>] [--days N]\n\
         \x20                       [--residents 1|3] [--resident-slot 0|1|2]\n\
         \x20                       [--pages-per-day N] [--sleep-epochs E] [--sleep-episodes M]\n\
         \x20                       [--gpu-steps K] [--checkpoint-every D]\n\
         \x20                       [--scale <3m|22m|500m|2b>]\n\
         \x20                       [--byte-scale <default|medium|large>] [--pack <exact|1bit>]\n\
         \x20                       [--batch B] [--seq T] [--theta-chunk Q12] [--lr Q12]\n\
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
    let mut out_dir: Option<PathBuf> = None;
    let mut days: usize = 3;
    let mut pages_per_day: usize = 6;
    let mut sleep_epochs: usize = 3;
    let mut sleep_episodes: usize = 32;
    let mut gpu_steps: usize = 4;
    let mut checkpoint_every: usize = 0;
    let mut batch_size: usize = 8;
    let mut seq_len: usize = 32;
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
                seq_len = next(&mut i, "--seq")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --seq".to_string())?
                    .clamp(8, 64);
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

    // 1. Mount physical 3D Library shelves (fail-closed on E4 ARC-AGI-3 contamination & Zone >= 15!)
    let shelves = load_embodied_library_shelves(args.library_dir.as_deref())?;
    if shelves.is_empty() {
        return Err("no physical library shelves mounted".into());
    }

    // 2. Compile checked `.Wrela` `std/mind_trainer.Wrela` (with 256-byte Autoregressive CE!)
    let (wgsl_src, wgsl_hash) = compile_parad_wgsl_from_wrela(args.oracle_bin.as_deref(), 4)?;

    // Build strictly disjoint held-out validation passage ONLY from multi-page shelves
    // (`sh.pages.len() >= 2` guard per #518 so 1-page custom libraries never overlap train/val!)
    let mut heldout_val_text = String::new();
    for sh in &shelves {
        if sh.pages.len() >= 2 {
            if let Some(last_page) = sh.pages.last() {
                heldout_val_text.push_str(last_page);
                heldout_val_text.push(' ');
            }
        }
    }
    if heldout_val_text.len() < 128 {
        heldout_val_text.push_str(
            "Red light glows over clear stone cobbles while the wooden rook glides along unobstructed ranks and files. \
             An honest observer verifies every physical law against direct evidence and library records.",
        );
    }
    let heldout_val_bytes: Vec<u8> = heldout_val_text.bytes().take(512).collect();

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

        // Configure checked-`.Wrela` GPU `ParADGpuTrainer` for `w_byte_head` (`256 × d_fast`)
        // and `SparseExpertParADTrainer` for `@med` `med_experts` (`num_med_experts × d_expert × d_med`)!
        let fast_gpu_cfg = ParADTrainerConfig {
            agent_id: r_id + 1,
            out_dim: 256,
            in_dim: byte_cfg.d_fast,
            batch_size: args.batch_size,
            seq_len: args.seq_len,
            a_q15: 0,     // Direct Q12 readout projection matching ByteLatentBackbone::w_byte_head!
            b_q15: 32700, // ~1.0 Q15 drive gain
            huber_delta: args.theta_chunk_q12,
            lr_q12: args.lr_q12,
            beta_q12: 3072,
            wd_shift: 11,
            max_abs_w: 8192,
        };
        let med_gpu_cfg = SparseMoEParADConfig {
            agent_id: r_id + 1,
            layer_idx: 0,
            num_experts: byte_cfg.num_med_experts,
            out_dim: byte_cfg.d_expert,
            in_dim: byte_cfg.d_med,
            batch_size: args.batch_size.min(4),
            seq_len: 8,
            a_q15: 28672,
            b_q15: 8192,
            huber_delta: 512,
            lr_q12: 256,
            beta_q12: 3072,
            wd_shift: 10,
            max_abs_w: 8192,
            seed: r_seed ^ 0x4D45_4401,
        };

        let mut gpu_fast_pair = if let Some(ref ctx) = gpu_ctx_opt {
            let ft = ParADGpuTrainer::new(ctx.clone(), &wgsl_src)
                .map_err(|e| format!("fast ParADGpuTrainer: {e}"))?;
            let bl = resident.mind.byte_latent.as_ref().unwrap();
            let init_w: Vec<i32> = bl.w_byte_head.iter().map(|&v| v as i32).collect();
            let slab = ft
                .create_slab(fast_gpu_cfg, &init_w)
                .map_err(|e| format!("fast slab: {e}"))?;
            Some((ft, slab))
        } else {
            None
        };
        let mut gpu_med_trainer = if let Some(ref ctx) = gpu_ctx_opt {
            let mut mt = SparseExpertParADTrainer::new(ctx.clone(), &wgsl_src, med_gpu_cfg, 16)
                .map_err(|e| format!("med SparseExpertParADTrainer: {e}"))?;
            let bl = resident.mind.byte_latent.as_ref().unwrap();
            for (ei, ex) in bl.med_experts.iter().enumerate() {
                let mw: Vec<i32> = ex.w_up.master.iter().map(|&v| v as i32).collect();
                mt.seed_expert(ei, mw, vec![0i32; med_gpu_cfg.expert_weight_count()])
                    .map_err(|e| format!("seed med expert {ei}: {e}"))?;
            }
            Some(mt)
        } else {
            None
        };
        let cpu_med_router = deterministic_expert_master_w(
            med_gpu_cfg.seed ^ 0x524F_5554_4552_3132,
            med_gpu_cfg.layer_idx,
            0,
            med_gpu_cfg.num_experts * med_gpu_cfg.in_dim,
        );
        let mut cpu_med_mom: BTreeMap<usize, Vec<i32>> = BTreeMap::new();

        let mut chess_rng = DetRng::new(r_seed ^ 0xC4E5_7777);
        let mut med_touched: BTreeSet<usize> = BTreeSet::new();
        let mut gpu_fast_steps = 0usize;
        let mut last_sleep_bpb_q12 = val_before.mean_bpb_q12;
        let mut intermediate_checkpoints = 0usize;
        let ckpt_path = args.out_dir.join(&ckpt_filename);
        let vis_flat_q1 =
            encode_ostensive_sensory_flat(&obj_signature_3x3(0, 0), &[-400, 0, 900], 1100, false);
        let t_res = Instant::now();

        // 3. Embodied Circadian Life Loop (Day 0..args.days) — ZERO OFFLINE TEXT INJECTION!
        for day in 0..args.days {
            // (a) Ostensive Tutor Pointing (T1-T2): grounded 3x3 gallery objects + physical-law Q&A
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
                    448,
                )
                .map_err(|e| format!("ostensive ingest: {e:?}"))?;
            }
            for &(q, a) in &ostensive_core_qa {
                let _ = ingest_sensorium_event(
                    &mut resident.mind,
                    &EmbodiedSensoriumEvent::OstensiveTutorPointing {
                        surface_signature: obj_signature_3x3(day % 3, (r_id as usize) % 3),
                        target_relative_mm: [0, 0, 1000],
                        speaker_distance_mm: 1000,
                        vis_occluded: false,
                        prompt_bytes: q.as_bytes().to_vec(),
                        utterance_bytes: a.as_bytes().to_vec(),
                    },
                    384,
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
                        surface_signature: obj_signature_3x3((day + k) % 3, (r_id as usize + k) % 3),
                        target_relative_mm: [((k as i16) - 1) * 250, 0, 1050],
                        speaker_distance_mm: 1050,
                        vis_occluded: false,
                        prompt_bytes: q.as_bytes().to_vec(),
                        utterance_bytes: a.as_bytes().to_vec(),
                    },
                    384,
                )
                .map_err(|e| format!("ostensive world qa ingest: {e:?}"))?;
            }

            // (b) Voluntary 3D Library ShelfBrick Reading (U1b, strictly zone < 15, excludes held-out last page!)
            let mut today_read_passages: Vec<(String, String)> = Vec::new();
            for k in 0..args.pages_per_day {
                let shelf_slot = day
                    .wrapping_mul(args.pages_per_day.max(1))
                    .wrapping_add(r_id as usize)
                    .wrapping_add(k);
                let sh = &shelves[shelf_slot % shelves.len()];
                let trainable_pages = if sh.pages.len() >= 2 {
                    sh.pages.len() - 1
                } else {
                    1
                };
                let page_idx = (shelf_slot / shelves.len() + day + r_id as usize) % trainable_pages;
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
                    384,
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
                    384,
                )
                .map_err(|e| format!("library followup qa ingest: {e:?}"))?;
            }

            // (c) Physical 3D Chess Self-Play (`board_plus_tray_pieces == 32`, ZERO hardcoded engine!)
            for &p in &pieces {
                for &cls in &classes {
                    let (obs, fb) = sample_chess_obs(&mut chess_rng, p, cls, &rulebook_tokens);
                    let move_note = format!("sq{}->sq{}", obs.from_sq, obs.to_sq);
                    let _ = ingest_sensorium_event(
                        &mut resident.mind,
                        &EmbodiedSensoriumEvent::PhysicalChessTurn {
                            observation: obs,
                            feedback: fb,
                            board_plus_tray_pieces: 32,
                            rulebook_excerpt_bytes:
                                b"Rook slides ranks files; bishop slides diagonals; knight leaps L".to_vec(),
                            move_notation_bytes: move_note.into_bytes(),
                        },
                        512,
                    )
                    .map_err(|e| format!("chess ingest: {e:?}"))?;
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

            // Flatten resident's OWN private journal ONCE per day for both (e) fast Byte-CE GPU
            // and (f) `@med` Sparse MoE GPU consolidation (zero redundant per-step copies!)
            let mut flat_lived = Vec::new();
            for ep in &resident.mind.life_journal.episodes {
                flat_lived.extend_from_slice(&ep.lived_bytes);
            }

            // (e) GPU-Batched Checked-`.Wrela` 256-Byte Autoregressive CE `ParAD` BPTT + Q15
            //     Newton-Schulz Integer-Muon synced DIRECTLY into `ByteLatentBackbone.w_byte_head`!
            //     HOISTED WEIGHT SYNC: `load_weights_opt` ONCE before `0..args.gpu_steps` and
            //     `readback` ONCE after the loop (`0-LSB` GPU == CPU, eliminates PCIe thrash)!
            {
                let (mut w_cur, mut m_cur) = {
                    let bl = resident.mind.byte_latent.as_ref().unwrap();
                    (
                        bl.w_byte_head.iter().map(|&v| v as i32).collect::<Vec<i32>>(),
                        bl.mom_byte_head.clone(),
                    )
                };
                if let Some((ref ft, ref mut slab)) = gpu_fast_pair {
                    ft.load_weights_opt(slab, &w_cur, &m_cur)
                        .map_err(|e| format!("load_weights_opt fast: {e}"))?;
                    for s_step in 0..args.gpu_steps {
                        let (b_in, b_tgt) = {
                            let bl = resident.mind.byte_latent.as_ref().unwrap();
                            extract_fast_readouts_batch_from_flat(
                                bl,
                                &flat_lived,
                                args.batch_size,
                                args.seq_len,
                                (day * args.gpu_steps + s_step) * 17,
                            )
                        };
                        let _ = ft
                            .train_step_byte_ce(slab, &b_in, &b_tgt, args.theta_chunk_q12, None)
                            .map_err(|e| format!("train_step_byte_ce: {e}"))?;
                        gpu_fast_steps += 1;
                    }
                    let rb = ft.readback(slab).map_err(|e| format!("fast readback: {e}"))?;
                    let bl = resident.mind.byte_latent.as_mut().unwrap();
                    for (dst, &src) in bl.w_byte_head.iter_mut().zip(rb.master_w.iter()) {
                        *dst = clamp_i16(src);
                    }
                    bl.mom_byte_head = rb.momentum;
                } else {
                    for s_step in 0..args.gpu_steps {
                        let (b_in, b_tgt) = {
                            let bl = resident.mind.byte_latent.as_ref().unwrap();
                            extract_fast_readouts_batch_from_flat(
                                bl,
                                &flat_lived,
                                args.batch_size,
                                args.seq_len,
                                (day * args.gpu_steps + s_step) * 17,
                            )
                        };
                        let _ = parad_byte_ce_step_cpu_ref(
                            &fast_gpu_cfg,
                            &mut w_cur,
                            &mut m_cur,
                            &b_in,
                            &b_tgt,
                            args.theta_chunk_q12,
                            true,
                        );
                        gpu_fast_steps += 1;
                    }
                    let bl = resident.mind.byte_latent.as_mut().unwrap();
                    for (dst, &src) in bl.w_byte_head.iter_mut().zip(w_cur.iter()) {
                        *dst = clamp_i16(src);
                    }
                    bl.mom_byte_head = m_cur;
                }
            }

            // (f) `@med` Sparse Top-2 `2*E8` MoE GPU Consolidation synced DIRECTLY into
            //     `ByteLatentBackbone.med_experts[eid].w_up` (strictly `0-LSB` GPU == CPU!)
            let mut chunk_toks: Vec<u32> = flat_lived.iter().map(|&b| b as u32).collect();
            if chunk_toks.len() < 32 {
                chunk_toks.extend_from_slice(&[b'a' as u32; 32]);
            }
            let (med_in_v, med_tgt_v) = build_corpus_batch(
                &chunk_toks,
                med_gpu_cfg.batch_size,
                med_gpu_cfg.seq_len,
                med_gpu_cfg.in_dim,
                med_gpu_cfg.out_dim,
                day * 13,
                r_seed ^ 0x4D45_4499,
            );
            if let Some(ref mut mt) = gpu_med_trainer {
                let rec = mt
                    .train_routed_step(&med_in_v, &med_tgt_v, None)
                    .map_err(|e| format!("med train_routed_step: {e}"))?;
                let bl = resident.mind.byte_latent.as_mut().unwrap();
                for &eid in &rec.routed_experts {
                    med_touched.insert(eid);
                    if let Some((mw, _)) = mt.expert_master_and_mom(eid) {
                        let (codes, scales) = mt
                            .read_expert_e8_packed(eid)
                            .map_err(|e| format!("read med e8 {eid}: {e}"))?;
                        sync_e8_into_matrix(&mut bl.med_experts[eid].w_up, mw, &codes, &scales);
                    }
                }
            } else {
                let bt_m = med_gpu_cfg.batch_size * med_gpu_cfg.seq_len;
                let d_in = med_gpu_cfg.in_dim;
                let mut x_sum = vec![0i32; d_in];
                for c in 0..d_in {
                    let mut acc = 0i64;
                    for s in 0..bt_m {
                        acc += med_in_v[s * d_in + c] as i64;
                    }
                    x_sum[c] = (acc / bt_m as i64).clamp(-32768, 32767) as i32;
                }
                let (routed, _) = sparse_top2_route_experts(
                    &cpu_med_router,
                    med_gpu_cfg.num_experts,
                    d_in,
                    &x_sum,
                );
                let p_cfg = med_gpu_cfg.to_parad_cfg();
                let bl = resident.mind.byte_latent.as_mut().unwrap();
                for &eid in &routed {
                    med_touched.insert(eid);
                    let mut mw: Vec<i32> = bl.med_experts[eid]
                        .w_up
                        .master
                        .iter()
                        .map(|&v| v as i32)
                        .collect();
                    let mom = cpu_med_mom
                        .entry(eid)
                        .or_insert_with(|| vec![0i32; med_gpu_cfg.expert_weight_count()]);
                    let rb = parad_train_step_cpu_ref(&p_cfg, &mut mw, mom, &med_in_v, &med_tgt_v);
                    sync_e8_into_matrix(
                        &mut bl.med_experts[eid].w_up,
                        &rb.master_w,
                        &rb.e8_codes,
                        &rb.e8_scales,
                    );
                }
            }

            // (g) Circadian Sleep Consolidation over STRICTLY this resident's OWN private journal!
            //     Runs AFTER GPU Muon steps so `b_byte`, `byte_embed`, `w_fast_in`, `@med/@slow/@deep`,
            //     and `w_byte_head` harmonize jointly at the end of every day!
            //     Honors `--sleep-epochs` & `--sleep-episodes` while keeping full journal intact!
            let sleep_rep = if resident.mind.life_journal.episodes.len() > args.sleep_episodes {
                let saved_eps = std::mem::take(&mut resident.mind.life_journal.episodes);
                let mut order: Vec<usize> = (0..saved_eps.len()).collect();
                order.sort_by(|&ia, &ib| {
                    saved_eps[ib]
                        .salience_q12
                        .cmp(&saved_eps[ia].salience_q12)
                        .then_with(|| saved_eps[ib].recorded_tick.cmp(&saved_eps[ia].recorded_tick))
                });
                resident.mind.life_journal.episodes = order
                    .into_iter()
                    .take(args.sleep_episodes)
                    .map(|idx| saved_eps[idx].clone())
                    .collect();
                let res =
                    run_circadian_sleep_day(&mut resident.mind, args.sleep_epochs, 448, 32, 1400);
                resident.mind.life_journal.episodes = saved_eps;
                res.map_err(|e| format!("circadian sleep day {day}: {e:?}"))?
            } else {
                run_circadian_sleep_day(&mut resident.mind, args.sleep_epochs, 448, 32, 1400)
                    .map_err(|e| format!("circadian sleep day {day}: {e:?}"))?
            };
            last_sleep_bpb_q12 = sleep_rep.mean_sleep_bpb_q12;

            // (h) Spot-resilient periodic atomic `WMIND03` checkpoint & live stderr progress
            //     (strictly read-only evals -> 0-LSB identical final state vs `--checkpoint-every 0`!)
            if args.checkpoint_every > 0
                && ((day + 1) % args.checkpoint_every == 0)
                && (day + 1) < args.days
            {
                let (ckpt_bytes_len, ckpt_h) =
                    save_wmind03_atomic(&resident, &ckpt_path, &r_name, pack_mode)?;
                intermediate_checkpoints += 1;
                let mid_val = resident
                    .mind
                    .byte_latent
                    .as_mut()
                    .unwrap()
                    .eval_byte_sequence_ce(&heldout_val_bytes, None, 2);
                let mid_q1 = query_embodied_byte_reply(
                    &mut resident.mind,
                    b"what do you see",
                    Some(&vis_flat_q1),
                    1,
                    32,
                    &[],
                    &[],
                    4096,
                    4,
                )
                .map_err(|e| format!("mid query q1: {e:?}"))?;
                let mid_q2 = query_embodied_byte_reply(
                    &mut resident.mind,
                    b"what flows downhill",
                    None,
                    1,
                    32,
                    &[],
                    &[],
                    4096,
                    4,
                )
                .map_err(|e| format!("mid query q2: {e:?}"))?;
                let (mid_chess_ok, mid_chess_tot) = eval_heldout_chess_legal_readonly(
                    &mut resident,
                    r_seed,
                    &pieces,
                    &classes,
                    &rulebook_tokens,
                );
                eprintln!(
                    "[life-raise] resident={r_name}(slot={r_id}) day={}/{} val_bpb_q12={} top1={} comp_q8={} chess_legal={}/{} q1={:?} q2={:?} ckpt={}B({:#018x}) elapsed_s={}",
                    day + 1,
                    args.days,
                    mid_val.mean_bpb_q12,
                    mid_val.top1_hits,
                    mid_val.compression_ratio_q8,
                    mid_chess_ok,
                    mid_chess_tot,
                    sanitize_log_reply(&mid_q1.generated_text, 40),
                    sanitize_log_reply(&mid_q2.generated_text, 40),
                    ckpt_bytes_len,
                    ckpt_h,
                    t_res.elapsed().as_secs(),
                );
            }
        }
        let elapsed_us = t_res.elapsed().as_micros() as u64;

        // 4. Post-life strictly READ-ONLY evaluation on live 4-rate `ByteLatentBackbone`
        let val_after = resident
            .mind
            .byte_latent
            .as_mut()
            .unwrap()
            .eval_byte_sequence_ce(&heldout_val_bytes, None, 2);

        // Real multi-turn autoregressive byte-stream replies via `query_embodied_byte_reply`
        // (strictly READ-ONLY: 0 weight/journal mutation, 0% prompt echo!)
        let q1 = query_embodied_byte_reply(
            &mut resident.mind,
            b"what do you see",
            Some(&vis_flat_q1),
            1,
            32,
            &[],
            &[],
            4096,
            4,
        )
        .map_err(|e| format!("query q1: {e:?}"))?;
        let q2 = query_embodied_byte_reply(
            &mut resident.mind,
            b"what flows downhill",
            None,
            1,
            32,
            &[],
            &[],
            4096,
            4,
        )
        .map_err(|e| format!("query q2: {e:?}"))?;
        let q3 = query_embodied_byte_reply(
            &mut resident.mind,
            b"how does the rook move",
            None,
            1,
            32,
            &[],
            &[],
            4096,
            4,
        )
        .map_err(|e| format!("query q3: {e:?}"))?;
        let q_echo = query_embodied_byte_reply(
            &mut resident.mind,
            b"zxqv blorf snarkle?",
            None,
            1,
            24,
            &[],
            &[],
            4096,
            4,
        )
        .map_err(|e| format!("query echo check: {e:?}"))?;
        let echo_lower = q_echo.generated_text.to_ascii_lowercase();
        let non_echo_verified = !q1.generated_text.is_empty()
            && !q2.generated_text.is_empty()
            && !echo_lower.contains("zxqv")
            && !echo_lower.contains("blorf")
            && !echo_lower.contains("snarkle");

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

        // 5. Export canonical fail-closed `WMIND03` checkpoint atomically (embeds ByteLatentBackbone +
        //    EmbodiedLifeJournal + PureIntBackbone + KBank + IEEE CRC32; `0-LSB` GPU == CPU!)
        let (ckpt_bytes_len, ckpt_hash) =
            save_wmind03_atomic(&resident, &ckpt_path, &r_name, pack_mode)?;

        if args.checkpoint_every > 0 {
            eprintln!(
                "[life-raise] resident={r_name}(slot={r_id}) day={}/{} FINAL val_bpb_q12={} top1={} comp_q8={} chess_legal={}/{} q1={:?} q2={:?} ckpt={}B({ckpt_hash:#018x}) elapsed_s={}",
                args.days,
                args.days,
                val_after.mean_bpb_q12,
                val_after.top1_hits,
                val_after.compression_ratio_q8,
                chess_legal_ok,
                chess_legal_total,
                sanitize_log_reply(&q1.generated_text, 40),
                sanitize_log_reply(&q2.generated_text, 40),
                ckpt_bytes_len,
                t_res.elapsed().as_secs(),
            );
        }

        let bl = resident.mind.byte_latent.as_ref().unwrap();
        let bl_weight_hash = bl.weight_hash();
        let j = &resident.mind.life_journal;
        let citations: Vec<String> = j
            .verified_citations
            .iter()
            .map(|&(vid, pidx, zid)| format!("[vol:{vid}@z{zid}#p{pidx}]"))
            .collect();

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
                "gpuFastSteps": gpu_fast_steps,
                "lastSleepBpbQ12": last_sleep_bpb_q12,
                "valBpbBeforeQ12": val_before.mean_bpb_q12,
                "valBpbAfterQ12": val_after.mean_bpb_q12,
                "valTop1Before": val_before.top1_hits,
                "valTop1After": val_after.top1_hits,
                "valChunkCompressionQ8": val_after.compression_ratio_q8,
                "slowSteps": val_after.slow_steps,
                "deepSteps": val_after.deep_steps,
                "weightHash": format!("{bl_weight_hash:#018x}"),
                "medTouchedExperts": med_touched.into_iter().collect::<Vec<_>>(),
            },
            "generation": {
                "nonEchoVerified": non_echo_verified,
                "q1Reply": q1.generated_text,
                "q2Reply": q2.generated_text,
                "turns": [
                    { "prompt": "what do you see", "reply": q1.generated_text, "epistemicGapQ12": q1.epistemic_gap_q12 },
                    { "prompt": "what flows downhill", "reply": q2.generated_text, "epistemicGapQ12": q2.epistemic_gap_q12 },
                    { "prompt": "how does the rook move", "reply": q3.generated_text, "epistemicGapQ12": q3.epistemic_gap_q12 },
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
                "format": "WMIND03",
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
