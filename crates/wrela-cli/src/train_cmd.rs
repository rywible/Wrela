//! `wrela train` — Wrela-Authored Pure-Integer Batched GPU Sequence Trainer CLI
//!
//! Compiles checked `.Wrela` `cartridges/std/mind_trainer.Wrela` (`ADMode.agentInternal`)
//! via `wrela-oracle` into certified zero-float WGSL, trains sparse Top-2 `2*E8` MoE
//! expert slabs (`3m`, `22m`, `500m`, `2b`) on Apple M4 Metal / AMD RADV / NVIDIA Blackwell
//! Vulkan (or bit-exact `0-LSB` CPU reference), and exports atomic fail-closed checkpoints:
//! - `3m` / `22m`: full `WMIND01` (`RealMindDialogueResident::save_wmind_file`)
//! - `500m` / `2b`: compact `2*E8`-only streaming shard (`WSHRD02\0` + IEEE CRC32,
//!   zero dense `i16` masters on disk).
//!
//! ZERO floating-point arithmetic (`f32`/`f64`) anywhere in training, routing,
//! corpus tokenization, loss evaluation, or checkpoint serialization.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use wrela_flash::gutenberg_pack::{
    starter_curriculum_corpus, verify_curriculum_entry_safety,
};
use wrela_gpu::{
    deterministic_expert_master_w, parad_train_step_cpu_ref, sparse_top2_route_experts,
    validate_wgsl_zero_float, GpuContext, ParADTrainerConfig, SparseExpertParADTrainer,
    SparseMoEParADConfig,
};
use wrela_host::fnv1a_64;
use wrela_host::real_mind::backbone::MindConfig;
use wrela_host::real_mind::dialogue_adapter::RealMindDialogueResident;
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};

/// Pure-integer IEEE 802.3 CRC32 (poly `0xEDB88320`, zero floats, zero deps).
fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

/// Compact `2*E8`-only sparse shard checkpoint magic (zero dense `i16` masters on disk).
pub const WSHRD02_MAGIC: &[u8; 8] = b"WSHRD02\0";
const WSHRD02_VERSION: u32 = 2;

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

    /// Exact `#477`-locked `MindConfig` presets (aligned with `@real-mind` M13).
    fn mind_config(self, seed: u64) -> MindConfig {
        match self {
            Self::Scale3m => MindConfig::default_verified(seed),
            Self::Scale22m => MindConfig::scale_16m(seed),
            Self::Scale500m => MindConfig {
                d_model: 512,
                num_layers: 8,
                num_experts: 56,
                d_expert: 1024,
                vocab_size: 1024,
                mem_key_dim: 64,
                mem_slots: 4096,
                semantic_slots: 512,
                spatial_bases: 16,
                seed,
            },
            Self::Scale2b => MindConfig {
                d_model: 768,
                num_layers: 12,
                num_experts: 96,
                d_expert: 1024,
                vocab_size: 2048,
                mem_key_dim: 64,
                mem_slots: 4096,
                semantic_slots: 512,
                spatial_bases: 16,
                seed,
            },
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

/// Zero-allocation exact learned parameter & active MAC accounting matching `MindConfig`.
struct ScaleEstimate {
    moe_weights: u64,
    moe_scales: u64,
    total_learned_params: u64,
    active_macs_per_tick: u64,
    packed_1bit_mib: u64,
}

fn estimate_scale(cfg: &MindConfig) -> ScaleEstimate {
    let d = cfg.d_model as u64;
    let l = cfg.num_layers as u64;
    let e = cfg.num_experts as u64;
    let de = cfg.d_expert as u64;
    let v = cfg.vocab_size as u64;
    let moe_weights = l * e * 2 * d * de;
    let moe_scales = moe_weights / 8;
    let ssm_and_router = l * (4 * d * d + e * d + 2 * d);
    let lang = 2 * v * d;
    let total_learned_params = moe_weights + moe_scales + ssm_and_router + lang;
    let active_macs_per_tick = l * (2 * 2 * d * de + 4 * d * d + e * d) + lang;
    // 1 bit/weight (241-point 2*E8 shell) + u16 row scales + SSM/lang
    let packed_bytes = (moe_weights / 8) + (l * e * 2 * (d + de) * 2) + (ssm_and_router + lang) * 2;
    let packed_1bit_mib = packed_bytes.div_ceil(1024 * 1024);
    ScaleEstimate {
        moe_weights,
        moe_scales,
        total_learned_params,
        active_macs_per_tick,
        packed_1bit_mib,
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
}

fn train_usage() {
    eprintln!(
        "usage: wrela train --scale <3m|22m|500m|2b> --out <path.wmind> [options]\n\
         \n\
         options:\n\
         \x20 --scale <3m|22m|500m|2b>   Model scale preset (default: 3m)\n\
         \x20 --gpu                      Execute on physical GPU via checked .Wrela ParAD WGSL\n\
         \x20 --cpu                      Force exact 0-LSB CPU reference path\n\
         \x20 --corpus <dir>             Optional open-license text corpus directory\n\
         \x20 --out <path>               Output checkpoint path (.wmind or .wshrd)\n\
         \x20 --steps <N>                Number of batched ParAD training steps (default: 8)\n\
         \x20 --batch <B>                Batch size in 1..=256\n\
         \x20 --seq <T>                  Sequence length in 1..=64\n\
         \x20 --checkpoint-every <K>     Atomic periodic checkpoint cadence (default: 0 = final only)\n\
         \x20 --seed <S>                 Deterministic 64-bit integer seed (default: 42)\n\
         \x20 --lr <Q12>                 Integer Q12 learning rate (default: 256)\n\
         \x20 --oracle <BIN>             Explicit wrela-oracle binary path"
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
    }))
}

/// Fail-closed check rejecting any sealed ARC-AGI-3 / Zone-15 contamination marker
/// in external training corpus text.
const SEALED_CONTAMINATION_MARKERS: &[&str] = &[
    "arc-agi-3",
    "arc_agi_3",
    "arcprize.org/arc-agi-3",
    "zone-15-sealed",
];

fn collect_corpus_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir).map_err(|e| format!("read_dir {}: {e}", dir.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("dir entry: {e}"))?;
        paths.push(entry.path());
    }
    paths.sort();
    for p in paths {
        if p.is_dir() {
            collect_corpus_files(&p, out)?;
        } else if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
            let ext_l = ext.to_ascii_lowercase();
            if matches!(ext_l.as_str(), "txt" | "md" | "text" | "corpus") {
                out.push(p);
            }
        }
    }
    Ok(())
}

/// Deterministic pure-integer morpheme/word tokenizer producing token IDs in `0..vocab_size`.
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

/// Load open-license corpus tokens (either from `--corpus <dir>` or built-in
/// E4-verified `starter_curriculum_corpus()` excluding sealed Zone 15).
fn load_verified_corpus_tokens(
    corpus_dir: Option<&Path>,
    vocab_size: usize,
) -> Result<(Vec<u32>, usize, u64), String> {
    let mut tokens = Vec::new();
    let mut source_docs = 0usize;
    if let Some(dir) = corpus_dir {
        let mut files = Vec::new();
        collect_corpus_files(dir, &mut files)?;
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
            source_docs += 1;
        }
    } else {
        let starter = starter_curriculum_corpus();
        for item in &starter {
            // Strictly enforce license + SHA-256 + contamination safety; exclude sealed Zone 15!
            verify_curriculum_entry_safety(item)
                .map_err(|e| format!("curriculum safety check failed: {e:?}"))?;
            if item.volume.address.zone == 15 {
                continue;
            }
            for page in &item.volume.pages {
                tokenize_text_pure_int(page, vocab_size, &mut tokens);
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
    let mut digest_bytes = Vec::with_capacity(tokens.len() * 4);
    for &t in &tokens {
        digest_bytes.extend_from_slice(&t.to_le_bytes());
    }
    let corpus_hash = fnv1a_64(&digest_bytes);
    Ok((tokens, source_docs, corpus_hash))
}

/// Pure-integer deterministic embedding & sequence batch builder (`x_q12`, `y_target`)
/// from corpus token streams (zero floats).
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

/// Atomic temp-file + rename write of compact `WSHRD02\0` sparse `2*E8` expert shard
/// (ZERO dense `i16` masters on disk; trailing pure-int IEEE CRC32).
fn save_wshrd02_atomic(
    path: &Path,
    cfg: &MindConfig,
    layer_idx: u32,
    corpus_hash: u64,
    steps_trained: u64,
    experts: &[(usize, Vec<u32>, Vec<u32>)],
) -> Result<(usize, u64), String> {
    let mut buf = Vec::new();
    buf.extend_from_slice(WSHRD02_MAGIC);
    buf.extend_from_slice(&WSHRD02_VERSION.to_le_bytes());
    for v in [
        cfg.d_model as u32,
        cfg.num_layers as u32,
        cfg.num_experts as u32,
        cfg.d_expert as u32,
        cfg.vocab_size as u32,
        layer_idx,
        experts.len() as u32,
    ] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    buf.extend_from_slice(&cfg.seed.to_le_bytes());
    buf.extend_from_slice(&corpus_hash.to_le_bytes());
    buf.extend_from_slice(&steps_trained.to_le_bytes());
    for (exp_id, codes, scales) in experts {
        buf.extend_from_slice(&(*exp_id as u32).to_le_bytes());
        buf.extend_from_slice(&(codes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(scales.len() as u32).to_le_bytes());
        for &w in codes {
            buf.extend_from_slice(&w.to_le_bytes());
        }
        for &w in scales {
            buf.extend_from_slice(&w.to_le_bytes());
        }
    }
    let crc = crc32_ieee(&buf);
    buf.extend_from_slice(&crc.to_le_bytes());

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
    }
    let tmp = path.with_extension("wshrd.tmp");
    {
        let mut f = fs::File::create(&tmp)
            .map_err(|e| format!("create temp shard {}: {e}", tmp.display()))?;
        f.write_all(&buf)
            .map_err(|e| format!("write temp shard: {e}"))?;
        f.sync_all()
            .map_err(|e| format!("sync temp shard: {e}"))?;
    }
    fs::rename(&tmp, path)
        .map_err(|e| format!("atomic rename {} -> {}: {e}", tmp.display(), path.display()))?;
    Ok((buf.len(), fnv1a_64(&buf)))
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

fn run_train(args: TrainArgs) -> Result<(), String> {
    let mind_cfg = args.scale.mind_config(args.seed);
    let est = estimate_scale(&mind_cfg);
    let (def_b, def_t) = args.scale.default_batch_seq();
    let batch_size = args.batch_size.unwrap_or(def_b);
    let seq_len = args.seq_len.unwrap_or(def_t);
    if batch_size == 0 || batch_size > 256 || seq_len == 0 || seq_len > 64 {
        return Err(format!(
            "invalid batch={batch_size} (1..=256) or seq={seq_len} (1..=64)"
        ));
    }

    let (tokens, corpus_docs, corpus_hash) =
        load_verified_corpus_tokens(args.corpus_dir.as_deref(), mind_cfg.vocab_size)?;
    let split_idx = ((tokens.len() * 9) / 10).max(16).min(tokens.len() - 16);
    let train_tokens = &tokens[..split_idx];
    let val_tokens = &tokens[split_idx..];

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
    let mut exported_shards: Vec<(usize, Vec<u32>, Vec<u32>)> = Vec::new();

    if args.use_gpu {
        let gpu_ctx = GpuContext::acquire().map_err(|e| format!("GPU acquire failed: {e}"))?;
        adapter_name = gpu_ctx.info.name.clone();
        backend_name = gpu_ctx.info.backend.clone();
        let mut gpu_trainer =
            SparseExpertParADTrainer::new(gpu_ctx, &wgsl_src, sparse_cfg, batch_size)
                .map_err(|e| format!("SparseExpertParADTrainer init: {e}"))?;

        // For 3m / 22m, seed layer-0 experts directly from the live RealMindDialogueResident!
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

        let mut touched_set = std::collections::BTreeSet::new();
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
                    res.save_wmind_file(&args.out_path, args.scale.label())?;
                }
            }
        }

        // Held-out validation loss strictly READ-ONLY (zero weight/momentum/decay mutation!)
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
                exported_shards.push((e, c_u32, s_u32));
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
        let mut expert_state: std::collections::BTreeMap<usize, (Vec<i32>, Vec<i32>)> =
            std::collections::BTreeMap::new();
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
        let mut touched_set = std::collections::BTreeSet::new();
        let mut last_e8: std::collections::BTreeMap<usize, (Vec<u32>, Vec<u32>)> =
            std::collections::BTreeMap::new();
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
        // Held-out val loss (lr=0)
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
        let val_cfg = ParADTrainerConfig { lr_q12: 0, ..p_cfg };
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
                    exported_shards.push((e, c_u32.clone(), s_u32.clone()));
                }
            }
        }
    }

    let elapsed_us = total_t0.elapsed().as_micros().max(1) as u64;
    let total_tokens_trained = (args.steps * batch_size * seq_len) as u64;
    let tokens_per_sec = (total_tokens_trained * 1_000_000) / elapsed_us;

    let (ckpt_format, ckpt_bytes, ckpt_hash) = if let Some(ref res) = resident {
        if let Some(parent) = args.out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
            }
        }
        res.save_wmind_file(&args.out_path, args.scale.label())?;
        let raw = fs::read(&args.out_path)
            .map_err(|e| format!("read saved checkpoint {}: {e}", args.out_path.display()))?;
        ("WMIND01", raw.len(), fnv1a_64(&raw))
    } else {
        let (bytes, hash) = save_wshrd02_atomic(
            &args.out_path,
            &mind_cfg,
            0,
            corpus_hash,
            args.steps as u64,
            &exported_shards,
        )?;
        ("WSHRD02", bytes, hash)
    };

    let report = serde_json::json!({
        "ok": true,
        "scale": args.scale.label(),
        "mindConfig": {
            "dModel": mind_cfg.d_model,
            "numLayers": mind_cfg.num_layers,
            "numExperts": mind_cfg.num_experts,
            "dExpert": mind_cfg.d_expert,
            "vocabSize": mind_cfg.vocab_size,
        },
        "accounting": {
            "moeWeights": est.moe_weights,
            "moeScales": est.moe_scales,
            "totalLearnedParams": est.total_learned_params,
            "activeMacsPerTick": est.active_macs_per_tick,
            "packed1BitMib": est.packed_1bit_mib,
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
            "documents": corpus_docs,
            "tokens": tokens.len(),
            "corpusHash": format!("{corpus_hash:#018x}"),
        },
        "training": {
            "steps": args.steps,
            "batchSize": batch_size,
            "seqLen": seq_len,
            "lrQ12": args.lr_q12,
            "firstLoss": first_loss,
            "lastLoss": last_loss,
            "valLoss": val_loss_final,
            "elapsedUs": elapsed_us,
            "tokensPerSec": tokens_per_sec,
            "touchedExperts": touched_experts_list,
        },
        "checkpoint": {
            "format": ckpt_format,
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
