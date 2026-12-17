//! Thin pure-I/O host CLI for the scripted development `life-raise` / `train` fixture.
//! Host-authored examples and disk pages are fixtures, not deployed sensor receipts.
//!
//! ZERO `real_mind::*` imports. ZERO hand-written Rust neural math.
//! Every single forward, backward, softmax CE, RMSNorm, SwiGLU, Conv8, S4, DeltaNet,
//! exact integer muP, Lyapunov 4-tier Benna-Fusi, and Boltzmann CDF step executes
//! strictly inside Lean-compiled `.Wrela` (`ParADCode.lean`) WGSL (`--gpu`) or
//! Wasmtime Wasm32 (`--cpu`), guaranteeing `0-LSB` Metal == Vulkan == Wasmtime parity.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;
use wrela_gpu::mind_gpu::{
    eval_compiled_mup_bytes, generate_compiled_boltzmann_reply, run_compiled_mup_sleep_step,
    ParADGpuTrainer, ParADWasmRunner, WrelaComputeBackend, WrelaTrunkMomenta, WrelaTrunkSyncDiffs,
};
use wrela_gpu::GpuContext;
use wrela_host::fnv1a_64;
use wrela_host::wmind04_io::{
    init_wmind04_tabula_rasa, save_wmind04_development_atomic, Wmind04Checkpoint, Wmind04Config,
};
use wrela_tune::oracle::{Operation, OracleClient};

const DEFAULT_THETA_CHUNK_Q12: i32 = 10_240;
const SEALED_EVAL_ZONE_ID: u16 = 15;
const SCRIPTED_DEVELOPMENT: &str = "scriptedDevelopment";

const PARAD_CARTRIDGE_WRELA: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;
import "std/byte_latent_mind.Wrela" as ByteLatentMind;

world ParADEmbodiedWorld {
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
enum ByteScalePreset {
    Default,
    Medium,
    Large,
}

impl ByteScalePreset {
    fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "default" | "small" => Ok(Self::Default),
            "medium" | "med" => Ok(Self::Medium),
            "large" | "big" => Ok(Self::Large),
            other => Err(format!(
                "unknown --byte-scale {other:?}; expected default, medium, or large"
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

    fn config(self, seed: u64, theta_chunk_q12: i32) -> Wmind04Config {
        match self {
            Self::Default => Wmind04Config::scale_default(seed, theta_chunk_q12),
            Self::Medium => Wmind04Config::scale_medium(seed, theta_chunk_q12),
            Self::Large => Wmind04Config::scale_large(seed, theta_chunk_q12),
        }
    }
}

struct LifeRaiseArgs {
    byte_scale: ByteScalePreset,
    residents: usize,
    resident_slot: Option<u32>,
    use_gpu: bool,
    library_dir: Option<PathBuf>,
    heldout_val_path: Option<PathBuf>,
    out_dir: PathBuf,
    days: usize,
    pages_per_day: usize,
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
    tier_c_calibrate: bool,
}

#[derive(Clone, Debug)]
struct ScriptedShelfVolume {
    volume_id: u16,
    zone_id: u16,
    _title: String,
    pages: Vec<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EpisodeKind {
    Ostensive,
    ShelfRead,
    Debate,
}

#[derive(Clone, Debug)]
struct RawJournalEpisode {
    kind: EpisodeKind,
    bytes: Vec<u8>,
}

fn find_repo_anchor() -> PathBuf {
    for rel in [
        "cartridges/showcase/EmbodiedFrontier.Wrela",
        "../../cartridges/showcase/EmbodiedFrontier.Wrela",
    ] {
        let p = PathBuf::from(rel);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/EmbodiedFrontier.Wrela")
}

fn compile_parad_from_wrela(
    oracle_bin: Option<&Path>,
    compile_wasm: bool,
) -> Result<(String, Option<Vec<u8>>, u64, PathBuf), String> {
    let client = OracleClient::discover(oracle_bin).map_err(|e| format!("discover oracle: {e}"))?;
    let oracle_path = client.bin_path().to_path_buf();
    let mut worker = client
        .spawn_worker()
        .map_err(|e| format!("spawn oracle worker: {e}"))?;
    let anchor = find_repo_anchor();
    let linked = worker
        .link_file(&anchor, PARAD_CARTRIDGE_WRELA.as_bytes())
        .map_err(|e| format!("link mind_trainer/byte_latent_mind.Wrela: {e}"))?;
    if !linked.accepted {
        return Err(format!("link rejected: {}", linked.metadata));
    }
    let wgsl_rep = worker
        .request(
            Operation::Inspect,
            &linked.artifact,
            "parad:wgsl:Agent:loss_probe:4",
        )
        .map_err(|e| format!("parad:wgsl: {e}"))?;
    if !wgsl_rep.accepted {
        return Err(format!("parad:wgsl rejected: {}", wgsl_rep.metadata));
    }
    let wgsl_hash = fnv1a_64(&wgsl_rep.artifact);
    let wgsl_src = String::from_utf8(wgsl_rep.artifact).map_err(|e| format!("wgsl utf8: {e}"))?;
    let wasm_opt = if compile_wasm {
        let wasm_rep = worker
            .request(
                Operation::Inspect,
                &linked.artifact,
                "parad:wasm:Agent:loss_probe:4",
            )
            .map_err(|e| format!("parad:wasm: {e}"))?;
        if !wasm_rep.accepted {
            return Err(format!("parad:wasm rejected: {}", wasm_rep.metadata));
        }
        Some(wasm_rep.artifact)
    } else {
        None
    };
    Ok((wgsl_src, wasm_opt, wgsl_hash, oracle_path))
}

fn check_e4_clean(path: &Path, text: &str) -> Result<(), String> {
    let lower_path = path.to_string_lossy().to_ascii_lowercase();
    let lower = text.to_ascii_lowercase();
    for forbidden in [
        "arc-agi-3",
        "arc_agi_3",
        "arcagi3",
        "zone_15",
        "zone15",
        "sealed_eval",
    ] {
        if lower_path.contains(forbidden) || lower.contains(forbidden) {
            return Err(format!(
                "E4 contamination rejected fail-closed: '{}' matched '{forbidden}'",
                path.display()
            ));
        }
    }
    Ok(())
}

fn split_into_pages(text: &str, page_chars: usize) -> Vec<String> {
    let clean: String = text
        .chars()
        .map(|c| {
            if c == '\n' || c == '\r' || c == '\t' {
                ' '
            } else if c.is_ascii() && !c.is_control() {
                c
            } else {
                ' '
            }
        })
        .collect();
    let words: Vec<&str> = clean.split_whitespace().collect();
    let mut pages = Vec::new();
    let mut cur = String::new();
    for w in words {
        if !cur.is_empty() && cur.len() + 1 + w.len() > page_chars {
            pages.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push(' ');
        }
        cur.push_str(w);
    }
    if !cur.is_empty() {
        pages.push(cur);
    }
    pages
}

fn starter_northlight_shelves() -> Vec<ScriptedShelfVolume> {
    vec![
        ScriptedShelfVolume {
            volume_id: 1,
            zone_id: 0,
            _title: "Fold Valley Hydrology".into(),
            pages: vec![
                "Water flows downhill through stone channels into the broad valley basin while clear streams carry smooth cobbles and silt.".into(),
                "Wet capillary water darkens porous riverbank stones along the shoreline and falling river water turns the timber mill wheel.".into(),
                "Calm water reflects the afternoon sky at low angles and reveals mossy pebbles beneath the quiet surface.".into(),
            ],
        },
        ScriptedShelfVolume {
            volume_id: 2,
            zone_id: 0,
            _title: "Wooden Chess Rulebook".into(),
            pages: vec![
                "The wooden rook slides along clear ranks and files across the board while the bishop slides along clear diagonal lines.".into(),
                "The knight leaps in an L shape over nearby pieces and thirty two pieces remain conserved across the board and wooden tray.".into(),
                "Careful players verify every legal square before moving a piece on the carved oak chessboard.".into(),
            ],
        },
        ScriptedShelfVolume {
            volume_id: 3,
            zone_id: 0,
            _title: "Northlight Method of Inquiry".into(),
            pages: vec![
                "Physical evidence tests every hypothesis before truth and repeatable observation separates a true law from a rumor.".into(),
                "An opaque stone wall blocks sight so an honest observer stays silent instead of guessing what lies behind stone.".into(),
                "Cite the open library shelf volume and page you actually read when reporting a claim in the study.".into(),
            ],
        },
        ScriptedShelfVolume {
            volume_id: 4,
            zone_id: 1,
            _title: "Cedar Ridge Ecology".into(),
            pages: vec![
                "Tall cedar and spruce trees grow along the damp valley slopes while older timber shelters moss and ferns below.".into(),
                "The warm brass lamp lights the oak study desk and brass astrolabe inside Northlight looking out across the river.".into(),
                "Seasonal rain feeds the mountain watershed and keeps the forest floor moist throughout autumn.".into(),
            ],
        },
    ]
}

fn load_scripted_library_shelves(library_dir: Option<&Path>) -> Result<Vec<ScriptedShelfVolume>, String> {
    let mut shelves = starter_northlight_shelves();
    let Some(dir) = library_dir else {
        return Ok(shelves);
    };
    if !dir.exists() {
        return Err(format!("--library path does not exist: {}", dir.display()));
    }
    let mut files = Vec::new();
    fn collect_txt(d: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
        let mut entries: Vec<PathBuf> = fs::read_dir(d)
            .map_err(|e| format!("read_dir {}: {e}", d.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .collect();
        entries.sort();
        for p in entries {
            if p.is_dir() {
                collect_txt(&p, out)?;
            } else if matches!(
                p.extension().and_then(|s| s.to_str()),
                Some("txt" | "md")
            ) {
                let fname = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if fname.contains("heldout") || fname.contains("val_") || fname.starts_with("val.") {
                    continue;
                }
                out.push(p);
            }
        }
        Ok(())
    }
    collect_txt(dir, &mut files)?;
    let mut next_vol: u16 = 100;
    for path in files {
        let raw = fs::read_to_string(&path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        check_e4_clean(&path, &raw)?;
        let pages = split_into_pages(&raw, 420);
        if pages.is_empty() {
            continue;
        }
        let title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("shelf_volume")
            .to_string();
        let zone_id = ((next_vol as usize) % (SEALED_EVAL_ZONE_ID as usize)) as u16;
        shelves.push(ScriptedShelfVolume {
            volume_id: next_vol,
            zone_id,
            _title: title,
            pages,
        });
        next_vol = next_vol.saturating_add(1);
    }
    Ok(shelves)
}

fn build_development_validation(
    heldout_path: Option<&Path>,
    library_dir: Option<&Path>,
    shelves: &[ScriptedShelfVolume],
) -> Result<(Vec<u8>, String), String> {
    let (raw_text, source_label) = if let Some(p) = heldout_path {
        let t = fs::read_to_string(p).map_err(|e| format!("read --heldout-val {}: {e}", p.display()))?;
        check_e4_clean(p, &t)?;
        (t, p.display().to_string())
    } else if let Some(dir) = library_dir {
        let cand = dir.join("heldout_val_modern.txt");
        if cand.exists() {
            let t = fs::read_to_string(&cand).map_err(|e| format!("read {}: {e}", cand.display()))?;
            check_e4_clean(&cand, &t)?;
            (t, cand.display().to_string())
        } else {
            (
                "Clear streams carve smooth channels along the granite slope while afternoon wind bends the alder branches beside mossy stones. An attentive observer measures each visible shadow twice before choosing which trail crosses the timber bridge safely.".to_string(),
                "builtin-development-passage".to_string(),
            )
        }
    } else {
        (
            "Clear streams carve smooth channels along the granite slope while afternoon wind bends the alder branches beside mossy stones. An attentive observer measures each visible shadow twice before choosing which trail crosses the timber bridge safely.".to_string(),
            "builtin-development-passage".to_string(),
        )
    };
    let clean: String = raw_text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let mut val_bytes = clean.into_bytes();
    if val_bytes.len() > 2048 {
        val_bytes.truncate(2048);
    }
    // Legacy 24-byte shelf-page de-duplication, not a sealed evaluation or an
    // independence guarantee: it excludes scripted conversations and compares
    // windows in the input passage before reconstructing the filtered bytes.
    let mut train_24: HashSet<u64> = HashSet::new();
    for sh in shelves {
        let n_train = if sh.pages.len() >= 2 {
            sh.pages.len() - 1
        } else {
            1
        };
        for page in sh.pages.iter().take(n_train) {
            let b = page.as_bytes();
            if b.len() >= 24 {
                for w in b.windows(24) {
                    train_24.insert(fnv1a_64(w));
                }
            }
        }
    }
    if val_bytes.len() >= 24 {
        let mut filtered = Vec::with_capacity(val_bytes.len());
        let mut i = 0usize;
        while i < val_bytes.len() {
            if i + 24 <= val_bytes.len() && train_24.contains(&fnv1a_64(&val_bytes[i..i + 24])) {
                i += 24;
            } else {
                filtered.push(val_bytes[i]);
                i += 1;
            }
        }
        val_bytes = filtered;
    }
    if val_bytes.len() < 32 {
        return Err("development validation passage has < 32 bytes after shelf overlap filtering".into());
    }
    Ok((val_bytes, source_label))
}

/// Pack next-byte pairs already present in the journal. No usable pairs
/// means no batch, never an authored substitute or a zero-filled update.
fn pack_raw_episode_batch(
    episodes: &[RawJournalEpisode],
    batch_size: usize,
    seq_len: usize,
    batch_step: usize,
) -> Result<(Vec<i32>, Vec<i32>), String> {
    let mut ost = Vec::new();
    let mut shelf = Vec::new();
    let mut deb = Vec::new();
    for (idx, ep) in episodes.iter().enumerate() {
        if ep.bytes.len() < 2 {
            continue;
        }
        match ep.kind {
            EpisodeKind::Ostensive => ost.push(idx),
            EpisodeKind::ShelfRead => shelf.push(idx),
            EpisodeKind::Debate => deb.push(idx),
        }
    }
    if ost.is_empty() && shelf.is_empty() && deb.is_empty() {
        return Err("no usable next-byte pair in journal".into());
    }
    let bt = batch_size
        .checked_mul(seq_len)
        .filter(|&n| n > 0)
        .ok_or_else(|| "invalid journal batch dimensions".to_string())?;
    let mut token_meta = vec![0i32; bt];
    let mut tgt_sal_meta = vec![0i32; bt];
    for b in 0..batch_size {
        let mut t = 0usize;
        let mut sub = 0usize;
        while t < seq_len {
            let pool = if b == 0 && (batch_step % 9 == 8) && !deb.is_empty() {
                &deb
            } else if b == 0 && !ost.is_empty() {
                &ost
            } else if !shelf.is_empty() {
                &shelf
            } else if !ost.is_empty() {
                &ost
            } else {
                &deb
            };
            let k = (batch_step * 7 + b * 3 + sub * 11) % pool.len();
            let ep = &episodes[pool[k]];
            sub += 1;
            let bytes = &ep.bytes;
            let start_off = if matches!(ep.kind, EpisodeKind::ShelfRead) && bytes.len() > seq_len + 2 {
                let max_off = bytes.len() - seq_len - 1;
                (batch_step * 97 + b * 43 + sub * 29) % max_off
            } else {
                0
            };
            let max_steps = bytes.len().saturating_sub(1).max(1);
            let mut in_reply = false;
            for k in start_off..max_steps {
                if t >= seq_len {
                    break;
                }
                let pos = b * seq_len + t;
                let cur_b = bytes[k];
                let nxt_b = bytes[(k + 1).min(bytes.len() - 1)];
                if cur_b == 0x1F {
                    in_reply = true;
                }
                let rst_bit = if k == start_off { 256 } else { 0 };
                let sal_bit = if in_reply { 256 } else { 0 };
                token_meta[pos] = (cur_b as i32) | rst_bit;
                tgt_sal_meta[pos] = (nxt_b as i32) | sal_bit;
                t += 1;
            }
        }
    }
    Ok((token_meta, tgt_sal_meta))
}

fn has_repeat_cycle(text: &str) -> bool {
    let b = text.as_bytes();
    if b.len() < 12 {
        return false;
    }
    for period in 1..=6usize {
        for start in 0..b.len().saturating_sub(period * 4) {
            let pat = &b[start..start + period];
            if pat.iter().all(|&c| c == b' ') {
                continue;
            }
            if b[start + period..start + 2 * period] == *pat
                && b[start + 2 * period..start + 3 * period] == *pat
                && b[start + 3 * period..start + 4 * period] == *pat
            {
                return true;
            }
        }
    }
    false
}

fn village_slot_spec(slot: u32) -> (u32, &'static str, &'static str) {
    match slot {
        0 => (0, "Vesper", "vesper"),
        1 => (1, "Lumen", "lumen"),
        _ => (2, "Cairn", "cairn"),
    }
}

fn scripted_checkpoint_basename(stem: &str) -> Result<String, String> {
    // The filename is deliberately distinct from live directory discovery.
    // WMIND04 bytes themselves do not carry authenticated provenance.
    if stem.is_empty() || stem == "." || stem == ".." || stem.contains(['/', '\\']) {
        return Err("resident name must be a nonempty filename stem".into());
    }
    Ok(format!("{stem}.scripted-development.wmind"))
}

/// Summarize a development LR comparison via the Oracle. The Oracle
/// receives scores and sample counts, not a verified sensory trace.
fn summarize_tier_c_gear(
    oracle_path: &Path,
    base_bpb_q12: i32,
    cand_bpb_q12: i32,
    n_samples: usize,
) -> Result<serde_json::Value, String> {
    let cart = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/std/dst_v2.Wrela");
    let cart_path = if cart.exists() {
        cart
    } else {
        PathBuf::from("cartridges/std/dst_v2.Wrela")
    };
    let out = Command::new(oracle_path)
        .args([
            "godel-switch",
            "--tier-c",
            "--old",
            cart_path.to_str().unwrap_or("cartridges/std/dst_v2.Wrela"),
            "--new",
            cart_path.to_str().unwrap_or("cartridges/std/dst_v2.Wrela"),
            "--base-bpb-q12",
            &base_bpb_q12.max(0).to_string(),
            "--cand-bpb-q12",
            &cand_bpb_q12.max(0).to_string(),
            "--samples",
            &n_samples.max(1).to_string(),
            "--range-q12",
            "16384",
        ])
        .output()
        .map_err(|e| format!("spawn wrela-oracle godel-switch --tier-c: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout);
    let parsed: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|_| {
        serde_json::json!({
            "ok": false,
            "tier": "C",
            "accepted": false,
            "raw": stdout.trim(),
            "exitCode": out.status.code(),
        })
    });
    Ok(parsed)
}

fn parse_life_raise_args(args: &[String]) -> Result<Option<LifeRaiseArgs>, String> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "usage: wrela life-raise --scripted-development --out-dir <dir> [--gpu|--cpu] [--byte-scale default|medium|large]\n\
             \x20 [--residents 1|3] [--resident-slot 0|1|2] [--library <dir>] [--heldout-val <file>]\n\
             \x20 [--days N] [--pages-per-day N] [--gpu-steps N] [--checkpoint-every N]\n\
             \x20 [--batch B] [--seq T] [--theta-chunk Q12] [--lr Q12] [--seed S]\n\
             \x20 [--resident-name NAME] [--oracle PATH] [--tier-c-calibrate]\n\
             Scripted development only; writes *.scripted-development.wmind. --heldout-val is a legacy name for development validation."
        );
        return Ok(None);
    }
    let mut byte_scale = ByteScalePreset::Default;
    let mut residents: usize = 1;
    let mut resident_slot: Option<u32> = None;
    let mut use_gpu = true;
    let mut library_dir: Option<PathBuf> = None;
    let mut heldout_val_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut days: usize = 4;
    let mut pages_per_day: usize = 8;
    let mut gpu_steps: usize = 8;
    let mut checkpoint_every: usize = 0;
    let mut batch_size: usize = 8;
    let mut seq_len: usize = 64;
    let mut theta_chunk_q12: i32 = DEFAULT_THETA_CHUNK_Q12;
    let mut lr_q12: i32 = 1024;
    let mut seed: u64 = 2026;
    let mut resident_name = "embodied_resident".to_string();
    let mut resident_name_explicit = false;
    let mut oracle_bin: Option<PathBuf> = None;
    let mut tier_c_calibrate = false;
    let mut scripted_development = false;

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
            "--scale" | "--pack" | "--sleep-epochs" | "--sleep-episodes" => {
                let _ = next(&mut i, flag)?;
            }
            "--byte-scale" => byte_scale = ByteScalePreset::parse(&next(&mut i, "--byte-scale")?)?,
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
                    .clamp(16, 512);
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
                scripted_checkpoint_basename(&resident_name)?;
                resident_name_explicit = true;
            }
            "--oracle" => oracle_bin = Some(PathBuf::from(next(&mut i, "--oracle")?)),
            "--tier-c-calibrate" => tier_c_calibrate = true,
            "--scripted-development" => scripted_development = true,
            other => return Err(format!("unknown flag for wrela life-raise: {other}")),
        }
        i += 1;
    }
    // This parser is the shared entry gate. A flag consumed as an option
    // value must never opt in. No backend/file/read-write work precedes it.
    if !scripted_development {
        return Err(
            "--scripted-development is required; this command does not train on deployed sensory life"
                .into(),
        );
    }
    let out_dir = out_dir.ok_or_else(|| "missing required --out-dir <dir>".to_string())?;
    Ok(Some(LifeRaiseArgs {
        byte_scale,
        residents,
        resident_slot,
        use_gpu,
        library_dir,
        heldout_val_path,
        out_dir,
        days,
        pages_per_day,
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
        tier_c_calibrate,
    }))
}

fn run_life_raise(args: LifeRaiseArgs) -> Result<(), String> {
    fs::create_dir_all(&args.out_dir)
        .map_err(|e| format!("create_dir_all {}: {e}", args.out_dir.display()))?;

    let shelves = load_scripted_library_shelves(args.library_dir.as_deref())?;
    let (validation_bytes, validation_source) = build_development_validation(
        args.heldout_val_path.as_deref(),
        args.library_dir.as_deref(),
        &shelves,
    )?;

    let (wgsl_src, wasm_opt, wgsl_hash, oracle_path) =
        compile_parad_from_wrela(args.oracle_bin.as_deref(), !args.use_gpu)?;
    let mut backend = if args.use_gpu {
        let ctx = GpuContext::acquire().map_err(|e| format!("acquire GPU: {e}"))?;
        let trainer = ParADGpuTrainer::new(ctx, &wgsl_src)
            .map_err(|e| format!("ParADGpuTrainer::new: {e}"))?;
        WrelaComputeBackend::Gpu(trainer)
    } else {
        let wasm_bytes = wasm_opt.ok_or_else(|| "missing compiled Wasm".to_string())?;
        let runner = ParADWasmRunner::new(&wasm_bytes)
            .map_err(|e| format!("ParADWasmRunner::new: {e}"))?;
        WrelaComputeBackend::Wasm(runner)
    };
    let backend_label = backend.label();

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
        vec![(0, args.resident_name.clone(), args.resident_name.clone())]
    };

    eprintln!("[life-raise scripted development] host-scripted examples and disk pages; not deployed sensory life");
    let ostensive_qa = [
        ("what do you see", "red cube resting on the stone desk"),
        ("what flows downhill", "water flows downhill through stone channels into the valley"),
        ("what tests every hypothesis", "physical evidence tests every hypothesis before truth"),
        ("how does the rook move", "the rook slides along clear ranks and files on the board"),
        ("how does the bishop move", "the bishop slides along clear diagonal lines on the board"),
        ("what turns the mill wheel", "falling river water pushes the timber paddles to turn the mill wheel"),
        ("where do cedar trees grow", "tall cedar and spruce trees grow along the damp valley slopes"),
        ("what lights the study desk", "the warm brass lamp lights the oak study desk and brass astrolabe"),
    ];

    // Optional development LR selection deliberately uses the same
    // validation bytes reported below. That is tuning, not independent evaluation.
    let mut active_lr = args.lr_q12;
    let mut tier_c_selection = serde_json::json!(null);
    if args.tier_c_calibrate {
        let probe_cfg = args.byte_scale.config(args.seed ^ 0x71E2, args.theta_chunk_q12);
        let gear_a = (args.lr_q12 / 2).clamp(256, 4096);
        let gear_b = args.lr_q12.clamp(512, 4096);
        let mut probe_eps = Vec::new();
        for &(q, a) in &ostensive_qa {
            probe_eps.push(RawJournalEpisode {
                kind: EpisodeKind::Ostensive,
                bytes: format!("\x02{q}\x1F{a}\x03").into_bytes(),
            });
        }
        for sh in shelves.iter().take(8) {
            if let Some(p0) = sh.pages.first() {
                probe_eps.push(RawJournalEpisode {
                    kind: EpisodeKind::ShelfRead,
                    bytes: format!("\x02{}\x03", p0).into_bytes(),
                });
            }
        }
        let mut run_probe = |lr: i32| -> Result<i32, String> {
            let mut ck = init_wmind04_tabula_rasa(99, "TierCProbe", probe_cfg);
            let mut pm = WrelaTrunkMomenta::zeros_for(&ck);
            for st in 0..4usize {
                let (tm, ts) =
                    pack_raw_episode_batch(&probe_eps, args.batch_size.min(8), args.seq_len.min(64), st)
                        .map_err(|e| format!("tier-c probe batch step {st}: {e}"))?;
                let _ = run_compiled_mup_sleep_step(
                    &mut backend,
                    &mut ck,
                    &mut pm,
                    &tm,
                    &ts,
                    args.batch_size.min(8),
                    args.seq_len.min(64),
                    lr,
                )
                .map_err(|e| format!("tier-c probe step: {e}"))?;
            }
            let ev = eval_compiled_mup_bytes(&mut backend, &ck, &validation_bytes, args.seq_len.min(128), false)
                .map_err(|e| format!("tier-c probe eval: {e}"))?;
            Ok(ev.mean_bpb_q12)
        };
        let bpb_a = run_probe(gear_a)?;
        let bpb_b = run_probe(gear_b)?;
        let (base_lr, base_bpb, cand_lr, cand_bpb) = if bpb_b <= bpb_a {
            (gear_a, bpb_a, gear_b, bpb_b)
        } else {
            (gear_b, bpb_b, gear_a, bpb_a)
        };
        let cert = summarize_tier_c_gear(&oracle_path, base_bpb, cand_bpb, validation_bytes.len().min(2048))?;
        if cert["accepted"].as_bool() == Some(true) {
            active_lr = cand_lr;
        } else {
            active_lr = base_lr;
        }
        tier_c_selection = serde_json::json!({
            "gearALr": gear_a,
            "gearABpbQ12": bpb_a,
            "gearBLr": gear_b,
            "gearBBpbQ12": bpb_b,
            "selectedLr": active_lr,
            "oracleReceipt": cert,
        });
    }

    let starter_len = shelves.iter().filter(|v| v.volume_id < 100).count().max(1);
    let ext_len = shelves.len().saturating_sub(starter_len);

    let mut resident_reports = Vec::new();
    let t_global = Instant::now();

    for (r_id, r_name, ckpt_stem) in village_specs {
        let r_seed = args.seed.wrapping_add(r_id as u64);
        let cfg = args.byte_scale.config(r_seed, args.theta_chunk_q12);
        let mut ckpt: Wmind04Checkpoint = init_wmind04_tabula_rasa(r_id, &r_name, cfg);
        let mut mom = WrelaTrunkMomenta::zeros_for(&ckpt);
        let mut journal: Vec<RawJournalEpisode> = Vec::new();
        let mut total_diffs = WrelaTrunkSyncDiffs::default();
        let mut total_sleep_us = 0u64;
        let mut day_curve = Vec::new();
        let ckpt_path = args.out_dir.join(scripted_checkpoint_basename(&ckpt_stem)?);

        let val_before = eval_compiled_mup_bytes(
            &mut backend,
            &ckpt,
            &validation_bytes,
            args.seq_len.min(128),
            false,
        )
        .map_err(|e| format!("eval before: {e}"))?;

        let t_res = Instant::now();
        for day in 0..args.days {
            // (a) Host-authored ostensive dialogue fixtures, not sensory arrivals.
            for &(q, a) in &ostensive_qa {
                let bytes = format!("\x02{q}\x1F{a}\x03").into_bytes();
                ckpt.lived_bytes_total += bytes.len() as u64;
                journal.push(RawJournalEpisode {
                    kind: EpisodeKind::Ostensive,
                    bytes,
                });
            }
            // (b) Inject fixture shelf bytes directly (zone < 15; multi-page volumes omit final page).
            for k in 0..args.pages_per_day {
                let slot = day * args.pages_per_day + (r_id as usize) + k;
                let sh = if ext_len > 0 && (k % 12 != 0) {
                    &shelves[starter_len + (slot.saturating_sub(slot / 12)) % ext_len]
                } else if ext_len > 0 {
                    &shelves[(slot / 12) % starter_len]
                } else {
                    &shelves[slot % shelves.len()]
                };
                if sh.zone_id >= SEALED_EVAL_ZONE_ID {
                    return Err(format!("E4 fail-closed: sealed zone {} reached", sh.zone_id));
                }
                let n_train = if sh.pages.len() >= 2 {
                    sh.pages.len() - 1
                } else {
                    1
                };
                let page_idx = (slot / ext_len.max(1) + day + (r_id as usize)) % n_train;
                let page_text = &sh.pages[page_idx];
                let bytes = format!("\x02{page_text}\x03").into_bytes();
                ckpt.lived_bytes_total += bytes.len() as u64;
                ckpt.citations.push((sh.volume_id, page_idx as u16, sh.zone_id));
                journal.push(RawJournalEpisode {
                    kind: EpisodeKind::ShelfRead,
                    bytes,
                });
            }
            // (c) Host-authored debate fixture, not a peer-speech receipt.
            let deb_bytes = b"\x02what tests every hypothesis\x1Fphysical evidence beats blind rumor and tests every hypothesis\x03".to_vec();
            ckpt.lived_bytes_total += deb_bytes.len() as u64;
            journal.push(RawJournalEpisode {
                kind: EpisodeKind::Debate,
                bytes: deb_bytes,
            });
            // Keep journal bounded (FIFO rolling memory window of most recent 2048 episodes)
            if journal.len() > 2048 {
                let drain = journal.len() - 2048;
                journal.drain(0..drain);
            }

            // (d) 100% `.Wrela`-compiled 4-clock exact integer muP + Benna-Fusi sleep steps!
            let mut last_step_ce = val_before.mean_bpb_q12;
            for step in 0..args.gpu_steps {
                let (token_meta, tgt_sal_meta) =
                    pack_raw_episode_batch(&journal, args.batch_size, args.seq_len, day * args.gpu_steps + step)
                        .map_err(|e| format!("journal batch day={} step={step}: {e}", day + 1))?;
                let rec = run_compiled_mup_sleep_step(
                    &mut backend,
                    &mut ckpt,
                    &mut mom,
                    &token_meta,
                    &tgt_sal_meta,
                    args.batch_size,
                    args.seq_len,
                    active_lr,
                )
                .map_err(|e| format!("sleep step day={} step={}: {e}", day + 1, step))?;
                total_diffs.add_assign(&rec.diffs);
                total_sleep_us += rec.elapsed_us;
                last_step_ce = rec.mean_ce_q12;
            }
            ckpt.days_lived = (day + 1) as u32;

            // (e) Periodic atomic development checkpoint and read-only validation telemetry.
            if args.checkpoint_every > 0
                && ((day + 1) % args.checkpoint_every == 0)
                && (day + 1) < args.days
            {
                let (_sz, ck_h) = save_wmind04_development_atomic(&ckpt, &ckpt_path)?;
                let mid = eval_compiled_mup_bytes(
                    &mut backend,
                    &ckpt,
                    &validation_bytes,
                    args.seq_len.min(128),
                    false,
                )
                .map_err(|e| format!("mid eval day {}: {e}", day + 1))?;
                let top1_x100 = (mid.top1_hits * 10_000) / mid.total_tokens.max(1);
                let bh_max = ckpt.cas_byte_head.max_abs_u0();
                let bb_max = ckpt.b_byte_head.iter().map(|&v| (v as i32).abs()).max().unwrap_or(0);
                let ffn_max = ckpt.cas_ffn_down.max_abs_u0();
                let cp_max = ckpt.cas_conv_proj.max_abs_u0();
                let m2f_max = ckpt.cas_med_to_fast.max_abs_u0();
                let s2m_max = ckpt.cas_slow_to_med.max_abs_u0();
                eprintln!(
                    "[life-raise scripted development] resident={r_name} day={}/{} val_bpb_q12={} top1_x100={} sleep_ce_q12={} norms(bh={},bb={},ffn={},cp={},m2f={},s2m={}) ckpt_hash={:#018x}",
                    day + 1,
                    args.days,
                    mid.mean_bpb_q12,
                    top1_x100,
                    last_step_ce,
                    bh_max,
                    bb_max,
                    ffn_max,
                    cp_max,
                    m2f_max,
                    s2m_max,
                    ck_h
                );
                day_curve.push(serde_json::json!({
                    "day": day + 1,
                    "valBpbQ12": mid.mean_bpb_q12,
                    "top1PctX100": top1_x100,
                    "bhMaxAbs": bh_max,
                    "bbMaxAbs": bb_max,
                    "ffnMaxAbs": ffn_max,
                    "cpMaxAbs": cp_max,
                    "m2fMaxAbs": m2f_max,
                    "s2mMaxAbs": s2m_max,
                }));
            }
        }

        // Final development validation, ablation and sampled replies to familiar prompts.
        let val_after = eval_compiled_mup_bytes(
            &mut backend,
            &ckpt,
            &validation_bytes,
            args.seq_len.min(128),
            false,
        )
        .map_err(|e| format!("eval after: {e}"))?;
        let val_ablated = eval_compiled_mup_bytes(
            &mut backend,
            &ckpt,
            &validation_bytes,
            args.seq_len.min(128),
            true,
        )
        .map_err(|e| format!("eval ablated: {e}"))?;
        let slow_deep_ablation_gain_q12 = val_ablated.mean_bpb_q12 - val_after.mean_bpb_q12;
        let top1_x100 = (val_after.top1_hits * 10_000) / val_after.total_tokens.max(1);

        let q1 = generate_compiled_boltzmann_reply(&mut backend, &ckpt, "what flows downhill", 56, 4, r_seed ^ 1)
            .map_err(|e| format!("reply q1: {e}"))?;
        let q2 = generate_compiled_boltzmann_reply(&mut backend, &ckpt, "how does the rook move", 56, 4, r_seed ^ 2)
            .map_err(|e| format!("reply q2: {e}"))?;
        let q3 = generate_compiled_boltzmann_reply(&mut backend, &ckpt, "what tests every hypothesis", 56, 4, r_seed ^ 3)
            .map_err(|e| format!("reply q3: {e}"))?;

        let (ckpt_bytes_len, ckpt_hash) = save_wmind04_development_atomic(&ckpt, &ckpt_path)?;
        let bh_max = ckpt.cas_byte_head.max_abs_u0();
        let bb_max = ckpt.b_byte_head.iter().map(|&v| (v as i32).abs()).max().unwrap_or(0);
        let ffn_max = ckpt.cas_ffn_down.max_abs_u0();
        let cp_max = ckpt.cas_conv_proj.max_abs_u0();
        let m2f_max = ckpt.cas_med_to_fast.max_abs_u0();
        let s2m_max = ckpt.cas_slow_to_med.max_abs_u0();
        eprintln!(
            "[life-raise scripted development] resident={r_name} day={}/{} FINAL val_bpb_q12={} top1_x100={} ablation_gain_q12={} norms(bh={},bb={},ffn={},cp={},m2f={},s2m={}) ckpt_hash={:#018x}",
            args.days,
            args.days,
            val_after.mean_bpb_q12,
            top1_x100,
            slow_deep_ablation_gain_q12,
            bh_max,
            bb_max,
            ffn_max,
            cp_max,
            m2f_max,
            s2m_max,
            ckpt_hash
        );
        day_curve.push(serde_json::json!({
            "day": args.days,
            "valBpbQ12": val_after.mean_bpb_q12,
            "top1PctX100": top1_x100,
            "bhMaxAbs": bh_max,
            "bbMaxAbs": bb_max,
            "ffnMaxAbs": ffn_max,
            "cpMaxAbs": cp_max,
            "m2fMaxAbs": m2f_max,
            "s2mMaxAbs": s2m_max,
        }));

        resident_reports.push(serde_json::json!({
            "residentId": r_id,
            "residentName": r_name,
            "byteScale": args.byte_scale.label(),
            "totalParams": cfg.total_params(),
            "scriptedDays": args.days,
            "scriptedTrainingBytesTotal": ckpt.lived_bytes_total,
            "scriptedCitationCount": ckpt.citations.len(),
            "validationBpbBeforeQ12": val_before.mean_bpb_q12,
            "validationBpbAfterQ12": val_after.mean_bpb_q12,
            "validationTop1PctX100": top1_x100,
            "slowDeepAblationGainQ12": slow_deep_ablation_gain_q12,
            "dayCurve": day_curve,
            "lyapunovMaxAbs": {
                "bh": bh_max,
                "bb": bb_max,
                "ffn": ffn_max,
                "cp": cp_max,
                "m2f": m2f_max,
                "s2m": s2m_max,
                "bhCap": ckpt.cas_byte_head.clamp_abs,
                "ffnCap": ckpt.cas_ffn_down.clamp_abs,
                "s2mCap": ckpt.cas_slow_to_med.clamp_abs,
            },
            "syncDiffs": {
                "all15Nonzero": total_diffs.all_15_nonzero(),
                "byteHead": total_diffs.byte_head,
                "bByteHead": total_diffs.b_byte_head,
                "ffnDown": total_diffs.ffn_down,
                "ffnGate": total_diffs.ffn_gate,
                "ffnUp": total_diffs.ffn_up,
                "convProj": total_diffs.conv_proj,
                "fastIn": total_diffs.fast_in,
                "byteEmbed": total_diffs.byte_embed,
                "convEmbed": total_diffs.conv_embed,
                "fastToMed": total_diffs.fast_to_med,
                "medToFast": total_diffs.med_to_fast,
                "medToSlow": total_diffs.med_to_slow,
                "slowToMed": total_diffs.slow_to_med,
                "slowToDeep": total_diffs.slow_to_deep,
                "deepToSlow": total_diffs.deep_to_slow,
            },
            "replies": {
                "q1": q1,
                "q1HasRepeatCycle": has_repeat_cycle(&q1),
                "q2": q2,
                "q2HasRepeatCycle": has_repeat_cycle(&q2),
                "q3": q3,
                "q3HasRepeatCycle": has_repeat_cycle(&q3),
            },
            "checkpoint": {
                "format": "WMDEVEL",
                "payloadFormat": "WMIND04",
                "provenance": SCRIPTED_DEVELOPMENT,
                "path": ckpt_path.display().to_string(),
                "bytes": ckpt_bytes_len,
                "hash": format!("{ckpt_hash:#018x}"),
            },
            "sleepElapsedUs": total_sleep_us,
            "residentElapsedMs": t_res.elapsed().as_millis() as u64,
        }));
    }

    let report = serde_json::json!({
        "ok": true,
        "command": "life-raise",
        "zeroOfflineTextInjection": false,
        "evidenceScope": {
            "provenance": SCRIPTED_DEVELOPMENT,
            "sensoryLifeObserved": false,
            "deploymentAuthority": false,
            "independentValidation": false,
            "validationUsedForLrSelection": args.tier_c_calibrate,
        },
        "zeroRustNeuralMath": true,
        "backend": backend_label,
        "wgslHash": format!("{wgsl_hash:#018x}"),
        "validationSource": validation_source,
        "validationBytes": validation_bytes.len(),
        "selectedLrQ12": active_lr,
        "tierCSelectionDiagnostic": tier_c_selection,
        "checkpoint": resident_reports.first().and_then(|r| r.get("checkpoint")).cloned().unwrap_or(serde_json::json!(null)),
        "residents": resident_reports,
        "totalElapsedMs": t_global.elapsed().as_millis() as u64,
    });
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    Ok(())
}

pub fn run_life_raise_cli(args: &[String]) -> ExitCode {
    match parse_life_raise_args(args) {
        Ok(Some(parsed)) => match run_life_raise(parsed) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: wrela life-raise: {e}");
                ExitCode::from(1)
            }
        },
        Ok(None) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(2)
        }
    }
}

pub fn run_train_cli(args: &[String]) -> ExitCode {
    run_life_raise_cli(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scripted_development_must_be_an_option_not_an_option_value() {
        let args = |parts: &[&str]| parts.iter().map(|part| (*part).to_string()).collect::<Vec<_>>();
        for a in [
            args(&["--out-dir", "unused"]),
            args(&["--out-dir", "unused", "--resident-name", "--scripted-development"]),
        ] {
            let Err(e) = parse_life_raise_args(&a) else { panic!("should reject without opt-in"); };
            assert!(e.starts_with("--scripted-development is required"));
        }
        let parsed = parse_life_raise_args(&args(&["--out-dir", "unused", "--scripted-development"]))
            .unwrap().expect("opt-in is a standalone flag");
        assert_eq!(parsed.out_dir, PathBuf::from("unused"));
    }

    #[test]
    fn journal_packer_rejects_empty_and_single_byte_episodes() {
        for journal in [
            vec![],
            vec![
                RawJournalEpisode { kind: EpisodeKind::Ostensive, bytes: vec![] },
                RawJournalEpisode { kind: EpisodeKind::ShelfRead, bytes: vec![b'x'] },
                RawJournalEpisode { kind: EpisodeKind::Debate, bytes: vec![b'y'] },
            ],
        ] {
            assert_eq!(
                pack_raw_episode_batch(&journal, 2, 16, 8).unwrap_err(),
                "no usable next-byte pair in journal"
            );
        }
    }

    #[test]
    fn journal_packer_preserves_raw_pairs_reset_salience_and_all_single_pools() {
        for kind in [EpisodeKind::Ostensive, EpisodeKind::ShelfRead, EpisodeKind::Debate] {
            let journal = [
                RawJournalEpisode { kind: EpisodeKind::Ostensive, bytes: vec![b'!'] },
                RawJournalEpisode { kind, bytes: vec![2, b'x', 31, b'y', 3] },
            ];
            for step in [0, 8] {
                let (tokens, targets) = pack_raw_episode_batch(&journal, 2, 4, step).unwrap();
                assert_eq!(tokens, [258, 120, 31, 121].repeat(2));
                assert_eq!(targets, [120, 31, 377, 259].repeat(2));
            }
            for (batch, seq) in [(0, 4), (1, 0), (usize::MAX, 2)] {
                assert_eq!(
                    pack_raw_episode_batch(&journal, batch, seq, 0).unwrap_err(),
                    "invalid journal batch dimensions"
                );
            }
        }
    }

    #[test]
    fn scripted_checkpoints_do_not_use_canonical_resident_basenames() {
        for slot in 0..3 {
            let (_, _, stem) = village_slot_spec(slot);
            assert_eq!(
                scripted_checkpoint_basename(stem).unwrap(),
                format!("{stem}.scripted-development.wmind")
            );
        }
        for invalid in ["", ".", "..", "../vesper", "a/b"] {
            assert!(scripted_checkpoint_basename(invalid).is_err());
        }
    }
}
