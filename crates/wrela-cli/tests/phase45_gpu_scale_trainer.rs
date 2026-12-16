//! Phase 45 (Wave 2A M12 + M12b): Large Sparse Top-2 `2*E8` MoE GPU Trainer &
//! Canonical `WMIND02` `wrela train` CLI
//!
//! End-to-end verification of:
//! 1. `SparseExpertParADTrainer` (`wrela-gpu`) executing Lean-compiled zero-float
//!    `cartridges/std/mind_trainer.Wrela` WGSL + GPU-to-GPU `E8BlockSlab` sync with
//!    `0-LSB` Apple M4 Metal == CPU reference parity and untouched-expert isolation.
//! 2. Full-width `500M` (`56 experts x 1024 x 512`, `28 MiB` `E8BlockSlab` VRAM) and
//!    `2B` (`96 experts x 1024 x 768`, `72 MiB` `E8BlockSlab` VRAM) tiled sparse GPU
//!    training & live `MIND_E8_MATVEC_WGSL` `0-LSB` inference on Apple M4 Metal.
//! 3. Live `wrela train --scale 3m --gpu` == `--cpu` over staged `.wrela-corpus/stages`
//!    (or built-in starter fallback): bit-exact `0-LSB` canonical `WMIND02` (`ExactE8I8`)
//!    checkpoint + Morpheme `PredLang` reading + Physical Chess Rulebook + Mechanism #1/#2
//!    `O(1)` compilation + `RealMindDialogueResident::load_wmind_file` reload.
//! 4. Live `wrela train --scale 500m --gpu` == `--cpu`: bit-exact `0-LSB` streaming
//!    canonical `WMIND02` (`PackedE8Shell1Bit`, `~82 MiB` for `541,280,164` params,
//!    IEEE CRC32 verified) + LIVE `RealMindDialogueResident::load_wmind_file` reload
//!    of the full `541M`-param resident + fail-closed E4 ARC-AGI-3 contamination rejection.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use wrela_gpu::{
    deterministic_expert_master_w, parad_train_step_cpu_ref, sparse_top2_route_experts, GpuContext,
    SparseExpertParADTrainer, SparseMoEParADConfig,
};
use wrela_host::real_mind::backbone::{is_valid_2e8_point, E8QuantizedMatrix};
use wrela_host::real_mind::checkpoint::WMIND02_MAGIC;
use wrela_host::real_mind::dialogue_adapter::RealMindDialogueResident;
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};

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

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn oracle_path() -> PathBuf {
    root().join("spec/.lake/build/bin/wrela-oracle")
}

fn wrela_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_wrela"))
}

/// Auto-discover external `.wrela-corpus/stages` if available on disk (zero hard dependency
/// so offline CI / pop-os without `.wrela-corpus/` gracefully falls back to built-in starter).
fn discover_staged_corpus_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("WRELA_CORPUS_DIR") {
        let p = PathBuf::from(env_dir);
        if p.is_dir() {
            return Some(p);
        }
    }
    let candidates = [
        root().join(".wrela-corpus/stages"),
        PathBuf::from("/Users/ryanwible/projects/wrela-next-next/.wrela-corpus/stages"),
    ];
    candidates.into_iter().find(|p| p.join("stage1_primers.txt").is_file())
}

const TRAINER_WRELA: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;

world ParADScaleTestWorld {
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

fn compile_wgsl(horizon: usize) -> String {
    let mut w: OracleWorker = OracleClient::discover(Some(&oracle_path()))
        .expect("discover wrela-oracle")
        .spawn_worker()
        .expect("spawn oracle worker");
    let anchor = root().join("cartridges/showcase/EmbodiedFrontier.Wrela");
    let linked = w
        .link_file(&anchor, TRAINER_WRELA.as_bytes())
        .expect("link trainer cartridge");
    assert!(linked.accepted, "{}", linked.metadata);
    let stage = format!("parad:wgsl:Agent:loss_probe:{horizon}");
    let rep = w
        .request(Operation::Inspect, &linked.artifact, &stage)
        .expect("parad:wgsl");
    assert!(rep.accepted, "{}", rep.metadata);
    assert_eq!(rep.metadata["adMode"], "agentInternal");
    assert_eq!(rep.metadata["zeroFloat"], true);
    String::from_utf8(rep.artifact).unwrap()
}

fn unpack_u32_e8(codes_u32: &[u32], scales_u32: &[u32]) -> (Vec<i8>, Vec<u16>) {
    let mut q = Vec::with_capacity(codes_u32.len() * 4);
    for &w in codes_u32 {
        for b in w.to_le_bytes() {
            q.push(b as i8);
        }
    }
    let mut s = Vec::with_capacity(scales_u32.len() * 2);
    for &w in scales_u32 {
        s.push((w & 0xFFFF) as u16);
        s.push(((w >> 16) & 0xFFFF) as u16);
    }
    (q, s)
}

fn det_vec(len: usize, seed: u64, bound: i32) -> Vec<i32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    let span = (bound as u64) * 2 + 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % span) as i32 - bound
        })
        .collect()
}

struct TempDir {
    path: PathBuf,
}
impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("wrela_m12b_{tag}_{}_{}", std::process::id(), nanos));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn phase45_sparse_moe_gpu_to_e8_slab_zero_lsb_parity_and_isolation() {
    let wgsl = compile_wgsl(16);
    let cfg = SparseMoEParADConfig {
        agent_id: 21,
        layer_idx: 0,
        num_experts: 16,
        out_dim: 192,
        in_dim: 128,
        batch_size: 8,
        seq_len: 16,
        a_q15: 24576,
        b_q15: 16384,
        huber_delta: 512,
        lr_q12: 320,
        beta_q12: 2048,
        wd_shift: 10,
        max_abs_w: 8192,
        seed: 0x1234_5678,
    };
    let ctx = GpuContext::acquire().expect("GPU adapter required");
    let mut gpu = SparseExpertParADTrainer::new(ctx, &wgsl, cfg, 4).expect("init sparse trainer");

    let router_w = deterministic_expert_master_w(
        cfg.seed ^ 0x524F_5554_4552_3132,
        cfg.layer_idx,
        0,
        cfg.num_experts * cfg.in_dim,
    );
    let mut cpu_state: std::collections::BTreeMap<usize, (Vec<i32>, Vec<i32>)> =
        std::collections::BTreeMap::new();
    let mut cpu_e8: std::collections::BTreeMap<usize, (Vec<u32>, Vec<u32>)> =
        std::collections::BTreeMap::new();
    let p_cfg = cfg.to_parad_cfg();

    let mut all_routed = std::collections::BTreeSet::new();
    for step in 0..6u64 {
        let seq_in = det_vec(cfg.batch_size * cfg.seq_len * cfg.in_dim, 0xAA00 + step * 31, 1200);
        let seq_tgt = det_vec(cfg.batch_size * cfg.seq_len * cfg.out_dim, 0xBB00 + step * 37, 1000);
        let receipt = gpu.train_routed_step(&seq_in, &seq_tgt, None).expect("GPU routed step");

        let bt = cfg.batch_size * cfg.seq_len;
        let mut x_sum = vec![0i32; cfg.in_dim];
        for c in 0..cfg.in_dim {
            let mut acc = 0i64;
            for s in 0..bt {
                acc += seq_in[s * cfg.in_dim + c] as i64;
            }
            x_sum[c] = (acc / (bt as i64)).clamp(-32768, 32767) as i32;
        }
        let (routed, rw) = sparse_top2_route_experts(&router_w, cfg.num_experts, cfg.in_dim, &x_sum);
        assert_eq!(receipt.routed_experts, routed);
        assert_eq!(receipt.route_weights_q8, rw);

        let mut cpu_loss = 0i64;
        for (si, &e) in routed.iter().enumerate() {
            let len = cfg.expert_weight_count();
            let (mw, mom) = cpu_state.entry(e).or_insert_with(|| {
                (
                    deterministic_expert_master_w(cfg.seed, cfg.layer_idx, e, len),
                    vec![0i32; len],
                )
            });
            let rb = parad_train_step_cpu_ref(&p_cfg, mw, mom, &seq_in, &seq_tgt);
            cpu_loss += (rb.total_loss * (rw[si] as i64)) >> 8;
            cpu_e8.insert(e, (rb.e8_codes, rb.e8_scales));
            all_routed.insert(e);
        }
        assert_eq!(receipt.total_loss, cpu_loss, "step {step} loss mismatch");
    }

    assert!(!all_routed.is_empty() && all_routed.len() < cfg.num_experts);
    let x_probe = det_vec(cfg.in_dim, 0x9999_0001, 2048);
    let zero_bias = vec![0i16; cfg.out_dim];

    for &e in &all_routed {
        let (gpu_mw, gpu_mom) = gpu.expert_master_and_mom(e).expect("touched expert");
        let (cpu_mw, cpu_mom) = &cpu_state[&e];
        assert_eq!(gpu_mw, cpu_mw.as_slice(), "expert {e} master_w mismatch");
        assert_eq!(gpu_mom, cpu_mom.as_slice(), "expert {e} momentum mismatch");

        let (gpu_codes, gpu_scales) = gpu.read_expert_e8_packed(e).expect("read E8 slab expert");
        let (cpu_codes, cpu_scales) = &cpu_e8[&e];
        assert_eq!(&gpu_codes, cpu_codes, "expert {e} GPU E8BlockSlab codes mismatch");
        assert_eq!(&gpu_scales, cpu_scales, "expert {e} GPU E8BlockSlab scales mismatch");

        let (q_i8, sc_u16) = unpack_u32_e8(&gpu_codes, &gpu_scales);
        for blk in 0..(cfg.expert_weight_count() / 8) {
            let mut pt = [0i8; 8];
            pt.copy_from_slice(&q_i8[blk * 8..blk * 8 + 8]);
            assert!(is_valid_2e8_point(&pt));
        }
        let mat = E8QuantizedMatrix {
            rows: cfg.out_dim,
            cols: cfg.in_dim,
            q: q_i8,
            scales: sc_u16,
            master: vec![],
        };
        let mut cpu_y = vec![0i32; cfg.out_dim];
        mat.matvec_q12(&x_probe, &zero_bias, &mut cpu_y);
        let gpu_y = gpu
            .infer_e8_batch(&[e as u32], &x_probe, false)
            .expect("GPU E8BlockSlab inference");
        assert_eq!(gpu_y, cpu_y, "expert {e} live E8BlockSlab 0-LSB inference mismatch");
    }

    for e in 0..cfg.num_experts {
        if !all_routed.contains(&e) {
            assert!(gpu.expert_master_and_mom(e).is_none());
            let (c, s) = gpu.read_expert_e8_packed(e).unwrap();
            assert!(c.iter().all(|&w| w == 0) && s.iter().all(|&w| w == 0));
        }
    }
    eprintln!(
        "[phase45_m12b] 16-expert SparseExpertParADTrainer 0-LSB GPU->E8BlockSlab sync & isolation PASS ({}/16 active)",
        all_routed.len()
    );
}

#[test]
fn phase45_scale_500m_and_2b_sparse_gpu_slab_training_and_inference() {
    let wgsl = compile_wgsl(16);

    let cfg_500m = SparseMoEParADConfig {
        agent_id: 500,
        layer_idx: 0,
        num_experts: 56,
        out_dim: 1024,
        in_dim: 512,
        batch_size: 8,
        seq_len: 16,
        a_q15: 24576,
        b_q15: 16384,
        huber_delta: 512,
        lr_q12: 256,
        beta_q12: 2048,
        wd_shift: 10,
        max_abs_w: 8192,
        seed: 500_001,
    };
    let ctx_500m = GpuContext::acquire().expect("GPU adapter required");
    let mut tr_500m = SparseExpertParADTrainer::new(ctx_500m, &wgsl, cfg_500m, 2)
        .expect("init real 500M 56-expert E8BlockSlab trainer");
    let in_500m = det_vec(cfg_500m.batch_size * cfg_500m.seq_len * cfg_500m.in_dim, 0x5001, 1024);
    let tgt_500m = det_vec(cfg_500m.batch_size * cfg_500m.seq_len * cfg_500m.out_dim, 0x5002, 768);
    let rec_500m = tr_500m
        .train_routed_step(&in_500m, &tgt_500m, None)
        .expect("500M routed GPU step");
    assert_eq!(tr_500m.touched_experts(), 2);
    assert_eq!(rec_500m.total_layer_weights, 56 * 1024 * 512);
    assert_eq!(rec_500m.active_expert_weights, 2 * 1024 * 512);

    let exp0_500m = rec_500m.routed_experts[0];
    let (c500, s500) = tr_500m.read_expert_e8_packed(exp0_500m).unwrap();
    let (q500, sc500) = unpack_u32_e8(&c500, &s500);
    let x500 = det_vec(cfg_500m.in_dim, 0x5009, 2048);
    let gpu_y500 = tr_500m.infer_e8_batch(&[exp0_500m as u32], &x500, false).unwrap();
    let mat500 = E8QuantizedMatrix {
        rows: cfg_500m.out_dim,
        cols: cfg_500m.in_dim,
        q: q500,
        scales: sc500,
        master: vec![],
    };
    let mut cpu_y500 = vec![0i32; cfg_500m.out_dim];
    mat500.matvec_q12(&x500, &vec![0i16; cfg_500m.out_dim], &mut cpu_y500);
    assert_eq!(gpu_y500, cpu_y500, "500M 56-expert E8BlockSlab 0-LSB mismatch!");

    let adapter_500m = tr_500m.adapter_info().name.clone();
    drop(tr_500m);

    let cfg_2b = SparseMoEParADConfig {
        agent_id: 2000,
        layer_idx: 0,
        num_experts: 96,
        out_dim: 1024,
        in_dim: 768,
        batch_size: 4,
        seq_len: 16,
        a_q15: 24576,
        b_q15: 16384,
        huber_delta: 512,
        lr_q12: 256,
        beta_q12: 2048,
        wd_shift: 10,
        max_abs_w: 8192,
        seed: 2_000_001,
    };
    let ctx_2b = GpuContext::acquire().expect("GPU adapter required");
    let mut tr_2b = SparseExpertParADTrainer::new(ctx_2b, &wgsl, cfg_2b, 2)
        .expect("init real 2B 96-expert E8BlockSlab trainer");
    let in_2b = det_vec(cfg_2b.batch_size * cfg_2b.seq_len * cfg_2b.in_dim, 0x2B01, 1024);
    let tgt_2b = det_vec(cfg_2b.batch_size * cfg_2b.seq_len * cfg_2b.out_dim, 0x2B02, 768);
    let rec_2b = tr_2b
        .train_routed_step(&in_2b, &tgt_2b, None)
        .expect("2B routed GPU step");
    assert_eq!(tr_2b.touched_experts(), 2);
    assert_eq!(rec_2b.total_layer_weights, 96 * 1024 * 768);
    assert_eq!(rec_2b.active_expert_weights, 2 * 1024 * 768);

    let exp0_2b = rec_2b.routed_experts[0];
    let (c2b, s2b) = tr_2b.read_expert_e8_packed(exp0_2b).unwrap();
    let (q2b, sc2b) = unpack_u32_e8(&c2b, &s2b);
    let x2b = det_vec(cfg_2b.in_dim, 0x2B09, 2048);
    let gpu_y2b = tr_2b.infer_e8_batch(&[exp0_2b as u32], &x2b, false).unwrap();
    let mat2b = E8QuantizedMatrix {
        rows: cfg_2b.out_dim,
        cols: cfg_2b.in_dim,
        q: q2b,
        scales: sc2b,
        master: vec![],
    };
    let mut cpu_y2b = vec![0i32; cfg_2b.out_dim];
    mat2b.matvec_q12(&x2b, &vec![0i16; cfg_2b.out_dim], &mut cpu_y2b);
    assert_eq!(gpu_y2b, cpu_y2b, "2B 96-expert E8BlockSlab 0-LSB mismatch!");

    eprintln!(
        "[phase45_m12b scale slabs on {}]\n  500M layer (56x1024x512 = 29.36M E8 weights, 28 MiB slab): routed={:?} step={}us (0-LSB verified)\n  2B   layer (96x1024x768 = 75.50M E8 weights, 72 MiB slab): routed={:?} step={}us (0-LSB verified)",
        adapter_500m, rec_500m.routed_experts, rec_500m.gpu_step_us, rec_2b.routed_experts, rec_2b.gpu_step_us
    );
}

#[test]
fn phase45_wrela_train_cli_3m_gpu_equals_cpu_zero_lsb_and_wmind02_reload() {
    let tmp = TempDir::new("cli3m_wmind02");
    let gpu_out = tmp.path.join("trained_3m_gpu.wmind");
    let cpu_out = tmp.path.join("trained_3m_cpu.wmind");
    let corpus_dir = discover_staged_corpus_dir();

    let run_cli = |mode: &str, out: &Path| -> serde_json::Value {
        let mut cmd = Command::new(wrela_bin());
        cmd.current_dir(root()).args([
            "train",
            "--scale",
            "3m",
            mode,
            "--steps",
            "4",
            "--batch",
            "8",
            "--seq",
            "16",
            "--checkpoint-every",
            "2",
            "--resident-name",
            "hearth_m12b",
            "--seed",
            "77",
            "--lr",
            "256",
            "--oracle",
            oracle_path().to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]);
        if let Some(ref cdir) = corpus_dir {
            cmd.args(["--corpus", cdir.to_str().unwrap()]);
        }
        let output = cmd.output().expect("spawn wrela train");
        assert!(
            output.status.success(),
            "wrela train 3m {mode} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("parse wrela train JSON")
    };

    let gpu_json = run_cli("--gpu", &gpu_out);
    let cpu_json = run_cli("--cpu", &cpu_out);

    assert_eq!(gpu_json["ok"], true);
    assert_eq!(gpu_json["device"]["gpuExecuted"], true);
    assert_eq!(gpu_json["paradWgsl"]["zeroFloatCertified"], true);
    assert_eq!(gpu_json["paradWgsl"]["adMode"], "agentInternal");
    assert_eq!(gpu_json["checkpoint"]["format"], "WMIND02");
    assert_eq!(gpu_json["checkpoint"]["packMode"], "ExactE8I8");
    assert_eq!(gpu_json["corpus"]["stagedCurriculum"], true);

    // Stage B grounded cognition metrics verified!
    let val_before = gpu_json["cognition"]["reading"]["valBptBeforeQ12"].as_i64().unwrap();
    let val_after = gpu_json["cognition"]["reading"]["valBptAfterQ12"].as_i64().unwrap();
    assert!(val_before > 0 && val_after > 0, "reading eval must run on held-out passages");
    assert_eq!(gpu_json["cognition"]["mechanisms"]["postSleepRollouts"], 0);
    assert_eq!(gpu_json["cognition"]["mechanisms"]["postSleepExact"], true);
    assert!(gpu_json["cognition"]["mechanisms"]["graduatedO1"].as_u64().unwrap() >= 1);

    // 0-LSB EXACT BIT PARITY between Apple M4 Metal --gpu and --cpu reference!
    assert_eq!(gpu_json["training"]["firstLoss"], cpu_json["training"]["firstLoss"]);
    assert_eq!(gpu_json["training"]["lastLoss"], cpu_json["training"]["lastLoss"]);
    assert_eq!(gpu_json["training"]["valLoss"], cpu_json["training"]["valLoss"]);
    assert_eq!(gpu_json["cognition"], cpu_json["cognition"]);
    assert_eq!(gpu_json["checkpoint"]["hash"], cpu_json["checkpoint"]["hash"]);

    let gpu_bytes = fs::read(&gpu_out).expect("read gpu wmind02");
    let cpu_bytes = fs::read(&cpu_out).expect("read cpu wmind02");
    assert!(gpu_bytes.starts_with(WMIND02_MAGIC), "expected WMIND02 magic");
    assert_eq!(gpu_bytes, cpu_bytes, "3m --gpu and --cpu WMIND02 checkpoints must match 0-LSB!");

    // Verify full WMIND02 load roundtrip into live RealMindDialogueResident!
    let (loaded, label) = RealMindDialogueResident::load_wmind_file(&gpu_out)
        .expect("RealMindDialogueResident::load_wmind_file must load GPU-trained WMIND02");
    assert_eq!(label, "hearth_m12b");
    assert_eq!(loaded.mind.backbone.cfg.d_model, 128);
    assert_eq!(loaded.mind.backbone.cfg.num_experts, 16);
    eprintln!(
        "[phase45_m12b cli 3m WMIND02] GPU == CPU 0-LSB PASS (bytes={}, hash={}, reading_bpt={}->{}, chess_legal={}/{}, chess_cap={}/{}, mech_O1_post_r={})",
        gpu_bytes.len(),
        gpu_json["checkpoint"]["hash"],
        val_before,
        val_after,
        gpu_json["cognition"]["chess"]["heldOutLegalCorrect"],
        gpu_json["cognition"]["chess"]["heldOutLegalTotal"],
        gpu_json["cognition"]["chess"]["heldOutCaptureCorrect"],
        gpu_json["cognition"]["chess"]["heldOutCaptureTotal"],
        gpu_json["cognition"]["mechanisms"]["postSleepRollouts"],
    );
}

#[test]
fn phase45_wrela_train_cli_500m_streaming_wmind02_1bit_and_e4_rejection() {
    let tmp = TempDir::new("cli500m_wmind02");
    let gpu_out = tmp.path.join("trained_500m_gpu.wmind");
    let cpu_out = tmp.path.join("trained_500m_cpu.wmind");
    let corpus_dir = discover_staged_corpus_dir();

    let run_500m = |mode: &str, out: &Path| -> serde_json::Value {
        let mut cmd = Command::new(wrela_bin());
        cmd.current_dir(root()).args([
            "train",
            "--scale",
            "500m",
            mode,
            "--steps",
            "2",
            "--batch",
            "4",
            "--seq",
            "16",
            "--resident-name",
            "titan_500m",
            "--seed",
            "500",
            "--lr",
            "256",
            "--oracle",
            oracle_path().to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]);
        if let Some(ref cdir) = corpus_dir {
            cmd.args(["--corpus", cdir.to_str().unwrap()]);
        }
        let output = cmd.output().expect("spawn wrela train 500m");
        assert!(
            output.status.success(),
            "wrela train 500m {mode} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice(&output.stdout).expect("parse 500m JSON")
    };

    let gpu_json = run_500m("--gpu", &gpu_out);
    let cpu_json = run_500m("--cpu", &cpu_out);

    assert_eq!(gpu_json["ok"], true);
    assert_eq!(gpu_json["mindConfig"]["dModel"], 512);
    assert_eq!(gpu_json["mindConfig"]["numLayers"], 8);
    assert_eq!(gpu_json["mindConfig"]["numExperts"], 56);
    assert_eq!(gpu_json["mindConfig"]["dExpert"], 1024);
    assert_eq!(gpu_json["mindConfig"]["vocabSize"], 1024);
    assert_eq!(
        gpu_json["accounting"]["totalLearnedParams"].as_u64().unwrap(),
        541_280_164
    );
    assert_eq!(gpu_json["checkpoint"]["format"], "WMIND02");
    assert_eq!(gpu_json["checkpoint"]["packMode"], "PackedE8Shell1Bit");

    // 0-LSB EXACT BIT PARITY across the entire ~82 MiB canonical WMIND02 file!
    assert_eq!(gpu_json["training"]["firstLoss"], cpu_json["training"]["firstLoss"]);
    assert_eq!(gpu_json["training"]["lastLoss"], cpu_json["training"]["lastLoss"]);
    assert_eq!(gpu_json["training"]["valLoss"], cpu_json["training"]["valLoss"]);
    assert_eq!(gpu_json["checkpoint"]["hash"], cpu_json["checkpoint"]["hash"]);
    assert_eq!(gpu_json["checkpoint"]["bytes"], cpu_json["checkpoint"]["bytes"]);

    let gpu_wmind = fs::read(&gpu_out).expect("read 500m gpu WMIND02");
    let cpu_wmind = fs::read(&cpu_out).expect("read 500m cpu WMIND02");
    assert_eq!(gpu_wmind, cpu_wmind, "500m --gpu and --cpu WMIND02 files must match 0-LSB!");
    assert!(gpu_wmind.starts_with(WMIND02_MAGIC));
    assert!(
        gpu_wmind.len() >= 75 * 1024 * 1024 && gpu_wmind.len() <= 96 * 1024 * 1024,
        "expected ~82 MiB PackedE8Shell1Bit WMIND02 for 541M params, got {} bytes",
        gpu_wmind.len()
    );
    let payload = &gpu_wmind[..gpu_wmind.len() - 4];
    let stored_crc = u32::from_le_bytes(gpu_wmind[gpu_wmind.len() - 4..].try_into().unwrap());
    assert_eq!(crc32_ieee(payload), stored_crc, "500m WMIND02 CRC32 mismatch!");

    // LIVE reload of the FULL 541M-parameter ~82 MiB WMIND02 checkpoint via RealMindDialogueResident!
    let (loaded_500m, label) = RealMindDialogueResident::load_wmind_file(&gpu_out)
        .expect("RealMindDialogueResident::load_wmind_file must load streaming 541M WMIND02!");
    assert_eq!(label, "titan_500m");
    assert_eq!(loaded_500m.mind.backbone.cfg.d_model, 512);
    assert_eq!(loaded_500m.mind.backbone.cfg.num_layers, 8);
    assert_eq!(loaded_500m.mind.backbone.cfg.num_experts, 56);
    assert_eq!(loaded_500m.mind.backbone.cfg.d_expert, 1024);
    assert_eq!(loaded_500m.mind.backbone.layers.len(), 8);
    assert_eq!(loaded_500m.mind.backbone.layers[0].experts.len(), 56);
    assert!(
        loaded_500m.mind.backbone.layers[0].experts[0].w_up.master.is_empty(),
        "WMIND02 inference load must keep dense i16 masters empty!"
    );
    drop(loaded_500m);

    // Negative control: E4 sealed ARC-AGI-3 contamination in --corpus MUST fail closed!
    let dirty_dir = tmp.path.join("dirty_corpus");
    fs::create_dir_all(&dirty_dir).unwrap();
    fs::write(
        dirty_dir.join("leak.txt"),
        "This corpus accidentally contains arc-agi-3 benchmark evaluation puzzles.",
    )
    .unwrap();
    let rejected_out = tmp.path.join("should_not_exist.wmind");
    let bad = Command::new(wrela_bin())
        .current_dir(root())
        .args([
            "train",
            "--scale",
            "3m",
            "--gpu",
            "--corpus",
            dirty_dir.to_str().unwrap(),
            "--steps",
            "1",
            "--oracle",
            oracle_path().to_str().unwrap(),
            "--out",
            rejected_out.to_str().unwrap(),
        ])
        .output()
        .expect("spawn contaminated wrela train");
    assert!(!bad.status.success(), "contaminated corpus MUST be rejected fail-closed");
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(
        stderr.contains("E4 contamination violation"),
        "expected E4 contamination error, got: {stderr}"
    );
    assert!(!rejected_out.exists(), "contaminated run must not write output checkpoint");

    let mib_x10 = (gpu_wmind.len() as u64 * 10) / (1024 * 1024);
    eprintln!(
        "[phase45_m12b cli 500m WMIND02] GPU == CPU 0-LSB PASS (params=541280164, bytes={} [{}.{} MiB], crc32=OK, LIVE_load_wmind_file=OK, E4_contamination_rejected=true)",
        gpu_wmind.len(),
        mib_x10 / 10,
        mib_x10 % 10,
    );
}
