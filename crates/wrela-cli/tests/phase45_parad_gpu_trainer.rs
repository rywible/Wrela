//! Phase 45 (Wave 2.1 M11): Wrela-Authored Pure-Integer Batched GPU Sequence Trainer
//!
//! End-to-end verification of `cartridges/std/mind_trainer.Wrela` +
//! `WrelaBackends.ParADCode` (`parad:wgsl:...` / `parad:wasm:...`) +
//! `wrela_gpu::ParADGpuTrainer`:
//! 1. Compile-time `ADMode.agentInternal` BlanketScope gate (rejects `@world`
//!    reads in dynamics or probes with `E8001`; rejects missing `MindTrainer`
//!    steps with `E9140`) + `naga` zero-float / `<= 8` storage / `<= 16 KiB` SRAM audit.
//! 2. 3-way exact `0-LSB` parity across 10 consecutive batched training steps:
//!    checked `.Wrela` Wasm32 (`wasmtime`) == Apple M4 Metal (`ParADGpuTrainer`)
//!    == independent CPU reference (`parad_train_step_cpu_ref`), PLUS bit-exact
//!    `2*E8` handoff into `MindGpuEngine::e8_matvec_q12_batch` & `backbone::quantize_e8_block`.
//! 3. Genuine multi-step temporal sequence learning with >4x held-out validation
//!    loss reduction, strict per-agent VRAM slab isolation, and zero-LR control.
//! 4. Batched GPU throughput benchmarks at `B=64×T=32 (64×64)` and `B=256×T=64 (128×128)`
//!    with honest `tokens/sec` and GPU vs Wasmtime speedup.

use std::path::{Path, PathBuf};
use std::time::Instant;
use wrela_gpu::{
    parad_train_step_cpu_ref, validate_wgsl_zero_float, AgentSlabSpec, GpuContext, MindGpuEngine,
    ParADGpuTrainer, ParADTrainerConfig, ParADTrainerReadback,
};
use wrela_host::real_mind::backbone::{is_valid_2e8_point, quantize_e8_block, E8QuantizedMatrix};
use wrela_host::{HostConfig, ReturnVal, WrelaHost, WrelaInstance};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn spawn_worker() -> OracleWorker {
    OracleClient::discover(Some(&root().join("spec/.lake/build/bin/wrela-oracle")))
        .expect("discover wrela-oracle")
        .spawn_worker()
        .expect("spawn wrela-oracle worker")
}

/// Valid blanket-clean `.Wrela` cartridge importing `std/mind_trainer.Wrela`
/// (which in turn imports `std/pred_lang.Wrela`).
const VALID_PARAD_TRAINER_WRELA: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;

world ParADTrainerWorld {
  clock fast = @1x;
  index Agent = fin(8);

  field world_secret[Agent] : i32 = 42 @world;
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

/// Negative control A: world-scoped dynamics reading `@world` field -> MUST fail `E8001`.
const WORLD_DYNAMICS_BREACH_WRELA: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;

world ParADBreachDynWorld {
  clock fast = @1x;
  index Agent = fin(8);

  field world_secret[Agent] : i32 = 42 @world;
  field h[Agent] : i32 = 0 @mind;
  field u[Agent] : i32 = 16 @mind;

  dynamics step_world @fast (locality: 0, rewind: none) {
    for a: Agent {
      shear h[a] += clamp(world_secret[a], 0, 32767);
    }
  }

  probe loss_probe { reduce(+, 0, for a: Agent => h[a]); }
}
"#;

/// Negative control B: probe reads `@world` field `world_secret[a]` -> MUST fail `E8003`.
const WORLD_PROBE_BREACH_WRELA: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;

world ParADBreachProbeWorld {
  clock fast = @1x;
  index Agent = fin(8);

  field world_secret[Agent] : i32 = 42 @world;
  field h[Agent] : i32 = 0 @mind;
  field u[Agent] : i32 = 16 @mind;

  dynamics policy @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent {
      shear h[a] += clamp(u[a], 0, 32767);
    }
  }

  probe loss_probe { reduce(+, 0, for a: Agent => world_secret[a]); }
}
"#;

/// Negative control C: omits `std/mind_trainer.Wrela` -> MUST fail `E9140`.
const MISSING_MIND_TRAINER_WRELA: &str = r#"
world ParADMissingStepsWorld {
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

fn link_inline(w: &mut OracleWorker, src: &str) -> Vec<u8> {
    let anchor = root().join("cartridges/showcase/EmbodiedFrontier.Wrela");
    let linked = w
        .link_file(&anchor, src.as_bytes())
        .expect("link inline ParAD cartridge");
    assert!(linked.accepted, "link failed: {}", linked.metadata);
    linked.artifact
}

/// Deterministic xorshift64 PRNG for pure-integer test tensors.
struct Rng64(u64);
impl Rng64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn next_signed(&mut self, bound: i32) -> i32 {
        let span = (bound as u64) * 2 + 1;
        (self.next_u64() % span) as i32 - bound
    }
}

/// Audited Wasmtime harness executing Lean-emitted `parad-wasm` via `WrelaHost`
/// (which enforces zero-float Wasm binary audit + fuel metering) using the exact
/// linear memory ABI defined in `spec/WrelaBackends/ParADCode.lean`.
struct WasmParADRunner {
    vm: WrelaInstance,
    cfg: ParADTrainerConfig,
    ptr_inputs: usize,
    ptr_targets: usize,
    ptr_weights: usize,
    ptr_scratch: usize,
    ptr_e8_codes: usize,
    ptr_e8_scales: usize,
}

impl WasmParADRunner {
    fn new(wasm_bytes: &[u8], cfg: ParADTrainerConfig, init_master_w: &[i32]) -> Self {
        cfg.validate().expect("valid cfg");
        let n_w = cfg.weight_count();
        let in_bytes = cfg.batch_size * cfg.seq_len * cfg.in_dim * 4;
        let tgt_bytes = cfg.batch_size * cfg.seq_len * cfg.out_dim * 4;
        let w_bytes = 3 * n_w * 4;
        let scr_bytes = (2 * cfg.batch_size * cfg.seq_len * cfg.out_dim
            + cfg.batch_size * cfg.out_dim)
            * 4;
        let codes_bytes = (n_w / 4) * 4;
        let scales_bytes = (n_w / 16) * 4;

        let align64 = |x: usize| (x + 63) & !63;
        let ptr_inputs = 65536usize;
        let ptr_targets = align64(ptr_inputs + in_bytes);
        let ptr_weights = align64(ptr_targets + tgt_bytes);
        let ptr_scratch = align64(ptr_weights + w_bytes);
        let ptr_e8_codes = align64(ptr_scratch + scr_bytes);
        let ptr_e8_scales = align64(ptr_e8_codes + codes_bytes);
        let total_needed = align64(ptr_e8_scales + scales_bytes);
        let max_mem_bytes = total_needed.max(64 * 65536).next_multiple_of(65536);

        let host = WrelaHost::new(HostConfig {
            max_instances: 1,
            max_memory_bytes: max_mem_bytes,
            ..HostConfig::default()
        })
        .expect("WrelaHost::new");
        let program = host
            .compile(wasm_bytes)
            .expect("WrelaHost audited compile of parad-wasm");
        let mut vm = program.instantiate().expect("instantiate parad-wasm");

        let cur_bytes = vm.memory_bytes();
        if total_needed > cur_bytes {
            let extra_pages = (total_needed - cur_bytes).div_ceil(65536);
            let res = vm
                .call_args(
                    "parad_grow_pages",
                    &[ReturnVal::I32(extra_pages as u32)],
                    1_000_000,
                )
                .expect("parad_grow_pages");
            assert_ne!(
                res.return_val,
                Some(ReturnVal::I32(u32::MAX)),
                "wasm memory.grow failed"
            );
        }

        let mut runner = Self {
            vm,
            cfg,
            ptr_inputs,
            ptr_targets,
            ptr_weights,
            ptr_scratch,
            ptr_e8_codes,
            ptr_e8_scales,
        };
        runner.write_header();
        let mut w_opt = vec![0i32; 3 * n_w];
        w_opt[..n_w].copy_from_slice(init_master_w);
        runner.write_i32_slice(ptr_weights, &w_opt);
        runner
    }

    fn write_header(&mut self) {
        let cfg_words = self.cfg.to_uniform_words();
        self.write_u32_slice(0, &cfg_words);
        let ptrs = [
            self.ptr_inputs as u32,
            self.ptr_targets as u32,
            self.ptr_weights as u32,
            self.ptr_scratch as u32,
            self.ptr_e8_codes as u32,
            self.ptr_e8_scales as u32,
        ];
        self.write_u32_slice(64, &ptrs);
    }

    fn write_u32_slice(&mut self, byte_off: usize, data: &[u32]) {
        let mem = self.vm.linear_memory_mut();
        for (i, &w) in data.iter().enumerate() {
            mem[byte_off + i * 4..byte_off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn write_i32_slice(&mut self, byte_off: usize, data: &[i32]) {
        let mem = self.vm.linear_memory_mut();
        for (i, &w) in data.iter().enumerate() {
            mem[byte_off + i * 4..byte_off + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }

    fn read_i32_slice(&self, byte_off: usize, count: usize) -> Vec<i32> {
        let mem = self.vm.linear_memory();
        (0..count)
            .map(|i| {
                let b = &mem[byte_off + i * 4..byte_off + i * 4 + 4];
                i32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
            .collect()
    }

    fn read_u32_slice(&self, byte_off: usize, count: usize) -> Vec<u32> {
        let mem = self.vm.linear_memory();
        (0..count)
            .map(|i| {
                let b = &mem[byte_off + i * 4..byte_off + i * 4 + 4];
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
            .collect()
    }

    fn train_step(&mut self, seq_inputs: &[i32], seq_targets: &[i32]) {
        self.write_i32_slice(self.ptr_inputs, seq_inputs);
        self.write_i32_slice(self.ptr_targets, seq_targets);
        let fuel = 5_000_000_000u64;
        for name in [
            "parad_bptt_fwd_bwd",
            "parad_grad_reduce",
            "parad_muon_ortho_update",
            "parad_e8_requant",
        ] {
            let res = self
                .vm
                .call_args(name, &[], fuel)
                .unwrap_or_else(|e| panic!("{name} trapped: {e}"));
            assert_eq!(res.return_val, Some(ReturnVal::I32(0)), "{name} rc");
        }
    }

    fn readback(&self) -> ParADTrainerReadback {
        let n_w = self.cfg.weight_count();
        let w_all = self.read_i32_slice(self.ptr_weights, 3 * n_w);
        let master_w = w_all[0..n_w].to_vec();
        let momentum = w_all[n_w..2 * n_w].to_vec();
        let grad_w = w_all[2 * n_w..3 * n_w].to_vec();
        let e8_codes = self.read_u32_slice(self.ptr_e8_codes, n_w / 4);
        let e8_scales = self.read_u32_slice(self.ptr_e8_scales, n_w / 16);
        let bt_out = self.cfg.batch_size * self.cfg.seq_len * self.cfg.out_dim;
        let loss_out = self.read_i32_slice(
            self.ptr_scratch + 2 * bt_out * 4,
            self.cfg.batch_size * self.cfg.out_dim,
        );
        let total_loss: i64 = loss_out.iter().map(|&v| v as i64).sum();
        ParADTrainerReadback {
            master_w,
            momentum,
            grad_w,
            e8_codes,
            e8_scales,
            loss_out,
            total_loss,
        }
    }
}

/// Generate a pure-integer multi-step temporal sequence dataset driven by a hidden
/// ground-truth weight matrix `w_star` through the exact `PredLang.ssm_step_q15` recurrence.
fn generate_ssm_sequence_batch(
    cfg: &ParADTrainerConfig,
    w_star: &[i32],
    seed: u64,
) -> (Vec<i32>, Vec<i32>) {
    let mut rng = Rng64::new(seed);
    let mut inputs = vec![0i32; cfg.batch_size * cfg.seq_len * cfg.in_dim];
    for x in &mut inputs {
        *x = rng.next_signed(1536);
    }
    let mut targets = vec![0i32; cfg.batch_size * cfg.seq_len * cfg.out_dim];
    let a = cfg.a_q15.clamp(0, 32700);
    let b_param = cfg.b_q15.clamp(-32700, 32700);
    for b in 0..cfg.batch_size {
        for r in 0..cfg.out_dim {
            let mut h_prev = 0i32;
            let row_base = r * cfg.in_dim;
            for t in 0..cfg.seq_len {
                let x_base = (b * cfg.seq_len + t) * cfg.in_dim;
                let mut dot: i64 = 0;
                for c in 0..cfg.in_dim {
                    dot += (w_star[row_base + c] as i64) * (inputs[x_base + c] as i64);
                }
                let drv_q12 = (dot >> 10).clamp(-32768, 32767) as i32;
                let rec = (h_prev.clamp(-32768, 32767) * a) >> 15;
                let drv = (drv_q12.clamp(-32768, 32767) * b_param) >> 15;
                let h_new = (rec + drv).clamp(-32768, 32767);
                targets[(b * cfg.seq_len + t) * cfg.out_dim + r] = h_new;
                h_prev = h_new;
            }
        }
    }
    (inputs, targets)
}

#[test]
fn phase45_parad_blanket_scope_and_zero_float_certification() {
    let mut w = spawn_worker();
    let valid_src = link_inline(&mut w, VALID_PARAD_TRAINER_WRELA);

    // 1. Positive control: valid @internal cartridge compiles to BOTH zero-float WGSL & Wasm32.
    let wgsl_rep = w
        .request(Operation::Inspect, &valid_src, "parad:wgsl:Agent:loss_probe:32")
        .expect("parad:wgsl request");
    assert!(wgsl_rep.accepted, "parad:wgsl rejected: {}", wgsl_rep.metadata);
    assert_eq!(wgsl_rep.metadata["adMode"], "agentInternal");
    assert_eq!(wgsl_rep.metadata["agentDomain"], "Agent");
    assert_eq!(wgsl_rep.metadata["probeName"], "loss_probe");
    assert_eq!(wgsl_rep.metadata["horizonTicks"], 32);
    assert_eq!(wgsl_rep.metadata["reluOpCount"], 1);
    assert_eq!(wgsl_rep.metadata["tapeBitsPerStep"], 8);
    assert_eq!(wgsl_rep.metadata["zeroFloat"], true);

    let wgsl_str = String::from_utf8(wgsl_rep.artifact.clone()).expect("utf8 wgsl");
    let audit = validate_wgsl_zero_float(&wgsl_str)
        .expect("Lean-emitted ParAD WGSL must pass naga zero-float & uniformity audit");
    assert!(audit.zero_float_certified);
    assert_eq!(audit.storage_buffers, 6);
    assert!(audit.storage_buffers <= 8);
    assert!(audit.workgroup_shared_bytes <= 16_384);
    assert_eq!(audit.workgroup_shared_bytes, 772);
    for entry in [
        "bptt_fwd_bwd_main",
        "grad_reduce_main",
        "muon_ortho_update_main",
        "e8_requant_main",
    ] {
        assert!(
            audit.entry_points.iter().any(|e| e == entry),
            "missing WGSL entry {entry}"
        );
    }

    let wasm_rep = w
        .request(Operation::Inspect, &valid_src, "parad:wasm:Agent:loss_probe:32")
        .expect("parad:wasm request");
    assert!(wasm_rep.accepted, "parad:wasm rejected: {}", wasm_rep.metadata);
    assert_eq!(wasm_rep.metadata["adMode"], "agentInternal");
    assert_eq!(wasm_rep.metadata["zeroFloat"], true);
    assert!(wasm_rep.artifact.starts_with(b"\0asm"), "valid wasm magic");
    let host = WrelaHost::new(HostConfig {
        max_instances: 1,
        max_memory_bytes: 64 * 65536,
        ..HostConfig::default()
    })
    .expect("WrelaHost");
    host.compile(&wasm_rep.artifact)
        .expect("WrelaHost must zero-float audit and compile parad-wasm binary");

    // 2. Negative control A: @world read in dynamics MUST fail with E8001 BlanketScope violation.
    let dyn_breach = link_inline(&mut w, WORLD_DYNAMICS_BREACH_WRELA);
    let dyn_rep = w
        .request(Operation::Inspect, &dyn_breach, "parad:wgsl:Agent:loss_probe:32")
        .expect("breach dyn request");
    assert!(!dyn_rep.accepted, "world-reading dynamics MUST be rejected");
    assert_eq!(
        dyn_rep.metadata["code"], "E8001",
        "expected E8001 BlanketScope error, got: {}",
        dyn_rep.metadata
    );

    // 3. Negative control B: @world read in probe MUST fail BlanketScope probe check (E8003).
    let probe_breach = link_inline(&mut w, WORLD_PROBE_BREACH_WRELA);
    let probe_rep = w
        .request(Operation::Inspect, &probe_breach, "parad:wasm:Agent:loss_probe:32")
        .expect("breach probe request");
    assert!(!probe_rep.accepted, "world-reading probe MUST be rejected");
    assert_eq!(
        probe_rep.metadata["code"], "E8003",
        "expected E8003 inaccessible @world probe error, got: {}",
        probe_rep.metadata
    );

    // 4. Negative control C: missing MindTrainer steps MUST fail with E9140.
    let missing = link_inline(&mut w, MISSING_MIND_TRAINER_WRELA);
    let miss_rep = w
        .request(Operation::Inspect, &missing, "parad:wgsl:Agent:loss_probe:32")
        .expect("missing steps request");
    assert!(!miss_rep.accepted, "missing MindTrainer steps MUST be rejected");
    assert_eq!(
        miss_rep.metadata["code"], "E9140",
        "expected E9140 missing trainer step error, got: {}",
        miss_rep.metadata
    );
}

#[test]
fn phase45_parad_three_way_zero_lsb_parity_and_e8_handoff() {
    let mut w = spawn_worker();
    let valid_src = link_inline(&mut w, VALID_PARAD_TRAINER_WRELA);
    let wgsl_rep = w
        .request(Operation::Inspect, &valid_src, "parad:wgsl:Agent:loss_probe:16")
        .expect("parad:wgsl");
    assert!(wgsl_rep.accepted, "{}", wgsl_rep.metadata);
    let wgsl_str = String::from_utf8(wgsl_rep.artifact).unwrap();

    let wasm_rep = w
        .request(Operation::Inspect, &valid_src, "parad:wasm:Agent:loss_probe:16")
        .expect("parad:wasm");
    assert!(wasm_rep.accepted, "{}", wasm_rep.metadata);

    let cfg = ParADTrainerConfig {
        agent_id: 7,
        out_dim: 32,
        in_dim: 32,
        batch_size: 16,
        seq_len: 16,
        a_q15: 24576,      // 0.75
        b_q15: 16384,      // 0.50
        huber_delta: 512,
        lr_q12: 384,
        beta_q12: 3072,    // 0.75 momentum
        wd_shift: 9,       // ~1/512 weight decay
        max_abs_w: 8192,
    };

    let mut rng = Rng64::new(0xDEAD_BEEF_1234);
    let n_w = cfg.weight_count();
    let mut init_w: Vec<i32> = (0..n_w).map(|_| rng.next_signed(1200)).collect();
    // Inject an all-zero block and extremal values to stress 2*E8 zero-block & saturation paths.
    for x in &mut init_w[0..8] {
        *x = 0;
    }
    init_w[8] = 8192;
    init_w[9] = -8192;

    let mut wasm_runner = WasmParADRunner::new(&wasm_rep.artifact, cfg, &init_w);
    let mut cpu_w = init_w.clone();
    let mut cpu_mom = vec![0i32; n_w];

    let gpu_ctx = GpuContext::acquire().expect("Apple M4 Metal / Vulkan adapter required");
    let trainer = ParADGpuTrainer::new(gpu_ctx, &wgsl_str).expect("init ParADGpuTrainer");
    let mut gpu_slab = trainer.create_slab(cfg, &init_w).expect("create GPU slab");

    let mut last_cpu = None;
    for step in 0..10u64 {
        let mut inputs = vec![0i32; cfg.batch_size * cfg.seq_len * cfg.in_dim];
        let mut targets = vec![0i32; cfg.batch_size * cfg.seq_len * cfg.out_dim];
        let mut s_rng = Rng64::new(0xA5A5_0000 + step * 7919);
        for x in &mut inputs {
            *x = s_rng.next_signed(4096);
        }
        for y in &mut targets {
            *y = s_rng.next_signed(4096);
        }
        // Inject a saturating burst on batch 0 to exercise 1-bit LandauerTape masking!
        for x in &mut inputs[0..cfg.in_dim] {
            *x = 32767;
        }

        wasm_runner.train_step(&inputs, &targets);
        trainer
            .train_step(&mut gpu_slab, &inputs, &targets)
            .expect("GPU train_step");
        last_cpu = Some(parad_train_step_cpu_ref(
            &cfg,
            &mut cpu_w,
            &mut cpu_mom,
            &inputs,
            &targets,
        ));
    }

    let cpu_rb = last_cpu.unwrap();
    let wasm_rb = wasm_runner.readback();
    let gpu_rb = trainer.readback(&gpu_slab).expect("GPU readback");

    // 3-way exact 0-LSB parity across ALL tensors!
    assert_eq!(wasm_rb.loss_out, cpu_rb.loss_out, "Wasm != CPU loss_out");
    assert_eq!(gpu_rb.loss_out, cpu_rb.loss_out, "GPU != CPU loss_out");
    assert_eq!(wasm_rb.grad_w, cpu_rb.grad_w, "Wasm != CPU grad_w");
    assert_eq!(gpu_rb.grad_w, cpu_rb.grad_w, "GPU != CPU grad_w");
    assert_eq!(wasm_rb.momentum, cpu_rb.momentum, "Wasm != CPU momentum");
    assert_eq!(gpu_rb.momentum, cpu_rb.momentum, "GPU != CPU momentum");
    assert_eq!(wasm_rb.master_w, cpu_rb.master_w, "Wasm != CPU master_w");
    assert_eq!(gpu_rb.master_w, cpu_rb.master_w, "GPU != CPU master_w");
    assert_eq!(wasm_rb.e8_codes, cpu_rb.e8_codes, "Wasm != CPU e8_codes");
    assert_eq!(gpu_rb.e8_codes, cpu_rb.e8_codes, "GPU != CPU e8_codes");
    assert_eq!(wasm_rb.e8_scales, cpu_rb.e8_scales, "Wasm != CPU e8_scales");
    assert_eq!(gpu_rb.e8_scales, cpu_rb.e8_scales, "GPU != CPU e8_scales");
    assert_eq!(wasm_rb.fnv1a_hash(), gpu_rb.fnv1a_hash());
    assert_eq!(gpu_rb.fnv1a_hash(), cpu_rb.fnv1a_hash());

    // Verify bit-exact 2*E8 compatibility with `backbone::quantize_e8_block` AND
    // direct live GPU inference handoff into `MindGpuEngine::e8_matvec_q12_batch`!
    let (gpu_q_i8, gpu_sc_u16) = gpu_rb.unpack_e8_weights();
    assert_eq!(gpu_q_i8.len(), n_w);
    assert_eq!(gpu_sc_u16.len(), n_w / 8);

    for blk in 0..(n_w / 8) {
        let mut src_i16 = [0i16; 8];
        for i in 0..8 {
            src_i16[i] = gpu_rb.master_w[blk * 8 + i].clamp(-32768, 32767) as i16;
        }
        let (ref_q, ref_sc) = quantize_e8_block(&src_i16);
        let mut got_q = [0i8; 8];
        got_q.copy_from_slice(&gpu_q_i8[blk * 8..blk * 8 + 8]);
        assert!(is_valid_2e8_point(&got_q), "invalid 2*E8 code at block {blk}");
        assert_eq!(got_q, ref_q, "GPU e8_requant != backbone::quantize_e8_block codes at block {blk}");
        assert_eq!(gpu_sc_u16[blk], ref_sc, "GPU e8_requant != backbone::quantize_e8_block scale at block {blk}");
    }

    // Handoff directly into `MindGpuEngine::create_e8_slab` and check 0-LSB inference parity!
    let infer_ctx = GpuContext::acquire().expect("acquire inference GPU ctx");
    let mind_engine = MindGpuEngine::new(infer_ctx).expect("MindGpuEngine init");
    let biases = vec![0i16; cfg.out_dim];
    let slab_spec = AgentSlabSpec {
        agent_id: cfg.agent_id,
        num_experts: 1,
        out_dim: cfg.out_dim,
        in_dim: cfg.in_dim,
    };
    let e8_slab = mind_engine
        .create_e8_slab(slab_spec, &gpu_q_i8, &gpu_sc_u16, &biases, 1)
        .expect("create E8BlockSlab from GPU-trained weights");

    let e8_cpu_mat = E8QuantizedMatrix {
        rows: cfg.out_dim,
        cols: cfg.in_dim,
        q: gpu_q_i8,
        scales: gpu_sc_u16,
        master: gpu_rb.master_w.iter().map(|&v| v as i16).collect(),
    };
    let mut x_rng = Rng64::new(0x5555_AAAA);
    let x_vec: Vec<i32> = (0..cfg.in_dim).map(|_| x_rng.next_signed(2048)).collect();
    let gpu_infer_y = mind_engine
        .e8_matvec_q12_batch(&e8_slab, &[0u32], &x_vec, false)
        .expect("GPU E8 matvec");
    let mut cpu_infer_y = vec![0i32; cfg.out_dim];
    e8_cpu_mat.matvec_q12(&x_vec, &biases, &mut cpu_infer_y);
    assert_eq!(
        gpu_infer_y, cpu_infer_y,
        "0-LSB E8 inference handoff mismatch after GPU training!"
    );
    eprintln!(
        "[phase45_parad] 10-step 3-way 0-LSB PASS (Wasmtime == {} == CPU ref, hash={:#018x}) + 0-LSB E8BlockSlab inference handoff PASS",
        trainer.adapter_info().name,
        gpu_rb.fnv1a_hash()
    );
}

#[test]
fn phase45_parad_held_out_convergence_and_slab_isolation() {
    let mut w = spawn_worker();
    let valid_src = link_inline(&mut w, VALID_PARAD_TRAINER_WRELA);
    let wgsl_rep = w
        .request(Operation::Inspect, &valid_src, "parad:wgsl:Agent:loss_probe:16")
        .expect("parad:wgsl");
    assert!(wgsl_rep.accepted, "{}", wgsl_rep.metadata);
    let wgsl_str = String::from_utf8(wgsl_rep.artifact).unwrap();

    let base_cfg = ParADTrainerConfig {
        agent_id: 0,
        out_dim: 16,
        in_dim: 32,
        batch_size: 16,
        seq_len: 16,
        a_q15: 24576,      // 0.75 temporal memory
        b_q15: 16384,      // 0.50 input drive
        huber_delta: 512,
        lr_q12: 512,
        beta_q12: 2048,    // 0.50 momentum
        wd_shift: 0,
        max_abs_w: 8192,
    };

    // Ground-truth plant weight matrix W_star
    let mut rng = Rng64::new(0xCAFE_BABE_0001);
    let n_w = base_cfg.weight_count();
    let w_star: Vec<i32> = (0..n_w).map(|_| rng.next_signed(384)).collect();

    // Separate training and held-out validation temporal sequence batches.
    let (train_in, train_tgt) = generate_ssm_sequence_batch(&base_cfg, &w_star, 0x1001_0001);
    let (val_in, val_tgt) = generate_ssm_sequence_batch(&base_cfg, &w_star, 0x2002_0002);

    let gpu_ctx = GpuContext::acquire().expect("GPU adapter required");
    let trainer = ParADGpuTrainer::new(gpu_ctx, &wgsl_str).expect("init ParADGpuTrainer");

    // Agent 0 starts from zeros; Agent 1 starts from distinct non-zero weights and MUST remain untouched.
    let init_w_a0 = vec![0i32; n_w];
    let init_w_a1: Vec<i32> = (0..n_w).map(|i| ((i as i32 * 37) % 511) - 255).collect();
    let mut slab_a0 = trainer.create_slab(base_cfg, &init_w_a0).expect("slab a0");
    let cfg_a1 = ParADTrainerConfig {
        agent_id: 1,
        ..base_cfg
    };
    let slab_a1 = trainer.create_slab(cfg_a1, &init_w_a1).expect("slab a1");
    let hash_a1_before = trainer.slab_hash(&slab_a1).expect("hash a1 before");

    let train_loss_init = trainer
        .eval_loss_only(&slab_a0, &train_in, &train_tgt)
        .expect("eval train init");
    let val_loss_init = trainer
        .eval_loss_only(&slab_a0, &val_in, &val_tgt)
        .expect("eval val init");
    assert!(train_loss_init > 0 && val_loss_init > 0);

    // Negative control: lr_q12 = 0, wd_shift = 0 must keep master_w bit-identical!
    let zero_lr_cfg = ParADTrainerConfig {
        lr_q12: 0,
        wd_shift: 0,
        ..base_cfg
    };
    let mut slab_ctrl = trainer.create_slab(zero_lr_cfg, &init_w_a1).expect("ctrl slab");
    trainer
        .train_step(&mut slab_ctrl, &train_in, &train_tgt)
        .expect("zero-lr step");
    assert_eq!(
        trainer.readback(&slab_ctrl).unwrap().master_w,
        init_w_a1,
        "zero-LR negative control must preserve master_w bit-for-bit"
    );

    // Train Agent 0 for 48 steps on GPU with pure-integer stepped LR schedule.
    for step in 0..48 {
        let lr = if step < 12 {
            512
        } else if step < 24 {
            256
        } else if step < 36 {
            128
        } else {
            64
        };
        let step_cfg = ParADTrainerConfig {
            lr_q12: lr,
            ..base_cfg
        };
        trainer
            .train_step_with_cfg(&mut slab_a0, step_cfg, &train_in, &train_tgt)
            .expect("gpu train step");
    }

    let train_loss_final = trainer
        .eval_loss_only(&slab_a0, &train_in, &train_tgt)
        .expect("eval train final");
    let val_loss_final = trainer
        .eval_loss_only(&slab_a0, &val_in, &val_tgt)
        .expect("eval val final");
    let hash_a1_after = trainer.slab_hash(&slab_a1).expect("hash a1 after");

    eprintln!(
        "[phase45_parad convergence] train_loss: {} -> {} ({}x drop), held_out_val_loss: {} -> {} ({}x drop), agent1_isolated={}",
        train_loss_init,
        train_loss_final,
        train_loss_init / train_loss_final.max(1),
        val_loss_init,
        val_loss_final,
        val_loss_init / val_loss_final.max(1),
        hash_a1_before == hash_a1_after
    );

    assert!(
        train_loss_final * 4 < train_loss_init,
        "expected >4x train loss drop: init={train_loss_init}, final={train_loss_final}"
    );
    assert!(
        val_loss_final * 4 < val_loss_init,
        "expected >4x held-out validation loss drop: init={val_loss_init}, final={val_loss_final}"
    );
    assert_eq!(
        hash_a1_before, hash_a1_after,
        "per-agent VRAM slab isolation violated!"
    );
}

#[test]
fn phase45_parad_batched_gpu_throughput_benchmark() {
    let mut w = spawn_worker();
    let valid_src = link_inline(&mut w, VALID_PARAD_TRAINER_WRELA);
    let wgsl_rep = w
        .request(Operation::Inspect, &valid_src, "parad:wgsl:Agent:loss_probe:64")
        .expect("parad:wgsl");
    assert!(wgsl_rep.accepted, "{}", wgsl_rep.metadata);
    let wgsl_str = String::from_utf8(wgsl_rep.artifact).unwrap();

    let wasm_rep = w
        .request(Operation::Inspect, &valid_src, "parad:wasm:Agent:loss_probe:64")
        .expect("parad:wasm");
    assert!(wasm_rep.accepted, "{}", wasm_rep.metadata);

    let gpu_ctx = GpuContext::acquire().expect("GPU adapter required");
    let trainer = ParADGpuTrainer::new(gpu_ctx, &wgsl_str).expect("init ParADGpuTrainer");

    // Benchmark A: B=64, T=32, D=64x64 (2,048 seq tokens/step) — GPU vs Wasmtime + 0-LSB check!
    let cfg_a = ParADTrainerConfig {
        agent_id: 10,
        out_dim: 64,
        in_dim: 64,
        batch_size: 64,
        seq_len: 32,
        a_q15: 24576,
        b_q15: 16384,
        huber_delta: 512,
        lr_q12: 256,
        beta_q12: 3072,
        wd_shift: 10,
        max_abs_w: 8192,
    };
    let mut rng_a = Rng64::new(0xB001_0001);
    let init_w_a: Vec<i32> = (0..cfg_a.weight_count())
        .map(|_| rng_a.next_signed(512))
        .collect();
    let (in_a, tgt_a) = generate_ssm_sequence_batch(&cfg_a, &init_w_a, 0xB001_0002);

    // 1-step 0-LSB parity check + Wasmtime timing on Shape A.
    let mut wasm_a = WasmParADRunner::new(&wasm_rep.artifact, cfg_a, &init_w_a);
    let t0_w = Instant::now();
    wasm_a.train_step(&in_a, &tgt_a);
    let wasm_us_a = t0_w.elapsed().as_micros() as u64;

    let mut slab_a_parity = trainer.create_slab(cfg_a, &init_w_a).unwrap();
    trainer.train_step(&mut slab_a_parity, &in_a, &tgt_a).unwrap();
    assert_eq!(
        trainer.readback(&slab_a_parity).unwrap().fnv1a_hash(),
        wasm_a.readback().fnv1a_hash(),
        "0-LSB parity failed on B=64xT=32 64x64 benchmark shape!"
    );

    // Warmup + 16-step GPU throughput on Shape A.
    let mut slab_a = trainer.create_slab(cfg_a, &init_w_a).unwrap();
    trainer.benchmark_steps(&mut slab_a, &in_a, &tgt_a, 2).unwrap();
    let steps_a = 16u32;
    let gpu_us_a = trainer
        .benchmark_steps(&mut slab_a, &in_a, &tgt_a, steps_a)
        .unwrap()
        .max(1);
    let gpu_us_per_step_a = gpu_us_a / (steps_a as u64);
    let tok_per_sec_a =
        ((cfg_a.batch_size * cfg_a.seq_len) as u64 * (steps_a as u64) * 1_000_000) / gpu_us_a;
    let speedup_a_x10 = (wasm_us_a * 10) / gpu_us_per_step_a.max(1);

    // Benchmark B: B=256, T=64, D=128x128 (16,384 seq tokens/step, 16,384 weights).
    let cfg_b = ParADTrainerConfig {
        agent_id: 11,
        out_dim: 128,
        in_dim: 128,
        batch_size: 256,
        seq_len: 64,
        a_q15: 24576,
        b_q15: 16384,
        huber_delta: 512,
        lr_q12: 256,
        beta_q12: 3072,
        wd_shift: 10,
        max_abs_w: 8192,
    };
    let mut rng_b = Rng64::new(0xB002_0001);
    let init_w_b: Vec<i32> = (0..cfg_b.weight_count())
        .map(|_| rng_b.next_signed(512))
        .collect();
    let in_b: Vec<i32> = (0..cfg_b.batch_size * cfg_b.seq_len * cfg_b.in_dim)
        .map(|_| rng_b.next_signed(1024))
        .collect();
    let tgt_b: Vec<i32> = (0..cfg_b.batch_size * cfg_b.seq_len * cfg_b.out_dim)
        .map(|_| rng_b.next_signed(1024))
        .collect();

    let mut slab_b = trainer.create_slab(cfg_b, &init_w_b).unwrap();
    trainer.benchmark_steps(&mut slab_b, &in_b, &tgt_b, 1).unwrap();
    let steps_b = 4u32;
    let gpu_us_b = trainer
        .benchmark_steps(&mut slab_b, &in_b, &tgt_b, steps_b)
        .unwrap()
        .max(1);
    let gpu_us_per_step_b = gpu_us_b / (steps_b as u64);
    let tok_per_sec_b =
        ((cfg_b.batch_size * cfg_b.seq_len) as u64 * (steps_b as u64) * 1_000_000) / gpu_us_b;

    eprintln!(
        "[phase45_parad bench on {} ({})]\n  Shape A (B=64, T=32, 64x64):  wasm={}us/step  gpu={}us/step  speedup={}.{}x  throughput={} tok/s (0-LSB verified)\n  Shape B (B=256, T=64, 128x128): gpu={}us/step  throughput={} tok/s",
        trainer.adapter_info().name,
        trainer.adapter_info().backend,
        wasm_us_a,
        gpu_us_per_step_a,
        speedup_a_x10 / 10,
        speedup_a_x10 % 10,
        tok_per_sec_a,
        gpu_us_per_step_b,
        tok_per_sec_b,
    );
    assert!(tok_per_sec_a > 0 && tok_per_sec_b > 0);
}
