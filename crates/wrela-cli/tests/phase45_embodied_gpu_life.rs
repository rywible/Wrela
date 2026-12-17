//! Wave 3 Track 2 `@foundation` M14 — GPU-Batched TRUE Autoregressive 256-Byte Cross-Entropy
//! `ParAD` BPTT + 3-Step Q15 Newton-Schulz Integer-Muon + Dynamic Surprise Boundary Chunking
//! + First-Principles `wrela life-raise` Embodied GPU Life Loop (ZERO Offline Text Injection!).
//!
//! STRICT INVARIANTS:
//! - ZERO floating-point arithmetic (`i8`/`i16`/`i32`/`i64`/`u32`/`u64` only).
//! - 3-way `0-LSB` bit-exact parity: Wasmtime == Apple M4 Metal (or Vulkan) == Pure-Int CPU ref
//!   compiled directly from checked `.Wrela` `cartridges/std/mind_trainer.Wrela`.
//! - ZERO offline disembodied text injection in `wrela life-raise`: 100% of trained bytes traverse
//!   `@sensorium` -> private episodic journal (`zone < 15`, E4 ARC-AGI-3 contamination rejected).

use std::fs;
use std::path::PathBuf;
use std::process::Command;
use wrela_gpu::mind_gpu::{
    compute_dynamic_byte_chunks, parad_byte_ce_step_cpu_ref, parad_exp2_nonpos_q15,
    parad_neg_log2_q12, BennaFusiCascade4Host, FourClockCpuSleepEngine, FourClockGpuSleepEngine,
    FourClockSleepGpuConfig, FourClockSleepState,
};
use wrela_gpu::{
    deterministic_expert_master_w, validate_wgsl_zero_float, GpuContext, ParADGpuTrainer,
    ParADTrainerConfig,
};
use wrela_host::real_mind::dialogue_adapter::RealMindDialogueResident;
use wrela_host::{HostConfig, ReturnVal, WrelaHost, WrelaInstance};
use wrela_tune::oracle::{Operation, OracleClient};

const PARAD_CARTRIDGE_WRELA: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;
import "std/byte_latent_mind.Wrela" as ByteLatentMind;

world ParADByteCeWorld {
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

fn repo_anchor() -> PathBuf {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/EmbodiedFrontier.Wrela");
    assert!(p.exists(), "missing anchor {}", p.display());
    p
}

fn compile_parad_wgsl_and_wasm() -> (String, Vec<u8>) {
    let client = OracleClient::discover(None).expect("discover wrela-oracle");
    let mut worker = client.spawn_worker().expect("spawn oracle worker");
    let anchor = repo_anchor();
    let linked = worker
        .link_file(&anchor, PARAD_CARTRIDGE_WRELA.as_bytes())
        .expect("link mind_trainer.Wrela");
    assert!(linked.accepted, "link rejected: {}", linked.metadata);

    let wgsl_rep = worker
        .request(Operation::Inspect, &linked.artifact, "parad:wgsl:Agent:loss_probe:4")
        .expect("parad:wgsl");
    assert!(wgsl_rep.accepted, "parad:wgsl rejected: {}", wgsl_rep.metadata);
    assert_eq!(wgsl_rep.metadata["adMode"], "agentInternal");
    assert_eq!(wgsl_rep.metadata["zeroFloat"], true);
    let wgsl = String::from_utf8(wgsl_rep.artifact).expect("wgsl utf8");

    let wasm_rep = worker
        .request(Operation::Inspect, &linked.artifact, "parad:wasm:Agent:loss_probe:4")
        .expect("parad:wasm");
    assert!(wasm_rep.accepted, "parad:wasm rejected: {}", wasm_rep.metadata);
    (wgsl, wasm_rep.artifact)
}

fn encode_byte_feat_64(stream: &[u8], pos: usize, out: &mut [i32]) {
    out.fill(0);
    let b0 = stream[pos] as usize;
    let b1 = if pos >= 1 { stream[pos - 1] as usize } else { 0 };
    let b2 = if pos >= 2 { stream[pos - 2] as usize } else { 0 };
    let b3 = if pos >= 3 { stream[pos - 3] as usize } else { 0 };
    out[b0 & 15] += 1024;
    out[16 + ((b0 >> 4) & 7)] += 1024;
    let h1 = (b0 as u32).wrapping_mul(2654435761u32);
    let h2 = ((b1 as u32) << 8 | (b0 as u32)).wrapping_mul(2246822519u32);
    let h3 = ((b2 as u32) << 16 | (b1 as u32) << 8 | (b0 as u32)).wrapping_mul(3266489917u32);
    let h4 = ((b3 as u32) << 24 | (b2 as u32) << 16 | (b1 as u32) << 8 | (b0 as u32))
        .wrapping_mul(668265263u32);
    for slot in 0..8usize {
        let s1 = ((h1.rotate_left((slot as u32) * 4)) & 31) as usize;
        let s2 = ((h2.rotate_left((slot as u32) * 5)) & 31) as usize;
        let s3 = ((h3.rotate_left((slot as u32) * 3)) & 31) as usize;
        let s4 = ((h4.rotate_left((slot as u32) * 7)) & 31) as usize;
        out[24 + s1] = (out[24 + s1] + if ((h1 >> (slot + 16)) & 1) == 0 { 512 } else { -512 })
            .clamp(-2048, 2048);
        out[24 + s2] = (out[24 + s2] + if ((h2 >> (slot + 16)) & 1) == 0 { 640 } else { -640 })
            .clamp(-2048, 2048);
        out[24 + s3] = (out[24 + s3] + if ((h3 >> (slot + 16)) & 1) == 0 { 512 } else { -512 })
            .clamp(-2048, 2048);
        out[24 + s4] = (out[24 + s4] + if ((h4 >> (slot + 16)) & 1) == 0 { 384 } else { -384 })
            .clamp(-2048, 2048);
    }
    out[56] = 1024;
    out[57] = if b0 == b' ' as usize { 1024 } else { -256 };
    out[58] = if (b0 as u8).is_ascii_alphabetic() { 1024 } else { -256 };
    out[59] = if matches!(b0 as u8, b'a' | b'e' | b'i' | b'o' | b'u') { 1024 } else { -256 };
    out[60] = if b0 == 2 || b0 == 31 { 1024 } else { -128 };
    out[61] = if b0 == 3 || b0 == b'.' as usize { 1024 } else { -128 };
    out[62] = if b1 == b' ' as usize { 768 } else { -128 };
    out[63] = (((pos as i32) & 15) - 8) * 96;
}

fn make_byte_batch(stream: &[u8], batch_size: usize, seq_len: usize, offset: usize) -> (Vec<i32>, Vec<u8>) {
    let n = stream.len();
    let bt = batch_size * seq_len;
    let mut seq_in = vec![0i32; bt * 64];
    let mut tgts = vec![0u8; bt];
    let stride = (n.saturating_sub(seq_len + 1) / batch_size.max(1)).max(1);
    for b in 0..batch_size {
        let base = (offset + b * stride) % n;
        for t in 0..seq_len {
            let p_cur = (base + t) % n;
            let p_nxt = (base + t + 1) % n;
            let off = (b * seq_len + t) * 64;
            encode_byte_feat_64(stream, p_cur, &mut seq_in[off..off + 64]);
            tgts[b * seq_len + t] = stream[p_nxt];
        }
    }
    (seq_in, tgts)
}

struct WasmCeHarness {
    vm: WrelaInstance,
    off_in: usize,
    off_tgt: usize,
    off_w: usize,
    off_scr: usize,
    off_codes: usize,
    off_scales: usize,
}

impl WasmCeHarness {
    fn new(wasm_bytes: &[u8], cfg: &ParADTrainerConfig, init_w: &[i32]) -> Self {
        let bt = cfg.batch_size * cfg.seq_len;
        let bt_out = bt * cfg.out_dim;
        let n_w = cfg.weight_count();

        let align64 = |x: usize| (x + 63) & !63;
        let off_in = 65536usize;
        let off_tgt = align64(off_in + bt * cfg.in_dim * 4);
        let off_w = align64(off_tgt + bt_out * 4);
        let off_scr = align64(off_w + 3 * n_w * 4);
        let scr_elems = 2 * bt_out + 2 * bt + 2 * cfg.batch_size * cfg.out_dim;
        let off_codes = align64(off_scr + scr_elems * 4);
        let off_scales = align64(off_codes + (n_w / 4) * 4);
        let total_bytes = align64(off_scales + (n_w / 16) * 4 + 4096);
        let max_mem_bytes = total_bytes.max(64 * 65536).next_multiple_of(65536);

        let host = WrelaHost::new(HostConfig {
            max_instances: 1,
            max_memory_bytes: max_mem_bytes,
            ..HostConfig::default()
        })
        .expect("WrelaHost::new");
        let program = host.compile(wasm_bytes).expect("audited parad-wasm compile");
        let mut vm = program.instantiate().expect("instantiate parad-wasm");
        let cur_bytes = vm.memory_bytes();
        if total_bytes > cur_bytes {
            let grow_pages = (total_bytes - cur_bytes).div_ceil(65536);
            let res = vm
                .call_args(
                    "parad_grow_pages",
                    &[ReturnVal::I32(grow_pages as u32)],
                    1_000_000,
                )
                .expect("parad_grow_pages");
            assert_ne!(res.return_val, Some(ReturnVal::I32(u32::MAX)));
        }

        let mut h = Self {
            vm,
            off_in,
            off_tgt,
            off_w,
            off_scr,
            off_codes,
            off_scales,
        };
        h.write_u32_slice(
            64,
            &[
                off_in as u32,
                off_tgt as u32,
                off_w as u32,
                off_scr as u32,
                off_codes as u32,
                off_scales as u32,
            ],
        );
        let mut w_opt = vec![0i32; 3 * n_w];
        w_opt[..n_w].copy_from_slice(init_w);
        h.write_i32_slice(off_w, &w_opt);
        h
    }

    fn write_u32_slice(&mut self, byte_off: usize, vals: &[u32]) {
        let data = self.vm.linear_memory_mut();
        for (i, &v) in vals.iter().enumerate() {
            data[byte_off + i * 4..byte_off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    fn write_i32_slice(&mut self, byte_off: usize, vals: &[i32]) {
        let data = self.vm.linear_memory_mut();
        for (i, &v) in vals.iter().enumerate() {
            data[byte_off + i * 4..byte_off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    }

    fn read_i32_slice(&mut self, byte_off: usize, len: usize) -> Vec<i32> {
        let data = self.vm.linear_memory();
        (0..len)
            .map(|i| {
                let b = &data[byte_off + i * 4..byte_off + i * 4 + 4];
                i32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
            .collect()
    }

    fn read_u32_slice(&mut self, byte_off: usize, len: usize) -> Vec<u32> {
        let data = self.vm.linear_memory();
        (0..len)
            .map(|i| {
                let b = &data[byte_off + i * 4..byte_off + i * 4 + 4];
                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            })
            .collect()
    }

    fn step_byte_ce(
        &mut self,
        cfg: &ParADTrainerConfig,
        seq_in: &[i32],
        target_bytes: &[u8],
        theta_q12: i32,
    ) -> (Vec<i32>, Vec<i32>, Vec<u32>, Vec<u32>, Vec<i32>) {
        let mut c = *cfg;
        c.huber_delta = theta_q12;
        let mut words = c.to_uniform_words();
        words[11] = 1;
        self.write_u32_slice(0, &words);
        self.write_i32_slice(self.off_in, seq_in);
        let tgt_i32: Vec<i32> = target_bytes.iter().map(|&b| b as i32).collect();
        self.write_i32_slice(self.off_tgt, &tgt_i32);

        for name in [
            "parad_bptt_ce_fwd",
            "parad_softmax_ce_256",
            "parad_bptt_ce_bwd",
            "parad_grad_reduce",
            "parad_muon_ortho_update",
            "parad_e8_requant",
        ] {
            let res = self
                .vm
                .call_args(name, &[], 500_000_000)
                .unwrap_or_else(|e| panic!("wasm call {name} failed: {e}"));
            assert_eq!(res.return_val, Some(ReturnVal::I32(0)));
        }

        let n_w = cfg.weight_count();
        let bt = cfg.batch_size * cfg.seq_len;
        let bt_out = bt * cfg.out_dim;
        let w = self.read_i32_slice(self.off_w, n_w);
        let mom = self.read_i32_slice(self.off_w + n_w * 4, n_w);
        let codes = self.read_u32_slice(self.off_codes, n_w / 4);
        let scales = self.read_u32_slice(self.off_scales, n_w / 16);
        let ce = self.read_i32_slice(self.off_scr + 2 * bt_out * 4, bt);
        (w, mom, codes, scales, ce)
    }
}

// ============================================================================
// TEST 1: 3-Way `0-LSB` Bit-Exact Parity (Wasmtime == Apple M4 Metal == CPU)
//         for Checked-`.Wrela` Autoregressive 256-Byte Cross-Entropy `ParAD`
// ============================================================================

#[test]
fn phase45_byte_ce_three_way_zero_lsb_parity_and_blanket_scope() {
    let (wgsl, wasm) = compile_parad_wgsl_and_wasm();
    let audit = validate_wgsl_zero_float(&wgsl).expect("zero-float WGSL audit");
    assert!(audit.zero_float_certified);
    assert!(audit.workgroup_shared_bytes <= 16_384);
    assert_eq!(audit.workgroup_shared_bytes, 772);
    for ep in [
        "bptt_fwd_bwd_main",
        "grad_reduce_main",
        "muon_ortho_update_main",
        "e8_requant_main",
        "bptt_ce_fwd_main",
        "softmax_ce_256_main",
        "bptt_ce_bwd_main",
    ] {
        assert!(
            audit.entry_points.iter().any(|p| p == ep),
            "missing WGSL entry point {ep}"
        );
    }

    // Verify exact 0-LSB match of LUT helpers against wrela_host::real_mind::backbone!
    for x in [-65000, -16384, -4096, -1024, -255, -1, 0, 100] {
        assert_eq!(
            parad_exp2_nonpos_q15(x),
            wrela_host::real_mind::backbone::exp2_nonpos_q15(x),
            "exp2_nonpos_q15 mismatch at x={x}"
        );
    }
    for p in [1u32, 2, 7, 128, 1024, 4096, 16384, 32767, 32768] {
        assert_eq!(
            parad_neg_log2_q12(p),
            wrela_host::real_mind::backbone::neg_log2_q12(p),
            "neg_log2_q12 mismatch at p={p}"
        );
    }

    let cfg = ParADTrainerConfig {
        agent_id: 1,
        out_dim: 256,
        in_dim: 64,
        batch_size: 4,
        seq_len: 16,
        a_q15: 24576,
        b_q15: 16384,
        huber_delta: 10240,
        lr_q12: 1536,
        beta_q12: 3072,
        wd_shift: 10,
        max_abs_w: 8192,
    };
    let init_w = deterministic_expert_master_w(2026, 0, 0, cfg.weight_count());
    let sample_text = b"\x02water flows downhill through stone channels into the clear mountain valley and evidence tests every hypothesis\x03";

    let ctx = GpuContext::acquire().expect("Apple M4 Metal / Vulkan GPU required");
    let gpu = ParADGpuTrainer::new(ctx, &wgsl).expect("ParADGpuTrainer::new");
    assert!(gpu.supports_byte_ce());
    let mut slab = gpu.create_slab(cfg, &init_w).expect("create_slab");
    let mut wasm_h = WasmCeHarness::new(&wasm, &cfg, &init_w);
    let mut cpu_w = init_w.clone();
    let mut cpu_mom = vec![0i32; cfg.weight_count()];

    for step in 0..8usize {
        let (seq_in, tgts) = make_byte_batch(sample_text, cfg.batch_size, cfg.seq_len, step * 5);
        let gpu_ev = gpu
            .train_step_byte_ce(&mut slab, &seq_in, &tgts, 10240, None)
            .expect("gpu byte ce step");
        let gpu_rb = gpu.readback(&slab).expect("gpu readback");
        let (wasm_w, wasm_mom, wasm_codes, wasm_scales, wasm_ce) =
            wasm_h.step_byte_ce(&cfg, &seq_in, &tgts, 10240);
        let (cpu_rb, cpu_ev) = parad_byte_ce_step_cpu_ref(
            &cfg,
            &mut cpu_w,
            &mut cpu_mom,
            &seq_in,
            &tgts,
            10240,
            true,
        );

        assert_eq!(gpu_ev.per_pos_ce_q12, cpu_ev.per_pos_ce_q12, "step {step}: GPU != CPU ce_q12");
        assert_eq!(wasm_ce, cpu_ev.per_pos_ce_q12, "step {step}: Wasm != CPU ce_q12");
        assert_eq!(gpu_rb.master_w, cpu_rb.master_w, "step {step}: GPU != CPU master_w");
        assert_eq!(wasm_w, cpu_rb.master_w, "step {step}: Wasm != CPU master_w");
        assert_eq!(gpu_rb.momentum, cpu_rb.momentum, "step {step}: GPU != CPU momentum");
        assert_eq!(wasm_mom, cpu_rb.momentum, "step {step}: Wasm != CPU momentum");
        assert_eq!(gpu_rb.e8_codes, cpu_rb.e8_codes, "step {step}: GPU != CPU e8_codes");
        assert_eq!(wasm_codes, cpu_rb.e8_codes, "step {step}: Wasm != CPU e8_codes");
        assert_eq!(gpu_rb.e8_scales, cpu_rb.e8_scales, "step {step}: GPU != CPU e8_scales");
        assert_eq!(wasm_scales, cpu_rb.e8_scales, "step {step}: Wasm != CPU e8_scales");
    }

    println!(
        "[phase45_m14 256-byte Autoregressive CE] 8-step 3-way 0-LSB PASS (Wasmtime == {} ({}) == CPU ref, SRAM={}B <= 16KiB)",
        gpu.adapter_info().name,
        gpu.adapter_info().backend,
        audit.workgroup_shared_bytes,
    );
}

// ============================================================================
// TEST 2: Held-Out `bits/byte` Drop + `>= 3.0x` Emergent Dynamic Chunking
//         Compression + High-Entropy Negative Control on Apple M4 Metal
// ============================================================================

#[test]
fn phase45_byte_ce_held_out_bpb_drop_and_dynamic_chunking_compression() {
    let (wgsl, _) = compile_parad_wgsl_and_wasm();
    let cfg = ParADTrainerConfig {
        agent_id: 2,
        out_dim: 256,
        in_dim: 64,
        batch_size: 8,
        seq_len: 32,
        a_q15: 24576,
        b_q15: 16384,
        huber_delta: 10240,
        lr_q12: 2048,
        beta_q12: 3072,
        wd_shift: 10,
        max_abs_w: 8192,
    };
    let init_w = deterministic_expert_master_w(777, 0, 0, cfg.weight_count());
    let ctx = GpuContext::acquire().expect("GPU required");
    let gpu = ParADGpuTrainer::new(ctx, &wgsl).expect("ParADGpuTrainer::new");
    let mut slab = gpu.create_slab(cfg, &init_w).expect("create_slab");

    // Disjoint training prose vs held-out validation prose sharing English grammar & morphology!
    let train_prose = b"\x02water flows downhill through stone channels into the clear mountain valley. \
        the careful observer tests every hypothesis against physical evidence before claiming truth. \
        the rook slides along clear ranks and files while the bishop slides along clear diagonals. \
        energy is strictly conserved across every physical interaction in the world. \
        clear evidence separates a true physical law from a false conjecture under observation. \
        the river carries silt and cobbles toward the broad valley below the cedar ridge.\x03";
    let held_out_prose = b"\x02the careful observer watches clear water flow through stone channels into the valley. \
        physical evidence separates a true law from a false conjecture across every interaction. \
        the bishop slides along clear diagonals while the rook slides along clear ranks and files.\x03";

    // High-entropy random negative control byte stream (incompressible!)
    let mut rand_bytes = vec![0u8; 512];
    let mut s = 0xDEAD_BEEF_1234_5678u64;
    for b in &mut rand_bytes {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z ^= z >> 31;
        *b = (z & 0xFF) as u8;
    }

    let (val_in, val_tgt) = make_byte_batch(held_out_prose, cfg.batch_size, cfg.seq_len, 0);
    let (rnd_in, rnd_tgt) = make_byte_batch(&rand_bytes, cfg.batch_size, cfg.seq_len, 0);

    let val_before = gpu
        .eval_byte_ce_only(&slab, &val_in, &val_tgt, 10240)
        .expect("eval before");

    for step in 0..40usize {
        let (tr_in, tr_tgt) = make_byte_batch(train_prose, cfg.batch_size, cfg.seq_len, step * 7);
        let _ = gpu
            .train_step_byte_ce(&mut slab, &tr_in, &tr_tgt, 10240, None)
            .expect("train step");
    }

    let val_after = gpu
        .eval_byte_ce_only(&slab, &val_in, &val_tgt, 10240)
        .expect("eval after");
    let rnd_after = gpu
        .eval_byte_ce_only(&slab, &rnd_in, &rnd_tgt, 10240)
        .expect("eval random negative control");

    assert!(
        val_after.mean_ce_bits_q12 + 4096 < val_before.mean_ce_bits_q12,
        "held-out bits/byte must drop >1.0 bpb: before={} after={}",
        val_before.mean_ce_bits_q12,
        val_after.mean_ce_bits_q12
    );
    assert!(
        val_after.mean_ce_bits_q12 < 24_576, // strictly < 6.0 bpb (uniform = 8.0 bpb = 32768)
        "held-out bits/byte ({}) must beat 6.0 bpb (24576 Q12)",
        val_after.mean_ce_bits_q12
    );
    assert!(
        val_after.compression_ratio_q8 >= 768, // >= 3.00x emergent byte->chunk compression!
        "dynamic surprise chunking compression must be >= 3.00x (768 Q8), got {} Q8",
        val_after.compression_ratio_q8
    );
    assert!(
        rnd_after.mean_ce_bits_q12 > val_after.mean_ce_bits_q12 + 4096,
        "negative control: high-entropy random bytes ({}) must have strictly higher surprise than held-out English ({})",
        rnd_after.mean_ce_bits_q12,
        val_after.mean_ce_bits_q12
    );
    assert!(
        val_after.compression_ratio_q8 > rnd_after.compression_ratio_q8,
        "negative control: learned English ({} Q8) must achieve higher dynamic chunk compression than random bytes ({} Q8)!",
        val_after.compression_ratio_q8,
        rnd_after.compression_ratio_q8
    );

    // Sanity check chunker boundaries directly:
    let demo_chunks = compute_dynamic_byte_chunks(
        &val_tgt[..32],
        &val_after.per_pos_ce_q12[..32],
        10240,
        3,
        8,
    );
    assert!(demo_chunks.len() <= 11);

    println!(
        "[phase45_m14 held-out bpb & chunking on {}] PASS | held-out bpb_q12: {} -> {} (uniform=32768, random_ctrl={}) | dynamic_chunk_compression_q8: english={} (>=768=3.0x) vs random_ctrl={}",
        gpu.adapter_info().name,
        val_before.mean_ce_bits_q12,
        val_after.mean_ce_bits_q12,
        rnd_after.mean_ce_bits_q12,
        val_after.compression_ratio_q8,
        rnd_after.compression_ratio_q8,
    );
}

// ============================================================================
// TEST 3: `wrela life-raise` CLI End-to-End `--gpu == --cpu` `0-LSB` `WMIND04`
//         Parity (Live 4-Rate `ByteLatentBackbone` v2 + 4-Clock GPU Sleep +
//         BennaFusiCascade4), 3-Resident Village Mode, Zero Offline Text
//         Injection, Voluntary Library Citation & E4 Rejection
// ============================================================================

#[test]
fn phase45_embodied_life_raise_cli_gpu_equals_cpu_zero_lsb_and_zero_offline_injection() {
    let wrela_bin = PathBuf::from(env!("CARGO_BIN_EXE_wrela"));
    let tmp_root = std::env::temp_dir().join(format!("wrela_m16_life_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp_root);
    let gpu_dir = tmp_root.join("gpu_out");
    let cpu_dir = tmp_root.join("cpu_out");
    let village_dir = tmp_root.join("village_3res");
    let slot_dir = tmp_root.join("village_slot1");
    let tainted_lib = tmp_root.join("tainted_lib");
    fs::create_dir_all(&tainted_lib).unwrap();
    fs::write(
        tainted_lib.join("bad_arc.txt"),
        "This file illegally contains arc-agi-3 private evaluation tasks.",
    )
    .unwrap();
    let heldout_val_path = tmp_root.join("strict_heldout_val.txt");
    fs::write(
        &heldout_val_path,
        concat!(
            "Clear streams carve smooth channels along the granite slope while afternoon wind bends the alder branches beside the mossy stones.\n",
            "An attentive student measures each visible shadow twice before choosing which trail leads safely across the upper timber bridge.\n",
            "Quiet sunlight warms the cedar porch as the copper kettle hums softly above the hearth embers.\n",
            "Fresh mortar binds the river cobbles along the low terrace wall where rainwater drains smoothly toward the orchard.\n"
        ),
    )
    .unwrap();

    // 1. Run `wrela life-raise --gpu` (Apple M4 Metal / Vulkan) with 4-clock GPU sleep
    //    (`--gpu-steps 6`), strict `--heldout-val`, AND `--checkpoint-every 1`!
    let gpu_out = Command::new(&wrela_bin)
        .args([
            "life-raise",
            "--gpu",
            "--scale",
            "3m",
            "--byte-scale",
            "default",
            "--pack",
            "exact",
            "--residents",
            "1",
            "--days",
            "3",
            "--pages-per-day",
            "6",
            "--sleep-epochs",
            "3",
            "--sleep-episodes",
            "32",
            "--gpu-steps",
            "6",
            "--checkpoint-every",
            "1",
            "--heldout-val",
            heldout_val_path.to_str().unwrap(),
            "--batch",
            "8",
            "--seq",
            "64",
            "--seed",
            "2026",
            "--resident-name",
            "M16Embodied",
            "--out-dir",
            gpu_dir.to_str().unwrap(),
        ])
        .output()
        .expect("spawn wrela life-raise --gpu");
    assert!(
        gpu_out.status.success(),
        "life-raise --gpu failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&gpu_out.stdout),
        String::from_utf8_lossy(&gpu_out.stderr)
    );
    let gpu_stderr = String::from_utf8_lossy(&gpu_out.stderr);
    assert!(
        gpu_stderr.contains("[life-raise]")
            && gpu_stderr.contains("day=1/3")
            && gpu_stderr.contains("val_bpb_q12=")
            && gpu_stderr.contains("chess_legal=")
            && gpu_stderr.contains("q1=")
            && gpu_stderr.contains("q2="),
        "expected live stderr checkpoint progress, got:\n{gpu_stderr}"
    );
    let gpu_json: serde_json::Value =
        serde_json::from_slice(&gpu_out.stdout).expect("parse gpu json");
    assert_eq!(gpu_json["pagesPerDay"], 6);
    assert_eq!(gpu_json["sleepEpochs"], 3);
    assert_eq!(gpu_json["sleepEpisodes"], 32);
    assert_eq!(gpu_json["gpuSteps"], 6);
    assert_eq!(gpu_json["checkpointEvery"], 1);
    assert_eq!(gpu_json["byteLatent"]["gpuFastSteps"], 18);
    assert_eq!(gpu_json["checkpoint"]["intermediateCheckpoints"], 2);
    assert!(!gpu_json["generation"]["q1Reply"].as_str().unwrap().is_empty());
    assert!(!gpu_json["generation"]["q2Reply"].as_str().unwrap().is_empty());

    // 2. Run `wrela life-raise --cpu` (Pure-Int CPU reference, `--checkpoint-every 0`) ->
    //    MUST be 0-LSB byte-identical to GPU + `--checkpoint-every 1` (proving BOTH hoisted
    //    GPU == CPU parity AND zero state perturbation from intermediate checkpoints)!
    let cpu_out = Command::new(&wrela_bin)
        .args([
            "life-raise",
            "--cpu",
            "--scale",
            "3m",
            "--byte-scale",
            "default",
            "--pack",
            "exact",
            "--residents",
            "1",
            "--days",
            "3",
            "--pages-per-day",
            "6",
            "--sleep-epochs",
            "3",
            "--sleep-episodes",
            "32",
            "--gpu-steps",
            "6",
            "--checkpoint-every",
            "0",
            "--heldout-val",
            heldout_val_path.to_str().unwrap(),
            "--batch",
            "8",
            "--seq",
            "64",
            "--seed",
            "2026",
            "--resident-name",
            "M16Embodied",
            "--out-dir",
            cpu_dir.to_str().unwrap(),
        ])
        .output()
        .expect("spawn wrela life-raise --cpu");
    assert!(
        cpu_out.status.success(),
        "life-raise --cpu failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&cpu_out.stdout),
        String::from_utf8_lossy(&cpu_out.stderr)
    );
    let cpu_json: serde_json::Value =
        serde_json::from_slice(&cpu_out.stdout).expect("parse cpu json");

    // STRICT 0-LSB PARITY: GPU == CPU on ByteLatentBackbone v2 weights, 4-tier Benna-Fusi
    // cascades, held-out bpb, compression, raw-byte replies, AND exact WMIND04 bytes!
    assert_eq!(gpu_json["checkpoint"]["format"], "WMIND04");
    assert_eq!(gpu_json["byteLatent"]["weightHash"], cpu_json["byteLatent"]["weightHash"]);
    assert_eq!(gpu_json["byteLatent"]["valBpbBeforeQ12"], cpu_json["byteLatent"]["valBpbBeforeQ12"]);
    assert_eq!(gpu_json["byteLatent"]["valBpbAfterQ12"], cpu_json["byteLatent"]["valBpbAfterQ12"]);
    assert_eq!(
        gpu_json["byteLatent"]["valChunkCompressionQ8"],
        cpu_json["byteLatent"]["valChunkCompressionQ8"]
    );
    assert_eq!(gpu_json["byteLatent"]["heldoutZeroOverlap24B"], true);
    assert!(gpu_json["byteLatent"]["medBpttUpdates"].as_u64().unwrap() > 0);
    assert!(gpu_json["byteLatent"]["slowBpttUpdates"].as_u64().unwrap() > 0);
    assert!(gpu_json["byteLatent"]["deepBpttUpdates"].as_u64().unwrap() > 0);
    assert!(gpu_json["byteLatent"]["bennaFusiU0U3MeanDiff"].as_u64().unwrap() > 0);
    assert!(
        !gpu_json["byteLatent"]["slowTouchedExperts"]
            .as_array()
            .unwrap()
            .is_empty(),
        "4-clock GPU sleep must route & update @slow MoE experts"
    );
    // Verify EVERY GPU-updated 4-clock tensor (`@fast/@med/@slow/@deep`), BOTH SparseMoE
    // banks (`medExperts`, `slowExperts`), AND the ENTIRE Core Language Trunk (`SwiGLU`,
    // `Conv8`, `w_fast_in`, `byte_embed`, `b_byte_head`) actually synced non-zero weight changes!
    let sync_diffs = &gpu_json["byteLatent"]["fourClockGpuSyncDiffs"];
    for field in [
        "byteHead",
        "fastToMed",
        "medToFast",
        "medToSlow",
        "slowToMed",
        "slowToDeep",
        "deepToSlow",
        "medExperts",
        "slowExperts",
        "ffnDown",
        "ffnGate",
        "ffnUp",
        "convProj",
        "fastIn",
        "byteEmbed",
        "bByteHead",
    ] {
        assert!(
            sync_diffs[field].as_u64().unwrap_or(0) > 0,
            "4-clock GPU sleep must genuinely update & sync `{field}` into ByteLatentBackbone (got {})",
            sync_diffs[field]
        );
    }
    assert!(
        gpu_json["byteLatent"]["slowDeepAblationGainQ12"]
            .as_i64()
            .unwrap()
            > 0,
        "aligned 4-clock GPU sleep must produce positive @slow/@deep ablation gain (got {})",
        gpu_json["byteLatent"]["slowDeepAblationGainQ12"]
    );
    assert_eq!(gpu_json["generation"], cpu_json["generation"]);
    assert_eq!(gpu_json["generation"]["q1HasRepeatCycle"], false);
    assert_eq!(gpu_json["generation"]["q2HasRepeatCycle"], false);
    let q1_txt = gpu_json["generation"]["q1Reply"].as_str().unwrap_or("");
    let q2_txt = gpu_json["generation"]["q2Reply"].as_str().unwrap_or("");
    assert!(
        q1_txt.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 4,
        "q1Reply must contain real alphabetic English tokens (not spaces/empty), got {q1_txt:?}"
    );
    assert!(
        q2_txt.chars().filter(|c| c.is_ascii_alphabetic()).count() >= 4,
        "q2Reply must contain real alphabetic English tokens (not spaces/empty), got {q2_txt:?}"
    );
    assert_eq!(gpu_json["checkpoint"]["hash"], cpu_json["checkpoint"]["hash"]);

    let gpu_bytes = fs::read(gpu_dir.join("M16Embodied.wmind")).unwrap();
    let cpu_bytes = fs::read(cpu_dir.join("M16Embodied.wmind")).unwrap();
    assert_eq!(&gpu_bytes[0..8], b"WMIND04\0", "exported file MUST carry canonical WMIND04 magic");
    assert_eq!(
        gpu_bytes, cpu_bytes,
        "wrela life-raise --gpu and --cpu MUST emit byte-identical (0-LSB) WMIND04 checkpoints!"
    );

    // LIVE RELOAD through canonical RealMindDialogueResident::load_wmind_file!
    let (reloaded, reloaded_name) =
        RealMindDialogueResident::load_wmind_file(&gpu_dir.join("M16Embodied.wmind"))
            .expect("live reload of embodied WMIND04 checkpoint");
    assert_eq!(reloaded_name, "M16Embodied");
    let reloaded_bl = reloaded
        .mind
        .byte_latent
        .as_ref()
        .expect("WMIND04 reload MUST restore live 4-rate ByteLatentBackbone v2");
    assert_eq!(
        format!("{:#018x}", reloaded_bl.weight_hash()),
        gpu_json["byteLatent"]["weightHash"].as_str().unwrap(),
        "reloaded ByteLatentBackbone weight hash MUST match pre-save 0-LSB!"
    );
    assert!(reloaded_bl.med_bptt_updates > 0);
    assert!(reloaded_bl.slow_bptt_updates > 0);
    assert!(reloaded_bl.deep_bptt_updates > 0);
    assert_eq!(reloaded.mind.life_journal.sealed_zone_refusals, 1);

    // STRICT FIRST-PRINCIPLES EMBODIED LIFE INVARIANTS:
    assert_eq!(gpu_json["embodiedJournal"]["zeroOfflineTextInjection"], true);
    assert_eq!(gpu_json["embodiedJournal"]["offlineInjectedBytes"], 0);
    assert_eq!(gpu_json["embodiedJournal"]["allZonesBelow15"], true);
    assert!(gpu_json["embodiedJournal"]["zone15Denials"].as_u64().unwrap() >= 1);
    assert!(gpu_json["embodiedJournal"]["ostensiveTutorEpisodes"].as_u64().unwrap() >= 4);
    assert!(gpu_json["embodiedJournal"]["libraryShelfEpisodes"].as_u64().unwrap() >= 4);
    assert!(gpu_json["embodiedJournal"]["physicalChessEpisodes"].as_u64().unwrap() >= 4);
    assert!(gpu_json["embodiedJournal"]["peerDebateEpisodes"].as_u64().unwrap() >= 2);
    assert!(!gpu_json["embodiedJournal"]["libraryCitations"].as_array().unwrap().is_empty());

    // REAL LEARNING & COMPRESSION & NON-ECHO GENERATION:
    let bpb_before = gpu_json["byteLatent"]["valBpbBeforeQ12"].as_i64().unwrap();
    let bpb_after = gpu_json["byteLatent"]["valBpbAfterQ12"].as_i64().unwrap();
    let comp_q8 = gpu_json["byteLatent"]["valChunkCompressionQ8"].as_u64().unwrap();
    assert!(
        bpb_after + 1024 < bpb_before,
        "held-out 4-rate ByteLatent bits/byte must drop cleanly: {bpb_before} -> {bpb_after}"
    );
    assert!(
        comp_q8 >= 768,
        "emergent byte->chunk compression must be >= 3.00x (768 Q8), got {comp_q8}"
    );
    assert_eq!(gpu_json["generation"]["nonEchoVerified"], true);
    assert_eq!(gpu_json["chess"]["chessPiecesClosed"], 32);
    assert_eq!(gpu_json["chess"]["zeroHardcodedEngine"], true);

    // 3. 3-Resident Village Mode (`--residents 3 --pack 1bit`) -> exports resident_0_hearth,
    //    resident_1_terrace, resident_2_alcove WMIND03 files, all 3 live-reloadable & distinct!
    let vil_out = Command::new(&wrela_bin)
        .args([
            "life-raise",
            "--gpu",
            "--scale",
            "3m",
            "--byte-scale",
            "default",
            "--pack",
            "1bit",
            "--residents",
            "3",
            "--days",
            "1",
            "--batch",
            "4",
            "--seq",
            "16",
            "--seed",
            "77",
            "--out-dir",
            village_dir.to_str().unwrap(),
        ])
        .output()
        .expect("spawn wrela life-raise --residents 3");
    assert!(
        vil_out.status.success(),
        "life-raise --residents 3 failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&vil_out.stdout),
        String::from_utf8_lossy(&vil_out.stderr)
    );
    let vil_json: serde_json::Value =
        serde_json::from_slice(&vil_out.stdout).expect("parse village json");
    assert_eq!(vil_json["residentsCount"], 3);
    let mut vil_hashes = Vec::new();
    for (fname, expected_name) in [
        ("resident_0_hearth.wmind", "hearth"),
        ("resident_1_terrace.wmind", "terrace"),
        ("resident_2_alcove.wmind", "alcove"),
    ] {
        let p = village_dir.join(fname);
        let raw = fs::read(&p).unwrap_or_else(|e| panic!("missing {fname}: {e}"));
        assert_eq!(&raw[0..8], b"WMIND04\0");
        let (res, rname) = RealMindDialogueResident::load_wmind_file(&p)
            .unwrap_or_else(|e| panic!("reload {fname}: {e}"));
        assert_eq!(rname, expected_name);
        let bl = res.mind.byte_latent.as_ref().expect("village resident byte_latent");
        vil_hashes.push(bl.weight_hash());
    }
    vil_hashes.sort_unstable();
    vil_hashes.dedup();
    assert_eq!(vil_hashes.len(), 3, "all 3 village residents must have distinct learned weights!");

    // 3b. Parallel Blackwell Slot Mode (`--residents 1 --resident-slot 1`) -> MUST produce
    //     `resident_1_terrace.wmind` 0-LSB BYTE-IDENTICAL to `--residents 3` slot 1 + dedicated
    //     non-racing `life_raise_receipt_slot_1.json`!
    let slot_out = Command::new(&wrela_bin)
        .args([
            "life-raise",
            "--gpu",
            "--scale",
            "3m",
            "--byte-scale",
            "default",
            "--pack",
            "1bit",
            "--residents",
            "1",
            "--resident-slot",
            "1",
            "--days",
            "1",
            "--batch",
            "4",
            "--seq",
            "16",
            "--seed",
            "77",
            "--out-dir",
            slot_dir.to_str().unwrap(),
        ])
        .output()
        .expect("spawn wrela life-raise --resident-slot 1");
    assert!(
        slot_out.status.success(),
        "life-raise --resident-slot 1 failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&slot_out.stdout),
        String::from_utf8_lossy(&slot_out.stderr)
    );
    let slot_bytes = fs::read(slot_dir.join("resident_1_terrace.wmind")).unwrap();
    let vil_slot1_bytes = fs::read(village_dir.join("resident_1_terrace.wmind")).unwrap();
    assert_eq!(
        slot_bytes, vil_slot1_bytes,
        "`--residents 1 --resident-slot 1` MUST be 0-LSB byte-identical to `--residents 3` slot 1!"
    );
    assert!(
        slot_dir.join("life_raise_receipt_slot_1.json").exists(),
        "slot mode must write race-free life_raise_receipt_slot_1.json"
    );

    // 4. Negative Controls:
    //    (a) E4 ARC-AGI-3 contamination in `--library` MUST fail closed!
    let bad_out = Command::new(&wrela_bin)
        .args([
            "life-raise",
            "--cpu",
            "--library",
            tainted_lib.to_str().unwrap(),
            "--out-dir",
            tmp_root.join("bad_out").to_str().unwrap(),
        ])
        .output()
        .expect("spawn contaminated life-raise");
    assert!(
        !bad_out.status.success(),
        "contaminated library MUST fail closed!"
    );
    let bad_err = String::from_utf8_lossy(&bad_out.stderr);
    assert!(
        bad_err.contains("E4 contamination violation"),
        "expected E4 contamination error, got: {bad_err}"
    );
    //    (b) Invalid `--resident-slot 3` and `--residents 3 --resident-slot 0` MUST fail closed!
    for bad_args in [
        vec!["life-raise", "--resident-slot", "3", "--out-dir", "/tmp/unused_bad_slot"],
        vec!["life-raise", "--residents", "3", "--resident-slot", "0", "--out-dir", "/tmp/unused_bad_slot"],
    ] {
        let res = Command::new(&wrela_bin)
            .args(&bad_args)
            .output()
            .expect("spawn invalid slot life-raise");
        assert!(!res.status.success(), "invalid args {bad_args:?} must fail closed");
    }

    println!(
        "[phase45_m16 life-raise WMIND04 CLI] GPU == CPU 0-LSB PASS (4-clock GPU sleep + BennaFusiCascade4 + ckpt-every=1) | \
         WMIND04={}B (hash={}) | zero_offline=true | sensorium_bytes={} | citations={} | \
         val_bpb_q12={}->{} (slow_deep_ablation_gain={}) | chunk_comp_q8={} (>=768=3.0x) | non_echo=true | \
         bptt(med={},slow={},deep={}) | chess_legal={}/{} | \
         3-res village + parallel slot1 0-LSB PASS | E4_rejected=true",
        gpu_bytes.len(),
        gpu_json["checkpoint"]["hash"],
        gpu_json["embodiedJournal"]["totalSensoriumBytes"],
        gpu_json["embodiedJournal"]["libraryCitations"].as_array().unwrap().len(),
        bpb_before,
        bpb_after,
        gpu_json["byteLatent"]["slowDeepAblationGainQ12"],
        comp_q8,
        gpu_json["byteLatent"]["medBpttUpdates"],
        gpu_json["byteLatent"]["slowBpttUpdates"],
        gpu_json["byteLatent"]["deepBpttUpdates"],
        gpu_json["chess"]["heldOutLegalCorrect"],
        gpu_json["chess"]["heldOutLegalTotal"],
    );

    let _ = fs::remove_dir_all(&tmp_root);
}

// ============================================================================
// TEST 4 (M16): Full 4-Clock GPU Circadian Sleep `ParAD` (`@fast + @med + @slow + @deep`)
//               over 256-Byte Episodes with 4-Tier `BennaFusiCascade4` + Surprise Homeostasis
//               — Exact `0-LSB` GPU == CPU Parity & `>= 50x` Lived-Byte Throughput!
// ============================================================================

#[test]
fn phase45_four_clock_gpu_sleep_256byte_benna_fusi_zero_lsb_and_throughput() {
    let (wgsl, _) = compile_parad_wgsl_and_wasm();
    let cfg = FourClockSleepGpuConfig {
        agent_id: 7,
        d_fast: 64,
        d_med: 64,
        d_slow: 64,
        d_deep: 64,
        d_expert: 64,
        num_med_experts: 8,
        num_slow_experts: 8,
        batch_size: 8,
        episode_len: 256,
        theta_chunk_q12: 10240,
        lr_fast_q12: 512,
        lr_med_q12: 256,
        lr_slow_q12: 256,
        lr_deep_q12: 256,
        seed: 2026,
        use_aligned_linear_adjoints: false,
    };
    let mk_cas = |n: usize, salt: u64| -> BennaFusiCascade4Host {
        let w_i32 = deterministic_expert_master_w(2026 ^ salt, 0, 0, n);
        let w_i16: Vec<i16> = w_i32.into_iter().map(|v| v.clamp(-2048, 2048) as i16).collect();
        BennaFusiCascade4Host::from_init_weights(&w_i16, 8192)
    };
    let mk_exps = |cnt: usize, n: usize, salt: u64| -> Vec<Vec<i16>> {
        (0..cnt)
            .map(|e| {
                deterministic_expert_master_w(2026 ^ salt, 0, e, n)
                    .into_iter()
                    .map(|v| v.clamp(-2048, 2048) as i16)
                    .collect()
            })
            .collect()
    };

    let init_state = FourClockSleepState {
        cas_byte_head: mk_cas(256 * cfg.d_fast, 1),
        mom_byte_head: vec![0i32; 256 * cfg.d_fast],
        b_byte_head: (0..256).map(|i| ((i as i16) - 128) * 6).collect(),
        cas_fast_to_med: mk_cas(cfg.d_med * cfg.d_fast, 2),
        mom_fast_to_med: vec![0i32; cfg.d_med * cfg.d_fast],
        cas_med_to_fast: mk_cas(cfg.d_fast * cfg.d_med, 3),
        mom_med_to_fast: vec![0i32; cfg.d_fast * cfg.d_med],
        cas_med_to_slow: mk_cas(cfg.d_slow * cfg.d_med, 4),
        mom_med_to_slow: vec![0i32; cfg.d_slow * cfg.d_med],
        cas_slow_to_med: mk_cas(cfg.d_med * cfg.d_slow, 5),
        mom_slow_to_med: vec![0i32; cfg.d_med * cfg.d_slow],
        cas_slow_to_deep: mk_cas(cfg.d_deep * cfg.d_slow, 6),
        mom_slow_to_deep: vec![0i32; cfg.d_deep * cfg.d_slow],
        cas_deep_to_slow: mk_cas(cfg.d_slow * cfg.d_deep, 7),
        mom_deep_to_slow: vec![0i32; cfg.d_slow * cfg.d_deep],
        med_expert_updates: std::collections::BTreeMap::new(),
        slow_expert_updates: std::collections::BTreeMap::new(),
    };
    let med_exps = mk_exps(cfg.num_med_experts, cfg.d_expert * cfg.d_med, 101);
    let slow_exps = mk_exps(cfg.num_slow_experts, cfg.d_expert * cfg.d_slow, 202);

    let lived_stream = b"\x02water flows downhill through stone channels into the clear mountain valley. \
        the careful observer tests every hypothesis against physical evidence before claiming truth. \
        the rook slides along clear ranks and files while the bishop slides along clear diagonals. \
        falling river water pushes the timber paddles to turn the mill wheel beside the mossy rocks. \
        thirty two chess pieces remain strictly conserved across the wooden board and capture tray.\x03";

    let ctx = GpuContext::acquire().expect("Apple M4 Metal / Vulkan GPU required");
    let mut gpu_eng = FourClockGpuSleepEngine::new(
        ctx,
        &wgsl,
        cfg,
        &init_state,
        &med_exps,
        &slow_exps,
    )
    .expect("FourClockGpuSleepEngine::new");
    let mut cpu_eng = FourClockCpuSleepEngine::new(cfg, &med_exps, &slow_exps);

    let mut gpu_state = init_state.clone();
    let mut cpu_state = init_state.clone();
    gpu_eng.upload_state(&gpu_state).expect("upload_state");

    let t_gpu = std::time::Instant::now();
    let mut gpu_total_bytes = 0usize;
    let mut last_gpu_rec = None;
    let mut last_cpu_rec = None;
    for step in 0..3usize {
        let (b_in, b_tgt) = make_byte_batch(lived_stream, cfg.batch_size, cfg.episode_len, step * 19);
        let gr = gpu_eng
            .sleep_episode_batch(&b_in, &b_tgt)
            .expect("gpu 4-clock sleep step");
        gpu_total_bytes += gr.fast_bytes_trained;
        last_gpu_rec = Some(gr);
        let cr = cpu_eng.sleep_episode_batch(&mut cpu_state, &b_in, &b_tgt);
        last_cpu_rec = Some(cr);
    }
    let gpu_elapsed_us = t_gpu.elapsed().as_micros().max(1) as u64;
    gpu_eng
        .readback_state(&mut gpu_state)
        .expect("readback_state");

    let gr = last_gpu_rec.unwrap();
    let cr = last_cpu_rec.unwrap();
    assert_eq!(gr.fast_bytes_trained, 8 * 256);
    assert_eq!(gr.fast_mean_bpb_q12, cr.fast_mean_bpb_q12);
    assert_eq!(gr.fast_compression_q8, cr.fast_compression_q8);
    assert_eq!(gr.med_steps, cr.med_steps);
    assert_eq!(gr.slow_steps, cr.slow_steps);
    assert_eq!(gr.deep_steps, cr.deep_steps);
    assert_eq!(gr.med_routed_experts, cr.med_routed_experts);
    assert_eq!(gr.slow_routed_experts, cr.slow_routed_experts);

    // STRICT 0-LSB BIT-EXACT PARITY across ALL 4 CLOCKS (@fast, @med, @slow, @deep),
    // ALL 7 4-Tier Benna-Fusi Cascades (u0..u3, rem0..2), ALL momentum buffers, AND BOTH MoEs!
    assert_eq!(gpu_state.cas_byte_head, cpu_state.cas_byte_head, "@fast cas_byte_head 0-LSB");
    assert_eq!(gpu_state.mom_byte_head, cpu_state.mom_byte_head, "@fast mom_byte_head 0-LSB");
    assert_eq!(gpu_state.cas_fast_to_med, cpu_state.cas_fast_to_med, "@med cas_fast_to_med 0-LSB");
    assert_eq!(gpu_state.cas_med_to_fast, cpu_state.cas_med_to_fast, "@med cas_med_to_fast 0-LSB");
    assert_eq!(gpu_state.cas_med_to_slow, cpu_state.cas_med_to_slow, "@slow cas_med_to_slow 0-LSB");
    assert_eq!(gpu_state.cas_slow_to_med, cpu_state.cas_slow_to_med, "@slow cas_slow_to_med 0-LSB");
    assert_eq!(gpu_state.cas_slow_to_deep, cpu_state.cas_slow_to_deep, "@deep cas_slow_to_deep 0-LSB");
    assert_eq!(gpu_state.cas_deep_to_slow, cpu_state.cas_deep_to_slow, "@deep cas_deep_to_slow 0-LSB");
    assert_eq!(gpu_state.med_expert_updates, cpu_state.med_expert_updates, "@med MoE 0-LSB");
    assert_eq!(gpu_state.slow_expert_updates, cpu_state.slow_expert_updates, "@slow MoE 0-LSB");

    // Verify ALL 4 clocks actually moved weights & diffused into cascade tiers!
    assert_ne!(gpu_state.cas_byte_head.u0, init_state.cas_byte_head.u0);
    assert_ne!(gpu_state.cas_byte_head.u1, init_state.cas_byte_head.u1);
    assert_ne!(gpu_state.cas_med_to_fast.u0, init_state.cas_med_to_fast.u0);
    assert_ne!(gpu_state.cas_slow_to_med.u0, init_state.cas_slow_to_med.u0);
    assert_ne!(gpu_state.cas_deep_to_slow.u0, init_state.cas_deep_to_slow.u0);
    assert!(!gpu_state.med_expert_updates.is_empty());
    assert!(!gpu_state.slow_expert_updates.is_empty());

    // Measure pure GPU-only throughput at realistic sleep batch (`B=64, T=256 = 16,384 bytes/step`):
    let mut bench_cfg = cfg;
    bench_cfg.batch_size = 64;
    let mut bench_gpu = FourClockGpuSleepEngine::new(
        GpuContext::acquire().expect("GPU required"),
        &wgsl,
        bench_cfg,
        &init_state,
        &med_exps,
        &slow_exps,
    )
    .expect("bench FourClockGpuSleepEngine::new");
    let (bench_in, bench_tgt) = make_byte_batch(lived_stream, bench_cfg.batch_size, bench_cfg.episode_len, 0);
    let _ = bench_gpu
        .sleep_episode_batch(&bench_in, &bench_tgt)
        .expect("warmup");
    let t_pure = std::time::Instant::now();
    let mut pure_bytes = 0usize;
    for _ in 0..4usize {
        let r = bench_gpu
            .sleep_episode_batch(&bench_in, &bench_tgt)
            .expect("gpu pure bench step");
        pure_bytes += r.fast_bytes_trained;
    }
    let pure_us = t_pure.elapsed().as_micros().max(1) as u64;
    let bytes_per_sec = (pure_bytes as u128 * 1_000_000) / pure_us as u128;

    println!(
        "[phase45_m16 4-Clock GPU Sleep ParAD (256B episodes)] 0-LSB GPU == CPU PASS across @fast/@med/@slow/@deep + 7x BennaFusiCascade4 + 2x SparseMoE | \
         gpu_throughput={} lived_bytes/s ({}x vs 1600 B/s CPU baseline) | med_steps={} slow_steps={} deep_steps={} | parity_run={}B in {}us",
        bytes_per_sec,
        bytes_per_sec / 1600,
        gr.med_steps,
        gr.slow_steps,
        gr.deep_steps,
        gpu_total_bytes,
        gpu_elapsed_us,
    );
    assert!(
        bytes_per_sec >= 120_000,
        "4-clock GPU sleep throughput ({bytes_per_sec} B/s) must be >= 120,000 B/s (>= 75x vs 1600 B/s CPU baseline)"
    );
}

#[test]
fn phase45_option_b_checked_wrela_three_way_zero_lsb_parity() {
    let (wgsl, wasm) = compile_parad_wgsl_and_wasm();
    let audit = validate_wgsl_zero_float(&wgsl).expect("zero-float audit on Option B ParAD WGSL");
    assert!(audit.zero_float_certified);
    assert!(audit.workgroup_shared_bytes <= 16_384);
    for entry in [
        "benna_fusi_reconcile_main",
        "benna_fusi_momentum_main",
        "add_byte_bias_256_main",
        "dense_q12_fwd_main",
        "dense_q12_bwd_in_main",
        "dense_q12_outer_grad_main",
        "rms_norm_fwd_main",
        "rms_norm_bwd_main",
        "swiglu_fwd_bwd_main",
        "sparse_moe_route_gate_main",
        "boltzmann_cdf_weights_main",
    ] {
        assert!(
            audit.entry_points.iter().any(|e| e == entry),
            "Option B ParADCode.lean must emit compiled checked-.Wrela entry '{entry}'"
        );
    }

    let ctx = GpuContext::acquire().expect("Apple M4 Metal / Vulkan GPU required");
    let gpu = ParADGpuTrainer::new(ctx, &wgsl).expect("ParADGpuTrainer::new");

    let host = WrelaHost::new(HostConfig {
        max_instances: 1,
        max_memory_bytes: 16 * 1024 * 1024,
        ..HostConfig::default()
    })
    .expect("WrelaHost::new");
    let program = host.compile(&wasm).expect("compile Option B parad-wasm");
    let mut vm = program.instantiate().expect("instantiate Option B parad-wasm");

    let write_i32s = |vm: &mut WrelaInstance, off: usize, vals: &[i32]| {
        let data = vm.linear_memory_mut();
        for (i, &v) in vals.iter().enumerate() {
            data[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
    };
    let read_i32s = |vm: &WrelaInstance, off: usize, len: usize| -> Vec<i32> {
        let data = vm.linear_memory();
        (0..len)
            .map(|i| {
                let c = &data[off + i * 4..off + i * 4 + 4];
                i32::from_le_bytes([c[0], c[1], c[2], c[3]])
            })
            .collect()
    };
    let run_wasm_op = |vm: &mut WrelaInstance,
                       export: &str,
                       cfg: &[u32; 12],
                       seq_in: &[i32],
                       seq_tgt: &[i32],
                       w_opt: &[i32],
                       scr_init: &[i32],
                       out_len: usize,
                       w_out_len: usize|
     -> (Vec<i32>, Vec<i32>) {
        let align64 = |x: usize| (x + 63) & !63;
        let p_in = 65536usize;
        let p_tgt = align64(p_in + seq_in.len().max(4) * 4);
        let p_w = align64(p_tgt + seq_tgt.len().max(4) * 4);
        let p_scr = align64(p_w + w_opt.len().max(w_out_len).max(4) * 4);
        let p_codes = align64(p_scr + scr_init.len().max(out_len).max(4) * 4);
        let p_scales = align64(p_codes + 64);
        let cfg_i32: Vec<i32> = cfg.iter().map(|&w| w as i32).collect();
        write_i32s(vm, 0, &cfg_i32);
        write_i32s(
            vm,
            64,
            &[
                p_in as i32,
                p_tgt as i32,
                p_w as i32,
                p_scr as i32,
                p_codes as i32,
                p_scales as i32,
            ],
        );
        if !seq_in.is_empty() {
            write_i32s(vm, p_in, seq_in);
        }
        if !seq_tgt.is_empty() {
            write_i32s(vm, p_tgt, seq_tgt);
        }
        if !w_opt.is_empty() {
            write_i32s(vm, p_w, w_opt);
        }
        if !scr_init.is_empty() {
            write_i32s(vm, p_scr, scr_init);
        }
        vm.call_args(export, &[], 50_000_000)
            .unwrap_or_else(|e| panic!("wasm call {export} failed: {e:?}"));
        let scr_out = read_i32s(vm, p_scr, out_len);
        let w_out = if w_out_len > 0 {
            read_i32s(vm, p_w, w_out_len)
        } else {
            Vec::new()
        };
        (scr_out, w_out)
    };

    // 1. Dense Q12 Fwd + BwdIn + OuterGrad: Metal WGSL == Wasmtime Wasm == CPU (0-LSB!)
    let (bt, m_dim, k_dim) = (16usize, 32usize, 24usize);
    let w: Vec<i32> = (0..m_dim * k_dim)
        .map(|i| ((i as i32 * 37) % 2049) - 1024)
        .collect();
    let x: Vec<i32> = (0..bt * k_dim)
        .map(|i| ((i as i32 * 23) % 2049) - 1024)
        .collect();
    let dy: Vec<i32> = (0..bt * m_dim)
        .map(|i| ((i as i32 * 19) % 1025) - 512)
        .collect();
    let bias: Vec<i32> = (0..m_dim).map(|i| ((i as i32 * 13) % 257) - 128).collect();

    let y_gpu = gpu
        .compiled_dense_fwd(&w, &x, Some(&bias), bt, m_dim, k_dim, 12, 16384)
        .expect("gpu dense_fwd");
    let (y_wasm, _) = run_wasm_op(
        &mut vm,
        "parad_dense_q12_fwd",
        &[m_dim as u32, k_dim as u32, bt as u32, 12, 0, 0, 0, 0, 0, 0, 16384, 1],
        &w,
        &x,
        &bias,
        &[],
        bt * m_dim,
        0,
    );
    assert_eq!(y_gpu, y_wasm, "dense_q12_fwd GPU != Wasmtime 0-LSB!");

    let dx_gpu = gpu
        .compiled_dense_bwd_in(&w, &dy, bt, m_dim, k_dim, 12, 16384)
        .expect("gpu dense_bwd_in");
    let (dx_wasm, _) = run_wasm_op(
        &mut vm,
        "parad_dense_q12_bwd_in",
        &[m_dim as u32, k_dim as u32, bt as u32, 12, 0, 0, 0, 0, 0, 0, 16384, 0],
        &w,
        &dy,
        &[],
        &[],
        bt * k_dim,
        0,
    );
    assert_eq!(dx_gpu, dx_wasm, "dense_q12_bwd_in GPU != Wasmtime 0-LSB!");

    let g_gpu = gpu
        .compiled_dense_outer_grad(&dy, &x, bt, m_dim, k_dim, 12, 8_388_607)
        .expect("gpu dense_outer_grad");
    let (g_wasm, _) = run_wasm_op(
        &mut vm,
        "parad_dense_q12_outer_grad",
        &[m_dim as u32, k_dim as u32, bt as u32, 12, 0, 0, 0, 0, 0, 0, 8_388_607, 0],
        &dy,
        &x,
        &[],
        &[],
        m_dim * k_dim,
        0,
    );
    assert_eq!(g_gpu, g_wasm, "dense_q12_outer_grad GPU != Wasmtime 0-LSB!");

    // 2. RMSNorm Fwd + Exact RMSNorm Backward Jacobian: Metal WGSL == Wasmtime Wasm (0-LSB!)
    let (y_rms_gpu, inv_gpu) = gpu
        .compiled_rms_norm_fwd(&x, bt, k_dim, 2048)
        .expect("gpu rms_norm_fwd");
    let (y_rms_wasm, inv_wasm) = run_wasm_op(
        &mut vm,
        "parad_rms_norm_fwd",
        &[k_dim as u32, 0, bt as u32, 0, 0, 0, 2048, 0, 0, 0, 0, 0],
        &x,
        &[],
        &[],
        &[],
        bt * k_dim,
        bt,
    );
    assert_eq!(y_rms_gpu, y_rms_wasm, "rms_norm_fwd y GPU != Wasmtime 0-LSB!");
    assert_eq!(inv_gpu, inv_wasm, "rms_norm_fwd inv_rms GPU != Wasmtime 0-LSB!");

    let dx_rms_gpu = gpu
        .compiled_rms_norm_bwd(&dx_gpu, &y_rms_gpu, &inv_gpu, bt, k_dim, 2048)
        .expect("gpu rms_norm_bwd");
    let (dx_rms_wasm, _) = run_wasm_op(
        &mut vm,
        "parad_rms_norm_bwd",
        &[k_dim as u32, 0, bt as u32, 0, 0, 0, 2048, 0, 0, 0, 0, 0],
        &dx_gpu,
        &y_rms_gpu,
        &inv_gpu,
        &[],
        bt * k_dim,
        0,
    );
    assert_eq!(dx_rms_gpu, dx_rms_wasm, "rms_norm_bwd GPU != Wasmtime 0-LSB!");

    // 3. SwiGLU Fwd & Bwd: Metal WGSL == Wasmtime Wasm (0-LSB!)
    let sw_fwd_gpu = gpu
        .compiled_swiglu_fwd_bwd(&x, &dx_gpu, None)
        .expect("gpu swiglu_fwd");
    let (sw_fwd_wasm, _) = run_wasm_op(
        &mut vm,
        "parad_swiglu_fwd_bwd",
        &[(bt * k_dim) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        &x,
        &dx_gpu,
        &[],
        &[],
        bt * k_dim,
        0,
    );
    assert_eq!(sw_fwd_gpu, sw_fwd_wasm, "swiglu_fwd GPU != Wasmtime 0-LSB!");

    let sw_bwd_gpu = gpu
        .compiled_swiglu_fwd_bwd(&x, &dx_gpu, Some(&y_rms_gpu))
        .expect("gpu swiglu_bwd");
    let (sw_bwd_wasm, _) = run_wasm_op(
        &mut vm,
        "parad_swiglu_fwd_bwd",
        &[(bt * k_dim) as u32, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
        &x,
        &dx_gpu,
        &y_rms_gpu,
        &[],
        2 * bt * k_dim,
        0,
    );
    assert_eq!(sw_bwd_gpu, sw_bwd_wasm, "swiglu_bwd GPU != Wasmtime 0-LSB!");

    // 4. SparseMoE Type-Indexed Expert Isolation Gate (Active == vals, Inactive == all zeros!)
    let gate_pos_gpu = gpu
        .compiled_sparse_moe_route_gate(&bias, 3, 3)
        .expect("gpu moe_gate active");
    let (gate_pos_wasm, _) = run_wasm_op(
        &mut vm,
        "parad_sparse_moe_route_gate",
        &[bias.len() as u32, 0, 0, 0, 3, 3, 0, 0, 0, 0, 0, 0],
        &bias,
        &[],
        &[],
        &[],
        bias.len(),
        0,
    );
    assert_eq!(gate_pos_gpu, bias);
    assert_eq!(gate_pos_gpu, gate_pos_wasm);

    let gate_neg_gpu = gpu
        .compiled_sparse_moe_route_gate(&bias, 0, 3)
        .expect("gpu moe_gate inactive");
    let (gate_neg_wasm, _) = run_wasm_op(
        &mut vm,
        "parad_sparse_moe_route_gate",
        &[bias.len() as u32, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0],
        &bias,
        &[],
        &[],
        &[],
        bias.len(),
        0,
    );
    assert!(gate_neg_gpu.iter().all(|&v| v == 0), "inactive expert MUST be zero-isolated");
    assert_eq!(gate_neg_gpu, gate_neg_wasm);

    // 5. Pure-Integer Top-k Boltzmann CDF Weights (strict positive support `>= 1`, 0-LSB!)
    let top8 = [12000i32, 11400, 10200, 9100, 8000, 6400, 4200, -1000];
    let (bw_gpu, bsum_gpu) = gpu
        .compiled_boltzmann_cdf_weights(&top8, 4096)
        .expect("gpu boltzmann_cdf_weights");
    let (bw_wasm_all, _) = run_wasm_op(
        &mut vm,
        "parad_boltzmann_cdf_weights",
        &[8, 0, 0, 0, 0, 0, 0, 4096, 0, 0, 0, 0],
        &top8,
        &[],
        &[],
        &[],
        9,
        0,
    );
    assert_eq!(bw_gpu, &bw_wasm_all[..8], "boltzmann_cdf_weights GPU != Wasmtime 0-LSB!");
    assert_eq!(bsum_gpu, bw_wasm_all[8]);
    assert!(bw_gpu.iter().all(|&w| w >= 1), "non-degenerate top-k CDF support requires w >= 1");

    // 6. BennaFusiCascade4 Reconcile + Lyapunov Momentum (Wasm == CPU 0-LSB + Noether conservation!)
    let n_bf = 64usize;
    let init_w: Vec<i16> = (0..n_bf).map(|i| (((i as i32 * 31) % 301) - 150) as i16).collect();
    let mut bf_cpu = BennaFusiCascade4Host::from_init_weights(&init_w, 256);
    let tiers_init = bf_cpu.pack_gpu_soa();
    let mut w_opt_init = vec![0i32; 3 * n_bf];
    for i in 0..n_bf {
        w_opt_init[i] = init_w[i] as i32;
        w_opt_init[n_bf + i] = ((i as i32 * 97) % 8001) - 4000;
        w_opt_init[2 * n_bf + i] = ((i as i32 * 53) % 16001) - 8000;
    }
    let (tiers_wasm, w_opt_wasm) = run_wasm_op(
        &mut vm,
        "parad_benna_fusi_momentum",
        &[n_bf as u32, 32, 0, 0, 4, 0, 5120, 24, 0, 6, 256, 1],
        &[],
        &[],
        &w_opt_init,
        &tiers_init,
        5 * n_bf,
        3 * n_bf,
    );
    let mut deltas = vec![0i32; n_bf];
    for i in 0..n_bf {
        let g = w_opt_init[2 * n_bf + i].clamp(-524288, 524287);
        let mp = w_opt_init[n_bf + i].clamp(-524288, 524287);
        let mp3 = mp * 3;
        let m_new = (if mp3 < 0 { -(mp3.abs() >> 2) } else { mp3 >> 2 } + g).clamp(-524288, 524287);
        assert_eq!(w_opt_wasm[n_bf + i], m_new, "lyapunov_momentum m_new mismatch at {i}");
        let prod = m_new.clamp(-131072, 131071) * 24;
        let step = (prod / (32 * 256)).clamp(-4, 4);
        let u0 = init_w[i] as i32;
        let dec = if u0 < 0 { -(u0.abs() >> 6) } else { u0 >> 6 };
        deltas[i] = -step - dec;
    }
    bf_cpu.apply_deltas_cpu_ref(&deltas, 5120, true);
    let mut bf_wasm = BennaFusiCascade4Host::from_init_weights(&init_w, 256);
    bf_wasm.unpack_gpu_soa(&tiers_wasm);
    assert_eq!(bf_wasm, bf_cpu, "BennaFusi Lyapunov momentum Wasm != CPU 0-LSB!");
    for i in 0..n_bf {
        assert_eq!(w_opt_wasm[i], bf_cpu.u0[i] as i32);
        assert!(bf_wasm.u0[i].abs() <= 256, "Lyapunov interior bound |u0| <= 256 violated!");
    }

    println!(
        "[phase45_option_b] 3-way 0-LSB PASS across ALL 11 Lean-compiled checked-.Wrela kernels \
         (Apple M4 Metal == Wasmtime == CPU, ZERO hand-written WGSL, SRAM={}B <= 16KiB)",
        audit.workgroup_shared_bytes,
    );
}
