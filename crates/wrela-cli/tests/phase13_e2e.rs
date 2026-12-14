//! Phase 13 end-to-end verification tests:
//! 1. Parameterized `MemoryLayout` ABI (`default_micro`, `tier_l_desktop`, header
//!    serialization, invalid-layout rejection, and `WrelaHost::with_layout`
//!    6-segment slice accessors).
//! 2. Re-tuned Phase 7 micro-kernels (`e8_snap_bench`, `sparse_dot_bench`,
//!    `sdf_march_bench`) across `apple-m4`, `rpi5`, `generic-x86_64` asserting
//!    `>= 1.5x` fuel reduction and bit-exact Dev/Prod parity.
//! 3. `tier_l_bench.Wrela` (`0.375 b/w` block-sparse E8, 64B hot columns,
//!    ternary dendrites, Fastfood WHT, `WideHv4k`, 4-rate clocking) asserting
//!    `>= 2.0x` fuel reduction under `--strict-prod`, bit-exact parity, and
//!    10,000-seed `--strict-prod` DST.

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_spray, BuildOptions, TestSprayOptions,
};
use wrela_host::{MemoryLayout, WrelaHost, INPUT_SIZE, STATE_SIZE};
use wrela_tune::OracleClient;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle() -> OracleClient {
    OracleClient::discover(None).expect("wrela-oracle binary should be built")
}

fn diverse_inputs() -> Vec<[u8; INPUT_SIZE]> {
    let mut vecs = Vec::with_capacity(16);
    vecs.push([0u8; INPUT_SIZE]);
    vecs.push([0xffu8; INPUT_SIZE]);
    for s in 0..14u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0x1313_c0de_0000 + s * 27183, (s % 4) as u32);
        vecs.push(inp);
    }
    vecs
}

#[test]
fn phase13_memory_layout_descriptors_and_host_slices() {
    let micro = MemoryLayout::default_micro();
    assert!(micro.valid());
    assert_eq!(micro.total_bytes(), 7680);
    assert_eq!(micro.wasm_pages(), 1);
    assert_eq!(micro.state_offset(), 0);
    assert_eq!(micro.input_offset(), 1024);
    assert_eq!(micro.table_offset(), 2048);
    assert_eq!(micro.output_offset(), 6144);
    assert_eq!(micro.eval_offset(), 7168);
    assert_eq!(micro.scratch_offset(), 7424);

    let desktop = MemoryLayout::tier_l_desktop();
    assert!(desktop.valid());
    assert_eq!(desktop.state_bytes, 67_108_864);
    assert_eq!(desktop.table_bytes, 134_217_728);
    assert_eq!(desktop.input_offset(), 67_108_864);
    assert_eq!(desktop.table_offset(), 67_108_864 + desktop.input_bytes);
    assert!(desktop.wasm_pages() <= 65536);

    // Header serialization round-trip for both micro and desktop layouts
    let hdr_micro = micro.to_header_bytes();
    assert_eq!(MemoryLayout::from_header_bytes(&hdr_micro).unwrap(), micro);
    let hdr_desktop = desktop.to_header_bytes();
    assert_eq!(MemoryLayout::from_header_bytes(&hdr_desktop).unwrap(), desktop);

    // Negative witnesses: unaligned, zero-size, or > Wasm32 total rejected
    let bad_align = MemoryLayout { state_bytes: 100, ..micro };
    assert!(!bad_align.valid());
    assert!(MemoryLayout::from_header_bytes(&bad_align.to_header_bytes()).is_err());

    let bad_zero = MemoryLayout { scratch_bytes: 0, ..micro };
    assert!(!bad_zero.valid());

    let bad_overflow = MemoryLayout {
        state_bytes: 0xffff_ffc0,
        input_bytes: 65536,
        ..micro
    };
    assert!(!bad_overflow.valid());

    // Instantiate a real compiled module via WrelaHost::with_layout and inspect all 6 slices
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/tier_l_bench.Wrela");
    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir()).unwrap();
    let host = WrelaHost::with_layout(micro).unwrap();
    let module = host.compile(&dev.wasm_bytes).unwrap();
    let inst = module.instantiate_with_layout(micro).unwrap();
    assert_eq!(inst.state_slice().len(), micro.state_bytes);
    assert_eq!(inst.input_slice().len(), micro.input_bytes);
    assert_eq!(inst.table_slice().len(), micro.table_bytes);
    assert_eq!(inst.output_slice().len(), micro.output_bytes);
    assert_eq!(inst.eval_slice().len(), micro.eval_bytes);
    assert_eq!(inst.scratch_slice().len(), micro.scratch_bytes);
}

#[test]
fn phase13_retuned_phase7_kernels_ge_1_5x_fuel_and_bit_exact() {
    let root = repo_root();
    let client = oracle();
    let host = WrelaHost::new_default().unwrap();
    let inputs = diverse_inputs();

    let kernels = [
        ("cartridges/bench/e8_snap_bench.Wrela", "e8_snap_step"),
        ("cartridges/bench/sparse_dot_bench.Wrela", "sparse_dot_step"),
        ("cartridges/bench/sdf_march_bench.Wrela", "sdf_march_step"),
    ];

    for (rel_path, kernel) in kernels {
        let path = root.join(rel_path);
        let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir())
            .unwrap_or_else(|e| panic!("Dev compile failed for {kernel}: {e}"));
        let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
        let mut dev_inst = dev_mod.instantiate().unwrap();

        let mut dev_runs = Vec::with_capacity(inputs.len());
        let mut dev_total_fuel = 0u64;
        for inp in &inputs {
            dev_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
            let res = dev_inst.call_zero_args(kernel, 50_000_000).unwrap();
            dev_total_fuel += res.fuel_used;
            dev_runs.push((res.return_val, res.state_hash, dev_inst.output().to_vec()));
        }

        for target in ["apple-m4", "rpi5", "generic-x86_64"] {
            let prod = compile_via_oracle(
                &client,
                &path,
                &BuildOptions {
                    strict_prod: true,
                    target: Some(target.to_string()),
                    kernel: Some(kernel.to_string()),
                    ..BuildOptions::internal_core_ir()
                },
            )
            .unwrap_or_else(|e| panic!("strict-prod compile failed for {kernel}/{target}: {e}"));
            assert_eq!(prod.mode, "optimized");

            let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
            let mut prod_inst = prod_mod.instantiate().unwrap();
            let mut prod_total_fuel = 0u64;
            for (idx, inp) in inputs.iter().enumerate() {
                prod_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
                let res = prod_inst.call_zero_args(kernel, 50_000_000).unwrap();
                prod_total_fuel += res.fuel_used;
                let (dev_ret, dev_hash, ref dev_out) = dev_runs[idx];
                assert_eq!(
                    res.return_val, dev_ret,
                    "{kernel}/{target} input #{idx} return mismatch"
                );
                assert_eq!(
                    res.state_hash, dev_hash,
                    "{kernel}/{target} input #{idx} state_hash mismatch"
                );
                assert_eq!(
                    prod_inst.output(),
                    dev_out.as_slice(),
                    "{kernel}/{target} input #{idx} output mismatch"
                );
            }

            let fuel_ratio = dev_total_fuel as f64 / prod_total_fuel as f64;
            assert!(
                fuel_ratio >= 1.50,
                "{kernel}/{target} expected >= 1.50x fuel speedup, got {fuel_ratio:.3}x ({dev_total_fuel} -> {prod_total_fuel})"
            );
        }
    }
}

#[test]
fn phase13_tier_l_cartridge_strict_prod_ge_2x_fuel_and_10k_dst() {
    let root = repo_root();
    let client = oracle();
    let host = WrelaHost::new_default().unwrap();
    let path = root.join("cartridges/bench/tier_l_bench.Wrela");
    let kernel = "tier_l_step";
    let inputs = diverse_inputs();

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir())
        .expect("Dev compile of tier_l_bench must succeed");
    let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
    let mut dev_inst = dev_mod.instantiate().unwrap();

    // Run a full 8-tick 4-rate clock epoch on each input to exercise 1x, 2x, 4x, and 8x domains
    let mut dev_runs = Vec::with_capacity(inputs.len());
    let mut dev_total_fuel = 0u64;
    for inp in &inputs {
        dev_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
        let mut last_ret = None;
        let mut last_hash = 0u64;
        for _tick in 0..8 {
            let res = dev_inst.call_zero_args(kernel, 50_000_000).unwrap();
            dev_total_fuel += res.fuel_used;
            last_ret = res.return_val;
            last_hash = res.state_hash;
        }
        dev_runs.push((last_ret, last_hash, dev_inst.output().to_vec()));
    }

    let mut prod_apple_wasm = Vec::new();
    for target in ["apple-m4", "rpi5", "generic-x86_64"] {
        let prod = compile_via_oracle(
            &client,
            &path,
            &BuildOptions {
                strict_prod: true,
                target: Some(target.to_string()),
                kernel: Some(kernel.to_string()),
                ..BuildOptions::internal_core_ir()
            },
        )
        .unwrap_or_else(|e| panic!("strict-prod compile failed for tier_l/{target}: {e}"));
        assert_eq!(prod.mode, "optimized");
        if target == "apple-m4" {
            prod_apple_wasm = prod.wasm_bytes.clone();
        }
        assert!(
            prod.wasm_bytes.len() < dev.wasm_bytes.len(),
            "tier_l prod wasm ({}) must be smaller than dev ({})",
            prod.wasm_bytes.len(),
            dev.wasm_bytes.len()
        );

        let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
        let mut prod_inst = prod_mod.instantiate().unwrap();
        let mut prod_total_fuel = 0u64;
        for (idx, inp) in inputs.iter().enumerate() {
            prod_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
            let mut last_ret = None;
            let mut last_hash = 0u64;
            for _tick in 0..8 {
                let res = prod_inst.call_zero_args(kernel, 50_000_000).unwrap();
                prod_total_fuel += res.fuel_used;
                last_ret = res.return_val;
                last_hash = res.state_hash;
            }
            let (dev_ret, dev_hash, ref dev_out) = dev_runs[idx];
            assert_eq!(last_ret, dev_ret, "tier_l/{target} #{idx} return mismatch");
            assert_eq!(last_hash, dev_hash, "tier_l/{target} #{idx} state_hash mismatch");
            assert_eq!(
                prod_inst.output(),
                dev_out.as_slice(),
                "tier_l/{target} #{idx} output mismatch"
            );
        }

        let fuel_ratio = dev_total_fuel as f64 / prod_total_fuel as f64;
        assert!(
            fuel_ratio >= 2.0,
            "tier_l/{target} expected >= 2.0x fuel speedup, got {fuel_ratio:.3}x ({dev_total_fuel} -> {prod_total_fuel})"
        );
    }

    // 10,000-seed --strict-prod DST verification across full 8-tick 4-rate epochs
    let dst = run_test_spray(
        &prod_apple_wasm,
        "optimized",
        &TestSprayOptions {
            seeds: 10_000,
            seed_start: 1,
            ticks: 8,
            threads: 4,
            filter_fn: Some("test_tier_l_invariants".to_string()),
            ..TestSprayOptions::default()
        },
    )
    .expect("10,000-seed tier_l DST must run");
    assert!(dst.ok, "10,000-seed tier_l DST failed: {:?}", dst.failures);
    assert_eq!(dst.seeds, 10_000);
    assert_eq!(dst.total_ticks_executed, 80_000);
    assert_eq!(dst.eval_state_hash_mutations, 0);
    assert!(dst.failures.is_empty());
}
