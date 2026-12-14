//! Phase 9 end-to-end verification tests for Integral Octonions & Spin(8)
//! triality, Weyl-group W(E8) quotient folding, in-register `i8x16.swizzle`
//! 4-bit T-MAC LUT MatMul (`swizzle_xor_fuse`), and fused finite-state tANS
//! register-only decompression (`phase9_octonion_tans_bench.Wrela`).

use std::path::PathBuf;
use wrela_cli::{
    compile_via_oracle, fill_seed_input, run_test_replay, run_test_spray, BuildOptions,
    TestSprayOptions,
};
use wrela_host::{WrelaHost, INPUT_SIZE, STATE_SIZE};
use wrela_tune::frontier_octonion::{
    is_scaled_2e8, weyl_h4_reflect_8, Octonion, TansTable, TmacLut4, WeylQuotientCodebook,
};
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
    let mut alt = [0u8; INPUT_SIZE];
    for (i, b) in alt.iter_mut().enumerate() {
        *b = if i % 2 == 0 { 0xaa } else { 0x55 };
    }
    vecs.push(alt);
    for s in 0..13u64 {
        let mut inp = [0u8; INPUT_SIZE];
        fill_seed_input(&mut inp, 0x9009_beef_0000 + s * 7919, (s % 4) as u32);
        vecs.push(inp);
    }
    vecs
}

#[test]
fn phase9_strict_prod_schedules_bit_exact_and_speedup_with_distinct_targets() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase9_octonion_tans_bench.Wrela");
    let kernel = "phase9_octonion_tans_step";
    let inputs = diverse_inputs();

    let dev = compile_via_oracle(&client, &path, &BuildOptions::internal_core_ir())
        .expect("Dev compile must succeed");
    let host = WrelaHost::new_default().unwrap();
    let dev_mod = host.compile(&dev.wasm_bytes).unwrap();
    let mut dev_inst = dev_mod.instantiate().unwrap();

    // Verify baked 128-byte tANS + Weyl E8 chamber ROM in `table[0..128]`
    let tbl = dev_inst.table();
    let tans = TansTable::build(4, &[9, 4, 2, 1]).expect("canonical tANS table");
    let expected_words = tans.pack_decode_words();
    for (slot, &w) in expected_words.iter().enumerate() {
        let got = u32::from_le_bytes(tbl[slot * 4..slot * 4 + 4].try_into().unwrap());
        assert_eq!(got, w, "baked tANS decode slot {slot} mismatch");
    }
    // Verify all 4 baked Weyl fundamental chamber rows in `table[64..96]` lie in 2*E8
    for row in 0..4usize {
        let mut v = [0i32; 8];
        for j in 0..8 {
            v[j] = (tbl[64 + row * 8 + j] as i32) - 8;
        }
        assert!(is_scaled_2e8(&v), "baked Weyl chamber {row} not in 2*E8: {v:?}");
    }

    let mut dev_runs = Vec::with_capacity(inputs.len());
    let mut dev_total_fuel = 0u64;
    for inp in &inputs {
        dev_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
        let res = dev_inst.call_zero_args(kernel, 50_000_000).unwrap();
        dev_total_fuel += res.fuel_used;
        dev_runs.push((res.return_val, res.state_hash, dev_inst.output().to_vec()));
    }
    dev_inst.load_buffers(&[0u8; STATE_SIZE], &inputs[4]).unwrap();
    let _ = dev_inst.bench_zero_args(kernel, 50_000_000, 10).unwrap();
    let (dev_ns, _) = dev_inst.bench_zero_args(kernel, 50_000_000, 100).unwrap();

    let mut target_wasms: Vec<(&str, Vec<u8>)> = Vec::new();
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
        .unwrap_or_else(|e| panic!("strict-prod compile failed for {target}: {e}"));
        assert_eq!(prod.mode, "optimized");
        assert!(
            prod.wasm_bytes.len() < dev.wasm_bytes.len(),
            "prod wasm ({}) should be smaller than dev ({}) on {target}",
            prod.wasm_bytes.len(),
            dev.wasm_bytes.len()
        );

        let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
        let mut prod_inst = prod_mod.instantiate().unwrap();
        let mut prod_total_fuel = 0u64;
        for (idx, inp) in inputs.iter().enumerate() {
            prod_inst.load_buffers(&[0u8; STATE_SIZE], inp).unwrap();
            let res = prod_inst.call_zero_args(kernel, 50_000_000).unwrap();
            prod_total_fuel += res.fuel_used;
            let (dev_ret, dev_hash, ref dev_out) = dev_runs[idx];
            assert_eq!(res.return_val, dev_ret, "return mismatch on {target} #{idx}");
            assert_eq!(res.state_hash, dev_hash, "state_hash mismatch on {target} #{idx}");
            assert_eq!(prod_inst.output(), dev_out.as_slice(), "output mismatch on {target} #{idx}");
        }
        prod_inst.load_buffers(&[0u8; STATE_SIZE], &inputs[4]).unwrap();
        let _ = prod_inst.bench_zero_args(kernel, 50_000_000, 10).unwrap();
        let (prod_ns_raw, _) = prod_inst.bench_zero_args(kernel, 50_000_000, 100).unwrap();
        let fuel_speedup = dev_total_fuel as f64 / prod_total_fuel as f64;
        let wall_speedup = dev_ns as f64 / prod_ns_raw.max(1) as f64;
        assert!(
            fuel_speedup >= 2.5,
            "expected >=2.5x fuel speedup on {target}, got {fuel_speedup:.2}x"
        );
        #[cfg(not(debug_assertions))]
        assert!(
            wall_speedup >= 2.0,
            "expected >=2.0x release wall speedup on {target}, got {wall_speedup:.2}x"
        );
        let _ = wall_speedup;
        target_wasms.push((target, prod.wasm_bytes));
    }

    assert_ne!(
        target_wasms[0].1, target_wasms[1].1,
        "apple-m4 and rpi5 explicit Phase 9 schedules should emit distinct Wasm binaries"
    );
}

#[test]
fn phase9_dst_reversible_rewind_and_anti_vacuity_sabotage() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase9_octonion_tans_bench.Wrela");

    let built = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase9_octonion_tans_step".to_string()),
            ..BuildOptions::internal_core_ir()
        },
    )
    .expect("strict-prod compile must succeed");
    assert_eq!(built.mode, "optimized");

    let spray = run_test_spray(
        &built.wasm_bytes,
        &built.mode,
        &TestSprayOptions {
            seeds: 2048,
            ticks: 4,
            threads: 4,
            ..TestSprayOptions::default()
        },
    )
    .expect("strict-prod DST must run");
    assert!(spray.ok, "2048-seed DST failed: {:?}", spray.failures);
    assert_eq!(spray.compile_mode, "optimized");
    assert_eq!(spray.eval_state_hash_mutations, 0);

    let replay = run_test_replay(
        &built.wasm_bytes,
        &built.mode,
        42,
        7,
        2,
        50_000_000,
        None,
    )
    .expect("strict-prod replay+rewind must succeed");
    assert!(replay.ok);
    let r = &replay.results[0];
    assert!(r.snapshot_rewind_verified);
    assert_eq!(r.reversible_rewind_verified, Some(true));
    assert_eq!(
        r.reversible_rewound_hash.as_deref(),
        Some(r.snapshot_hash_at_rewind.as_str())
    );

    // Anti-vacuity: sabotaging Cayley-Dickson octonion multiplication (`-` -> `+`)
    // breaks Degen's 8-square norm identity and MUST fail `test_p9` in DST!
    let src = std::fs::read_to_string(&path).unwrap();
    let sabotaged = src.replace(
        "l = scratch[96 + i] - scratch[112 + i];",
        "l = scratch[96 + i] + scratch[112 + i];",
    );
    assert_ne!(src, sabotaged);
    let tmp = std::env::temp_dir().join("phase9_sabotaged_test.Wrela");
    std::fs::write(&tmp, &sabotaged).unwrap();
    let sab_built = compile_via_oracle(&client, &tmp, &BuildOptions::internal_core_ir())
        .expect("sabotaged kernel compiles in dev");
    let _ = std::fs::remove_file(&tmp);
    let sab_res = run_test_spray(
        &sab_built.wasm_bytes,
        &sab_built.mode,
        &TestSprayOptions {
            seeds: 16,
            ticks: 2,
            threads: 2,
            ..TestSprayOptions::default()
        },
    )
    .expect("sabotaged spray runs");
    assert!(
        !sab_res.ok && !sab_res.failures.is_empty(),
        "anti-vacuity failed: sabotaged octonion norm unexpectedly passed DST!"
    );
}

#[test]
fn phase9_rust_offline_octonion_weyl_tmac_tans_certificates() {
    let a = Octonion::new([3, -2, 1, 4, -1, 2, -3, 1]);
    let b = Octonion::new([-1, 2, 3, -1, 2, 0, 1, -2]);
    let u = Octonion::new([2, 1, -1, 0, 1, -1, 1, 0]);
    assert_eq!(a.mul(b).norm_sq(), a.norm_sq() * b.norm_sq());
    assert_eq!(u.conj().mul(u.mul(a)), a.scale(u.norm_sq() as i64));
    assert_eq!(u.mul(a).mul(b.mul(u)), u.mul(a.mul(b).mul(u)));

    let cws = [
        [2, 2, 2, 2, 0, 0, 0, 0],
        [0, -2, 0, 2, 2, 0, -2, 0],
        [1, -1, 1, -1, 1, 1, 1, 1],
        [-3, 1, 1, 1, -1, 1, 1, 3],
    ];
    let folded = WeylQuotientCodebook::fold(&cws).expect("valid 2*E8 codebook");
    for (i, cw) in cws.iter().enumerate() {
        assert_eq!(folded.unfold(i), *cw);
        assert_eq!(weyl_h4_reflect_8(&weyl_h4_reflect_8(cw)), *cw);
    }

    let lut = TmacLut4::build([15, -9, 7, -11]).expect("valid T-MAC LUT");
    let nibs = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let got = lut.swizzle_16(&nibs);
    for m in 0..16 {
        assert_eq!(got[m] as i32, -(got[m ^ 15] as i32));
    }

    let tbl = TansTable::build(4, &[9, 4, 2, 1]).expect("valid tANS table");
    assert!(tbl.check());
    let syms: Vec<usize> = (0..128).map(|i| match i % 16 { 0..=8 => 0, 9..=12 => 1, 13..=14 => 2, _ => 3 }).collect();
    let (st, bits) = tbl.encode_stream(&syms, 16).expect("encode");
    assert!(bits.len() < syms.len() * 2, "must beat fixed 2-bit encoding");
    let (dec, end_st, consumed) = tbl.decode_stream(syms.len(), st, &bits).expect("decode");
    assert_eq!(dec, syms);
    assert_eq!(end_st, 16);
    assert_eq!(consumed, bits.len());
}

#[test]
fn phase9_end_to_end_tans_encoded_stream_and_exact_8coord_weyl_dot_in_wasm() {
    let root = repo_root();
    let client = oracle();
    let path = root.join("cartridges/bench/phase9_octonion_tans_bench.Wrela");
    let prod = compile_via_oracle(
        &client,
        &path,
        &BuildOptions {
            strict_prod: true,
            target: Some("apple-m4".to_string()),
            kernel: Some("phase9_octonion_tans_step".to_string()),
            ..BuildOptions::internal_core_ir()
        },
    )
    .expect("strict-prod compile must succeed");

    let host = WrelaHost::new_default().unwrap();
    let prod_mod = host.compile(&prod.wasm_bytes).unwrap();
    let mut inst = prod_mod.instantiate().unwrap();

    // Encode a 16-symbol skewed stream with the certified [9,4,2,1] tANS table!
    let tbl = TansTable::build(4, &[9, 4, 2, 1]).expect("canonical tANS table");
    let syms: [usize; 16] = [0, 1, 0, 2, 0, 0, 3, 1, 0, 0, 2, 0, 1, 0, 0, 1];
    let init_enc_state = 19usize;
    let (start_dec_state, packed_bytes, total_bits) = tbl
        .encode_stream_lsb_bytes(&syms, init_enc_state)
        .expect("encode");
    assert!(
        total_bits < 32,
        "16 skewed symbols should compress below 32 bits, got {}",
        total_bits
    );

    // Copy the packed LSB-first bitstream into `input[4..]` and set `input[0] = start_dec_state - 16`.
    let mut inp = [0u8; INPUT_SIZE];
    inp[0..4].copy_from_slice(&((start_dec_state - 16) as i32).to_le_bytes());
    inp[4..4 + packed_bytes.len()].copy_from_slice(&packed_bytes);
    // Set distinct signed activations in `input[64 + 4*j]` for j = 0..16, including negatives!
    let acts: [i32; 16] = [
        -16, 15, -7, 9, -11, 13, -3, 6, 12, -14, 5, -9, 11, -1, 4, -8,
    ];
    for (j, &a) in acts.iter().enumerate() {
        let raw = (a + 16) as i32;
        inp[64 + j * 4..68 + j * 4].copy_from_slice(&raw.to_le_bytes());
    }

    // Read the 4 baked Weyl fundamental chamber 8D vectors directly from Wasm ROM table[64..96].
    let rom = inst.table();
    let mut chambers = [[0i32; 8]; 4];
    for row in 0..4 {
        for j in 0..8 {
            chambers[row][j] = (rom[64 + row * 8 + j] as i32) - 8;
        }
        assert!(is_scaled_2e8(&chambers[row]));
        let h4 = weyl_h4_reflect_8(&chambers[row]);
        assert!(is_scaled_2e8(&h4), "H4 reflection must preserve 2*E8");
    }

    // Compute exact expected 8-coordinate Weyl dot product over all 16 decoded symbols
    // (including the even 4-lane Weyl W(D8) sign flip on odd steps `(k & 4) != 0`).
    let mut expected_da: i32 = 0;
    for j in 0..16 {
        let ch = chambers[syms[j]];
        let a = acts[j];
        let lo: i32 = (ch[0] + ch[1] + ch[2] + ch[3]) * a;
        let hi: i32 = (ch[4] + ch[5] + ch[6] + ch[7]) * a;
        expected_da += if j % 2 == 1 { -lo } else { lo } + hi;
    }

    inst.load_buffers(&[0u8; STATE_SIZE], &inp).unwrap();
    let _ = inst
        .call_zero_args("phase9_octonion_tans_step", 50_000_000)
        .unwrap();
    let out = inst.output();
    let got_da = i32::from_le_bytes(out[0..4].try_into().unwrap());
    let got_end_state = i32::from_le_bytes(out[12..16].try_into().unwrap());
    assert_eq!(
        got_end_state as usize, init_enc_state,
        "Wasm sequential tANS decoder must finish at exact initial encoder state"
    );
    assert_eq!(
        got_da, expected_da,
        "Wasm fused tANS -> 8-coord Weyl unfold -> signed 32-bit dot must equal exact reference"
    );
}
