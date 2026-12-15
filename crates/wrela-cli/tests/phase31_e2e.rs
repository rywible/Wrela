//! Phase 31 E2E Exit Gate:
//! 1. Compile-Time Inductive `law` Proof Checker (`DeclVerify.lean` + `wrela prove`):
//!    - Statically discharges `SimWorld.Wrela`'s `law energy_closed` (`PROVED ∀ t ∈ ℕ`,
//!      `expectedSum == 6400`), leaving `colony_truth` as `RUNTIME-DST`.
//!    - Synthesizes & Lean-kernel-certifies 3D affine Farkas and non-diagonal SOS `L D L^T`
//!      Lyapunov certificates via `crates/wrela-tune/src/invariant_solver.rs` +
//!      `wrela-oracle check-law-cert`.
//!    - Strictly rejects sabotaged worlds (leaking `shear`), wrong conservation sums,
//!      non-identity helpers, negative Farkas multipliers, and non-PSD `L D L^T` diagonals.
//! 2. Certified $O(1)$-Memory Reversible Reverse-Mode AD (`DeclAD.lean` + `wrela grad`):
//!    - Compiles `cartridges/bench_v2/phase31_rev_physics.Wrela` via `wrela-oracle lower-adjoint`
//!      into audited `AuditWasm` (`passesBinaryAudit == true`) + `AuditWGSL` (`wgslZeroFloatAudit == true`).
//!    - Executes across `T = 1, 10, 100, 1000` ticks on BOTH Wasmtime AND Apple M4 Metal WebGPU:
//!      * Strictly constant memory footprint (`stateBytes`, `scratchBytes`, `wasmBytes`, `wgslBytes`),
//!      * Exact bit-for-bit tick-0 `stateHash` restoration after backward rewind at `T = 1..1000`,
//!      * Exact bit-for-bit agreement between reverse-mode AD `⟨θBar, dθ⟩ + ⟨xBar0, dx0⟩` and
//!        forward-mode discrete finite differences `L(x0 + dx0, θ + dθ) - L(x0, θ)` (mod `2^32`)
//!        across ALL `T = 1, 10, 100, 1000` on BOTH Wasmtime and Metal WebGPU!
//!    - Demonstrates real integer gradient-descent optimization driving terminal position error
//!      monotonically down on `phase31_rev_physics.Wrela` using the certified $O(1)$-memory
//!      adjoint cartridge!

use std::path::PathBuf;
use std::process::Command;
use wrela_gpu::{validate_wgsl_zero_float, WrelaGpuHost};
use wrela_host::{MemoryLayout, WrelaHost};
use wrela_tune::invariant_solver::{
    lower_adjoint_via_oracle, make_flux_conservation_cert, prove_world_laws_via_oracle,
    solve_farkas_inductive, solve_sos_lyapunov, tamper_farkas_neg_mult, tamper_flux_wrong_sum,
    tamper_sos_neg_diag, verify_law_cert_via_oracle, AffTermJson,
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

fn wrela_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_wrela"))
}

fn run_adjoint_wasm(
    _engine: &WrelaHost,
    module: &wrela_host::WrelaModule,
    layout: MemoryLayout,
    n_state: usize,
    n_param: usize,
    ticks: u32,
    state_words: &[i32],
    params: &[i32],
    custom_y: Option<&[i32]>,
) -> (i32, Vec<i32>, Vec<i32>, u64, u64, Vec<u8>) {
    let mut inst = module
        .instantiate_with_layout(layout)
        .expect("instantiate adjoint wasm");
    let mut st_buf = vec![0u8; layout.state_bytes];
    for (i, &v) in state_words.iter().enumerate() {
        let off = 4 + 4 * i;
        st_buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
    inst.state_mut()[..layout.state_bytes].copy_from_slice(&st_buf);
    let hash_before = inst.state_hash();

    let mut in_buf = vec![0u8; layout.input_bytes];
    in_buf[0..4].copy_from_slice(&ticks.to_le_bytes());
    if let Some(yb) = custom_y {
        in_buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        for (i, &y) in yb.iter().enumerate() {
            let off = 8 + 4 * n_param + 4 * i;
            in_buf[off..off + 4].copy_from_slice(&y.to_le_bytes());
        }
    } else {
        in_buf[4..8].copy_from_slice(&0u32.to_le_bytes());
    }
    for (j, &pv) in params.iter().enumerate() {
        let off = 8 + 4 * j;
        in_buf[off..off + 4].copy_from_slice(&pv.to_le_bytes());
    }
    inst.input_mut()[..layout.input_bytes].copy_from_slice(&in_buf);

    let fuel = 5_000_000u64.saturating_add((ticks as u64) * 50_000);
    inst.call_zero_args("step_adjoint", fuel)
        .expect("step_adjoint succeeds");
    let hash_after = inst.state_hash();
    let out = inst.output().to_vec();
    let loss = i32::from_le_bytes(out[0..4].try_into().unwrap());
    let theta_bar: Vec<i32> = (0..n_param)
        .map(|j| {
            let off = 4 + 4 * j;
            i32::from_le_bytes(out[off..off + 4].try_into().unwrap())
        })
        .collect();
    let x_bar0: Vec<i32> = (0..n_state)
        .map(|i| {
            let off = 4 + 4 * n_param + 4 * i;
            i32::from_le_bytes(out[off..off + 4].try_into().unwrap())
        })
        .collect();
    (loss, theta_bar, x_bar0, hash_before, hash_after, out)
}

#[test]
fn phase31_prove_simworld_and_negative_sabotage() {
    let oracle = OracleClient::discover(None).expect("discover wrela-oracle");
    let simworld = repo_root().join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela");

    // 1. Auto-prove SimWorld.Wrela via wrela-oracle prove-laws
    let rep = prove_world_laws_via_oracle(oracle.bin_path(), &simworld)
        .expect("prove-laws on SimWorld.Wrela");
    assert!(rep.ok, "prove-laws must succeed");
    assert_eq!(rep.world, "SimWorld");
    assert_eq!(rep.total_laws, 2);
    assert_eq!(rep.proved_laws, 1);

    let energy = rep
        .laws
        .iter()
        .find(|l| l.law == "energy_closed")
        .expect("energy_closed law present");
    assert!(energy.proved, "energy_closed must be statically proved");
    assert_eq!(energy.status, "PROVED ∀ t ∈ ℕ");
    assert_eq!(energy.field_name.as_deref(), Some("heat"));
    assert_eq!(energy.expected_sum, Some(6400));

    let colony = rep
        .laws
        .iter()
        .find(|l| l.law == "colony_truth")
        .expect("colony_truth law present");
    assert!(!colony.proved);
    assert_eq!(colony.status, "RUNTIME-DST");

    // 2. Verify CLI `wrela prove SimWorld.Wrela`
    let cli_out = Command::new(wrela_bin())
        .args([
            "prove",
            &simworld.to_string_lossy(),
            "--oracle",
            &oracle.bin_path().to_string_lossy(),
        ])
        .output()
        .expect("run wrela prove");
    assert!(
        cli_out.status.success(),
        "wrela prove failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_stdout = String::from_utf8_lossy(&cli_out.stdout);
    assert!(cli_stdout.contains("PROVED ∀ t ∈ ℕ"));
    assert!(cli_stdout.contains("energy_closed"));
    assert!(cli_stdout.contains("RUNTIME-DST"));

    // 3. Direct FluxConservationCert check (positive + tampered sum negative)
    let good_cert = make_flux_conservation_cert("heat", 6400);
    let good_json = serde_json::to_string(&good_cert).unwrap();
    let good_chk =
        verify_law_cert_via_oracle(oracle.bin_path(), &simworld, "energy_closed", &good_json)
            .expect("verify good flux cert");
    assert!(good_chk.ok && good_chk.accepted);
    assert_eq!(good_chk.elided_items + 1, good_chk.orig_items);

    let bad_cert = tamper_flux_wrong_sum(&good_cert);
    let bad_json = serde_json::to_string(&bad_cert).unwrap();
    let bad_chk =
        verify_law_cert_via_oracle(oracle.bin_path(), &simworld, "energy_closed", &bad_json)
            .expect("verify tampered flux cert");
    assert!(bad_chk.ok && !bad_chk.accepted, "tampered sum MUST be rejected");

    // 4. Sabotaged world with leaking shear on `heat` MUST be rejected
    let tmp_dir = std::env::temp_dir().join(format!("phase31_sabotage_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let sabotaged_path = tmp_dir.join("sabotaged.Wrela");
    std::fs::write(
        &sabotaged_path,
        r#"world SabotagedLeak {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 100;
  dynamics leak @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      shear heat[c] += 1;
    }
  }
  law energy_closed {
    reduce(+, 0, for c: Cell => heat[c]) == 400;
  }
}
"#,
    )
    .unwrap();
    let sab_prove = prove_world_laws_via_oracle(oracle.bin_path(), &sabotaged_path)
        .expect("prove-laws on sabotaged world");
    assert!(sab_prove.ok);
    assert_eq!(sab_prove.proved_laws, 0, "leaking world must NOT be statically proved");

    let sab_cert_json = serde_json::to_string(&make_flux_conservation_cert("heat", 400)).unwrap();
    let sab_chk = verify_law_cert_via_oracle(
        oracle.bin_path(),
        &sabotaged_path,
        "energy_closed",
        &sab_cert_json,
    )
    .expect("check-law-cert on sabotaged world");
    assert!(sab_chk.ok && !sab_chk.accepted, "leaking shear world MUST reject flux cert");
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase31_farkas_and_sos_solver_and_tamper_rejection() {
    let oracle = OracleClient::discover(None).expect("discover wrela-oracle");
    let simworld = repo_root().join("crates/wrela-cli/tests/fixtures/phase27/SimWorld.Wrela");
    let rotor_world = repo_root().join("cartridges/bench_v2/phase31_rotor_invariants.Wrela");

    // 1. Real world-bound Farkas & SOS certificates on `phase31_rotor_invariants.Wrela`!
    //    `wrela prove` must synthesize AND Lean-kernel-certify BOTH `sum_bound` (Farkas)
    //    AND `energy_bound` (SOS `L D L^T`) automatically!
    let cli_rotor = Command::new(wrela_bin())
        .args([
            "prove",
            &rotor_world.to_string_lossy(),
            "--oracle",
            &oracle.bin_path().to_string_lossy(),
        ])
        .output()
        .expect("run wrela prove on rotor world");
    assert!(
        cli_rotor.status.success(),
        "wrela prove on rotor world failed: {}",
        String::from_utf8_lossy(&cli_rotor.stderr)
    );
    let rotor_stdout = String::from_utf8_lossy(&cli_rotor.stdout);
    assert!(
        rotor_stdout.contains("proved=2/2"),
        "expected both Farkas & SOS laws proved on rotor world, got:\n{rotor_stdout}"
    );
    assert!(rotor_stdout.contains("sum_bound") && rotor_stdout.contains("(farkas)"));
    assert!(rotor_stdout.contains("energy_bound") && rotor_stdout.contains("(sos)"));

    // 2. Direct Farkas certificate on `phase31_rotor_invariants.Wrela::sum_bound`
    let invs = vec![
        AffTermJson {
            coeffs: vec![1, 0],
            bias: 10,
        },
        AffTermJson {
            coeffs: vec![-1, 0],
            bias: 10,
        },
        AffTermJson {
            coeffs: vec![0, 1],
            bias: 10,
        },
        AffTermJson {
            coeffs: vec![0, -1],
            bias: 10,
        },
    ];
    let step_mat = vec![vec![0, -1], vec![1, 0]];
    let step_bias = vec![0, 0];
    let law = AffTermJson {
        coeffs: vec![-1, -1],
        bias: 20,
    };
    let farkas = solve_farkas_inductive(2, &invs, &step_mat, &step_bias, &law, &[10, 0])
        .expect("Rust Farkas solver must succeed on 90-degree rotor");
    let farkas_json = serde_json::to_string(&farkas).unwrap();
    let f_rep =
        verify_law_cert_via_oracle(oracle.bin_path(), &rotor_world, "sum_bound", &farkas_json)
            .expect("Lean verify world-bound Farkas cert");
    assert!(
        f_rep.ok && f_rep.accepted,
        "valid world-bound Farkas cert must be accepted by Lean"
    );
    assert_eq!(f_rep.elided_items + 1, f_rep.orig_items);

    // Cross-world / wrong-law forgery: submitting the SAME valid Farkas cert against
    // `SimWorld.Wrela::colony_truth` or `SimWorld.Wrela::energy_closed` MUST be rejected!
    let f_cross =
        verify_law_cert_via_oracle(oracle.bin_path(), &simworld, "colony_truth", &farkas_json)
            .expect("Lean verify cross-world Farkas cert");
    assert!(
        f_cross.ok && !f_cross.accepted,
        "Farkas cert from RotorWorld MUST be rejected on SimWorld::colony_truth!"
    );

    // Tampered Farkas (negative multiplier) MUST be rejected
    let bad_farkas_json = serde_json::to_string(&tamper_farkas_neg_mult(&farkas)).unwrap();
    let f_bad = verify_law_cert_via_oracle(
        oracle.bin_path(),
        &rotor_world,
        "sum_bound",
        &bad_farkas_json,
    )
    .expect("Lean verify tampered Farkas cert");
    assert!(
        f_bad.ok && !f_bad.accepted,
        "negative Farkas multiplier MUST be rejected"
    );

    // 3. Direct homogeneous SOS L D L^T Lyapunov certificate on `phase31_rotor_invariants.Wrela::energy_bound`
    let p = vec![vec![0, 0, 0], vec![0, 1, 0], vec![0, 0, 1]];
    let t = vec![vec![1, 0, 0], vec![0, 0, -1], vec![0, 1, 0]];
    let q = vec![vec![0, 0, 0], vec![0, 1, 0], vec![0, 0, 1]];
    let sos = solve_sos_lyapunov(3, &p, 100, &t, &q, 100, &[1, 10, 0])
        .expect("Rust SOS LDL^T solver must succeed on 90-degree rotor");
    let sos_json = serde_json::to_string(&sos).unwrap();
    let s_rep =
        verify_law_cert_via_oracle(oracle.bin_path(), &rotor_world, "energy_bound", &sos_json)
            .expect("Lean verify world-bound SOS cert");
    assert!(
        s_rep.ok && s_rep.accepted,
        "valid world-bound SOS LDL^T cert must be accepted by Lean"
    );

    // Cross-world forgery: SOS cert from RotorWorld MUST be rejected on SimWorld::colony_truth!
    let s_cross =
        verify_law_cert_via_oracle(oracle.bin_path(), &simworld, "colony_truth", &sos_json)
            .expect("Lean verify cross-world SOS cert");
    assert!(
        s_cross.ok && !s_cross.accepted,
        "SOS cert from RotorWorld MUST be rejected on SimWorld::colony_truth!"
    );

    // Tampered SOS (negative LDL^T diagonal) MUST be rejected
    let bad_sos_json = serde_json::to_string(&tamper_sos_neg_diag(&sos)).unwrap();
    let s_bad = verify_law_cert_via_oracle(
        oracle.bin_path(),
        &rotor_world,
        "energy_bound",
        &bad_sos_json,
    )
    .expect("Lean verify tampered SOS cert");
    assert!(
        s_bad.ok && !s_bad.accepted,
        "non-PSD SOS diagonal MUST be rejected"
    );

    // 4. Negative security/hardening tests covering Round 1 findings:
    //    - Saturating flux world, duplicate law name, `initial_*` shadowing,
    //    - Half-specified `--cert-law` / `--cert-file`,
    //    - Trailing-comma JSON rejection in `check-law-cert`,
    //    - Invalid `--loss` probe and `--ticks > i32::MAX` rejection in `wrela grad`.
    let tmp_dir = std::env::temp_dir().join(format!("phase31_neg_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);

    // 4a. Saturating / DMP-violating flux world MUST be rejected by `prove-laws` & `check-law-cert`
    let sat_path = tmp_dir.join("sat_flux.Wrela");
    std::fs::write(
        &sat_path,
        r#"world SatFluxNeg {
  index Cell = fin(4);
  index Edge = neighbors(Cell, radius: 1);
  clock fast = @1x;
  field heat[Cell] : i32 = 100;
  dynamics sat @fast (locality: 1, rewind: landauer) {
    for (u, v): Edge {
      flux heat[u -> v] = 1000;
    }
  }
  law energy_closed {
    reduce(+, 0, for c: Cell => heat[c]) == 400;
  }
}
"#,
    )
    .unwrap();
    let sat_prove = prove_world_laws_via_oracle(oracle.bin_path(), &sat_path).unwrap();
    assert!(sat_prove.ok && sat_prove.proved_laws == 0, "DMP-violating flux MUST NOT be proved");

    // 4b. Duplicate law name MUST be rejected
    let dup_path = tmp_dir.join("dup_law.Wrela");
    std::fs::write(
        &dup_path,
        r#"world DupLawNeg {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 100;
  law energy_closed {
    reduce(+, 0, for c: Cell => heat[c]) == 400;
  }
  law energy_closed {
    0 == 1;
  }
}
"#,
    )
    .unwrap();
    let dup_prove = prove_world_laws_via_oracle(oracle.bin_path(), &dup_path).unwrap();
    assert!(dup_prove.ok && dup_prove.proved_laws == 0, "duplicate law name MUST NOT be proved");

    // 4c. `initial_*` loop-variable shadowing MUST be rejected
    let shadow_path = tmp_dir.join("shadow_law.Wrela");
    std::fs::write(
        &shadow_path,
        r#"world ShadowLawNeg {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 100;
  law energy_closed {
    reduce(+, 0, for initial_heat: Cell => heat[initial_heat]) == 400;
  }
}
"#,
    )
    .unwrap();
    let shadow_prove = prove_world_laws_via_oracle(oracle.bin_path(), &shadow_path).unwrap();
    assert!(shadow_prove.ok && shadow_prove.proved_laws == 0, "initial_* shadowing MUST NOT be proved");

    // 4d. Half-specified `--cert-law` without `--cert-file` MUST fail closed (exit 2)
    let half_cert = Command::new(wrela_bin())
        .args([
            "prove",
            &simworld.to_string_lossy(),
            "--cert-law",
            "energy_closed",
            "--oracle",
            &oracle.bin_path().to_string_lossy(),
        ])
        .output()
        .expect("run wrela prove half-specified cert");
    assert!(
        !half_cert.status.success(),
        "half-specified --cert-law without --cert-file MUST fail closed"
    );

    // 4e. Trailing-comma JSON MUST be rejected by Lean `parseMiniJson`
    let trailing_json = r#"{"family":"flux_conservation","fieldName":"heat","expectedSum":6400,}"#;
    let trailing_rep = verify_law_cert_via_oracle(
        oracle.bin_path(),
        &simworld,
        "energy_closed",
        trailing_json,
    )
    .expect("check-law-cert trailing comma");
    assert!(
        !trailing_rep.ok && !trailing_rep.accepted,
        "trailing comma JSON MUST fail cert-parse"
    );

    // 4f. Bogus `--loss` probe and `--ticks > i32::MAX` MUST be rejected by `wrela grad`
    let rev_world = repo_root().join("cartridges/bench_v2/phase31_rev_physics.Wrela");
    let bad_loss_out = Command::new(wrela_bin())
        .args([
            "grad",
            &rev_world.to_string_lossy(),
            "--ticks",
            "10",
            "--loss",
            "nonexistent_probe",
            "--oracle",
            &oracle.bin_path().to_string_lossy(),
        ])
        .output()
        .expect("run wrela grad with bogus --loss");
    assert!(
        !bad_loss_out.status.success(),
        "bogus --loss probe MUST be rejected by wrela grad"
    );

    let huge_ticks_out = Command::new(wrela_bin())
        .args([
            "grad",
            &rev_world.to_string_lossy(),
            "--ticks",
            "3000000000",
            "--oracle",
            &oracle.bin_path().to_string_lossy(),
        ])
        .output()
        .expect("run wrela grad with ticks > i32::MAX");
    assert!(
        !huge_ticks_out.status.success(),
        "--ticks > i32::MAX MUST be rejected by wrela grad"
    );

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase31_reversible_ad_wasm_and_metal_parity_and_o1_memory() {
    let oracle = OracleClient::discover(None).expect("discover wrela-oracle");
    let world_path = repo_root().join("cartridges/bench_v2/phase31_rev_physics.Wrela");
    let tmp_dir = std::env::temp_dir().join(format!("phase31_ad_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let wasm_path = tmp_dir.join("rev_physics_adj.wasm");
    let wgsl_path = tmp_dir.join("rev_physics_adj.wgsl");

    let rep = lower_adjoint_via_oracle(
        oracle.bin_path(),
        &world_path,
        Some("total_pos"),
        Some(&wasm_path),
        Some(&wgsl_path),
    )
    .expect("lower-adjoint on phase31_rev_physics.Wrela");
    assert!(rep.ok && rep.accepted);
    assert!(rep.passes_binary_audit);
    assert!(rep.wgsl_zero_float_audit);
    assert_eq!(rep.n_state, 8, "4 pos + 4 vel state slots");
    assert_eq!(rep.n_param, 4, "4 accel parameter slots");
    assert_eq!(rep.scratch_bytes, 64, "O(1) adjoint scratch must be 64 B");

    let wasm_bytes = std::fs::read(&wasm_path).unwrap();
    let wgsl_src = std::fs::read_to_string(&wgsl_path).unwrap();
    let naga_rep = validate_wgsl_zero_float(&wgsl_src).expect("naga zero-float audit must pass");
    assert!(naga_rep.zero_float_certified);

    let layout = MemoryLayout {
        state_bytes: rep.state_bytes,
        input_bytes: rep.input_bytes,
        table_bytes: rep.table_bytes,
        output_bytes: rep.output_bytes,
        eval_bytes: rep.eval_bytes,
        scratch_bytes: rep.scratch_bytes,
        max_ast_nodes: 16_384,
    };
    let engine = WrelaHost::with_layout(layout).expect("WrelaHost");
    let module = engine.compile(&wasm_bytes).expect("compile adjoint wasm");
    let mut gpu = WrelaGpuHost::new(&wgsl_src, layout, &[]).expect("WrelaGpuHost on Metal");
    println!(
        "[phase31_ad] GPU={} stateBytes={} scratchBytes={} (O(1)) wasmBytes={} wgslBytes={}",
        gpu.device_info().name,
        rep.state_bytes,
        rep.scratch_bytes,
        rep.wasm_bytes,
        rep.wgsl_bytes
    );

    let x0: Vec<i32> = vec![10, 20, -5, 100, 2, -1, 4, 0];
    let dx0: Vec<i32> = vec![1, -2, 3, 0, -1, 2, 1, -3];
    let theta: Vec<i32> = vec![3, -2, 5, 1];
    let dtheta: Vec<i32> = vec![2, 1, -3, 4];
    let ybar: Vec<i32> = vec![1, -2, 3, 5, 0, 1, -1, 2];

    let x0_pert: Vec<i32> = x0
        .iter()
        .zip(&dx0)
        .map(|(&a, &b)| a.wrapping_add(b))
        .collect();
    let theta_pert: Vec<i32> = theta
        .iter()
        .zip(&dtheta)
        .map(|(&a, &b)| a.wrapping_add(b))
        .collect();

    for &ticks in &[1u32, 10, 100, 1000] {
        // 1. Wasmtime reverse-mode AD
        let (loss_base, theta_bar, x_bar0, hash_before, hash_after, wasm_out) = run_adjoint_wasm(
            &engine,
            &module,
            layout,
            rep.n_state,
            rep.n_param,
            ticks,
            &x0,
            &theta,
            Some(&ybar),
        );
        assert_eq!(
            hash_before, hash_after,
            "T={ticks}: Wasmtime tick-0 stateHash MUST be restored bit-for-bit!"
        );

        // 2. Discrete finite difference on perturbed (x0 + dx0, theta + dtheta)
        let (loss_pert, _, _, _, _, _) = run_adjoint_wasm(
            &engine,
            &module,
            layout,
            rep.n_state,
            rep.n_param,
            ticks,
            &x0_pert,
            &theta_pert,
            Some(&ybar),
        );
        let fd_delta = loss_pert.wrapping_sub(loss_base);
        let adj_dot_x: i32 = x_bar0
            .iter()
            .zip(&dx0)
            .fold(0i32, |acc, (&g, &d)| acc.wrapping_add(g.wrapping_mul(d)));
        let adj_dot_theta: i32 = theta_bar
            .iter()
            .zip(&dtheta)
            .fold(0i32, |acc, (&g, &d)| acc.wrapping_add(g.wrapping_mul(d)));
        let adj_total = adj_dot_x.wrapping_add(adj_dot_theta);
        assert_eq!(
            fd_delta, adj_total,
            "T={ticks}: exact bit-for-bit finite-difference vs O(1) reverse-AD mismatch!"
        );

        // 3. Metal WebGPU bit-exact parity (both rewind stateHash AND full output bytes!)
        let mut st_buf = vec![0u8; layout.state_bytes];
        for (i, &v) in x0.iter().enumerate() {
            let off = 4 + 4 * i;
            st_buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        let mut in_buf = vec![0u8; layout.input_bytes];
        in_buf[0..4].copy_from_slice(&ticks.to_le_bytes());
        in_buf[4..8].copy_from_slice(&1u32.to_le_bytes());
        for (j, &pv) in theta.iter().enumerate() {
            let off = 8 + 4 * j;
            in_buf[off..off + 4].copy_from_slice(&pv.to_le_bytes());
        }
        for (i, &y) in ybar.iter().enumerate() {
            let off = 8 + 4 * rep.n_param + 4 * i;
            in_buf[off..off + 4].copy_from_slice(&y.to_le_bytes());
        }
        gpu.write_state(&st_buf);
        gpu.step_ticks(&in_buf, 1).expect("Metal step_ticks");
        let gpu_hash = gpu.compute_state_hash_gpu().expect("Metal stateHash");
        let gpu_out = gpu.read_output_bytes().expect("Metal output");
        assert_eq!(
            gpu_hash, hash_before,
            "T={ticks}: Metal GPU tick-0 stateHash MUST be restored bit-for-bit!"
        );
        assert_eq!(
            gpu_out, wasm_out,
            "T={ticks}: Metal GPU adjoint output MUST be bit-identical to Wasmtime!"
        );
        println!(
            "  T={ticks:<4} loss={loss_base:<12} fd_delta==adj_dot={fd_delta:<12} hash={hash_before:#018x} scratchBytes={} Metal==Wasmtime=EXACT",
            rep.scratch_bytes
        );
    }

    // 4. Verify CLI `wrela grad <world.Wrela> --ticks 100 --loss total_pos --gpu`
    let cli_out = Command::new(wrela_bin())
        .args([
            "grad",
            &world_path.to_string_lossy(),
            "--ticks",
            "100",
            "--loss",
            "total_pos",
            "--gpu",
            "--oracle",
            &oracle.bin_path().to_string_lossy(),
        ])
        .output()
        .expect("run wrela grad --gpu");
    assert!(
        cli_out.status.success(),
        "wrela grad --gpu failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );
    let cli_stdout = String::from_utf8_lossy(&cli_out.stdout);
    assert!(cli_stdout.contains("rewindExact=true"));
    assert!(cli_stdout.contains("bit-exact"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn phase31_gradient_descent_optimization_curve() {
    let oracle = OracleClient::discover(None).expect("discover wrela-oracle");
    let world_path = repo_root().join("cartridges/bench_v2/phase31_rev_physics.Wrela");
    let tmp_dir = std::env::temp_dir().join(format!("phase31_opt_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let wasm_path = tmp_dir.join("rev_opt.wasm");

    let rep = lower_adjoint_via_oracle(
        oracle.bin_path(),
        &world_path,
        Some("total_pos"),
        Some(&wasm_path),
        None,
    )
    .expect("lower-adjoint");
    assert!(rep.ok && rep.accepted);
    let wasm_bytes = std::fs::read(&wasm_path).unwrap();
    let layout = MemoryLayout {
        state_bytes: rep.state_bytes,
        input_bytes: rep.input_bytes,
        table_bytes: rep.table_bytes,
        output_bytes: rep.output_bytes,
        eval_bytes: rep.eval_bytes,
        scratch_bytes: rep.scratch_bytes,
        max_ast_nodes: 16_384,
    };
    let engine = WrelaHost::with_layout(layout).unwrap();
    let module = engine.compile(&wasm_bytes).unwrap();

    // Target terminal positions at T = 20 ticks for the 4 nodes!
    // Exact dynamics: pos_T[i] = pos_0[i] + T * vel_0[i] + (T*(T+1)/2) * accel[i]
    // With T = 20, T*(T+1)/2 = 210; pick targets corresponding to optimal accel = [7, -4, 12, -9].
    let ticks = 20u32;
    let x0 = vec![10, 10, 10, 10, 2, 2, 2, 2];
    let target_pos = [
        10 + 20 * 2 + 210 * 7,
        10 + 20 * 2 + 210 * (-4),
        10 + 20 * 2 + 210 * 12,
        10 + 20 * 2 + 210 * (-9),
    ];

    let mut theta = vec![0i32, 0, 0, 0];
    let mut losses = Vec::new();

    for iter in 0..12 {
        // Read terminal pos_T[i] by probing basis vectors e_i (or one pass per coordinate)
        let mut pos_t = [0i32; 4];
        for i in 0..4 {
            let mut ei = vec![0i32; 8];
            ei[i] = 1;
            let (val, _, _, hb, ha, _) = run_adjoint_wasm(
                &engine,
                &module,
                layout,
                rep.n_state,
                rep.n_param,
                ticks,
                &x0,
                &theta,
                Some(&ei),
            );
            assert_eq!(hb, ha);
            pos_t[i] = val;
        }
        let sq_err: i64 = (0..4)
            .map(|i| {
                let e = (pos_t[i] - target_pos[i]) as i64;
                e * e
            })
            .sum();
        losses.push(sq_err);

        // Compute exact O(1)-memory reverse-mode gradient of L = 1/2 * sum (pos_T[i] - target[i])^2
        // by feeding terminal cotangent yBar[i] = pos_T[i] - target[i]!
        let mut ybar = vec![0i32; 8];
        for i in 0..4 {
            ybar[i] = pos_t[i] - target_pos[i];
        }
        let (_, theta_bar, _, hb, ha, _) = run_adjoint_wasm(
            &engine,
            &module,
            layout,
            rep.n_state,
            rep.n_param,
            ticks,
            &x0,
            &theta,
            Some(&ybar),
        );
        assert_eq!(hb, ha, "rewind exact on optimization iter {iter}");

        // Exact integer gradient step: dL/dtheta_i = 210 * (pos_T[i] - target[i]) = 210^2 * (theta_i - theta*_i).
        // Step size lr = 1 / 65536 (bit-shift >> 16) converges smoothly & monotonically to exact optimum!
        for i in 0..4 {
            let g = theta_bar[i] as i64;
            let step = if g > 0 {
                ((g + 32768) / 65536).max(1)
            } else if g < 0 {
                -(((-g) + 32768) / 65536).max(1)
            } else {
                0
            };
            theta[i] -= step as i32;
        }
    }

    println!(
        "[phase31_opt] squared error curve over 12 O(1)-AD gradient steps: {:?}, final theta={:?}",
        losses, theta
    );
    assert!(
        losses[0] > 10_000_000,
        "initial squared error must be substantial"
    );
    for w in losses.windows(2) {
        assert!(
            w[1] <= w[0],
            "loss must decrease monotonically: {} -> {}",
            w[0],
            w[1]
        );
    }
    assert_eq!(
        *losses.last().unwrap(),
        0,
        "O(1)-memory reversible AD gradient descent must converge to exact optimum 0!"
    );
    assert_eq!(theta, vec![7, -4, 12, -9]);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}
