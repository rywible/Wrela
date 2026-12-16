//! Phase 39 C2 & C3.1–2 — Arithmetic & Domain Edge Closure Suite.
//!
//! Exercises Wrela's dense indexing (`index_at` and stored `idx<Domain>`),
//! signed Euclidean division (`/`), remainder (`%`), unsigned division/remainder,
//! and signed absolute value (`abs`) across all critical 32-bit boundaries:
//!   - both signs (`+`/`-`), zero, and extreme 32-bit words
//!     (`i32::MIN`, `i32::MIN + 1`, `-1`, `0`, `1`, `i32::MAX - 1`, `i32::MAX`),
//!   - bit-exact agreement across TypedDecl, ParIR, AuditWasm, Wasmtime, GPU, and SRAM,
//!   - invalid domains (static out-of-bounds, zero-size domains, pool indexing,
//!     wrong types/domains, unsupported fixed-point div/rem/abs) verifying clean
//!     deterministic rejection with exact `E*` diagnostics, non-empty failure spans,
//!     and non-zero CLI exit codes,
//!   - runtime domain guards catching division by zero, `i32::MIN / -1`, and
//!     out-of-bounds raw indices at the exact failing tick with clean rollback.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use wrela_cli::inspect::verify_tiled;
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};
use wrela_tune::world::World;

const BOUNDARY_WORDS: [i32; 12] = [
    i32::MIN,
    i32::MIN + 1,
    -65536,
    -19,
    -2,
    -1,
    0,
    1,
    2,
    19,
    i32::MAX - 1,
    i32::MAX,
];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn oracle_path() -> PathBuf {
    root().join("spec/.lake/build/bin/wrela-oracle")
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&oracle_path()))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_wrela"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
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
        let path = std::env::temp_dir().join(format!(
            "wrela-phase39-arith-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn write(&self, name: &str, content: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, content).unwrap();
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// Build a 144-cell (12x12) world evaluating signed/unsigned division, remainder,
/// and absolute value across the full Cartesian product of `BOUNDARY_WORDS`.
fn arithmetic_matrix_world() -> String {
    r#"
world ArithEdgeMatrix {
  index Cell = fin(144);
  clock fast = @1x;
  field sq[Cell] : i32 = 0;
  field sr[Cell] : i32 = 0;
  field uq[Cell] : u32 = 0;
  field ur[Cell] : u32 = 0;
  field ab_a[Cell] : i32 = 0;
  field ab_b[Cell] : i32 = 0;
  field tick_acc[Cell] : i32 = 0;

  step sample(k: i32) -> i32 {
    match k {
      0 => 0 - 2147483647 - 1;
      1 => 0 - 2147483647;
      2 => 0 - 65536;
      3 => 0 - 19;
      4 => 0 - 2;
      5 => 0 - 1;
      6 => 0;
      7 => 1;
      8 => 2;
      9 => 19;
      10 => 2147483646;
      _ => 2147483647;
    }
  }

  dynamics compute @fast (locality: 0, rewind: none) {
    for c: Cell {
      let i = to_i32(c);
      let row = i / 12;
      let col = i % 12;
      let a = sample(col);
      let b = sample(row);
      store sq[c] = a / b;
      store sr[c] = a % b;
      store uq[c] = to_u32(a) / to_u32(b);
      store ur[c] = to_u32(a) % to_u32(b);
      store ab_a[c] = abs(a);
      store ab_b[c] = abs(b);
      store tick_acc[c] = tick_acc[c] + 1;
    }
  }
}
"#
    .to_owned()
}

/// Cross-check TypedDecl, ParIR, AuditWasm, and Wasmtime bit-for-bit over `ticks` steps.
fn assert_four_backend_bit_exact(
    w: &mut OracleWorker,
    src: &[u8],
    ticks: u32,
    tape_events: &[(u32, &str, [u8; 4])],
) -> Vec<Vec<u8>> {
    let abi_reply = w.request(Operation::Inspect, src, "abi").unwrap();
    assert!(abi_reply.accepted, "abi failed: {}", abi_reply.metadata);
    let wasm_reply = w.request(Operation::Inspect, src, "wasm").unwrap();
    assert!(
        wasm_reply.accepted && !wasm_reply.artifact.is_empty(),
        "wasm failed: {}",
        wasm_reply.metadata
    );
    assert_eq!(wasm_reply.metadata["exactLowering"], true);
    assert_eq!(wasm_reply.metadata["audit"], true);

    let manifest = CartridgeManifest::parse(&abi_reply.metadata).unwrap();
    let host = WrelaHost::with_layout(manifest.layout().into()).unwrap();
    let mut wasmtime = host
        .instantiate_cartridge(&wasm_reply.artifact, &wasm_reply.metadata, manifest)
        .unwrap();

    // Load three independent Lean worlds: TypedDecl (`run`), ParIR (`check_par`), AuditWasm (`cross_check`).
    let mut decl_w = World::load(w, src).unwrap();
    let init_state = decl_w.state().to_vec();
    let init_input = decl_w.input().to_vec();
    let init_output = decl_w.output().to_vec();
    wasmtime.state_mut().copy_from_slice(&init_state);
    wasmtime.input_mut().copy_from_slice(&init_input);
    wasmtime.output_mut().copy_from_slice(&init_output);

    let mut decl_states = vec![init_state.clone()];
    for step in 0..ticks {
        for &(at, ch, bytes) in tape_events {
            if at == step {
                assert!(decl_w.push_channel(ch, &bytes).unwrap());
                assert!(wasmtime.push_channel(ch, &bytes).unwrap());
            }
        }
        decl_w.run(1).unwrap();
        wasmtime.step_v2(u64::MAX).unwrap();
        assert_eq!(
            wasmtime.state(),
            decl_w.state(),
            "Wasmtime vs TypedDecl state mismatch at step {}",
            step + 1
        );
        assert_eq!(
            wasmtime.input(),
            decl_w.input(),
            "Wasmtime vs TypedDecl input mismatch at step {}",
            step + 1
        );
        assert_eq!(
            wasmtime.output(),
            decl_w.output(),
            "Wasmtime vs TypedDecl output mismatch at step {}",
            step + 1
        );
        decl_states.push(decl_w.state().to_vec());
    }
    drop(decl_w);

    // Independent ParIR check (`check_par`).
    let mut par_w = World::load(w, src).unwrap();
    for step in 0..ticks {
        for &(at, ch, bytes) in tape_events {
            if at == step {
                assert!(par_w.push_channel(ch, &bytes).unwrap());
            }
        }
        par_w.check_par(1).unwrap();
        assert_eq!(
            par_w.state(),
            decl_states[(step + 1) as usize].as_slice(),
            "ParIR vs TypedDecl mismatch at step {}",
            step + 1
        );
    }
    drop(par_w);

    // Independent AuditWasm check (`cross_check`: TypedDecl == ParIR == decoded AuditWasm).
    let mut audit_w = World::load_checked(w, src).unwrap();
    for step in 0..ticks {
        for &(at, ch, bytes) in tape_events {
            if at == step {
                assert!(audit_w.push_channel(ch, &bytes).unwrap());
            }
        }
        let obs = audit_w.cross_check(1).unwrap();
        assert_eq!(obs["checkedSteps"], 1);
        assert_eq!(obs["scheduledParSteps"], 1);
        assert_eq!(
            audit_w.state(),
            decl_states[(step + 1) as usize].as_slice(),
            "AuditWasm vs TypedDecl mismatch at step {}",
            step + 1
        );
    }
    decl_states
}

#[test]
fn signed_unsigned_div_rem_abs_all_critical_boundaries_parity() {
    let mut w = worker();
    let src = arithmetic_matrix_world();
    let bytes = src.as_bytes();

    // 1. Direct 4-way bit-exact parity: TypedDecl, ParIR, AuditWasm, Wasmtime.
    let states = assert_four_backend_bit_exact(&mut w, bytes, 2, &[]);
    assert_eq!(states.len(), 3);

    // 2. Full 6-way parity including Vulkan GPU & WGSL SRAM pairs, verifying every single
    //    cell of the 12x12 boundary matrix against exact widened Euclidean math.
    let mut checked_cells = 0usize;
    let mut saw_min_div_neg1 = false;
    let mut saw_div_by_zero = 0usize;
    let mut saw_abs_min = false;
    let mut saw_neg_euclidean_rem = false;

    let report = verify_tiled(&mut w, bytes, 2, &mut None, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        for i in 0..144usize {
            let a = BOUNDARY_WORDS[i % 12];
            let b = BOUNDARY_WORDS[i / 12];
            let a64 = i64::from(a);
            let b64 = i64::from(b);

            let expected_sq = a64.checked_div_euclid(b64).unwrap_or(0) as i32;
            let expected_sr = a64.checked_rem_euclid(b64).unwrap_or(0) as i32;
            let (ua, ub) = (a as u32, b as u32);
            let expected_uq = ua.checked_div(ub).unwrap_or(0);
            let expected_ur = ua.checked_rem(ub).unwrap_or(0);
            let expected_abs_a = a64.abs() as i32;
            let expected_abs_b = b64.abs() as i32;

            let got_sq: i32 = world.read_field("sq", i)?;
            let got_sr: i32 = world.read_field("sr", i)?;
            let got_uq: u32 = world.read_field("uq", i)?;
            let got_ur: u32 = world.read_field("ur", i)?;
            let got_ab_a: i32 = world.read_field("ab_a", i)?;
            let got_ab_b: i32 = world.read_field("ab_b", i)?;

            assert_eq!(got_sq, expected_sq, "tick {tick} i32 div {a}/{b}");
            assert_eq!(got_sr, expected_sr, "tick {tick} i32 rem {a}%{b}");
            assert_eq!(got_uq, expected_uq, "tick {tick} u32 div {ua}/{ub}");
            assert_eq!(got_ur, expected_ur, "tick {tick} u32 rem {ua}%{ub}");
            assert_eq!(got_ab_a, expected_abs_a, "tick {tick} abs({a})");
            assert_eq!(got_ab_b, expected_abs_b, "tick {tick} abs({b})");

            // Check fundamental Euclidean division laws explicitly.
            if b == 0 {
                assert_eq!(got_sq, 0);
                assert_eq!(got_sr, 0);
                assert_eq!(got_uq, 0);
                assert_eq!(got_ur, 0);
                saw_div_by_zero += 1;
            } else if a == i32::MIN && b == -1 {
                assert_eq!(got_sq, i32::MIN, "i32::MIN / -1 wraps to i32::MIN");
                assert_eq!(got_sr, 0, "i32::MIN % -1 == 0");
                saw_min_div_neg1 = true;
            } else {
                assert!(
                    got_sr >= 0 && i64::from(got_sr) < b64.abs(),
                    "Euclidean remainder range violated for {a}%{b}: {got_sr}"
                );
                assert_eq!(
                    b64 * i64::from(got_sq) + i64::from(got_sr),
                    a64,
                    "Euclidean identity b*q+r==a violated for {a}/{b}"
                );
                if a < 0 && got_sr > 0 {
                    saw_neg_euclidean_rem = true;
                }
            }
            if a == i32::MIN {
                assert_eq!(got_ab_a, i32::MIN, "abs(i32::MIN) wraps to i32::MIN");
                saw_abs_min = true;
            }
            if a == i32::MIN + 1 {
                assert_eq!(got_ab_a, i32::MAX, "abs(i32::MIN + 1) == i32::MAX");
            }
            if a == i32::MIN + 1 && b == -1 {
                assert_eq!(got_sq, i32::MAX);
                assert_eq!(got_sr, 0);
            }
            if a == i32::MAX && b == -1 {
                assert_eq!(got_sq, i32::MIN + 1);
                assert_eq!(got_sr, 0);
            }
            checked_cells += 1;
        }
        Ok(())
    })
    .unwrap();

    assert_eq!(checked_cells, 288);
    assert!(saw_min_div_neg1);
    assert_eq!(saw_div_by_zero, 24); // 12 pairs * 2 ticks
    assert!(saw_abs_min);
    assert!(saw_neg_euclidean_rem);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(report["hardwareExecuted"], true);
}

#[test]
fn dense_indexing_extremes_clamping_and_out_of_bounds_isolation() {
    // Non-power-of-two dense domain (17 slots) exercising extreme signed indices via `index_at`
    // and stored `idx<Cell>` column boundary isolation.
    const INDEX_WORLD: &str = r#"
world DenseIndexEdge {
  index Cell = fin(17);
  clock fast = @1x;
  field data[Cell] : i32 = 0;
  field gathered[Cell] : i32 = 0;
  field target[Cell] : idx<Cell> = 0;
  field via_stored[Cell] : i32 = 0;
  field sentinel[Cell] : i32 = 7777;

  step probe_pos(k: i32) -> i32 {
    match k {
      0 => 0 - 2147483647 - 1;
      1 => 0 - 2147483647;
      2 => 0 - 17;
      3 => 0 - 1;
      4 => 0;
      5 => 1;
      6 => 8;
      7 => 15;
      8 => 16;
      9 => 17;
      10 => 18;
      11 => 2147483646;
      12 => 2147483647;
      13 => (0 - 19) / 4;
      14 => (0 - 19) % 4;
      15 => abs(0 - 16);
      _ => abs(0 - 2147483647 - 1);
    }
  }

  dynamics fill @fast (locality: 0, rewind: none) {
    for c: Cell {
      let i = to_i32(c);
      store data[c] = (i + 1) * 100 + 3;
    }
  }

  dynamics lookup @fast (locality: 16, rewind: none) {
    for c: Cell {
      let i = to_i32(c);
      let pos = probe_pos(i);
      let clamped = index_at(c, pos);
      store gathered[c] = data[clamped];
      store via_stored[c] = data[target[c]];
    }
  }
}
"#;

    let expected_raw: [i32; 17] = [
        i32::MIN,
        i32::MIN + 1,
        -17,
        -1,
        0,
        1,
        8,
        15,
        16,
        17,
        18,
        i32::MAX - 1,
        i32::MAX,
        (-19i32).div_euclid(4), // -5 -> clamps to 0
        (-19i32).rem_euclid(4), // 1 -> slot 1
        16,                     // abs(-16) -> slot 16
        i32::MIN,               // abs(i32::MIN) wraps negative -> clamps to 0
    ];

    let mut w = worker();
    assert_four_backend_bit_exact(&mut w, INDEX_WORLD.as_bytes(), 2, &[]);

    let report = verify_tiled(&mut w, INDEX_WORLD.as_bytes(), 2, &mut None, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        for i in 0..17usize {
            let clamped_idx = expected_raw[i].clamp(0, 16);
            let want = (clamped_idx + 1) * 100 + 3;
            assert_eq!(
                world.read_field::<i32>("gathered", i)?,
                want,
                "tick {tick} index_at lane {i} raw={}",
                expected_raw[i]
            );
            assert_eq!(world.read_field::<i32>("via_stored", i)?, 103);
            assert_eq!(world.read_field::<i32>("sentinel", i)?, 7777);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(report["hardwareExecuted"], true);

    // Adversarial memory-level test: inject out-of-bounds stored `idx<Cell>` values (including
    // the exact offset delta to `sentinel` and `u32::MAX`), verifying zero out-of-bounds read
    // and identical behavior across TypedDecl, ParIR, AuditWasm, and Wasmtime.
    let abi = w.request(Operation::Inspect, INDEX_WORLD.as_bytes(), "abi").unwrap();
    let wasm = w.request(Operation::Inspect, INDEX_WORLD.as_bytes(), "wasm").unwrap();
    let col_off = |name: &str| {
        abi.metadata["columns"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == name)
            .unwrap()["off"]
            .as_u64()
            .unwrap() as usize
    };
    let data_off = col_off("field.data");
    let target_off = col_off("field.target");
    let via_off = col_off("field.via_stored");
    let sentinel_off = col_off("field.sentinel");
    let alias_idx = ((sentinel_off - data_off) / 4) as u32;
    assert!(alias_idx >= 17);

    let init = w
        .request_bytes(Operation::RunV2, INDEX_WORLD.as_bytes(), &0u32.to_le_bytes())
        .unwrap();
    assert!(init.accepted);
    let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
    let host = WrelaHost::with_layout(manifest.layout().into()).unwrap();

    for bad_idx in [17u32, 18, alias_idx, i32::MAX as u32, 1u32 << 31, u32::MAX] {
        let mut mem = init.artifact.clone();
        mem[target_off..target_off + 4].copy_from_slice(&bad_idx.to_le_bytes());
        let req = [&1u32.to_le_bytes()[..], &mem].concat();
        let decl = w
            .request_bytes(Operation::RunV2, INDEX_WORLD.as_bytes(), &req)
            .unwrap();
        let checked = w
            .request_bytes(Operation::CrossCheckV2, INDEX_WORLD.as_bytes(), &req)
            .unwrap();
        assert!(decl.accepted && checked.accepted);
        assert_eq!(decl.artifact, checked.artifact);
        let got_via = i32::from_le_bytes(decl.artifact[via_off..via_off + 4].try_into().unwrap());
        assert_eq!(
            got_via, 0,
            "out-of-bounds stored idx {bad_idx} must mask to 0, never read sentinel 7777"
        );

        let mut cpu = host
            .instantiate_cartridge(
                &wasm.artifact,
                &wasm.metadata,
                CartridgeManifest::parse(&abi.metadata).unwrap(),
            )
            .unwrap();
        let l = cpu.manifest().unwrap().layout();
        cpu.state_mut().copy_from_slice(&mem[..l.state_bytes]);
        cpu.input_mut()
            .copy_from_slice(&mem[l.state_bytes..l.state_bytes + l.input_bytes]);
        cpu.output_mut()
            .copy_from_slice(&mem[l.state_bytes + l.input_bytes..]);
        cpu.step_v2(u64::MAX).unwrap();
        assert_eq!(
            cpu.state(),
            &decl.artifact[..l.state_bytes],
            "Wasmtime diverged on OOB stored idx {bad_idx}"
        );
    }
}

#[test]
fn invalid_domains_rejected_with_exact_spans_and_nonzero_exit() {
    let mut w = worker();
    let tmp = TempDir::new("invalid-domains");
    let oracle = oracle_path();
    let oracle_s = oracle.to_str().unwrap();

    // 1. Elaboration-stage invalid domains (`E3001`, `E3004`) with exact failure spans and CLI exit != 0.
    let elab_cases: [(&str, &str, &str, &str); 9] = [
        (
            "zero_fin",
            "world Bad { index Cell = fin(0); clock fast = @1x; field x[Cell] : i32 = 0; }",
            "E3004",
            "fin(0)",
        ),
        (
            "oob_idx_init",
            "world Bad { index Cell = fin(16); clock fast = @1x; field target[Cell] : idx<Cell> = 16; }",
            "E3004",
            "target",
        ),
        (
            "oob_at_init",
            "world Bad { index Cell = fin(16); clock fast = @1x; field x[Cell] : i32 = at(16, 1); }",
            "E3004",
            "at(16, 1)",
        ),
        (
            "index_at_non_index_anchor",
            r#"world Bad {
              index Cell = fin(16); clock fast = @1x; field v[Cell] : i32 = 0;
              dynamics d @fast (locality: 1, rewind: none) {
                for c: Cell { store v[c] = v[index_at(0, 1)]; }
              }
            }"#,
            "E3004",
            "0",
        ),
        (
            "index_at_pool_domain",
            r#"world Bad {
              pool Cell = active(max: 16); clock fast = @1x; field v[Cell] : i32 = 0;
              dynamics d @fast (locality: 1, rewind: none) {
                for c: Cell { store v[c] = v[index_at(c, 0)]; }
              }
            }"#,
            "E3004",
            "index_at(c, 0)",
        ),
        (
            "cross_domain_lookup",
            r#"world Bad {
              index Left = fin(8); index Right = fin(8); clock fast = @1x;
              field v[Left] : i32 = 0; field out[Right] : i32 = 0;
              dynamics d @fast (locality: 0, rewind: none) {
                for r: Right { store out[r] = v[r]; }
              }
            }"#,
            "E3004",
            "r",
        ),
        (
            "abs_non_numeric",
            r#"world Bad {
              index I = fin(4); clock fast = @1x; field x[I] : i32 = 0;
              dynamics d @fast (locality: 0, rewind: none) {
                for i: I { store x[i] = abs(true); }
              }
            }"#,
            "E3001",
            "abs(true)",
        ),
        (
            "mixed_signed_unsigned_div",
            r#"world Bad {
              index I = fin(4); clock fast = @1x; field x[I] : i32 = 0;
              dynamics d @fast (locality: 0, rewind: none) {
                for i: I { store x[i] = to_i32(i) / to_u32(i); }
              }
            }"#,
            "E3001",
            "to_u32(i)",
        ),
        (
            "index_at_bool_pos",
            r#"world Bad {
              index I = fin(4); clock fast = @1x; field x[I] : i32 = 0;
              dynamics d @fast (locality: 1, rewind: none) {
                for i: I { store x[i] = x[index_at(i, true)]; }
              }
            }"#,
            "E3001",
            "true",
        ),
    ];

    for (name, src, code, expected_snippet) in elab_cases {
        let r = w.request(Operation::Check, src.as_bytes(), "").unwrap();
        assert!(!r.accepted, "{name} unexpectedly accepted");
        assert_eq!(r.metadata["code"], code, "{name}: {}", r.metadata);
        let start = r.metadata["byteStart"].as_u64().unwrap() as usize;
        let end = r.metadata["byteEnd"].as_u64().unwrap() as usize;
        assert!(start < end && end <= src.len(), "{name}: bad span {start}..{end}");
        let span_text = &src[start..end];
        assert!(
            span_text.contains(expected_snippet),
            "{name}: expected span to contain '{expected_snippet}', got '{span_text}'"
        );

        // Verify CLI `wrela check` exits non-zero and prints the formatted `error[E*]` diagnostic.
        let file = tmp.write(&format!("{name}.Wrela"), src);
        let out = cli(&["check", file.to_str().unwrap(), "--oracle", oracle_s]);
        assert!(
            !out.status.success(),
            "{name}: CLI check unexpectedly succeeded"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains(&format!("error[{code}]")),
            "{name}: missing error[{code}] in stderr:\n{stderr}"
        );
        assert!(stderr.contains('^'), "{name}: missing caret span in stderr:\n{stderr}");
    }

    // 2. Lowering-stage domain rejections (`E9110`) with exact spans and non-zero exit:
    //    fixed-point division, fixed-point remainder, and unsigned abs.
    let lowering_cases: [(&str, &str, &str); 3] = [
        (
            "fix16_div",
            r#"world BadFixDiv {
              index I = fin(4); clock fast = @1x; field x[I] : fix16 = 4; field y[I] : fix16 = 2;
              dynamics d @fast (locality: 0, rewind: none) {
                for i: I { store x[i] = x[i] / y[i]; }
              }
            }"#,
            "x[i] / y[i]",
        ),
        (
            "fix16_rem",
            r#"world BadFixRem {
              index I = fin(4); clock fast = @1x; field x[I] : fix16 = 5; field y[I] : fix16 = 2;
              dynamics d @fast (locality: 0, rewind: none) {
                for i: I { store x[i] = x[i] % y[i]; }
              }
            }"#,
            "x[i] % y[i]",
        ),
        (
            "u32_abs",
            r#"world BadU32Abs {
              index I = fin(4); clock fast = @1x; field x[I] : u32 = 5;
              dynamics d @fast (locality: 0, rewind: none) {
                for i: I { store x[i] = abs(x[i]); }
              }
            }"#,
            "abs(x[i])",
        ),
    ];

    for (name, src, snippet) in lowering_cases {
        let file = tmp.write(&format!("{name}.Wrela"), src);
        for stage in ["wasm", "wgsl"] {
            let out = cli(&[
                "inspect",
                file.to_str().unwrap(),
                "--stage",
                stage,
                "--oracle",
                oracle_s,
            ]);
            assert!(
                !out.status.success(),
                "{name}/{stage}: expected non-zero exit"
            );
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                stderr.contains("error[E9110]"),
                "{name}/{stage}: expected error[E9110], got:\n{stderr}"
            );
            let info: Value = serde_json::from_slice(&out.stdout).unwrap();
            let block = &info["blocked"];
            assert_eq!(block["code"], "E9110", "{name}/{stage}: {info}");
            let s = block["byteStart"].as_u64().unwrap() as usize;
            let e = block["byteEnd"].as_u64().unwrap() as usize;
            assert!(
                s < e && src[s..e].contains(snippet),
                "{name}/{stage}: span '{}' did not contain '{snippet}'",
                &src[s..e.min(src.len())]
            );
        }
    }
}

#[test]
fn runtime_domain_guards_reject_div_zero_min_div_neg1_and_oob_index() {
    // A guarded arithmetic & indexing world where invalid runtime domains
    // (division by zero, i32::MIN / -1 overflow, or out-of-bounds raw index)
    // trigger explicit deterministic law violations and clean transactional rollback.
    const GUARDED: &str = r#"
world GuardedArith {
  index Req = fin(1);
  index Cell = fin(16);
  clock fast = @1x;
  channel num_in[cap: 4] : i32 @input;
  channel den_in[cap: 4] : i32 @input;
  channel idx_in[cap: 4] : i32 @input;

  field data[Cell] : i32 = 0;
  field last_num[Req] : i32 = 0;
  field last_den[Req] : i32 = 1;
  field last_idx[Req] : i32 = 0;
  field out_q[Cell] : i32 = 0;
  field out_r[Cell] : i32 = 0;
  field out_abs[Cell] : i32 = 0;
  field out_val[Cell] : i32 = 0;

  dynamics ingest @fast (locality: 0, rewind: none) {
    pop a = num_in;
    pop b = den_in;
    pop k = idx_in;
    for r: Req {
      store last_num[r] = a;
      store last_den[r] = b;
      store last_idx[r] = k;
    }
  }

  dynamics fill_data @fast (locality: 0, rewind: none) {
    for c: Cell {
      store data[c] = to_i32(c) * 10 + 1;
    }
  }

  dynamics eval_arith @fast (locality: 15, rewind: none) {
    for c: Cell {
      let a = fold(r: Req, acc = 0) { last_num[r] };
      let b = fold(r: Req, acc = 1) { last_den[r] };
      let k = fold(r: Req, acc = 0) { last_idx[r] };
      store out_q[c] = a / b;
      store out_r[c] = a % b;
      store out_abs[c] = abs(a);
      store out_val[c] = data[index_at(c, k)];
    }
  }

  law nonzero_divisor {
    reduce(+, 0, for r: Req => if last_den[r] == 0 { 1 } else { 0 }) == 0;
  }
  law no_signed_div_overflow {
    reduce(+, 0, for r: Req => if last_num[r] == (0 - 2147483647 - 1) && last_den[r] == -1 { 1 } else { 0 }) == 0;
  }
  law index_in_bounds {
    reduce(+, 0, for r: Req => if last_idx[r] < 0 || last_idx[r] >= 16 { 1 } else { 0 }) == 0;
  }
  probe first_q { reduce(+, 0, for c: Cell => if to_i32(c) == 0 { out_q[c] } else { 0 }); }
  probe first_r { reduce(+, 0, for c: Cell => if to_i32(c) == 0 { out_r[c] } else { 0 }); }
  probe first_abs { reduce(+, 0, for c: Cell => if to_i32(c) == 0 { out_abs[c] } else { 0 }); }
  probe first_val { reduce(+, 0, for c: Cell => if to_i32(c) == 0 { out_val[c] } else { 0 }); }
}
"#;

    let tmp = TempDir::new("runtime-guards");
    let world_file = tmp.write("GuardedArith.Wrela", GUARDED);
    let oracle = oracle_path();
    let oracle_s = oracle.to_str().unwrap();

    let make_tape = |steps: &[(i32, i32, i32)]| -> Value {
        let mut events = Vec::new();
        for (t, &(a, b, k)) in steps.iter().enumerate() {
            events.push(json!({"at": t, "channel": "num_in", "bytes": a.to_le_bytes()}));
            events.push(json!({"at": t, "channel": "den_in", "bytes": b.to_le_bytes()}));
            events.push(json!({"at": t, "channel": "idx_in", "bytes": k.to_le_bytes()}));
        }
        json!({"version": 1, "ticks": steps.len(), "events": events})
    };

    // 1. Positive control: valid extreme boundary inputs across 4 ticks, verified across all backends.
    let good_steps = [
        (-19, 4, 0),
        (i32::MIN + 1, -1, 15),
        (i32::MAX, -2, 7),
        (0, i32::MIN, 1),
    ];
    let good_tape = tmp.write("good.json", &make_tape(&good_steps).to_string());
    let good_out = cli(&[
        "advance",
        world_file.to_str().unwrap(),
        "--verify",
        "hardware",
        "--tape",
        good_tape.to_str().unwrap(),
        "--oracle",
        oracle_s,
    ]);
    assert!(
        good_out.status.success(),
        "valid boundary tape failed: {}",
        String::from_utf8_lossy(&good_out.stderr)
    );
    let good_json: Value = serde_json::from_slice(&good_out.stdout).unwrap();
    assert_eq!(good_json["ok"], true);
    assert_eq!(good_json["tick"], 4);
    assert_eq!(good_json["observations"]["probes"]["first_q"], 0);
    assert_eq!(good_json["observations"]["probes"]["first_r"], 0);
    assert_eq!(good_json["observations"]["probes"]["first_abs"], 0);
    assert_eq!(good_json["observations"]["probes"]["first_val"], 11);

    // Also cross-check TypedDecl, ParIR, AuditWasm, Wasmtime directly on the same changing tape.
    let mut w = worker();
    let mut flat_events = Vec::new();
    for (t, &(a, b, k)) in good_steps.iter().enumerate() {
        flat_events.push((t as u32, "num_in", a.to_le_bytes()));
        flat_events.push((t as u32, "den_in", b.to_le_bytes()));
        flat_events.push((t as u32, "idx_in", k.to_le_bytes()));
    }
    assert_four_backend_bit_exact(&mut w, GUARDED.as_bytes(), 4, &flat_events);

    // 2. Negative controls: valid tick 1 followed by each invalid runtime domain at tick 2.
    let bad_cases: [(&str, (i32, i32, i32), &str); 4] = [
        ("div_by_zero", (19, 0, 3), "law/nonzero_divisor"),
        ("min_div_neg1", (i32::MIN, -1, 3), "law/no_signed_div_overflow"),
        ("oob_negative_idx", (19, 3, -1), "law/index_in_bounds"),
        ("oob_high_idx", (19, 3, 16), "law/index_in_bounds"),
    ];

    for (label, bad_step, expected_reason) in bad_cases {
        let tape = tmp.write(
            &format!("{label}.json"),
            &make_tape(&[(-19, 4, 2), bad_step, (5, 2, 1)]).to_string(),
        );
        let trace = tmp.path.join(format!("{label}.frames"));
        let res = cli(&[
            "advance",
            world_file.to_str().unwrap(),
            "--verify",
            "hardware",
            "--tape",
            tape.to_str().unwrap(),
            "--trace-out",
            trace.to_str().unwrap(),
            "--oracle",
            oracle_s,
        ]);
        assert_eq!(
            res.status.code(),
            Some(1),
            "{label}: expected exit code 1, stderr: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        let report: Value = serde_json::from_slice(&res.stdout).unwrap();
        assert_eq!(report["ok"], false, "{label}: {report}");
        assert_eq!(report["tick"], 1, "{label}: tick 1 must commit, tick 2 must roll back");
        assert_eq!(report["checkedCandidates"], 2, "{label}: {report}");
        assert_eq!(
            report["firstStop"],
            json!({"eventId": 2, "rejected": true, "reasons": [expected_reason]}),
            "{label}: {report}"
        );
        let row_bytes = report["trace"]["bytesPerBoundary"].as_u64().unwrap() as usize;
        assert_eq!(
            std::fs::read(&trace).unwrap().len(),
            2 * row_bytes,
            "{label}: trace must only contain ticks 0 and 1"
        );
    }
}
