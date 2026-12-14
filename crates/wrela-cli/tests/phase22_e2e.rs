//! Phase 22 End-to-End Verification Suite (`.Wrela 2.0` Declarative Surface Grammar):
//! 1. Verifies `wrela-oracle decl-gen-cov --seed 0 --count 1000` achieves 100% grammar
//!    production coverage (`covMask == 0x00ffffffffffffff`, all 56 grammar bits `0..55`)
//!    and lossless hostile-rendered round-trip across 1,000 generated worlds.
//! 2. Verifies `wrela-oracle parse-decl` accepts a full hand-written `.Wrela 2.0`
//!    declarative world covering all 16 `WorldItem` declarations (with Option B
//!    non-vitalist `bundle` and `lineage_proof` keywords).
//! 3. Verifies strict rejection (`exit != 0`, `"ok":false`) on:
//!    - chained non-associative comparisons (`1 == 2 == 3`, `a < b < c`),
//!    - deprecated vitalist keywords (`egg`, `proof_of_life`),
//!    - non-ASCII bytes (`0x80`, UTF-8 BOM, NUL byte),
//!    - unterminated strings & block comments,
//!    - trailing tokens after closing `}`,
//!    - deterministic mutated-byte fuzzing (truncations + structural corruptions)
//!      of Lean-emitted declarative sources.
//!
//! Rust remains 100% syntax-blind and semantics-blind on `.Wrela` source: every
//! lex/parse decision is made exclusively by the Lean-compiled `wrela-oracle` binary.

use std::path::PathBuf;
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle_bin() -> PathBuf {
    repo_root().join("spec/.lake/build/bin/wrela-oracle")
}

fn temp_file(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("wrela_phase22_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

#[test]
fn phase22_1000_seed_hostile_roundtrip_and_full_grammar_coverage() {
    let emitted = temp_file("gen_seed0.Wrela");
    let out = Command::new(oracle_bin())
        .args([
            "decl-gen-cov",
            "--seed",
            "0",
            "--count",
            "1000",
            "--emit-source",
            emitted.to_str().unwrap(),
        ])
        .output()
        .expect("run wrela-oracle decl-gen-cov");
    assert!(
        out.status.success(),
        "decl-gen-cov failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).unwrap();
    let v: serde_json::Value = serde_json::from_str(stdout.trim()).unwrap();
    assert_eq!(v["ok"], true, "expected ok:true: {v}");
    assert_eq!(v["count"], 1000, "expected 1000 round-tripped seeds: {v}");
    assert_eq!(v["fullCoverage"], true, "expected fullCoverage:true: {v}");
    assert_eq!(
        v["covMask"], "0x00ffffffffffffff",
        "expected all 56 grammar bits set: {v}"
    );

    // Re-parse the emitted hostile-rendered source via `parse-decl`
    let parse_out = Command::new(oracle_bin())
        .args(["parse-decl", "--source", emitted.to_str().unwrap()])
        .output()
        .expect("run wrela-oracle parse-decl on emitted gen_seed0");
    assert!(
        parse_out.status.success(),
        "parse-decl failed on emitted hostile source: {}",
        String::from_utf8_lossy(&parse_out.stdout)
    );
    let pv: serde_json::Value =
        serde_json::from_str(String::from_utf8(parse_out.stdout).unwrap().trim()).unwrap();
    assert_eq!(pv["ok"], true);
    assert_eq!(pv["world"], "GenWorld");
    assert_eq!(pv["items"], 21);
    assert_eq!(pv["fullCoverage"], true);
    assert_eq!(pv["covMask"], "0x00ffffffffffffff");

    let _ = std::fs::remove_file(&emitted);
}

#[test]
fn phase22_handwritten_simworld_declarative_surface_parses_100pct() {
    let src = r#"
// Phase 22 illustrative .Wrela 2.0 world (all 16 WorldItem forms, Option B hygiene)
world SimWorld {
  type Action = enum { Move(u32), Rest };
  type BodyRec = record { px: fix16; py: fix16; };

  index Slot = fin(16);
  index Cell = morton3d(64);
  index Edge = neighbors(Cell, radius: 1);

  pool Agent = active(max: 128);

  clock fast = @1x;
  clock gated = when ready;
  clock slow = delay 4;

  field heat[Cell] : i32 = 1_000;
  channel inbox[cap: 64] : Action @ input;
  channel outbox[cap: 64] : Action @ output;

  entity body[Agent] {
    pos: vec3<fix16>;
    vel: vec3<fix16>;
    belief: hv4k;
  }

  shape room(p: vec3<fix16>) -> fix16 {
    let hall = box(16, 8, 16);
    let pillar = sphere(2) @ move(0, -2, 0);
    eval(hall \ (pillar & (box(2, 2, 2) @ rep(4, 4, 4)) | sphere(1)), p);
  }

  cortex mind[active: 65_536..1_048_576] {
    hot_state: 64 KB;
    weights: block_sparse_e8(375) @ fast;
    dendrites: ternary_and_popcnt @ fast;
    transform: fastfood_wht8;
    memory: wide_hv(4096) @ fast;
    cold_bank: flash_slab(64 KB, lru: 8 MB, delay: 16) @ fast;
    cold_bank: formula_slab(basis: wht16, meta: lobe, lru: 8 MB, delay: 16) @ fast;
    plasticity {
      hebbian(rate: 1) @ fast;
      homeostasis(target_bps: 300) @ fast;
      neurogenesis(on: surprise > 512) @ fast;
      bundle_hv(mind) @ fast;
      consolidate(mind) @ fast;
    }
  }

  step eval_ctrl(acc0: i32, prog: u32) -> i32 {
    let tmp = (-acc0) + 0x10 + 0b1010;
    if tmp < 32 {
      repeat(max: 16, acc = tmp) {
        match (prog & 3) {
          0 => acc + 1;
          true => acc;
          _ => prev acc;
        }
      }
    } else {
      fold(c: Cell, acc = 0) { acc + heat[c] }
    }
  }

  dynamics physics @ fast (locality: 1, rewind: landauer) {
    for ag: Agent {
      let d = room(body[ag].pos);
      shear body[ag].pos += body[ag].vel;
      shear heat[ag] ^= d;
      spawn Agent(1);
      retire Agent(ag);
      push inbox(7);
      pop ev = inbox;
    }
    for (u, v): Edge {
      let q = (prev heat[u] - prev heat[v]) >> 4;
      flux heat[u -> v] = q;
    }
  }

  law energy_closed {
    reduce(+, 0, map(for c: Cell => heat[c])) == 1_000;
  }

  probe colony_probe @ fast {
    scan(+, 0, scatter(+, heat, 0, for c: Cell => body[*].belief));
  }

  tune apple_m4 {
    room: tropical_farkas + morton_cone(8);
  }

  bundle browser_bundle {
    budget: 2 MB;
    grow: 15s @ fast;
    primer: "primers/core.txt";
    lineage_proof: ivc_hypernova(every: 256);
    seed_url: hex16;
  }

  test core_dst(seeds: 100_000, ticks: 1_000) {
    assert energy_closed;
    assert rewind_to(0).state_hash == initial.state_hash;
  }
}
"#;
    let p = temp_file("simworld_handwritten.Wrela");
    std::fs::write(&p, src.as_bytes()).unwrap();
    let out = Command::new(oracle_bin())
        .args(["parse-decl", "--source", p.to_str().unwrap()])
        .output()
        .expect("run parse-decl on SimWorld");
    assert!(
        out.status.success(),
        "parse-decl failed on handwritten SimWorld: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value =
        serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["world"], "SimWorld");
    assert_eq!(v["fullCoverage"], true);
    assert_eq!(v["covMask"], "0x00ffffffffffffff");
    let _ = std::fs::remove_file(&p);
}

#[test]
fn phase22_canonical_plan_simworld_parses_verbatim() {
    let plan_path = repo_root().join("docs/WRELA_DECLARATIVE_DSL_PLAN.md");
    let plan = std::fs::read_to_string(&plan_path).expect("read WRELA_DECLARATIVE_DSL_PLAN.md");
    let start_marker = "```wrela\n";
    let start = plan
        .find(start_marker)
        .expect("find ```wrela block in §2.1")
        + start_marker.len();
    let end = plan[start..]
        .find("\n```")
        .expect("find closing fence for §2.1 block")
        + start;
    let simworld_src = &plan[start..end];
    assert!(simworld_src.starts_with("world SimWorld {"));

    let p = temp_file("plan_section_2_1_simworld.Wrela");
    std::fs::write(&p, simworld_src.as_bytes()).unwrap();
    let out = Command::new(oracle_bin())
        .args(["parse-decl", "--source", p.to_str().unwrap()])
        .output()
        .expect("run parse-decl on canonical §2.1 SimWorld");
    assert!(
        out.status.success(),
        "canonical §2.1 SimWorld failed to parse: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let v: serde_json::Value =
        serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
    assert_eq!(v["ok"], true, "{v}");
    assert_eq!(v["world"], "SimWorld", "{v}");
    assert_eq!(v["items"], 23, "{v}");
    let _ = std::fs::remove_file(&p);
}

#[test]
fn phase22_negative_rejection_and_mutated_byte_fuzzing() {
    let bad_cases: &[(&str, &[u8], &str)] = &[
        (
            "chained_eq",
            b"world Bad { step f(a: i32) -> bool { 1 == 2 == 3 } }",
            "decl-parse",
        ),
        (
            "chained_lt",
            b"world Bad { step f(a: i32) -> bool { a < 10 < 20 } }",
            "decl-parse",
        ),
        (
            "deprecated_egg",
            b"world Bad { egg b { budget: 2 MB; } }",
            "decl-parse",
        ),
        (
            "deprecated_proof_of_life",
            b"world Bad { bundle b { budget: 2 MB; grow: 15s @ fast; primer: \"p\"; proof_of_life: ivc_hypernova(every: 256); seed_url: hex16; } }",
            "decl-parse",
        ),
        (
            "trailing_tokens",
            b"world Bad { pool P = active(max: 4); } trailing",
            "decl-parse",
        ),
        (
            "missing_rbrace",
            b"world Bad { pool P = active(max: 4);",
            "decl-parse",
        ),
        (
            "unterminated_string",
            b"world Bad { bundle b { primer: \"oops } }",
            "decl-lex",
        ),
        (
            "unterminated_block_comment",
            b"world Bad { /* oops }",
            "decl-lex",
        ),
        ("non_ascii_0x80", b"world \x80 {}", "decl-lex"),
        ("utf8_bom", b"\xEF\xBB\xBFworld Bad {}", "decl-lex"),
        ("nul_byte", b"world Bad {\0}", "decl-lex"),
        ("empty_input", b"", "decl-parse"),
    ];

    for (label, bytes, expected_stage) in bad_cases {
        let p = temp_file(&format!("neg_{label}.Wrela"));
        std::fs::write(&p, bytes).unwrap();
        let out = Command::new(oracle_bin())
            .args(["parse-decl", "--source", p.to_str().unwrap()])
            .output()
            .expect("run parse-decl negative case");
        assert!(
            !out.status.success(),
            "negative case {label} unexpectedly succeeded: {}",
            String::from_utf8_lossy(&out.stdout)
        );
        let v: serde_json::Value =
            serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
        assert_eq!(v["ok"], false, "case {label}: {v}");
        assert_eq!(v["stage"], *expected_stage, "case {label}: {v}");
        let _ = std::fs::remove_file(&p);
    }

    // Mutated-byte truncation & corruption fuzzing on Lean-emitted valid source
    let emitted = temp_file("fuzz_base.Wrela");
    let gen_out = Command::new(oracle_bin())
        .args([
            "decl-gen-cov",
            "--seed",
            "7",
            "--count",
            "1",
            "--emit-source",
            emitted.to_str().unwrap(),
        ])
        .output()
        .expect("emit base source for fuzzing");
    assert!(gen_out.status.success());
    let base_bytes = std::fs::read(&emitted).unwrap();
    assert!(base_bytes.len() > 200);

    // Every strict prefix truncation must be rejected cleanly (no crash, ok:false).
    for frac in [1usize, 5, 13, 25, 50, 75, 90, 99] {
        let cut = (base_bytes.len() * frac) / 100;
        let p = temp_file(&format!("trunc_{frac}.Wrela"));
        std::fs::write(&p, &base_bytes[..cut]).unwrap();
        let out = Command::new(oracle_bin())
            .args(["parse-decl", "--source", p.to_str().unwrap()])
            .output()
            .expect("run parse-decl on truncated buffer");
        assert!(
            !out.status.success(),
            "truncation at {frac}% ({cut}B) unexpectedly parsed!"
        );
        let v: serde_json::Value =
            serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
        assert_eq!(v["ok"], false);
        let _ = std::fs::remove_file(&p);
    }

    // High-bit flip at 16 deterministic offsets must always be rejected by `decl-lex`.
    for i in 0..16usize {
        let mut mutated = base_bytes.clone();
        let idx = (i * 97 + 11) % mutated.len();
        mutated[idx] |= 0x80;
        let p = temp_file(&format!("flip_{i}.Wrela"));
        std::fs::write(&p, &mutated).unwrap();
        let out = Command::new(oracle_bin())
            .args(["parse-decl", "--source", p.to_str().unwrap()])
            .output()
            .expect("run parse-decl on high-bit-mutated buffer");
        assert!(
            !out.status.success(),
            "high-bit mutation at offset {idx} unexpectedly parsed!"
        );
        let v: serde_json::Value =
            serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["stage"], "decl-lex");
        let _ = std::fs::remove_file(&p);
    }

    // Valid-ASCII structural corruptions must be rejected by `decl-parse` (not just `decl-lex`).
    let clean_valid = "world MutTest { index Cell = fin(8); field heat[Cell] : i32 = 1; step f(a: i32) -> i32 { a + 1 * 2 } }";
    let ascii_mutants: &[(&str, String)] = &[
        ("delete_first_semi", clean_valid.replacen(';', "", 1)),
        ("delete_closing_brace", clean_valid[..clean_valid.len() - 1].to_string()),
        ("swap_colon_to_semi", clean_valid.replacen(':', ";", 1)),
        ("extra_rparen", clean_valid.replacen("1 * 2", "1 * 2)", 1)),
        ("extra_lbrace", clean_valid.replacen("{ a", "{{ a", 1)),
        ("double_plus_op", clean_valid.replacen("a + 1", "a + + 1", 1)),
        ("stray_keyword_in_expr", clean_valid.replacen("1 * 2", "1 * world", 1)),
        ("missing_arrow_type", clean_valid.replacen("-> i32", "->", 1)),
    ];
    for (label, msrc) in ascii_mutants {
        let p = temp_file(&format!("ascii_mut_{label}.Wrela"));
        std::fs::write(&p, msrc.as_bytes()).unwrap();
        let out = Command::new(oracle_bin())
            .args(["parse-decl", "--source", p.to_str().unwrap()])
            .output()
            .expect("run parse-decl on ASCII structural mutant");
        assert!(
            !out.status.success(),
            "ASCII structural mutant {label} unexpectedly parsed!"
        );
        let v: serde_json::Value =
            serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
        assert_eq!(v["ok"], false, "mutant {label}: {v}");
        assert_eq!(v["stage"], "decl-parse", "mutant {label}: {v}");
        let _ = std::fs::remove_file(&p);
    }

    let _ = std::fs::remove_file(&emitted);
}
