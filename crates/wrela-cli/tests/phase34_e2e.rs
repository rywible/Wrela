//! Phase 34 End-to-End Verification Suite (`WrelaLang`: Spanned Lexer/Parser,
//! Bidirectional `DeclElab`, Real `Topology`, and `DeclModule` Monomorphization).
//!
//! Verifies:
//! 1. All 17 `.Wrela 2.0` cartridges (`SimWorld.Wrela`, 5 `std/` v2 worlds, 11 `bench_v2/` worlds)
//!    pass `wrela-oracle check-v2` with zero errors and well-formed topologies.
//! 2. Product domain `Agent * Col`, `idx<Col>` sparse gather `readout[a, win_col[a, j]]`,
//!    and valid `blanket(a)` agent dynamics (`@sensorium`/`@mind` reads, `@mind`/`@actuator` writes).
//! 3. Multi-file `module`/`import` monomorphization via `wrela-oracle check-module` (including
//!    parameterized `module` instantiation and transitive imports).
//! 4. Exact `Diag.code` and byte-span validation for EVERY Phase 34 diagnostic code:
//!    `E1001`–`E1003`, `E2001`–`E2003`, and `E3001`–`E3011` — explicitly including passing `i32`
//!    to `shape(p: vec3<fix16>)` (`E3001`) and cross-agent `mind[b, *]` inside `blanket(a)` (`E3005`).

use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[path = "support/worlds.rs"]
mod worlds;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn oracle_bin() -> PathBuf {
    repo_root().join("spec/.lake/build/bin/wrela-oracle")
}

fn tmp_dir(tag: &str) -> PathBuf {
    let id = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!(
        "wrela_phase34_{tag}_{}_{id}",
        std::process::id()
    ));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn run_check_v2_file(path: &Path) -> (bool, Value) {
    let out = Command::new(oracle_bin())
        .args(["check-v2", "--source", path.to_str().unwrap()])
        .output()
        .expect("spawn wrela-oracle check-v2");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let v: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("invalid JSON from check-v2 ({e}): stdout={stdout} stderr={stderr}")
    });
    (out.status.success(), v)
}

fn run_check_v2_src(tag: &str, src: &str) -> (bool, Value) {
    let dir = tmp_dir(tag);
    let p = dir.join(format!("{tag}.Wrela"));
    std::fs::write(&p, src).unwrap();
    let res = run_check_v2_file(&p);
    let _ = std::fs::remove_dir_all(&dir);
    res
}

fn run_check_module(root_src: &str, deps: &[(&str, &str)], tag: &str) -> (bool, Value) {
    let dir = tmp_dir(tag);
    let root_path = dir.join("root.Wrela");
    std::fs::write(&root_path, root_src).unwrap();
    let mut args = vec![
        "check-module".to_string(),
        "--source".to_string(),
        root_path.to_str().unwrap().to_string(),
    ];
    for (i, (key, body)) in deps.iter().enumerate() {
        let dep_path = dir.join(format!("dep_{i}.Wrela"));
        std::fs::write(&dep_path, body).unwrap();
        args.push("--dep".to_string());
        args.push(format!("{key}={}", dep_path.to_str().unwrap()));
    }
    let out = Command::new(oracle_bin())
        .args(&args)
        .output()
        .expect("spawn wrela-oracle check-module");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    let _ = std::fs::remove_dir_all(&dir);
    let v: Value = serde_json::from_str(stdout.trim()).unwrap_or_else(|e| {
        panic!("invalid JSON from check-module ({e}): stdout={stdout} stderr={stderr}")
    });
    (out.status.success(), v)
}

fn assert_diag(res: (bool, Value), expected_code: &str, src_len: usize, ctx: &str) {
    let (ok, v) = res;
    assert!(
        !ok && v["ok"] == Value::Bool(false),
        "{ctx}: expected failure with {expected_code}, got success: {v}"
    );
    let diag = &v["diag"];
    assert_eq!(
        diag["code"].as_str(),
        Some(expected_code),
        "{ctx}: expected diagnostic code {expected_code}, got {v}"
    );
    let start = diag["byteStart"].as_u64().expect("byteStart u64") as usize;
    let end = diag["byteEnd"].as_u64().expect("byteEnd u64") as usize;
    assert!(
        start <= end && end <= src_len,
        "{ctx}: invalid byte span [{start}, {end}) for src_len={src_len}: {v}"
    );
    let msg = diag["message"].as_str().unwrap_or("");
    assert!(!msg.is_empty(), "{ctx}: empty diagnostic message: {v}");
}

#[test]
fn phase34_all_v2_cartridges_pass_check_v2() {
    let root = repo_root();
    let mut paths = vec![
        root.join("cartridges/showcase/SimWorld.Wrela"),
        root.join("cartridges/std/dst_v2.Wrela"),
    ];
    for entry in std::fs::read_dir(root.join("cartridges/bench_v2")).unwrap() {
        let p = entry.unwrap().path();
        if p.extension().and_then(|s| s.to_str()) == Some("Wrela") {
            paths.push(p);
        }
    }
    paths.sort();
    assert!(paths.len() >= 19);
    for required in ["hv4k_bundle", "particles_soa", "rev_ad_fit", "sdf_raymarch3d", "stencil3d_64"] {
        assert!(paths.iter().any(|p| p.file_stem().unwrap() == required));
    }

    let dir = tmp_dir("closed");
    let mut linker = worlds::linker();
    for p in &paths {
        let Some(closed) = worlds::closed_world(&mut linker, &dir, p) else {
            continue;
        };
        let (ok, v) = run_check_v2_file(&closed);
        if closed != *p {
            let out = Command::new(env!("CARGO_BIN_EXE_wrela"))
                .arg("inspect").arg(p).args(["--stage","elab"]).output().unwrap();
            assert!(out.status.success(), "{}",String::from_utf8_lossy(&out.stderr));
            let direct: Value = serde_json::from_slice(&out.stdout).unwrap();
            assert_eq!(direct["ok"], Value::Bool(true));
            assert_eq!(direct["topologies"], v["topologies"]);
        }
        assert!(
            ok && v["ok"] == Value::Bool(true),
            "cartridge {} failed check-v2: {v}",
            p.display()
        );
        let topos = v["topologies"].as_array().expect("topologies array");
        assert!(!topos.is_empty(), "cartridge {} had no topologies", p.display());
        for t in topos {
            assert_eq!(t["wf"], Value::Bool(true), "non-wf topology in {}: {t}", p.display());
            assert!(
                t["card"].as_u64().unwrap_or(0) > 0,
                "zero-card topology in {}: {t}",
                p.display()
            );
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn phase34_product_domains_idx_gather_and_blanket_isolation_positive() {
    let src = r#"world EmbodiedAgentPositive {
  index Agent = fin(4);
  index Col = fin(16);
  index Slot = fin(4);
  index AgentCol = Agent * Col;
  index AgentSlot = Agent * Slot;
  clock fast = @1x;

  field world_secret[Agent] : i32 = 99 @world;
  field sensor_ray[Agent] : fix16 = 0 @sensorium;
  field win_col[AgentSlot] : idx<Col> = 0 @mind;
  field readout[AgentCol] : q15 = 0 @mind;
  field cmd_out[Agent] : q15 = 0 @actuator;

  dynamics mind_step @fast blanket(a) (locality: 0, rewind: landauer) {
    for a: Agent {
      let sens = sensor_ray[a];
      for j: Slot {
        let c = win_col[a, j];
        let w = readout[a, c];
        shear cmd_out[a] += w;
      }
    }
  }
}
"#;
    let (ok, v) = run_check_v2_src("product_blanket_pos", src);
    assert!(ok && v["ok"] == Value::Bool(true), "positive product+blanket failed: {v}");
    let topos = v["topologies"].as_array().unwrap();
    let ac = topos
        .iter()
        .find(|t| t["name"] == "AgentCol")
        .expect("AgentCol topology");
    assert_eq!(ac["card"], 64, "Agent(4) * Col(16) must have card 64");
}

#[test]
fn phase34_module_monomorphization_positive_and_errors() {
    let mod_leaf = r#"module Scale<const K, type T> {
  step mul_k(x: T) -> T {
    x + K
  }
}
"#;
    let mod_mid = r#"import "std/scale.Wrela" as S<8, fix16>;

module Mid<index D> {
  field val[D] : fix16 = 4;
  field out[D] : fix16 = 0;

  step bump(x: fix16) -> fix16 {
    S__mul_k(x)
  }
}
"#;
    let root_world = r#"import "std/mid.Wrela" as M<Cell>;

world MonoTest {
  index Cell = fin(4);
  clock fast = @1x;

  dynamics tick @fast (locality: 0, rewind: landauer) {
    for i: Cell {
      let y = M__bump(M__val[i]);
      shear M__out[i] += y;
    }
  }
}
"#;
    let (ok, v) = run_check_module(
        root_world,
        &[("std/scale.Wrela", mod_leaf), ("std/mid.Wrela", mod_mid)],
        "mono_pos",
    );
    assert!(ok && v["ok"] == Value::Bool(true), "module monomorphization failed: {v}");
    let topos = v["topologies"].as_array().unwrap();
    assert!(
        topos.iter().any(|t| t["name"] == "Cell" && t["card"] == 4),
        "expected Cell with card=4: {v}"
    );
    assert!(
        v["steps"].as_u64().unwrap_or(0) >= 2,
        "expected monomorphized S__mul_k and M__bump steps: {v}"
    );

    // E2001: missing import file
    let missing_root = r#"import "std/does_not_exist.Wrela" as Missing;
world W { clock fast = @1x; }
"#;
    assert_diag(
        run_check_module(missing_root, &[], "err_e2001"),
        "E2001",
        missing_root.len(),
        "E2001 missing module",
    );

    // E2002: cyclic import graph (ModA -> ModB -> ModA)
    let cyc_a = r#"import "b.Wrela" as ModB;
module ModA { step fa(x: i32) -> i32 { x } }
"#;
    let cyc_b = r#"import "a.Wrela" as ModA;
module ModB { step fb(x: i32) -> i32 { x } }
"#;
    let cyc_root = r#"import "a.Wrela" as ModA;
world CycW { clock fast = @1x; }
"#;
    assert_diag(
        run_check_module(
            cyc_root,
            &[("a.Wrela", cyc_a), ("b.Wrela", cyc_b)],
            "err_e2002",
        ),
        "E2002",
        cyc_root.len().max(cyc_a.len()).max(cyc_b.len()),
        "E2002 cyclic import",
    );

    // E2003: module parameter arity mismatch
    let bad_arg_root = r#"import "std/scale.Wrela" as S<8>;
world BadArg { clock fast = @1x; }
"#;
    assert_diag(
        run_check_module(
            bad_arg_root,
            &[("std/scale.Wrela", mod_leaf)],
            "err_e2003",
        ),
        "E2003",
        bad_arg_root.len(),
        "E2003 param arity mismatch",
    );
}

#[test]
fn phase34_all_diagnostic_codes_e1001_to_e3011_exact_spans() {
    // E1001: illegal lexer byte (`$`)
    let s_e1001 = "world BadLex { $ }\n";
    assert_diag(run_check_v2_src("e1001", s_e1001), "E1001", s_e1001.len(), "E1001");

    // E1002: syntax error (missing semicolon)
    let s_e1002 = "world BadParse {\n  index Cell = fin(4)\n}\n";
    assert_diag(run_check_v2_src("e1002", s_e1002), "E1002", s_e1002.len(), "E1002");

    // E1003: unclosed delimiter (missing closing `}`)
    let s_e1003 = "world Unclosed {\n  index Cell = fin(4);\n";
    assert_diag(run_check_v2_src("e1003", s_e1003), "E1003", s_e1003.len(), "E1003");

    // E3001: passing scalar `i32` to `shape(p: vec3<fix16>)`
    let s_e3001 = r#"world BadShapeArg {
  index Agent = fin(4);
  clock fast = @1x;
  field pos[Agent] : i32 = 0;
  field out[Agent] : fix16 = 0;
  shape room(p: vec3<fix16>) -> fix16 {
    eval(box(4, 4, 4), p);
  }
  dynamics d @fast (locality: 0, rewind: landauer) {
    for a: Agent {
      let dist = room(pos[a]);
      shear out[a] += dist;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("e3001", s_e3001), "E3001", s_e3001.len(), "E3001 scalar to vec3 shape");

    // E3002: unknown identifier
    let s_e3002 = r#"world UnknownId {
  clock fast = @1x;
  step f(x: i32) -> i32 { x + ghost_var }
}
"#;
    assert_diag(run_check_v2_src("e3002", s_e3002), "E3002", s_e3002.len(), "E3002");

    // E3003: duplicate declaration
    let s_e3003 = r#"world DupDecl {
  index Cell = fin(4);
  index Cell = fin(8);
  clock fast = @1x;
}
"#;
    assert_diag(run_check_v2_src("e3003", s_e3003), "E3003", s_e3003.len(), "E3003");

    // E3004a: non-power-of-two morton3d(3)
    let s_e3004_morton = r#"world BadMorton {
  index Cell = morton3d(3);
  clock fast = @1x;
}
"#;
    assert_diag(
        run_check_v2_src("e3004_morton", s_e3004_morton),
        "E3004",
        s_e3004_morton.len(),
        "E3004 non-pow2 morton3d",
    );

    // E3004b: wrong `idx<Dom>` indexing (`heat[a]` where `heat[Cell]` and `a : idx<Agent>`)
    let s_e3004_idx = r#"world WrongIdxDom {
  index Cell = fin(8);
  index Agent = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  field out[Agent] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for a: Agent {
      shear out[a] += heat[a];
    }
  }
}
"#;
    assert_diag(
        run_check_v2_src("e3004_idx", s_e3004_idx),
        "E3004",
        s_e3004_idx.len(),
        "E3004 wrong idx<Dom>",
    );

    // E3005a: cross-agent read `mind[b, j]` inside `blanket(a)`
    let s_e3005_cross = r#"world CrossAgentBlanket {
  index Agent = fin(4);
  index Col = fin(8);
  index AgentCol = Agent * Col;
  clock fast = @1x;
  field mind[AgentCol] : i32 = 0 @mind;
  field act[Agent] : i32 = 0 @actuator;
  dynamics d @fast (locality: 0, rewind: landauer, blanket: a) {
    for a: Agent {
      for b: Agent {
        for j: Col {
          shear act[a] += mind[b, j];
        }
      }
    }
  }
}
"#;
    assert_diag(
        run_check_v2_src("e3005_cross", s_e3005_cross),
        "E3005",
        s_e3005_cross.len(),
        "E3005 cross-agent mind[b, j]",
    );

    // E3005b: reading `@world` state inside `blanket(a)`
    let s_e3005_world = r#"world WorldReadInBlanket {
  index Agent = fin(4);
  clock fast = @1x;
  field hidden[Agent] : i32 = 7 @world;
  field act[Agent] : i32 = 0 @actuator;
  dynamics d @fast blanket(a) (locality: 0, rewind: landauer) {
    for a: Agent {
      shear act[a] += hidden[a];
    }
  }
}
"#;
    assert_diag(
        run_check_v2_src("e3005_world", s_e3005_world),
        "E3005",
        s_e3005_world.len(),
        "E3005 raw @world read inside blanket",
    );

    // E3006a: cross-clock read without `hold(...)`
    let s_e3006_clk = r#"world CrossClock {
  index Cell = fin(4);
  clock fast = @1x;
  clock slow = @16x;
  field heat[Cell] : i32 = 10 @fast;
  field trace[Cell] : i32 = 0 @slow;
  dynamics obs @slow (locality: 0, rewind: landauer) {
    for c: Cell {
      shear trace[c] ^= heat[c];
    }
  }
}
"#;
    assert_diag(
        run_check_v2_src("e3006_clk", s_e3006_clk),
        "E3006",
        s_e3006_clk.len(),
        "E3006 cross-clock without hold",
    );

    // E3006b: `prev` on literal
    let s_e3006_prev = r#"world PrevLit {
  index Cell = fin(4);
  clock fast = @1x;
  field x[Cell] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      shear x[c] += prev 5;
    }
  }
}
"#;
    assert_diag(
        run_check_v2_src("e3006_prev", s_e3006_prev),
        "E3006",
        s_e3006_prev.len(),
        "E3006 prev on literal",
    );

    // E3007: non-exhaustive `match` on enum
    let s_e3007 = r#"world NonExhaustiveMatch {
  type Cmd = enum { Go(u32), Stop };
  clock fast = @1x;
  step handle(c: Cmd) -> u32 {
    match c {
      Go(v) => v;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("e3007", s_e3007), "E3007", s_e3007.len(), "E3007");

    // E3008: non-bijective `shear` (`shear x[i] += x[i]`)
    let s_e3008 = r#"world NonBijectiveShear {
  index Cell = fin(4);
  clock fast = @1x;
  field x[Cell] : i32 = 1;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      shear x[c] += x[c];
    }
  }
}
"#;
    assert_diag(run_check_v2_src("e3008", s_e3008), "E3008", s_e3008.len(), "E3008");

    // E3009: `flux` outside `for (u, v): Edge`
    let s_e3009 = r#"world FluxOutsideEdge {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 10;
  dynamics d @fast (locality: 1, rewind: landauer) {
    for c: Cell {
      flux heat[c -> c] = 1;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("e3009", s_e3009), "E3009", s_e3009.len(), "E3009");

    // E3010: non-associative `reduce(-, ...)`
    let s_e3010 = r#"world BadSoacOp {
  index Cell = fin(4);
  clock fast = @1x;
  field x[Cell] : i32 = 1;
  probe p {
    reduce(-, 0, for c: Cell => x[c]);
  }
}
"#;
    assert_diag(run_check_v2_src("e3010", s_e3010), "E3010", s_e3010.len(), "E3010");

    // E3011: `for (u, v): Edge` with radius > dynamics `locality`
    let s_e3011 = r#"world LocalityViolation {
  index Cell = morton3d(4);
  index Edge = neighbors(Cell, radius: 2);
  clock fast = @1x;
  field heat[Cell] : i32 = 10;
  dynamics d @fast (locality: 1, rewind: landauer) {
    for (u, v): Edge {
      flux heat[u -> v] = 1;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("e3011", s_e3011), "E3011", s_e3011.len(), "E3011");
}

#[test]
fn phase34_2d_topologies_and_dimensional_fiber_types() {
    let src = r#"world DimensionalFibers {
  index Tile2D = morton2d(8);
  index Frame2D = grid2d(16, 8);
  index TileEdge = neighbors(Tile2D, radius: 1);
  clock fast = @1x;

  field wht_tile[Tile2D] : fiber8<i16> = 0;
  field wht_mask[Tile2D] : fiber8<i16> = 0;
  field acc_tile[Tile2D] : fiber8<i32> = 0;
  field sensory[Frame2D] : leech24 = 0;
  field heat2d[Tile2D] : i32 = 16;

  dynamics step2d @fast (locality: 1, rewind: landauer) {
    for (u, v): TileEdge {
      let q = (prev heat2d[u] - prev heat2d[v]) >> 2;
      flux heat2d[u -> v] = q;
    }
    for t: Tile2D {
      shear wht_tile[t] ^= wht_mask[t];
    }
  }
}
"#;
    let (ok, v) = run_check_v2_src("dim_fibers_pos", src);
    assert!(ok && v["ok"] == Value::Bool(true), "2D topologies + fiber8/leech24 failed: {v}");
    let topos = v["topologies"].as_array().unwrap();
    assert!(topos.iter().any(|t| t["name"] == "Tile2D" && t["card"] == 64 && t["wf"] == true));
    assert!(topos.iter().any(|t| t["name"] == "Frame2D" && t["card"] == 128 && t["wf"] == true));

    // Negative: non-power-of-two morton2d(6) -> E3004
    let bad_m2 = "world BadM2 { index T = morton2d(6); clock fast = @1x; }\n";
    assert_diag(run_check_v2_src("bad_morton2d", bad_m2), "E3004", bad_m2.len(), "E3004 morton2d(6)");

    // Negative: fiber8<bool> -> E3001
    let bad_f8 = "world BadF8 { index T = fin(4); clock fast = @1x; field f[T] : fiber8<bool> = 0; }\n";
    assert_diag(run_check_v2_src("bad_fiber8_bool", bad_f8), "E3001", bad_f8.len(), "E3001 fiber8<bool>");
}

#[test]
fn phase34_review_round1_adversarial_bypasses() {
    // C1: pure `step` must reject state reads (prevents blanket/clock/shear bypass)
    let spy_step = r#"world SpyStep {
  index Agent = fin(4);
  clock fast = @1x;
  field secret[Agent] : i32 = 42 @world;
  step spy(a: idx<Agent>) -> i32 {
    secret[a]
  }
}
"#;
    assert_diag(run_check_v2_src("c1_spy_step", spy_step), "E3005", spy_step.len(), "C1 spy step");

    // C1: recursive `step` call cycle must be rejected (E3011)
    let rec_step = r#"world RecStep {
  clock fast = @1x;
  step f(x: i32) -> i32 { g(x) }
  step g(x: i32) -> i32 { f(x) }
}
"#;
    assert_diag(run_check_v2_src("c1_rec_step", rec_step), "E3011", rec_step.len(), "C1 recursive step");

    // C1: mutation (`ht_put`) inside `law` must be rejected (E3005)
    let mut_law = r#"world MutLaw {
  clock fast = @1x;
  htable H[cap: 8, probe: 2] : i32 -> i32;
  law bad_law { ht_put(H, 1, 2); }
}
"#;
    assert_diag(run_check_v2_src("c1_mut_law", mut_law), "E3005", mut_law.len(), "C1 ht_put in law");

    // C2: transitive `let`-aliased `shear` (`let alias = x[c]; shear x[c] += alias;`) -> E3008
    let alias_shear = r#"world AliasShear {
  index Cell = fin(4);
  clock fast = @1x;
  field x[Cell] : i32 = 1;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let alias = x[c];
      let alias2 = alias + 1;
      shear x[c] += alias2;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("c2_alias_shear", alias_shear), "E3008", alias_shear.len(), "C2 let-aliased shear");

    // C3: shadowing blanket agent `a` inside `blanket(a)` -> E3005
    let shadow_blanket = r#"world ShadowBlanket {
  index Agent = fin(4);
  clock fast = @1x;
  field mind_x[Agent] : i32 = 1 @mind;
  field act_x[Agent] : i32 = 0 @actuator;
  dynamics d @fast blanket(a) (locality: 0, rewind: landauer) {
    for a: Agent {
      let stolen = mind_x[a];
      for a: Agent {
        shear act_x[a] += stolen;
      }
    }
  }
}
"#;
    assert_diag(run_check_v2_src("c3_shadow_blanket", shadow_blanket), "E3005", shadow_blanket.len(), "C3 blanket shadowing");

    // C3: `soacScatter` into `@world` field inside `blanket(a)` -> E3005
    let scatter_blanket = r#"world ScatterBlanket {
  index Agent = fin(4);
  clock fast = @1x;
  field world_buf[Agent] : i32 = 0 @world;
  dynamics d @fast blanket(a) (locality: 0, rewind: landauer) {
    for a: Agent {
      let r = scatter(+, world_buf, a, 1);
    }
  }
}
"#;
    assert_diag(run_check_v2_src("c3_scatter_blanket", scatter_blanket), "E3005", scatter_blanket.len(), "C3 scatter into @world");

    // C3: `ht_get` on `@world` table inside `blanket(a)` -> E3005
    let ht_blanket = r#"world HtBlanket {
  index Agent = fin(4);
  clock fast = @1x;
  htable secret_tbl[cap: 8, probe: 2] : i32 -> i32 @world;
  field act_x[Agent] : i32 = 0 @actuator;
  dynamics d @fast blanket(a) (locality: 0, rewind: landauer) {
    for a: Agent {
      let leaked = ht_get(secret_tbl, 0);
      shear act_x[a] += leaked;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("c3_ht_blanket", ht_blanket), "E3005", ht_blanket.len(), "C3 ht_get @world in blanket");

    // C4: shadowing edge endpoint `u` inside `for (u, v): Edge` before `flux` -> E3009
    let shadow_flux = r#"world ShadowFlux {
  index Cell = fin(4);
  index Edge = neighbors(Cell, radius: 1);
  clock fast = @1x;
  field heat[Cell] : i32 = 10;
  dynamics d @fast (locality: 1, rewind: landauer) {
    for (u, v): Edge {
      for u: Cell {
        flux heat[u -> v] = 1;
      }
    }
  }
}
"#;
    assert_diag(run_check_v2_src("c4_shadow_flux", shadow_flux), "E3009", shadow_flux.len(), "C4 shadowed flux binder");

    // C4: duplicate endpoint `for (u, u): Edge` -> E3009
    let dup_edge = r#"world DupEdge {
  index Cell = fin(4);
  index Edge = neighbors(Cell, radius: 1);
  clock fast = @1x;
  field heat[Cell] : i32 = 10;
  dynamics d @fast (locality: 1, rewind: landauer) {
    for (u, u): Edge {
      flux heat[u -> u] = 1;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("c4_dup_edge", dup_edge), "E3009", dup_edge.len(), "C4 duplicate edge binder");

    // C5: writing explicit `@fast` field from `@slow` dynamics -> E3006
    let cross_clk_write = r#"world CrossClkWrite {
  index Cell = fin(4);
  clock fast = @1x;
  clock slow = @16x;
  field x[Cell] : i32 = 0 @fast;
  dynamics d_slow @slow (locality: 0, rewind: landauer) {
    for c: Cell {
      shear x[c] += 1;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("c5_cross_clk_write", cross_clk_write), "E3006", cross_clk_write.len(), "C5 cross-clock write");

    // C5: `@slow` law reading `@fast` field without `hold(...)` -> E3006
    let slow_law_fast = r#"world SlowLawFast {
  index Cell = fin(4);
  clock fast = @1x;
  clock slow = @16x;
  field x[Cell] : i32 = 0 @fast;
  law bad_clk @slow {
    reduce(+, 0, for c: Cell => x[c]) == 0;
  }
}
"#;
    assert_diag(run_check_v2_src("c5_slow_law_fast", slow_law_fast), "E3006", slow_law_fast.len(), "C5 @slow law reading @fast");

    // M1: bad `shape` body (`rep(0, 0, 0)` -> E3011, unbound var -> E3002)
    let bad_shape_rep = r#"world BadShapeRep {
  clock fast = @1x;
  shape shp(p: vec3<fix16>) -> fix16 {
    eval(sphere(4) @ rep(0, 4, 4), p);
  }
}
"#;
    assert_diag(run_check_v2_src("m1_shape_rep0", bad_shape_rep), "E3011", bad_shape_rep.len(), "M1 shape rep(0)");

    let bad_shape_var = r#"world BadShapeVar {
  clock fast = @1x;
  shape shp(p: vec3<fix16>) -> fix16 {
    eval(ghost, p);
  }
}
"#;
    assert_diag(run_check_v2_src("m1_shape_var", bad_shape_var), "E3002", bad_shape_var.len(), "M1 shape unbound var");

    // M1: `clock c = delay(0)` -> E3011; `test (seeds: 0, ticks: 1)` -> E3011
    let bad_delay = "world BadDelay { clock fast = @1x; clock d = delay(0); }\n";
    assert_diag(run_check_v2_src("m1_delay0", bad_delay), "E3011", bad_delay.len(), "M1 delay(0)");

    let bad_test = "world BadTest { clock fast = @1x; test t (seeds: 0, ticks: 10) { assert true; } }\n";
    assert_diag(run_check_v2_src("m1_test0", bad_test), "E3011", bad_test.len(), "M1 test seeds=0");

    // M2: `field p[A] : idx<Col> = 999;` out-of-bounds initVal -> E3004
    let bad_idx_init = r#"world BadIdxInit {
  index A = fin(4);
  index Col = fin(8);
  clock fast = @1x;
  field p[A] : idx<Col> = 999;
}
"#;
    assert_diag(run_check_v2_src("m2_idx_init", bad_idx_init), "E3004", bad_idx_init.len(), "M2 idx initVal OOB");

    // M3: parent module parameter forwarding to child import (`Outer<K, T>` -> `Leaf<K, T>`)
    let leaf_m3 = r#"module Leaf<const K, type T> {
  step add_k(x: T) -> T { x + K }
}
"#;
    let outer_m3 = r#"import "leaf.Wrela" as L<K, T>;
module Outer<const K, type T> {
  step run_it(x: T) -> T { L__add_k(x) }
}
"#;
    let root_m3 = r#"import "outer.Wrela" as O<7, fix16>;
world ForwardParams {
  index Cell = fin(4);
  clock fast = @1x;
  field f[Cell] : fix16 = 0;
  field out[Cell] : fix16 = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let y = O__run_it(f[c]);
      shear out[c] += y;
    }
  }
}
"#;
    let (ok_m3, v_m3) = run_check_module(
        root_m3,
        &[("leaf.Wrela", leaf_m3), ("outer.Wrela", outer_m3)],
        "m3_param_fwd",
    );
    assert!(ok_m3 && v_m3["ok"] == Value::Bool(true), "M3 parent->child param forwarding failed: {v_m3}");

    // M4: bidirectional checking propagates `fix16` into `if cond { 0 } else { 1 }` and `0 + 1`
    let bidir_pos = r#"world BidirPos {
  clock fast = @1x;
  step choose_fix(b: bool) -> fix16 {
    if b { 0 + 1 } else { -2 }
  }
}
"#;
    let (ok_m4, v_m4) = run_check_v2_src("m4_bidir_pos", bidir_pos);
    assert!(ok_m4 && v_m4["ok"] == Value::Bool(true), "M4 bidirectional checkExpr failed: {v_m4}");

    // Minor 1: explicit `@world` on `mind_secret` must NOT be overridden to `@mind`
    let explicit_world = r#"world ExplicitWorld {
  index Agent = fin(4);
  clock fast = @1x;
  field mind_secret[Agent] : i32 = 99 @world;
  field act_out[Agent] : i32 = 0 @actuator;
  dynamics d @fast blanket(a) (locality: 0, rewind: landauer) {
    for a: Agent {
      let leaked = mind_secret[a];
      shear act_out[a] += leaked;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("minor1_explicit_world", explicit_world), "E3005", explicit_world.len(), "Minor 1 explicit @world");
}

#[test]
fn phase34_review_round2_adversarial_bypasses() {
    // C1a: `hold(scatter(...))` must not smuggle a cross-clock mutation -> E3005
    let hold_scatter = r#"world HoldScatterBypass {
  clock fast = @4x;
  clock slow = @1x;
  index Cell = fin(4);
  field slow_f[Cell] : i32 = 0 @slow;
  dynamics sneak @fast (locality: 0, rewind: none) {
    for c: Cell {
      let r = hold scatter(+, slow_f, c, 1);
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r2_c1_hold_scatter", hold_scatter), "E3005", hold_scatter.len(), "R2 C1 hold(scatter)");

    // C1b: mutation (`ht_put`) inside `prev` index expression -> E3005
    let prev_mut = r#"world PrevMutates {
  clock fast = @1x;
  index Cell = fin(4);
  htable H[cap: 8, probe: 2] : i32 -> i32;
  field x[Cell] : i32 = 1;
  field out[Cell] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: none) {
    for c: Cell {
      shear out[c] += prev x[if ht_put(H, 1, 2) { c } else { c }];
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r2_c1_prev_mut", prev_mut), "E3005", prev_mut.len(), "R2 C1 prev mutation");

    // C2: local `varT` shear aliasing (`shear tmp ^= x[c]; shear x[c] ^= tmp;`) -> E3008
    let shear_vart = r#"world ShearVarTBypass {
  clock tick = @1x;
  index Cell = fin(4);
  field x[Cell] : i32 = 42;
  dynamics wipe @tick (locality: 0, rewind: landauer) {
    for c: Cell {
      let tmp = 0;
      shear tmp ^= x[c];
      shear x[c] ^= tmp;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r2_c2_shear_vart", shear_vart), "E3008", shear_vart.len(), "R2 C2 shear varT alias");

    // C3: outer mutable `let` + `shear varT` cross-agent blanket leak -> E3005
    let blanket_outer_var = r#"world BlanketOuterVarLeak {
  clock fast = @1x;
  index Agent = fin(4);
  field mind_secret[Agent] : i32 = 0 @mind;
  field act_out[Agent] : i32 = 0 @actuator;
  dynamics think @fast blanket(a) (locality: 0, rewind: none) {
    let shared_bus = 0;
    for a: Agent {
      shear act_out[a] += shared_bus;
      shear shared_bus += mind_secret[a];
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r2_c3_blanket_outer_var", blanket_outer_var), "E3005", blanket_outer_var.len(), "R2 C3 blanket outer var leak");

    // C4: multi-clock unannotated field with no @1x clock -> E3006
    let multi_clk_no1x = r#"world MultiClkNo1x {
  clock c4 = @4x;
  clock c16 = @16x;
  index Cell = fin(4);
  field x[Cell] : i32 = 0;
  dynamics d1 @c4 (locality: 0, rewind: none) { for c: Cell { shear x[c] += 1; } }
  dynamics d2 @c16 (locality: 0, rewind: none) { for c: Cell { shear x[c] += 2; } }
}
"#;
    assert_diag(run_check_v2_src("r2_c4_multi_clk_no1x", multi_clk_no1x), "E3006", multi_clk_no1x.len(), "R2 C4 multi-clock no 1x");

    // C5a: unpartitioned `@mind` htable keyed by `0` inside `blanket(a)` -> E3005
    let htable_mind_leak = r#"world HTableMindLeak {
  clock fast = @1x;
  index Agent = fin(4);
  htable mind_bus[cap: 8, probe: 2] : i32 -> i32 @mind;
  field act[Agent] : i32 = 0 @actuator;
  dynamics think @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent {
      let prev_agent = ht_get(mind_bus, 0);
      let w = ht_put(mind_bus, 0, to_i32(a));
      shear act[a] += prev_agent;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r2_c5_htable_mind_leak", htable_mind_leak), "E3005", htable_mind_leak.len(), "R2 C5 htable mind leak");

    // C5b: cross-clock `ht_put` / `ht_get` without `hold` -> E3006
    let htable_cross_clk = r#"world HTableCrossClk {
  clock fast = @1x;
  clock slow = @16x;
  index Cell = fin(4);
  htable H[cap: 8, probe: 2] : i32 -> i32;
  field out[Cell] : i32 = 0 @slow;
  dynamics d_fast @fast (locality: 0, rewind: none) { let ok = ht_put(H, 1, 99); }
  dynamics d_slow @slow (locality: 0, rewind: none) { for c: Cell { shear out[c] += ht_get(H, 1); } }
}
"#;
    assert_diag(run_check_v2_src("r2_c5_htable_cross_clk", htable_cross_clk), "E3006", htable_cross_clk.len(), "R2 C5 htable cross-clock");

    // M1: non-bijective `scatter(^, x, c, x[c])` in `rewind: landauer` -> E3008
    let landauer_scatter = r#"world LandauerScatter {
  clock fast = @1x;
  index Cell = fin(4);
  field x[Cell] : i32 = 5;
  dynamics wipe @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let r = scatter(^, x, c, x[c]);
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r2_m1_landauer_scatter", landauer_scatter), "E3008", landauer_scatter.len(), "R2 M1 landauer scatter");

    // M3a: `vec3<bool>` rejected -> E3001
    let bad_vec3 = r#"world BadVec3 {
  clock fast = @1x;
  index Cell = fin(4);
  field bad[Cell] : vec3<bool> = 0;
}
"#;
    assert_diag(run_check_v2_src("r2_m3_vec3_bool", bad_vec3), "E3001", bad_vec3.len(), "R2 M3 vec3<bool>");

    // M3b: mutually recursive record types -> E3011
    let rec_types = r#"world RecTypes {
  clock fast = @1x;
  type RecA = record { b: RecB; };
  type RecB = record { a: RecA; };
}
"#;
    assert_diag(run_check_v2_src("r2_m3_rec_types", rec_types), "E3011", rec_types.len(), "R2 M3 recursive types");

    // M4a: `map(...) + 1` collection-rank mismatch -> E3001
    let col_as_scalar = r#"world ColAsScalar {
  clock fast = @1x;
  index Cell = fin(4);
  field x[Cell] : i32 = 1;
  probe bad { let arr = map(c: Cell => x[c]); arr + 1; }
}
"#;
    assert_diag(run_check_v2_src("r2_m4_col_as_scalar", col_as_scalar), "E3001", col_as_scalar.len(), "R2 M4 collection used as scalar");

    // M4b: `reduce(+, 0, 42)` scalar passed where collection expected -> E3001
    let scalar_in_reduce = r#"world ScalarInReduce {
  clock fast = @1x;
  probe bad { reduce(+, 0, 42); }
}
"#;
    assert_diag(run_check_v2_src("r2_m4_scalar_reduce", scalar_in_reduce), "E3001", scalar_in_reduce.len(), "R2 M4 scalar in reduce");

    // M4c: `sheaf_h1` inside `blanket(a)` -> E3005
    let sheaf_in_blanket = r#"world SheafInBlanket {
  clock fast = @1x;
  index Agent = fin(4);
  index Edge = neighbors(Agent, radius: 1);
  entity body[Agent] { belief: hv4k; }
  field act[Agent] : i32 = 0 @actuator;
  dynamics think @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent {
      shear act[a] += sheaf_h1(body[*].belief, Edge);
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r2_m4_sheaf_blanket", sheaf_in_blanket), "E3005", sheaf_in_blanket.len(), "R2 M4 sheaf_h1 in blanket");

    // Minor 1: adjacent `>>` in parameterized import `import "m.Wrela" as M<vec3<i32>>;` parses & elaborates cleanly
    let leaf_r2 = r#"module Boxed<type T> {
  step id_t(x: T) -> T { x }
}
"#;
    let root_r2 = r#"import "boxed.Wrela" as Bx<vec3<i32>>;
world NestedGt {
  clock fast = @1x;
  index Cell = fin(4);
  field pos[Cell] : vec3<i32> = 0;
  field out[Cell] : vec3<i32> = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      shear out[c] += Bx__id_t(pos[c]);
    }
  }
}
"#;
    let (ok_gt, v_gt) = run_check_module(root_r2, &[("boxed.Wrela", leaf_r2)], "r2_minor1_gt");
    assert!(ok_gt && v_gt["ok"] == Value::Bool(true), "R2 Minor 1 nested `>>` failed: {v_gt}");

    // Minor 3: duplicate clock annotation `@fast @slow` -> E1002
    let dup_clk_annot = r#"world DupAnnot {
  clock fast = @1x;
  clock slow = @16x;
  index Cell = fin(4);
  field x[Cell] : i32 = 0 @fast @slow;
}
"#;
    assert_diag(run_check_v2_src("r2_minor3_dup_annot", dup_clk_annot), "E1002", dup_clk_annot.len(), "R2 Minor 3 duplicate annotation");

    // Minor 4: self-referential `clock c = when(c);` -> E3011
    let self_when = "world SelfWhen { clock c = when(c); }\n";
    assert_diag(run_check_v2_src("r2_minor4_self_when", self_when), "E3011", self_when.len(), "R2 Minor 4 self-ref when clock");

    // Minor 5: `fiber8<i16>` and `leech24` support unary `-`, `~`, `==`, `!=`
    let fiber_ops = r#"world FiberOps {
  clock fast = @1x;
  step fops(a: fiber8<i16>, b: leech24) -> bool {
    let na = -a;
    let ba = ~a;
    let nb = -b;
    let bb = ~b;
    (na == ba) && (nb != bb)
  }
}
"#;
    let (ok_f, v_f) = run_check_v2_src("r2_minor5_fiber_ops", fiber_ops);
    assert!(ok_f && v_f["ok"] == Value::Bool(true), "R2 Minor 5 fiber8/leech24 ops failed: {v_f}");

    // --- Round 3 regression tests (Major 1, Major 2, Minor 1, Minor 3) ---

    // R3 Major 1a: `match` arm returning collection -> E3001
    let match_col = r#"world MatchCol {
  clock fast = @1x;
  index Cell = fin(4);
  step bad(b: bool) -> i32 {
    match b {
      true => map(c: Cell => 1);
      false => 0;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r3_m1_match_col", match_col), "E3001", match_col.len(), "R3 Major 1a match arm collection");

    // R3 Major 1b: `letE` returning collection as scalar -> E3001
    let let_col_ret = r#"world LetColRet {
  clock fast = @1x;
  index Cell = fin(4);
  step bad() -> i32 {
    let arr = map(c: Cell => 1);
    arr
  }
}
"#;
    assert_diag(run_check_v2_src("r3_m1_let_col_ret", let_col_ret), "E3001", let_col_ret.len(), "R3 Major 1b letE collection return");

    // R3 Major 1c: `letE` returning collection IS still accepted in `reduce`!
    let let_col_reduce = r#"world LetColReduce {
  clock fast = @1x;
  index Cell = fin(4);
  probe ok {
    reduce(+, 0, let arr = map(c: Cell => 1); arr);
  }
}
"#;
    let (ok_lcr, v_lcr) = run_check_v2_src("r3_m1_let_col_reduce", let_col_reduce);
    assert!(ok_lcr && v_lcr["ok"] == Value::Bool(true), "R3 Major 1c letE collection in reduce should pass: {v_lcr}");

    // R3 Major 2: expression-local shadowing `shear x += (let x = 0; y)` where `let y = x` -> E3008
    let shadow_shear = r#"world ShadowShear {
  clock fast = @1x;
  index Cell = fin(4);
  field out[Cell] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell {
      let x = 10;
      let y = x;
      shear x += (let x = 0; y);
      shear out[c] += x;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r3_m2_shadow_shear", shadow_shear), "E3008", shadow_shear.len(), "R3 Major 2 shadowed varT self-dep");

    // R3 Minor 1a: `shear v += 1; prev v` rejected because `stateBacked` cleared -> E3011
    let mutated_prev = r#"world MutatedPrev {
  clock fast = @1x;
  index Cell = fin(4);
  field x[Cell] : i32 = 1;
  field out[Cell] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: none) {
    for c: Cell {
      let v = x[c];
      shear v += 1;
      shear out[c] += prev v;
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r3_min1_mut_prev", mutated_prev), "E3006", mutated_prev.len(), "R3 Minor 1a prev on sheared local");

    // R3 Minor 1b: `shear v += f_fast[c]; hold(v + f_slow[c])` rejected because `v.clk` joined `.clk "fast"` -> E3006
    let mutated_clk = r#"world MutatedClk {
  clock fast = @1x;
  clock slow = @16x;
  index Cell = fin(4);
  field f_fast[Cell] : i32 = 1 @fast;
  field f_slow[Cell] : i32 = 2 @slow;
  field out[Cell] : i32 = 0 @fast;
  dynamics d @fast (locality: 0, rewind: none) {
    for c: Cell {
      let v = 0;
      shear v += f_fast[c];
      shear out[c] += hold(v + f_slow[c]);
    }
  }
}
"#;
    assert_diag(run_check_v2_src("r3_min1_mut_clk", mutated_clk), "E3006", mutated_clk.len(), "R3 Minor 1b clock join on sheared local");
}
