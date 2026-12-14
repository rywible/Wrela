//! Phase 24 End-to-End Verification Suite (Certified Declarative Lowering):
//! Verifies `wrela-oracle lower-decl` and the full 5-way differential parity chain:
//!   `evalDeclStep` (DeclAST) == `evalStep` (CoreAST) == `evalWgslStep` (Lean AuditWGSL)
//!   == `wrela-host` (Wasmtime AuditWasm) == `wrela-gpu` (naga + Apple Metal WebGPU)
//!
//! Tests:
//! 1. Verbatim §2.1 `SimWorld` extracted from `docs/WRELA_DECLARATIVE_DSL_PLAN.md` lowers
//!    cleanly to `AuditWasm` + `naga`-validated `AuditWGSL` (`wgslZeroFloatAudit == true`),
//!    executes bit-identically on Wasmtime and real WebGPU hardware, and proves lowered
//!    `law_*` functions are strictly non-interfering (`stateHash` and `output` unchanged).
//! 2. 1,000 deterministic random `.Wrela 2.0` declarative worlds exercising `index`
//!    (`fin`, `morton3d`, `neighbors`), `pool` (`spawn`/`retire`), multi-rate `clock`
//!    (`@1x`, `@4x`, `@16x`, `delay`), `field`, `entity` SoA, `channel` (`input`/`output`),
//!    `shape`, `cortex`, `step`, `dynamics` (`shear` `+=`/`^=`, `prev`-guarded `flux`,
//!    `hold`), `law`, and `probe` achieve 100% bit-exact 5-way differential parity across
//!    `evalDeclStep`, `evalStep`, `evalWgslStep`, `wrela-host` (Wasmtime), and `wrela-gpu`
//!    (`naga` + real WebGPU compute dispatch).
//! 3. Lowered `law_*` and `probe_*` functions execute cleanly and leave `stateHash` and
//!    `output` 100% bit-identical in both Lean and Wasmtime.
//! 4. Invalid declarative worlds are rejected with nonzero exit by `wrela-oracle lower-decl`.
//!
//! Rust stays 100% syntax-blind and semantics-blind on `.Wrela` source.

use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use wrela_gpu::host::GpuContext;
use wrela_gpu::{validate_wgsl_zero_float, WrelaGpuHost};
use wrela_host::{MemoryLayout, WrelaHost};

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

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "odd hex length: {}", s.len());
    let mut out = Vec::with_capacity(s.len() / 2);
    let bs = s.as_bytes();
    for i in (0..bs.len()).step_by(2) {
        let hi = (bs[i] as char).to_digit(16).expect("hex hi");
        let lo = (bs[i + 1] as char).to_digit(16).expect("hex lo");
        out.push(((hi << 4) | lo) as u8);
    }
    out
}

fn layout_from_json(v: &serde_json::Value) -> MemoryLayout {
    MemoryLayout {
        state_bytes: v["stateBytes"].as_u64().unwrap() as usize,
        input_bytes: v["inputBytes"].as_u64().unwrap() as usize,
        table_bytes: v["tableBytes"].as_u64().unwrap() as usize,
        output_bytes: v["outputBytes"].as_u64().unwrap() as usize,
        eval_bytes: v["evalBytes"].as_u64().unwrap() as usize,
        scratch_bytes: v["scratchBytes"].as_u64().unwrap() as usize,
        max_ast_nodes: 16_384,
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e3779b97f4a7c15)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize) % (hi - lo + 1)
    }
}

/// Deterministically synthesize a diverse valid `.Wrela 2.0` world exercising
/// indices (`fin`, `morton3d`, `neighbors`), pools, ALL multi-rate clocks
/// (`@1x`, `@4x`, `@16x`, `@64x`, `delay`, `when`), fields, entities, channels,
/// shapes + steps CALLED from dynamics, cortices, reversible `shear`, conserving
/// `flux` with `prev`, `hold`, `law`, and `probe`.
fn generate_random_decl_world(seed: u64) -> (String, Vec<u8>, Vec<u8>, u32) {
    let mut rng = SplitMix64::new(seed);
    let use_morton = rng.next_u64() % 4 == 0;
    let cell_decl = if use_morton {
        "index Cell = morton3d(2);".to_string()
    } else {
        format!("index Cell = fin({});", rng.range(2, 6))
    };
    let agent_n = rng.range(1, 4);
    let pool_cap = rng.range(2, 4);
    let slow_rate = match rng.next_u64() % 4 {
        0 => Some("@4x"),
        1 => Some("@16x"),
        2 => Some("@64x"),
        _ => None,
    };
    let use_delay = rng.next_u64() % 3 == 0;
    let use_when = rng.next_u64() % 3 == 0;
    let use_flux = rng.next_u64() % 5 != 0;
    let use_channels = rng.next_u64() % 2 == 0;
    let use_pool_ops = rng.next_u64() % 3 == 0;
    let use_shape = rng.next_u64() % 2 == 0;
    let use_cortex = rng.next_u64() % 2 == 0;
    let use_xor_shear = rng.next_u64() % 2 == 0;
    let call_step_in_dyn = rng.next_u64() % 2 == 0;

    let mut s = String::new();
    s.push_str(&format!("world RandWorld{seed} {{\n"));
    s.push_str(&format!("  {cell_decl}\n"));
    s.push_str("  index Edge = neighbors(Cell, radius: 1);\n");
    s.push_str(&format!("  index Agent = fin({agent_n});\n"));
    s.push_str(&format!("  pool Items = active(max: {pool_cap});\n"));
    s.push_str("  clock fast = @1x;\n");
    if let Some(rate) = slow_rate {
        s.push_str(&format!("  clock slow = {rate};\n"));
    }
    if use_delay {
        s.push_str(&format!("  clock late = delay {};\n", rng.range(1, 3)));
    }
    if use_when {
        s.push_str("  clock on_heat = when heat;\n");
    }
    s.push_str("  field heat[Cell] : i32 = 0;\n");
    if slow_rate.is_some() {
        s.push_str("  field trace[Cell] : i32 = 0;\n");
    }
    if use_delay {
        s.push_str("  field bonus[Cell] : i32 = 0;\n");
    }
    if use_when {
        s.push_str("  field triggered[Cell] : i32 = 0;\n");
    }
    s.push_str("  entity body[Agent] { pos : i32; vel : i32; }\n");
    if use_channels {
        s.push_str("  channel cmd[cap: 4] : i32 @input;\n");
        s.push_str("  channel obs[cap: 4] : i32 @output;\n");
    }
    if use_shape {
        let bx = rng.range(2, 16);
        let sr = rng.range(1, 4);
        s.push_str(&format!(
            "  shape room(p: vec3<fix16>) -> fix16 {{\n    let b = box({bx}, {bx}, {bx});\n    let sp = sphere({sr});\n    eval(b \\ sp, p);\n  }}\n"
        ));
    }
    if use_cortex {
        s.push_str("  cortex ctrl[active: 1 .. 4] { hot_state : 64B; }\n");
    }
    s.push_str(&format!(
        "  step helper(x: i32) -> i32 {{ x + {} }}\n",
        rng.range(1, 9)
    ));

    // Fast dynamics block (actively calls `shape room` and `step helper`!)
    let dv = rng.range(1, 15);
    let mask_k = rng.range(1, 31);
    let shift_k = rng.range(1, 3);
    s.push_str("  dynamics phys @fast (locality: 1, rewind: landauer) {\n");
    if use_channels {
        s.push_str("    pop inp = cmd;\n");
    }
    s.push_str("    for a: Agent {\n");
    if use_shape && call_step_in_dyn {
        s.push_str("      let d_room = room(body[a].pos);\n");
        s.push_str("      let h_step = helper(d_room);\n");
        if use_xor_shear {
            s.push_str("      shear body[a].vel ^= h_step;\n");
        } else {
            s.push_str("      shear body[a].vel += h_step;\n");
        }
    } else if call_step_in_dyn {
        s.push_str("      let h_step = helper(body[a].pos);\n");
        if use_xor_shear {
            s.push_str("      shear body[a].vel ^= h_step;\n");
        } else {
            s.push_str("      shear body[a].vel += h_step;\n");
        }
    } else if use_xor_shear {
        s.push_str(&format!("      shear body[a].vel ^= {mask_k};\n"));
    } else {
        s.push_str(&format!("      shear body[a].vel += {dv};\n"));
    }
    if use_channels {
        s.push_str("      shear body[a].pos += body[a].vel + inp;\n");
        s.push_str("      push obs(body[a].pos);\n");
    } else {
        s.push_str("      shear body[a].pos += body[a].vel;\n");
    }
    s.push_str("    }\n");
    if use_flux {
        s.push_str("    for (u, v): Edge {\n");
        s.push_str(&format!(
            "      let q = (prev heat[u] - prev heat[v]) >> {shift_k};\n"
        ));
        s.push_str("      flux heat[u -> v] = q;\n");
        s.push_str("    }\n");
    } else {
        let dh = rng.range(1, 7);
        s.push_str(&format!(
            "    for c: Cell {{ shear heat[c] += {dh}; }}\n"
        ));
    }
    if use_pool_ops {
        let init_v = rng.range(1, 50);
        s.push_str(&format!("    spawn Items({init_v});\n"));
        if rng.next_u64() % 2 == 0 {
            s.push_str("    for rslot: Items { retire Items(rslot); }\n");
        }
    }
    s.push_str("  }\n");

    if slow_rate.is_some() {
        s.push_str("  dynamics slow_trace @slow (locality: 0, rewind: landauer) {\n");
        s.push_str("    for c: Cell { shear trace[c] ^= hold(heat[c]); }\n");
        s.push_str("  }\n");
    }
    if use_delay {
        let db = rng.range(1, 11);
        s.push_str("  dynamics delayed_step @late (locality: 0, rewind: landauer) {\n");
        s.push_str(&format!(
            "    for c: Cell {{ shear bonus[c] += {db}; }}\n"
        ));
        s.push_str("  }\n");
    }
    if use_when {
        let dw = rng.range(1, 5);
        s.push_str("  dynamics when_step @on_heat (locality: 0, rewind: landauer) {\n");
        s.push_str(&format!(
            "    for c: Cell {{ shear triggered[c] += {dw}; }}\n"
        ));
        s.push_str("  }\n");
    }

    s.push_str("  law heat_sum { reduce(+, 0, for c: Cell => heat[c]) >= 0; }\n");
    s.push_str("  probe pos_total { reduce(+, 0, for a: Agent => body[a].pos); }\n");
    s.push_str("}\n");

    // Seed small deterministic initial state (tick = 0 at offset 0..4, small signed i32 values in state words)
    let mut state_seed = vec![0u8; 64];
    for w in 1..16 {
        let val = ((rng.next_u64() % 200) as i32) - 50;
        state_seed[4 * w..4 * w + 4].copy_from_slice(&val.to_le_bytes());
    }
    let mut input_seed = vec![0u8; 64];
    for w in 0..8 {
        let val = ((rng.next_u64() % 64) as i32) - 32;
        input_seed[4 * w..4 * w + 4].copy_from_slice(&val.to_le_bytes());
    }
    let ticks = rng.range(1, 4) as u32;
    (s, state_seed, input_seed, ticks)
}

#[test]
fn phase24_verbatim_simworld_lowers_and_matches_wasm_and_metal_gpu() {
    let plan_path = repo_root().join("docs/WRELA_DECLARATIVE_DSL_PLAN.md");
    let doc = std::fs::read_to_string(&plan_path).expect("read plan doc");
    let start_marker = "```wrela\nworld SimWorld {";
    let start = doc
        .find(start_marker)
        .expect("SimWorld code fence in §2.1")
        + "```wrela\n".len();
    let rest = &doc[start..];
    let end = rest.find("\n```").expect("closing code fence for SimWorld");
    let simworld_src = &rest[..end];

    let dir = std::env::temp_dir().join(format!("wrela_phase24_sim_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src_path = dir.join("SimWorld.Wrela");
    let wasm_path = dir.join("SimWorld.wasm");
    let wgsl_path = dir.join("SimWorld.wgsl");
    let tags_path = dir.join("SimWorld.tags.json");
    std::fs::write(&src_path, simworld_src).unwrap();

    let out = Command::new(oracle_bin())
        .args([
            "lower-decl",
            "--source",
            src_path.to_str().unwrap(),
            "--emit-wasm",
            wasm_path.to_str().unwrap(),
            "--emit-wgsl",
            wgsl_path.to_str().unwrap(),
            "--emit-tags",
            tags_path.to_str().unwrap(),
        ])
        .output()
        .expect("run wrela-oracle lower-decl on SimWorld");
    assert!(
        out.status.success(),
        "lower-decl SimWorld failed: stdout={} stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let meta: serde_json::Value =
        serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
    assert_eq!(meta["ok"], true);
    assert_eq!(meta["world"], "SimWorld");
    assert_eq!(meta["wgslZeroFloatAudit"], true);

    // Verify LowerTags JSON emitted cleanly for Phase 25 dispatch
    let tags: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&tags_path).unwrap()).unwrap();
    assert_eq!(tags["worldName"], "SimWorld");
    assert_eq!(tags["shapes"], serde_json::json!(["room"]));
    assert_eq!(tags["cortices"], serde_json::json!(["mind"]));
    assert_eq!(tags["dynamics"], serde_json::json!(["physics"]));
    assert_eq!(
        tags["laws"],
        serde_json::json!(["energy_closed", "colony_truth"])
    );
    assert_eq!(tags["steps"], serde_json::json!(["run_desk_vm", "accel"]));
    assert_eq!(tags["localityRadius"], 1);
    assert_eq!(tags["landauerRewind"], true);
    assert_eq!(tags["parallelCommutative"], true);

    let layout = layout_from_json(&meta["layout"]);
    assert!(layout.valid(), "SimWorld layout must be valid: {layout:?}");
    assert!(
        meta["wgslTaskPhases"].as_u64().unwrap() >= 3,
        "SimWorld must extract >= 3 parallel WGSL task phases (2 shears + 1 flux): {meta}"
    );

    // Extract ACTUAL allocated offsets from Lean's slotMap (zero guessed offsets!)
    let heat_off = meta["slotMap"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["name"] == "heat")
        .expect("heat field in slotMap")["off"]
        .as_u64()
        .unwrap() as usize;
    let entity_off = |fld: &str| -> usize {
        meta["slotMap"]["entityFields"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["entity"] == "body" && e["field"] == fld)
            .unwrap_or_else(|| panic!("body.{fld} in slotMap"))["off"]
            .as_u64()
            .unwrap() as usize
    };
    let pos_off = entity_off("pos");
    let vel_off = entity_off("vel");
    let belief_off = entity_off("belief");

    let wasm_bytes = std::fs::read(&wasm_path).unwrap();
    let wgsl_text = std::fs::read_to_string(&wgsl_path).unwrap();
    assert_eq!(&wasm_bytes[..4], b"\x00asm");

    // 1. Validate SimWorld AuditWGSL through naga zero-float AST audit
    let audit = validate_wgsl_zero_float(&wgsl_text).expect("naga zero-float audit on SimWorld");
    assert!(audit.zero_float_certified);

    // 2. Execute SimWorld on Wasmtime (wrela-host): init_world -> law checks -> 2 ticks -> law checks
    let host = WrelaHost::with_layout(layout).expect("init WrelaHost with SimWorld layout");
    let module = host.compile(&wasm_bytes).expect("compile SimWorld AuditWasm");
    let mut inst = module
        .instantiate_with_layout(layout)
        .expect("instantiate SimWorld");

    let init_input = vec![0u8; layout.input_bytes];
    let initial_table = inst.table().to_vec();
    inst.load_buffers(&vec![0u8; layout.state_bytes], &init_input)
        .unwrap();

    // Run lowered `init_world()` so all 262,144 cells of `heat` start at declared `initVal = 1000`
    let r_init = inst.call_zero_args("init_world", 500_000_000).unwrap();
    assert_eq!(r_init.return_val, Some(wrela_host::ReturnVal::I32(1)));
    let mut init_state = inst.state().to_vec();
    let heat0_init = i32::from_le_bytes(init_state[heat_off..heat_off + 4].try_into().unwrap());
    assert_eq!(heat0_init, 1000, "init_world must initialize heat[0] = 1000");

    // Verify `law_energy_closed` returns 1 when conserved and 0 when perturbed by 1!
    let r_ec_ok = inst.call_zero_args("law_energy_closed", 500_000_000).unwrap();
    assert_eq!(
        r_ec_ok.return_val,
        Some(wrela_host::ReturnVal::I32(1)),
        "law_energy_closed must return 1 immediately after init_world"
    );
    let mut perturbed = init_state.clone();
    perturbed[heat_off..heat_off + 4].copy_from_slice(&1001i32.to_le_bytes());
    inst.load_buffers(&perturbed, &init_input).unwrap();
    let r_ec_bad = inst.call_zero_args("law_energy_closed", 500_000_000).unwrap();
    assert_eq!(
        r_ec_bad.return_val,
        Some(wrela_host::ReturnVal::I32(0)),
        "law_energy_closed must detect +1 heat conservation violation"
    );

    // Verify `law_colony_truth` (`sheaf_h1(body[*].belief, Edge) == 0`) returns 1 uniform, 0 disagreeing!
    inst.load_buffers(&init_state, &init_input).unwrap();
    let r_ct_ok = inst.call_zero_args("law_colony_truth", 500_000_000).unwrap();
    assert_eq!(
        r_ct_ok.return_val,
        Some(wrela_host::ReturnVal::I32(1)),
        "law_colony_truth must return 1 when all agent beliefs agree"
    );
    let mut disagree = init_state.clone();
    disagree[belief_off..belief_off + 4].copy_from_slice(&7i32.to_le_bytes());
    inst.load_buffers(&disagree, &init_input).unwrap();
    let r_ct_bad = inst.call_zero_args("law_colony_truth", 500_000_000).unwrap();
    assert_eq!(
        r_ct_bad.return_val,
        Some(wrela_host::ReturnVal::I32(0)),
        "law_colony_truth must return 0 when neighbor beliefs disagree"
    );

    // Seed a zero-sum thermal gradient at the REAL heat_off (heat[0]=1400, heat[1]=600; total unchanged!)
    init_state[heat_off..heat_off + 4].copy_from_slice(&1400i32.to_le_bytes());
    init_state[heat_off + 4..heat_off + 8].copy_from_slice(&600i32.to_le_bytes());
    inst.load_buffers(&init_state, &init_input).unwrap();
    let hash_before = inst.state_hash();

    let mut wasm_ret = 0u32;
    for _ in 0..2 {
        let r = inst.call_zero_args("step_world", 2_000_000_000).unwrap();
        wasm_ret = r.return_val.unwrap().raw_bits() as u32;
    }
    let wasm_hash = inst.state_hash();
    let wasm_output = inst.output().to_vec();
    let post_state = inst.state().to_vec();
    assert_eq!(wasm_ret, 2, "SimWorld tick counter must advance to 2");
    assert_ne!(wasm_hash, hash_before, "SimWorld stateHash must change");

    // Verify genuine physics evolution:
    // - Tick 1: pos=0, room(0)=1 > 0 -> accel(0,1)=-32 -> vel=-32
    // - Tick 2: pos=-32, room(-32)=-8 <= 0 -> accel(-32,-8)=+256 -> vel=+224
    // - Heat diffused from cell 0 (1400 -> 1325 -> ...) while total energy stayed EXACTLY conserved!
    let pos0_after = i32::from_le_bytes(post_state[pos_off..pos_off + 4].try_into().unwrap());
    let vel0_after = i32::from_le_bytes(post_state[vel_off..vel_off + 4].try_into().unwrap());
    let heat0_after = i32::from_le_bytes(post_state[heat_off..heat_off + 4].try_into().unwrap());
    assert_eq!(pos0_after, -32, "SimWorld body[0].pos must advance via real shape_room + step_accel");
    assert_eq!(vel0_after, 224, "SimWorld body[0].vel must bounce from -32 to +224 via real CSG room SDF");
    assert_ne!(heat0_after, 1400, "SimWorld heat[0] must diffuse via antisymmetric flux");

    // 3. Verify lowered `law_energy_closed` and `law_colony_truth` return 1 AND are strictly non-interfering
    for law_fn in ["law_energy_closed", "law_colony_truth"] {
        let h0 = inst.state_hash();
        let o0 = inst.output().to_vec();
        let r_law = inst
            .call_zero_args(law_fn, 500_000_000)
            .unwrap_or_else(|e| panic!("call {law_fn} failed: {e}"));
        assert_eq!(
            r_law.return_val,
            Some(wrela_host::ReturnVal::I32(1)),
            "{law_fn} must still hold (return 1) after 2 ticks of flux + physics"
        );
        assert_eq!(inst.state_hash(), h0, "{law_fn} must not modify stateHash");
        assert_eq!(inst.output(), o0.as_slice(), "{law_fn} must not modify output");
    }

    // Verify concrete return values of auxiliary lowered functions (never discarded!)
    let r_room = inst.call_zero_args("shape_room", 1_000_000).unwrap();
    assert_eq!(r_room.return_val, Some(wrela_host::ReturnVal::I32(1)), "shape_room(0) == 1");
    let r_accel = inst.call_zero_args("step_accel", 1_000_000).unwrap();
    assert_eq!(r_accel.return_val, Some(wrela_host::ReturnVal::I32(256)), "step_accel(0, 0) == 256");
    let r_vm = inst.call_zero_args("step_run_desk_vm", 1_000_000).unwrap();
    assert_eq!(r_vm.return_val, Some(wrela_host::ReturnVal::I32(64)), "step_run_desk_vm(0, 0) == 64");
    let r_mind = inst.call_zero_args("cortex_mind", 1_000_000).unwrap();
    let mind_act = match r_mind.return_val {
        Some(wrela_host::ReturnVal::I32(v)) => v,
        other => panic!("unexpected cortex_mind return: {other:?}"),
    };
    assert!(
        (65_536..=1_048_576).contains(&mind_act),
        "cortex_mind active count {mind_act} must be clamped inside [65536, 1048576]"
    );

    // 4. Execute the SAME SimWorld AuditWGSL shader on real Apple Metal WebGPU (`wrela-gpu`)
    let mut gpu =
        WrelaGpuHost::new(&wgsl_text, layout, &initial_table).expect("init WrelaGpuHost SimWorld");
    gpu.write_state(&init_state);
    let gpu_res = gpu.step_ticks(&init_input, 2).expect("gpu step_ticks SimWorld");
    let gpu_output = gpu.read_output_bytes().unwrap();
    assert_eq!(
        gpu_res.ret_lo, wasm_ret,
        "SimWorld GPU vs Wasmtime return value mismatch"
    );
    assert_eq!(
        gpu_res.state_hash, wasm_hash,
        "SimWorld GPU vs Wasmtime stateHash mismatch"
    );
    assert_eq!(
        gpu_output, wasm_output,
        "SimWorld GPU vs Wasmtime output bytes mismatch"
    );

    // 5. Full 5-way parity (`evalDeclStep == evalStep == evalWgslStep == Wasmtime == Metal GPU`)
    // on a scaled SimWorld twin preserving ALL SimWorld constructs (`morton3d(2)`, `room`, `mind`,
    // `run_desk_vm`, `accel`, `physics` calling `room`/`accel`, `flux`, `energy_closed`, `colony_truth`)!
    let scaled_sim = simworld_src
        .replace("morton3d(64)", "morton3d(2)")
        .replace("active(max: 128)", "active(max: 4)")
        .replace("active(max: 256)", "active(max: 8)");
    let scaled_src_path = dir.join("SimWorldScaled.Wrela");
    let scaled_wasm_path = dir.join("SimWorldScaled.wasm");
    let scaled_wgsl_path = dir.join("SimWorldScaled.wgsl");
    std::fs::write(&scaled_src_path, &scaled_sim).unwrap();
    let scaled_out = Command::new(oracle_bin())
        .args([
            "lower-decl",
            "--source",
            scaled_src_path.to_str().unwrap(),
            "--emit-wasm",
            scaled_wasm_path.to_str().unwrap(),
            "--emit-wgsl",
            scaled_wgsl_path.to_str().unwrap(),
            "--ticks",
            "3",
            "--fuel",
            "65536",
        ])
        .output()
        .expect("run 5-way parity on scaled SimWorld");
    assert!(
        scaled_out.status.success(),
        "scaled SimWorld lower-decl failed: stdout={} stderr={}",
        String::from_utf8_lossy(&scaled_out.stdout),
        String::from_utf8_lossy(&scaled_out.stderr)
    );
    let smeta: serde_json::Value =
        serde_json::from_str(String::from_utf8(scaled_out.stdout).unwrap().trim()).unwrap();
    assert_eq!(smeta["ok"], true);
    assert_eq!(smeta["declMatchesCore"], true, "SimWorldScaled evalDeclStep != evalStep: {smeta}");
    assert_eq!(smeta["coreMatchesWgsl"], true, "SimWorldScaled evalStep != evalWgslStep: {smeta}");
    assert_eq!(smeta["declRet"], 3);
    let slayout = layout_from_json(&smeta["layout"]);
    let swasm = std::fs::read(&scaled_wasm_path).unwrap();
    let swgsl = std::fs::read_to_string(&scaled_wgsl_path).unwrap();
    let shost = WrelaHost::with_layout(slayout).unwrap();
    let smod = shost.compile(&swasm).unwrap();
    let mut sinst = smod.instantiate_with_layout(slayout).unwrap();
    let stbl = sinst.table().to_vec();
    let sinit_st = vec![0u8; slayout.state_bytes];
    let sinit_in = vec![0u8; slayout.input_bytes];
    sinst.load_buffers(&sinit_st, &sinit_in).unwrap();
    let mut swasm_ret = 0u32;
    for _ in 0..3 {
        let r = sinst.call_zero_args("step_world", 10_000_000).unwrap();
        swasm_ret = r.return_val.unwrap().raw_bits() as u32;
    }
    let sdecl_hash = u64::from_str_radix(smeta["declStateHash"].as_str().unwrap(), 16).unwrap();
    assert_eq!(swasm_ret, 3);
    assert_eq!(sinst.state_hash(), sdecl_hash, "SimWorldScaled Wasmtime != evalDeclStep");
    let mut sgpu = WrelaGpuHost::new(&swgsl, slayout, &stbl).unwrap();
    sgpu.write_state(&sinit_st);
    let sgpu_res = sgpu.step_ticks(&sinit_in, 3).unwrap();
    assert_eq!(sgpu_res.ret_lo, 3);
    assert_eq!(sgpu_res.state_hash, sdecl_hash, "SimWorldScaled Metal GPU != evalDeclStep");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase24_1000_random_worlds_5way_differential_parity() {
    const TOTAL_WORLDS: usize = 1000;

    // Acquire one shared real WebGPU device (Apple M4 Metal on macOS) and one WrelaHost
    let gpu_ctx = GpuContext::acquire().expect("acquire WebGPU context for 1000-world parity");
    let host_layout = MemoryLayout {
        state_bytes: 1024,
        input_bytes: 1024,
        table_bytes: 1024,
        output_bytes: 1024,
        eval_bytes: 256,
        scratch_bytes: 1024,
        max_ast_nodes: 16_384,
    };
    let host = WrelaHost::with_layout(host_layout).expect("init pooled WrelaHost");

    // Launch one persistent `wrela-oracle worker` process to lower + evaluate all 1,000 worlds
    let mut child = Command::new(oracle_bin())
        .arg("worker")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn wrela-oracle worker");
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let mut naga_verified_count = 0usize;
    let mut line = String::new();
    struct GpuJob {
        seed: u64,
        wgsl_text: String,
        layout: MemoryLayout,
        table_bytes: Vec<u8>,
        init_state: Vec<u8>,
        init_input: Vec<u8>,
        ticks: u32,
        decl_ret: u32,
        decl_hash: u64,
        decl_out: Vec<u8>,
    }
    let mut gpu_jobs: Vec<GpuJob> = Vec::with_capacity(TOTAL_WORLDS);
    let t_start = std::time::Instant::now();

    for seed in 0..(TOTAL_WORLDS as u64) {
        let (src, state_seed, input_seed, ticks) = generate_random_decl_world(seed);
        let cmd = format!(
            "lower-decl {} {} {} {}\n",
            hex_encode(src.as_bytes()),
            hex_encode(&state_seed),
            hex_encode(&input_seed),
            ticks
        );
        stdin.write_all(cmd.as_bytes()).unwrap();
        stdin.flush().unwrap();

        line.clear();
        stdout.read_line(&mut line).unwrap();
        let v: serde_json::Value = serde_json::from_str(line.trim())
            .unwrap_or_else(|e| panic!("seed {seed}: invalid worker JSON: {e}; raw={line}"));
        assert_eq!(
            v["ok"], true,
            "seed {seed} failed lower-decl: {v}\nsource:\n{src}"
        );
        assert_eq!(v["wgslZeroFloatAudit"], true, "seed {seed}: wgsl audit");
        assert_eq!(v["directLowerable"], true, "seed {seed}: directLowerable");
        assert_eq!(
            v["declMatchesCore"], true,
            "seed {seed}: evalDeclStep != evalStep: {v}"
        );
        assert_eq!(
            v["coreMatchesWgsl"], true,
            "seed {seed}: evalStep != evalWgslStep: {v}"
        );

        let layout = layout_from_json(&v["layout"]);
        assert!(layout.valid(), "seed {seed}: invalid layout {layout:?}");

        let decl_hash = u64::from_str_radix(v["declStateHash"].as_str().unwrap(), 16).unwrap();
        let decl_out = hex_decode(v["declOutputHex"].as_str().unwrap());
        let decl_ret = v["declRet"].as_u64().unwrap() as u32;
        let wasm_bytes = hex_decode(v["wasmHex"].as_str().unwrap());
        let table_bytes = hex_decode(v["tableHex"].as_str().unwrap());
        let wgsl_text = v["wgsl"].as_str().unwrap().to_string();

        // Pad initial state & input to exact synthesized layout
        let mut init_state = vec![0u8; layout.state_bytes];
        let st_copy = state_seed.len().min(init_state.len());
        init_state[..st_copy].copy_from_slice(&state_seed[..st_copy]);
        let mut init_input = vec![0u8; layout.input_bytes];
        let in_copy = input_seed.len().min(init_input.len());
        init_input[..in_copy].copy_from_slice(&input_seed[..in_copy]);

        // Backend 4: Wasmtime (`wrela-host`) execution on ALL 1,000 worlds
        let module = host
            .compile(&wasm_bytes)
            .unwrap_or_else(|e| panic!("seed {seed}: Wasmtime compile failed: {e}"));
        let mut inst = module
            .instantiate_with_layout(layout)
            .unwrap_or_else(|e| panic!("seed {seed}: Wasmtime instantiate failed: {e}"));
        inst.load_buffers(&init_state, &init_input).unwrap();
        let mut wasm_ret = 0u32;
        for _ in 0..ticks {
            let r = inst.call_zero_args("step_world", 10_000_000).unwrap();
            wasm_ret = r.return_val.unwrap().raw_bits() as u32;
        }
        let wasm_hash = inst.state_hash();
        let wasm_out = inst.output().to_vec();

        assert_eq!(
            wasm_ret, decl_ret,
            "seed {seed}: Wasmtime ret ({wasm_ret}) != evalDeclStep ret ({decl_ret})"
        );
        assert_eq!(
            wasm_hash, decl_hash,
            "seed {seed}: Wasmtime stateHash ({wasm_hash:016x}) != evalDeclStep ({decl_hash:016x})"
        );
        assert_eq!(
            wasm_out, decl_out,
            "seed {seed}: Wasmtime output != evalDeclStep output"
        );

        // Also verify law_* and probe_* non-interference across 50 sampled random worlds!
        if seed % 20 == 0 {
            let lh0 = inst.state_hash();
            let lo0 = inst.output().to_vec();
            inst.call_zero_args("law_heat_sum", 1_000_000)
                .unwrap_or_else(|e| panic!("seed {seed}: law_heat_sum failed: {e}"));
            assert_eq!(inst.state_hash(), lh0, "seed {seed}: law_heat_sum mutated state");
            assert_eq!(inst.output(), lo0.as_slice(), "seed {seed}: law_heat_sum mutated output");
            inst.call_zero_args("probe_pos_total", 1_000_000)
                .unwrap_or_else(|e| panic!("seed {seed}: probe_pos_total failed: {e}"));
            assert_eq!(inst.state_hash(), lh0, "seed {seed}: probe_pos_total mutated state");
            assert_eq!(inst.output(), lo0.as_slice(), "seed {seed}: probe_pos_total mutated output");
        }

        // Backend 5a: `naga` strict zero-float WGSL AST validation on ALL 1,000 worlds
        let audit = validate_wgsl_zero_float(&wgsl_text)
            .unwrap_or_else(|e| panic!("seed {seed}: naga audit failed: {e}"));
        assert!(audit.zero_float_certified);
        naga_verified_count += 1;

        gpu_jobs.push(GpuJob {
            seed,
            wgsl_text,
            layout,
            table_bytes,
            init_state,
            init_input,
            ticks,
            decl_ret,
            decl_hash,
            decl_out,
        });
    }

    let _ = stdin.write_all(b"quit\n");
    let _ = stdin.flush();
    let status = child.wait().unwrap();
    assert!(status.success(), "wrela-oracle worker exited with {status}");
    eprintln!(
        "[phase24] 1000 worlds Lean(Decl+Core+Wgsl)+Wasmtime+naga passed in {:.2}s; dispatching Metal GPU across 8 threads...",
        t_start.elapsed().as_secs_f64()
    );

    // Backend 5b: real WebGPU hardware (`WrelaGpuHost` Metal) dispatch on ALL 1,000 worlds in parallel
    let num_threads = 8usize;
    let chunk_size = (gpu_jobs.len() + num_threads - 1) / num_threads;
    let gpu_verified = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for chunk in gpu_jobs.chunks(chunk_size) {
            let ctx = gpu_ctx.clone();
            let counter = &gpu_verified;
            s.spawn(move || {
                for job in chunk {
                    let mut gpu = WrelaGpuHost::with_context(
                        ctx.clone(),
                        &job.wgsl_text,
                        job.layout,
                        &job.table_bytes,
                    )
                    .unwrap_or_else(|e| panic!("seed {}: GPU host creation failed: {e}", job.seed));
                    gpu.write_state(&job.init_state);
                    let gpu_res = gpu
                        .step_ticks(&job.init_input, job.ticks)
                        .unwrap_or_else(|e| panic!("seed {}: GPU step_ticks failed: {e}", job.seed));
                    let gpu_out = gpu.read_output_bytes().unwrap();

                    assert_eq!(
                        gpu_res.ret_lo, job.decl_ret,
                        "seed {}: GPU ret ({}) != evalDeclStep ret ({})",
                        job.seed, gpu_res.ret_lo, job.decl_ret
                    );
                    assert_eq!(
                        gpu_res.state_hash, job.decl_hash,
                        "seed {}: GPU stateHash ({:016x}) != evalDeclStep ({:016x})",
                        job.seed, gpu_res.state_hash, job.decl_hash
                    );
                    assert_eq!(
                        gpu_out, job.decl_out,
                        "seed {}: GPU output != evalDeclStep output",
                        job.seed
                    );
                    let done = counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if done % 250 == 0 {
                        eprintln!("[phase24] Metal GPU verified {done}/{TOTAL_WORLDS} worlds...");
                    }
                }
            });
        }
    });

    let gpu_verified_count = gpu_verified.load(std::sync::atomic::Ordering::Relaxed);
    eprintln!(
        "[phase24] ALL {TOTAL_WORLDS} worlds 5-way bit-exact parity verified in {:.2}s!",
        t_start.elapsed().as_secs_f64()
    );
    assert_eq!(naga_verified_count, TOTAL_WORLDS);
    assert_eq!(gpu_verified_count, TOTAL_WORLDS);
}

#[test]
fn phase24_law_and_probe_noninterference_e2e() {
    let src = r#"
world LawProbeCheck {
  index Cell = fin(4);
  index Edge = neighbors(Cell, radius: 1);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  dynamics diffuse @fast (locality: 1, rewind: landauer) {
    for (u, v): Edge {
      let q = (prev heat[u] - prev heat[v]) >> 1;
      flux heat[u -> v] = q;
    }
  }
  law conserved { reduce(+, 0, for c: Cell => heat[c]) == 42; }
  probe total_heat { reduce(+, 0, for c: Cell => heat[c]); }
}
"#;
    let dir = std::env::temp_dir().join(format!("wrela_phase24_law_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src_path = dir.join("LawProbeCheck.Wrela");
    let wasm_path = dir.join("LawProbeCheck.wasm");
    std::fs::write(&src_path, src).unwrap();

    // Seed state: tick=0, heat[0]=30, heat[1]=12, heat[2]=0, heat[3]=0 (sum == 42)
    let mut st = vec![0u8; 64];
    st[4..8].copy_from_slice(&30i32.to_le_bytes());
    st[8..12].copy_from_slice(&12i32.to_le_bytes());
    let st_hex = hex_encode(&st);

    // Check law_conserved via Lean oracle
    let out_law = Command::new(oracle_bin())
        .args([
            "lower-decl",
            "--source",
            src_path.to_str().unwrap(),
            "--emit-wasm",
            wasm_path.to_str().unwrap(),
            "--eval-state",
            &st_hex,
            "--eval-fn",
            "law_conserved",
        ])
        .output()
        .unwrap();
    assert!(out_law.status.success());
    let v_law: serde_json::Value =
        serde_json::from_str(String::from_utf8(out_law.stdout).unwrap().trim()).unwrap();
    assert_eq!(v_law["ok"], true);
    assert_eq!(v_law["nonInterfering"], true);
    assert_eq!(v_law["ret"], 1, "law_conserved must evaluate to 1 (true)");

    // Check probe_total_heat via Lean oracle
    let out_probe = Command::new(oracle_bin())
        .args([
            "lower-decl",
            "--source",
            src_path.to_str().unwrap(),
            "--eval-state",
            &st_hex,
            "--eval-fn",
            "probe_total_heat",
        ])
        .output()
        .unwrap();
    assert!(out_probe.status.success());
    let v_probe: serde_json::Value =
        serde_json::from_str(String::from_utf8(out_probe.stdout).unwrap().trim()).unwrap();
    assert_eq!(v_probe["ok"], true);
    assert_eq!(v_probe["nonInterfering"], true);
    assert_eq!(v_probe["ret"], 42, "probe_total_heat must return 42");

    // Cross-check on Wasmtime
    let layout = layout_from_json(&v_law["layout"]);
    let wasm = std::fs::read(&wasm_path).unwrap();
    let host = WrelaHost::with_layout(layout).unwrap();
    let module = host.compile(&wasm).unwrap();
    let mut inst = module.instantiate_with_layout(layout).unwrap();
    inst.load_buffers(&st, &vec![0u8; layout.input_bytes])
        .unwrap();
    let h0 = inst.state_hash();
    let o0 = inst.output().to_vec();
    let r_law = inst.call_zero_args("law_conserved", 1_000_000).unwrap();
    assert_eq!(r_law.return_val, Some(wrela_host::ReturnVal::I32(1)));
    assert_eq!(inst.state_hash(), h0);
    assert_eq!(inst.output(), o0.as_slice());
    let r_probe = inst.call_zero_args("probe_total_heat", 1_000_000).unwrap();
    assert_eq!(r_probe.return_val, Some(wrela_host::ReturnVal::I32(42)));
    assert_eq!(inst.state_hash(), h0);
    assert_eq!(inst.output(), o0.as_slice());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase24_invalid_worlds_rejected_by_lower_decl() {
    let cases = [
        (
            "bad_index",
            r#"
world BadIdx {
  index Cell = fin(4);
  index Agent = fin(2);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for a: Agent { let x = heat[a]; }
  }
}
"#,
            Some("index-bounds"),
        ),
        (
            "bad_shear",
            r#"
world BadShear {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 1;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell { shear heat[c] += heat[c]; }
  }
}
"#,
            Some("shear-bijective"),
        ),
        (
            "bad_flux_live",
            r#"
world BadFlux {
  index Cell = fin(4);
  index Edge = neighbors(Cell, radius: 1);
  clock fast = @1x;
  field heat[Cell] : i32 = 10;
  dynamics d @fast (locality: 1, rewind: landauer) {
    for (u, v): Edge {
      flux heat[u -> v] = (heat[u] - heat[v]) >> 1;
    }
  }
}
"#,
            Some("flux-conserving"),
        ),
        (
            "bad_clock",
            r#"
world BadClk {
  index Cell = fin(4);
  clock fast = @1x;
  clock slow = @4x;
  field heat[Cell] : i32 = 0;
  field trace[Cell] : i32 = 0;
  dynamics d1 @fast (locality: 0, rewind: landauer) {
    for c: Cell { shear heat[c] += 1; }
  }
  dynamics d2 @slow (locality: 0, rewind: landauer) {
    for c: Cell { shear trace[c] += heat[c]; }
  }
}
"#,
            Some("clocks"),
        ),
        (
            "unresolved_call",
            r#"
world BadCall {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell { let x = missing_fn(heat[c]); }
  }
}
"#,
            None,
        ),
        (
            "undeclared_free_var",
            r#"
world BadFree {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    for c: Cell { let x = ghost_var + 1; }
  }
}
"#,
            None,
        ),
        (
            "reserved_temp_name",
            r#"
world BadReserved {
  index Cell = fin(4);
  clock fast = @1x;
  field heat[Cell] : i32 = 0;
  dynamics d @fast (locality: 0, rewind: landauer) {
    let __tick = 7;
  }
}
"#,
            None,
        ),
    ];

    let dir = std::env::temp_dir().join(format!("wrela_phase24_bad_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for (name, src, expected_fail) in cases {
        let p = dir.join(format!("{name}.Wrela"));
        std::fs::write(&p, src).unwrap();
        let out = Command::new(oracle_bin())
            .args(["lower-decl", "--source", p.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            !out.status.success(),
            "case {name} must be rejected by lower-decl"
        );
        let v: serde_json::Value =
            serde_json::from_str(String::from_utf8(out.stdout).unwrap().trim()).unwrap();
        assert_eq!(v["ok"], false, "case {name}: {v}");
        if let Some(exp) = expected_fail {
            assert_eq!(
                v["firstFailure"], exp,
                "case {name}: wrong failure reason: {v}"
            );
        }
    }

    // Also verify CLI strictly rejects malformed --eval-state hex and --fuel (no silent fallback!)
    let valid_p = dir.join("ValidHexTest.Wrela");
    std::fs::write(
        &valid_p,
        "world OkW { index Cell = fin(2); clock fast = @1x; field heat[Cell] : i32 = 0; dynamics d @fast (locality: 0, rewind: landauer) { for c: Cell { shear heat[c] += 1; } } }\n",
    )
    .unwrap();
    let bad_hex = Command::new(oracle_bin())
        .args([
            "lower-decl",
            "--source",
            valid_p.to_str().unwrap(),
            "--eval-state",
            "ZZZZ",
        ])
        .output()
        .unwrap();
    assert!(!bad_hex.status.success(), "malformed --eval-state hex must fail");
    let v_hex: serde_json::Value =
        serde_json::from_str(String::from_utf8(bad_hex.stdout).unwrap().trim()).unwrap();
    assert_eq!(v_hex["ok"], false);
    assert_eq!(v_hex["stage"], "hex");

    let bad_fuel = Command::new(oracle_bin())
        .args([
            "lower-decl",
            "--source",
            valid_p.to_str().unwrap(),
            "--fuel",
            "not_a_number",
        ])
        .output()
        .unwrap();
    assert!(!bad_fuel.status.success(), "malformed --fuel must fail");
    let v_fuel: serde_json::Value =
        serde_json::from_str(String::from_utf8(bad_fuel.stdout).unwrap().trim()).unwrap();
    assert_eq!(v_fuel["ok"], false);
    assert_eq!(v_fuel["stage"], "fuel");

    let _ = std::fs::remove_dir_all(&dir);
}
