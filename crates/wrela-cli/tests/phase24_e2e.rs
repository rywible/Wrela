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
/// indices (`fin`, `morton3d`, `neighbors`), pools, multi-rate clocks, fields,
/// entities, channels, shapes, cortices, steps, reversible `shear`, conserving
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
    let use_slow = rng.next_u64() % 2 == 0;
    let use_delay = rng.next_u64() % 3 == 0;
    let use_flux = rng.next_u64() % 5 != 0;
    let use_channels = rng.next_u64() % 2 == 0;
    let use_pool_ops = rng.next_u64() % 3 == 0;
    let use_shape = rng.next_u64() % 2 == 0;
    let use_cortex = rng.next_u64() % 2 == 0;
    let use_xor_shear = rng.next_u64() % 2 == 0;

    let mut s = String::new();
    s.push_str(&format!("world RandWorld{seed} {{\n"));
    s.push_str(&format!("  {cell_decl}\n"));
    s.push_str("  index Edge = neighbors(Cell, radius: 1);\n");
    s.push_str(&format!("  index Agent = fin({agent_n});\n"));
    s.push_str(&format!("  pool Items = active(max: {pool_cap});\n"));
    s.push_str("  clock fast = @1x;\n");
    if use_slow {
        s.push_str("  clock slow = @4x;\n");
    }
    if use_delay {
        s.push_str(&format!("  clock late = delay {};\n", rng.range(1, 3)));
    }
    s.push_str("  field heat[Cell] : i32 = 0;\n");
    if use_slow {
        s.push_str("  field trace[Cell] : i32 = 0;\n");
    }
    if use_delay {
        s.push_str("  field bonus[Cell] : i32 = 0;\n");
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

    // Fast dynamics block
    let dv = rng.range(1, 15);
    let mask_k = rng.range(1, 31);
    let shift_k = rng.range(1, 3);
    s.push_str("  dynamics phys @fast (locality: 1, rewind: landauer) {\n");
    if use_channels {
        s.push_str("    pop inp = cmd;\n");
    }
    s.push_str("    for a: Agent {\n");
    if use_xor_shear {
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

    if use_slow {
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

    let wasm_bytes = std::fs::read(&wasm_path).unwrap();
    let wgsl_text = std::fs::read_to_string(&wgsl_path).unwrap();
    assert_eq!(&wasm_bytes[..4], b"\x00asm");

    // 1. Validate SimWorld AuditWGSL through naga zero-float AST audit
    let audit = validate_wgsl_zero_float(&wgsl_text).expect("naga zero-float audit on SimWorld");
    assert!(audit.zero_float_certified);

    // 2. Execute SimWorld on Wasmtime (wrela-host) for 2 ticks
    let host = WrelaHost::with_layout(layout).expect("init WrelaHost with SimWorld layout");
    let module = host.compile(&wasm_bytes).expect("compile SimWorld AuditWasm");
    let mut inst = module
        .instantiate_with_layout(layout)
        .expect("instantiate SimWorld");

    let mut init_state = vec![0u8; layout.state_bytes];
    // Seed initial heat[0] = 1000, heat[1] = 200 (tick = 0 at offset 0..4)
    init_state[4..8].copy_from_slice(&1000i32.to_le_bytes());
    init_state[8..12].copy_from_slice(&200i32.to_le_bytes());
    let init_input = vec![0u8; layout.input_bytes];
    let initial_table = inst.table().to_vec();

    inst.load_buffers(&init_state, &init_input).unwrap();
    let hash_before = inst.state_hash();

    let mut wasm_ret = 0u32;
    for _ in 0..2 {
        let r = inst.call_zero_args("step_world", 2_000_000_000).unwrap();
        wasm_ret = r.return_val.unwrap().raw_bits() as u32;
    }
    let wasm_hash = inst.state_hash();
    let wasm_output = inst.output().to_vec();
    assert_eq!(wasm_ret, 2, "SimWorld tick counter must advance to 2");
    assert_ne!(wasm_hash, hash_before, "SimWorld stateHash must change");

    // 3. Verify lowered `law_energy_closed` and `law_colony_truth` are strictly non-interfering
    for law_fn in ["law_energy_closed", "law_colony_truth"] {
        let h0 = inst.state_hash();
        let o0 = inst.output().to_vec();
        inst.call_zero_args(law_fn, 500_000_000)
            .unwrap_or_else(|e| panic!("call {law_fn} failed: {e}"));
        assert_eq!(
            inst.state_hash(),
            h0,
            "{law_fn} must not modify stateHash"
        );
        assert_eq!(inst.output(), o0.as_slice(), "{law_fn} must not modify output");
    }
    // Verify auxiliary lowered functions exist and run cleanly
    inst.call_zero_args("shape_room", 1_000_000).unwrap();
    inst.call_zero_args("step_accel", 1_000_000).unwrap();
    inst.call_zero_args("step_run_desk_vm", 1_000_000).unwrap();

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
            "index-bounds",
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
            "shear-bijective",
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
            "flux-conserving",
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
            "clocks",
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
        assert_eq!(
            v["firstFailure"], expected_fail,
            "case {name}: wrong failure reason: {v}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
