use std::{
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Instant,
};
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::{CartridgeManifest, Vec3Fix16, WrelaHost};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleReply, OracleWorker},
    world::World,
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn oracle() -> PathBuf {
    root().join("spec/.lake/build/bin/wrela-oracle")
}
fn worker() -> OracleWorker {
    OracleClient::discover(Some(&oracle()))
        .unwrap()
        .spawn_worker()
        .unwrap()
}
fn inspect(w: &mut OracleWorker, src: &[u8], stage: &str) -> OracleReply {
    let r = w.request(Operation::Inspect, src, stage).unwrap();
    assert!(r.accepted, "{stage}: {}", r.metadata);
    r
}
fn source(n: u32, k: u32, op: &str) -> String {
    format!("world Demo {{ index I = fin({n}); clock fast = @1x; field x[I] : i32 = 1; dynamics update @fast (locality: 0, rewind: landauer) {{ for i: I {{ shear x[i] {op} {k}; }} }} probe total {{ reduce(+, 0, for i: I => x[i]); }} }}")
}

#[test]
fn framing_limits_diagnostics_and_catalog() {
    let rules = Command::new(oracle()).arg("export-rules").output().unwrap();
    assert!(rules.status.success());
    assert_eq!(
        String::from_utf8(rules.stdout).unwrap().trim(),
        wrela_tune::generated_rules::RULE_CATALOG_JSON
    );
    for (header, code) in [(0xffffffffu32, 0), (16 * 1024 * 1024 + 1, 2), (10, 2)] {
        let mut proc = Command::new(oracle())
            .arg("framed-worker")
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        proc.stdin
            .take()
            .unwrap()
            .write_all(&header.to_le_bytes())
            .unwrap();
        assert_eq!(proc.wait().unwrap().code(), Some(code));
    }
    let mut w = worker();
    let bad = b"world Bad {\n  field x[Missing] : i32 = 0;\n}";
    let r = w.request(Operation::Check, bad, "").unwrap();
    assert!(!r.accepted);
    let path = std::env::temp_dir().join(format!("invalid-{}.Wrela", std::process::id()));
    std::fs::write(&path, bad).unwrap();
    let cli = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("check")
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    let err = String::from_utf8(cli.stderr).unwrap();
    assert!(
        !cli.status.success()
            && err.contains("error[")
            && err.contains('^')
            && err.contains("Missing"),
        "{err}"
    );
    let src = source(35, 3, "+=");
    let start = Instant::now();
    for _ in 0..200 {
        assert!(
            w.request(Operation::Check, src.as_bytes(), "")
                .unwrap()
                .accepted
        );
    }
    eprintln!("check {:.1} us", start.elapsed().as_secs_f64() * 5000.);
    let src = include_bytes!("fixtures/phase27/SimWorld.Wrela");
    let cert = wrela_tune::invariant_solver::make_flux_conservation_cert("heat", 6400);
    let opts = format!("energy_closed\n{}", serde_json::to_string(&cert).unwrap());
    let start = Instant::now();
    for _ in 0..200 {
        let r = w.request(Operation::VerifyCert, src, &opts).unwrap();
        assert!(
            r.accepted && r.metadata["accepted"] == true,
            "{}",
            r.metadata
        );
    }
    eprintln!(
        "verify_cert {:.1} us",
        start.elapsed().as_secs_f64() * 5000.
    );
}

#[test]
fn emitted_wasm_and_metal_match_reference() {
    let ctx = GpuContext::acquire().expect("GPU for V2 dispatch");
    let mut worker = worker();
    let mut seed = 0xf61acd93u32;
    let random = (0..500).map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (
            1 + (seed >> 16) % 96,
            1 + (seed >> 4) % 4096,
            if seed & 1 == 0 { "+=" } else { "^=" },
        )
    });
    for (id, (n, k, op)) in [
        (1, 17, "+="),
        (4, 9, "^="),
        (35, 3, "+="),
        (257, 7, "^="),
        (515, 13, "+="),
    ]
    .into_iter()
    .chain(random)
    .enumerate()
    {
        let src = source(n, k, op);
        let src = src.as_bytes();
        let abi = inspect(&mut worker, src, "abi").metadata;
        let wasm = inspect(&mut worker, src, "wasm");
        let shader = inspect(&mut worker, src, "wgsl");
        assert_eq!(wasm.metadata["audit"], true);
        let manifest = || CartridgeManifest::parse(&abi).unwrap();
        let mut bad = abi.clone();
        bad["columns"][0]["name"] = "field.wrong".into();
        assert!(CartridgeManifest::parse(&bad)
            .unwrap()
            .verify(&wasm.artifact, &wasm.metadata)
            .is_err());
        assert!(manifest()
            .verify(&wasm.artifact[1..], &wasm.metadata)
            .is_err());
        let host = WrelaHost::with_layout(manifest().layout().into()).unwrap();
        let mut cpu = host
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
            .unwrap();
        let gpu = WrelaGpuSession::new(
            ctx.clone(),
            std::str::from_utf8(&shader.artifact).unwrap(),
            &shader.metadata,
            manifest(),
        )
        .unwrap();
        let paired = inspect(&mut worker, src, "sram");
        assert_eq!(paired.metadata["stepsPerDispatch"], 2);
        let tile = WrelaGpuSession::new(
            ctx.clone(),
            std::str::from_utf8(&paired.artifact).unwrap(),
            &paired.metadata,
            manifest(),
        )
        .unwrap();
        let mut world = World::load(&mut worker, src).unwrap();
        cpu.state_mut().copy_from_slice(world.state());
        gpu.write_state(world.state()).unwrap();
        tile.write_state(world.state()).unwrap();
        for step in 1..=4 {
            world.cross_check(1).unwrap();
            cpu.step_v2(1_000_000).unwrap();
            gpu.run(1);
            let paired_state = if step % 2 == 1 {
                tile.run(1);
                tile.read_midpoint().unwrap()
            } else {
                tile.read_state().unwrap()
            };
            assert!(cpu.state() == world.state(), "Wasm {id} step {step}");
            assert!(
                gpu.read_state().unwrap() == world.state(),
                "GPU {id} step {step}"
            );
            assert!(paired_state == world.state(), "SRAM {id} step {step}");
            if step == 3 {
                let expected = if op == "+=" { 1 + 3 * k } else { 1 ^ k };
                assert_eq!(world.read_probe("total").unwrap(), n * expected);
            }
        }
        assert_eq!(tile.read_output().unwrap(), world.output());
        assert_eq!(tile.read_input().unwrap(), world.input());
        let expected = if op == "+=" { 1 + 4 * k } else { 1 };
        assert_eq!(world.read_probe("total").unwrap(), n * expected);
        assert_eq!(
            cpu.read_field::<i32>("x", n as usize - 1).unwrap(),
            expected as i32
        );
        assert_eq!(
            gpu.read_field::<i32>("field.x", 0).unwrap(),
            expected as i32
        );
        assert!(cpu.read_field::<u32>("x", 0).is_err());
        assert!(cpu.read_field::<i32>("x", n as usize).is_err());
        assert!(cpu.state() == world.state(), "Wasm mismatch for n={n}");
        assert!(
            gpu.read_state().unwrap() == world.state(),
            "GPU mismatch for n={n}"
        );
        assert_eq!(cpu.output(), world.output());
        assert_eq!(gpu.read_output().unwrap(), world.output());
        if id >= 5 {
            continue;
        }
        assert_eq!(cpu.read_probe("total", &mut world).unwrap(), n * expected);
        assert_eq!(gpu.read_probe("total", &mut world).unwrap(), n * expected);
        assert!(cpu.read_probe("unknown", &mut world).is_err());
        eprintln!(
            "{} {n} {op} {k} hash={:016x}",
            ctx.info.name,
            cpu.state_hash()
        );
    }
}

#[test]
fn named_fields_channels_and_stages() {
    let mut w = worker();
    let path = root().join("cartridges/showcase/SimWorld.Wrela");
    let sim = w
        .link_file(&path, &std::fs::read(&path).unwrap())
        .unwrap()
        .artifact;
    let abi = inspect(&mut w, &sim, "abi");
    let m = wrela_web::CartridgeManifest::parse(&abi.metadata).unwrap();
    assert_eq!(m.probe_type("total_pos").unwrap(), "fix16");
    let mut input = vec![0; m.layout().input_bytes];
    assert!(m.push_channel(&mut input, "threshold_in", &[1]).is_err());
    assert!(m.push_channel(&mut input, "telemetry", &[0; 8]).is_err());
    for _ in 0..8 {
        assert!(m
            .push_channel(&mut input, "threshold_in", &[1, 0, 0, 0, 3, 0, 0, 0])
            .unwrap());
    }
    assert!(!m.push_channel(&mut input, "threshold_in", &[0; 8]).unwrap());
    let state = vec![0; m.layout().state_bytes];
    assert_eq!(
        m.read_field::<Vec3Fix16>(&state, "body.pos", 0).unwrap(),
        Vec3Fix16([0; 3])
    );
    assert_eq!(
        m.read_field::<[u32; 128]>(&state, "role", 7).unwrap(),
        [0; 128]
    );
    assert!(m.read_field::<[u32; 128]>(&state, "role", 8).is_err());
    assert_eq!(
        m.read_field::<wrela_host::abi::Q15>(&state, "Cortex__sensory", 3)
            .unwrap()
            .0,
        0
    );
    assert!(m.read_field::<i16>(&state, "Cortex__sensory", 3).is_err());
    for dir in ["bench_v2", "showcase"] {
        for file in std::fs::read_dir(root().join("cartridges").join(dir)).unwrap() {
            let file = file.unwrap().path();
            if file.extension().is_none_or(|s| s != "Wrela") {
                continue;
            }
            let linked = w.link_file(&file, &std::fs::read(&file).unwrap()).unwrap();
            assert!(linked.accepted, "{}: {}", file.display(), linked.metadata);
            if linked.metadata.get("modules").is_some() {
                assert!(
                    matches!(
                        linked.metadata["modules"][0].as_str(),
                        Some("AgentMindV2" | "BranchBank")
                    ),
                    "unexpected module-only file {}: {}",
                    file.display(),
                    linked.metadata
                );
                continue;
            }
            let src = linked.artifact;
            let path = std::env::temp_dir().join(format!("closed-{}.Wrela", std::process::id()));
            std::fs::write(&path, &src).unwrap();
            for stage in [
                "elab", "abi", "par", "observe", "laws", "ssa", "wasm", "wgsl",
            ] {
                let r = inspect(&mut w, &src, stage);
                if matches!(stage, "abi" | "wasm" | "wgsl") {
                    let out = path.with_extension("artifact");
                    let mut cli = Command::new(oracle());
                    cli.args(["inspect", "--stage", stage, "--source"])
                        .arg(&path);
                    if !r.artifact.is_empty() {
                        cli.arg("--out").arg(&out);
                    }
                    let cli = cli.output().unwrap();
                    assert!(cli.status.success());
                    assert_eq!(
                        serde_json::from_slice::<serde_json::Value>(&cli.stdout).unwrap(),
                        r.metadata
                    );
                    if !r.artifact.is_empty() {
                        assert_eq!(std::fs::read(&out).unwrap(), r.artifact);
                        std::fs::remove_file(out).unwrap();
                    }
                }
                if stage == "abi" {
                    CartridgeManifest::parse(&r.metadata).unwrap();
                }
                if matches!(stage, "wasm" | "wgsl") {
                    assert_eq!(r.metadata["exactLowering"], !r.artifact.is_empty());
                }
            }
            std::fs::remove_file(path).unwrap();
        }
    }
}

#[test]
fn worker_matches_one_shot_on_500_worlds() {
    let mut worker = worker();
    let dir = std::env::temp_dir().join(format!("worker-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("source.Wrela");
    let out = dir.join("out");
    let mut seed = 123u32;
    for _ in 0..500 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let src = source(
            1 + (seed >> 12) % 4096,
            1 + (seed >> 4) % 1024,
            if seed & 1 == 0 { "+=" } else { "^=" },
        );
        std::fs::write(&path, &src).unwrap();
        for stage in ["abi", "wasm", "wgsl"] {
            let r = inspect(&mut worker, src.as_bytes(), stage);
            let cli = Command::new(oracle())
                .args(["inspect", "--stage", stage, "--source"])
                .arg(&path)
                .arg("--out")
                .arg(&out)
                .output()
                .unwrap();
            assert!(
                cli.status.success(),
                "{src}: {}",
                String::from_utf8_lossy(&cli.stdout)
            );
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&cli.stdout).unwrap(),
                r.metadata
            );
            assert_eq!(std::fs::read(&out).unwrap(), r.artifact);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn contract_build_v2_protects_linked_inputs_before_writing_any_artifact() {
    let dir = std::env::temp_dir().join(format!("wrela-output-guard-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let scene = dir.join("scene");
    std::fs::create_dir_all(scene.join("std")).unwrap();
    std::fs::create_dir(dir.join("std")).unwrap();
    let src = scene.join("Demo.Wrela");
    let mid = scene.join("mid.Wrela");
    let leaf = dir.join("std/leaf.Wrela");
    let shadow = scene.join("std/leaf.Wrela");
    let world = format!("import \"mid.Wrela\" as M;\n{}", source(35, 3, "+="));
    let middle = "import \"std/leaf.Wrela\" as L;\nmodule Mid { step f() -> i32 { L__k() } }";
    let inner = "module Leaf { step k() -> i32 { 3 } }";
    std::fs::write(&src, &world).unwrap();
    std::fs::write(&mid, middle).unwrap();
    std::fs::write(&leaf, inner).unwrap();
    let wasm = dir.join("Demo.wasm");
    let shader = dir.join("Demo.wgsl");
    let state = wasm.with_extension("state");
    let manifest = wasm.with_extension("manifest.json");
    std::fs::write(&wasm, b"last good build").unwrap();

    let build = |wgsl: &Path| {
        Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("build")
            .arg(&src)
            .args(["--target", "v2", "--out"])
            .arg(&wasm)
            .arg("--wgsl-out")
            .arg(wgsl)
            .arg("--oracle")
            .arg(oracle())
            .output()
            .unwrap()
    };
    let reject = |wgsl: &Path| {
        let run = build(wgsl);
        let err = String::from_utf8_lossy(&run.stderr);
        assert!(!run.status.success() && err.contains("must be distinct"), "{err}");
        assert_eq!(std::fs::read_to_string(&src).unwrap(), world);
        assert_eq!(std::fs::read_to_string(&mid).unwrap(), middle);
        assert_eq!(std::fs::read_to_string(&leaf).unwrap(), inner);
        assert!(!shadow.exists() && !shader.exists());
        assert_eq!(std::fs::read(&wasm).unwrap(), b"last good build");
    };
    for output in [&src, &mid, &leaf, &shadow, &wasm] {
        reject(output);
    }
    assert!(!state.exists() && !manifest.exists());
    #[cfg(unix)]
    {
        std::fs::hard_link(&leaf, &state).unwrap();
        reject(&shader);
        std::fs::remove_file(&state).unwrap();
        std::os::unix::fs::symlink(&mid, &manifest).unwrap();
        reject(&shader);
        std::fs::remove_file(&manifest).unwrap();
    }

    // Positive control: the same dependency graph is buildable with disjoint outputs.
    let run = build(&shader);
    assert!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    assert!(std::fs::read(&wasm).unwrap().starts_with(b"\0asm"));
    for artifact in [&shader, &state, &manifest] {
        assert!(artifact.metadata().unwrap().len() > 0);
    }
    assert_eq!(std::fs::read_to_string(&mid).unwrap(), middle);
    assert_eq!(std::fs::read_to_string(&leaf).unwrap(), inner);
    assert!(!shadow.exists());
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn browser_loads_v2_build_and_rejects_mismatches() {
    let dir = std::env::temp_dir().join(format!("browser-v2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("Demo.Wrela");
    std::fs::write(&src, source(35, 3, "+=")).unwrap();
    let collision = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("run")
        .arg(&src)
        .arg("--out")
        .arg(&src)
        .output()
        .unwrap();
    assert!(!collision.status.success());
    assert_eq!(std::fs::read_to_string(&src).unwrap(), source(35, 3, "+="));
    let status = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("build")
        .arg(&src)
        .args(["--target", "v2"])
        .output()
        .unwrap();
    assert!(
        status.status.success(),
        "{}",
        String::from_utf8_lossy(&status.stderr)
    );
    std::fs::write(dir.join("worker.mjs"), wrela_web::BOOTSTRAP_WORKER_JS).unwrap();
    let script = r#"
        import { readFileSync as read } from 'node:fs';
        import assert from 'node:assert/strict';
        import { instantiateV2, fnv1a64 } from './worker.mjs';
        const manifest = read('Demo.manifest.json', 'utf8');
        const wasm = read('Demo.wasm');
        const state = read('Demo.state');
        const world = await instantiateV2(manifest, wasm, state);
        assert.equal(world.readField('x', 34), 1);
        for (let i = 0; i < 3; ++i) world.tick();
        assert.equal(world.readField('field.x', 34), 10);
        assert.throws(() => world.readField('x', 35));
        assert.throws(() => world.pushChannel('missing', []));
        await assert.rejects(instantiateV2(manifest.replace('field.x', 'field.y'), wasm, state));
        await assert.rejects(instantiateV2(manifest, wasm.slice(1), state));
        console.log(fnv1a64(world.state()).toString());
    "#;
    let node = Command::new("node")
        .current_dir(&dir)
        .args(["--input-type=module", "-e", script])
        .output()
        .unwrap();
    assert!(
        node.status.success(),
        "{}",
        String::from_utf8_lossy(&node.stderr)
    );
    let mut worker = worker();
    let bytes = std::fs::read(src).unwrap();
    let mut world = World::load(&mut worker, &bytes).unwrap();
    assert_eq!(
        String::from_utf8(node.stdout).unwrap().trim(),
        world.run(3).unwrap()["stateHash"].to_string()
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn observe_pipe_matches_metal_pixels_and_frame_hash() {
    let ctx = GpuContext::acquire().unwrap();
    let mut w = worker();
    for (file, shape, width, height) in [
        ("bench_v2/sdf_raymarch3d.Wrela", "scene", 35, 23),
        ("showcase/SimWorld.Wrela", "room", 16, 16),
        ("showcase/EmbodiedWorld.Wrela", "terrain", 64, 64),
    ] {
        let path = root().join("cartridges").join(file);
        let linked = w.link_file(&path, &std::fs::read(&path).unwrap()).unwrap();
        assert!(linked.accepted);
        let src = &linked.artifact;
        let opts = format!("{shape}\n{width}\n{height}");
        let reference = w
            .request(Operation::Scanout, src, &format!("{opts}\nreference"))
            .unwrap();
        assert!(reference.accepted, "{}", reference.metadata);
        let shader = w
            .request(Operation::Scanout, src, &format!("{opts}\nwgsl"))
            .unwrap();
        assert!(shader.accepted, "{}", shader.metadata);
        let pipeline =
            wrela_gpu::Scanout::new(ctx.clone(), &shader.artifact, &shader.metadata).unwrap();
        pipeline.render(None).unwrap();
        let rgb = pipeline.read_rgb().unwrap();
        assert_eq!(rgb.len(), width * height * 3);
        assert_eq!(rgb.len(), reference.artifact.len());
        assert_eq!(
            rgb.iter()
                .zip(&reference.artifact)
                .position(|(a, b)| a != b),
            None,
            "{file}"
        );
        let hash = wrela_host::fnv1a_64(&rgb);
        assert_eq!(hash, reference.metadata["frameHash"].as_u64().unwrap());
        assert_eq!(reference.metadata["parIRExecuted"], true);
        assert_eq!(reference.metadata["parIRPayloadHash"], hash);
        assert!(reference.metadata["stateHash"].is_u64());
        eprintln!(
            "{} {file} {width}x{height} frameHash={hash:016x}",
            ctx.info.name
        );
        assert!(
            !w.request(Operation::Scanout, src, "missing\n16\n16\nwgsl")
                .unwrap()
                .accepted
        );
        if shape == "terrain" {
            let shader = w
                .request(Operation::Scanout, src, "terrain\n3840\n2160\nwgsl")
                .unwrap();
            let pipeline =
                wrela_gpu::Scanout::new(ctx.clone(), &shader.artifact, &shader.metadata).unwrap();
            pipeline.render(None).unwrap();
            let rgb = pipeline.read_rgb().unwrap();
            assert_eq!(rgb.len(), 3840 * 2160 * 3);
            eprintln!(
                "Metal 3840x2160 terrain frameHash={:016x}",
                wrela_host::fnv1a_64(&rgb)
            );
        }
    }
}

#[test]
fn typed_world_continuation_preserves_output_and_matches_par_ir() {
    let mut worker = worker();
    let path = root().join("cartridges/showcase/SimWorld.Wrela");
    let src = worker
        .link_file(&path, &std::fs::read(&path).unwrap())
        .unwrap()
        .artifact;
    let mut split = World::load(&mut worker, &src).unwrap();
    let first = split.run(1).unwrap();
    assert_eq!(first["lawMonitor"]["colony_truth"]["samples"], 1);
    let one = split.output().to_vec();
    split.run(0).unwrap();
    assert_eq!(one, split.output());
    let second = split.run(1).unwrap();
    assert_eq!(second["lawMonitor"]["colony_truth"]["samples"], 0);
    assert_ne!(one, split.output());
    let state = split.state().to_vec();
    let output = split.output().to_vec();
    let mut whole = World::load(&mut worker, &src).unwrap();
    let r = whole.check_par(2).unwrap();
    assert!(!r["referenceKernels"].as_array().unwrap().is_empty());
    assert_eq!(r["laws"]["colony_truth"], true);
    assert_eq!(r["laws"]["energy_closed"], true);
    assert!(whole.state() == state);
    assert!(whole.output() == output);
}

#[test]
fn hardware_cli_preserves_word_boundaries() {
    let dir = std::env::temp_dir().join(format!("words-v2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("Words.Wrela");
    let output = dir.join("words.state");
    for (ty, operand, expected) in [
        ("i32", "-3", (-8i32) as u32),
        ("i32", "-2147483648", 0x8000_0001),
        ("u32", "4294967295", 0xffff_fffe),
    ] {
        let src = format!("world Words {{ index I = fin(35); clock fast = @1x; field x[I] : {ty} = 1; dynamics update @fast (locality: 0, rewind: landauer) {{ for i: I {{ shear x[i] += {operand}; }} }} }}");
        std::fs::write(&path, &src).unwrap();
        let cmd = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&path)
            .args(["--ticks", "3", "--verify", "hardware", "--out"])
            .arg(&output)
            .output()
            .unwrap();
        assert!(
            cmd.status.success(),
            "{src} {}",
            String::from_utf8_lossy(&cmd.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&cmd.stdout).unwrap();
        assert_eq!(report["verified"].as_array().unwrap().len(), 5);
        let state = std::fs::read(&output).unwrap();
        let abi = inspect(&mut worker(), src.as_bytes(), "abi");
        let m = CartridgeManifest::parse(&abi.metadata).unwrap();
        for i in [0, 34] {
            let actual = if ty == "u32" {
                m.read_field::<u32>(&state, "x", i).unwrap()
            } else {
                m.read_field::<i32>(&state, "x", i).unwrap() as u32
            };
            assert_eq!(actual, expected);
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn contract_sum_law_depends_on_the_expression_initializer_and_transition() {
    let mut w = worker();
    let src = include_str!("../../../cartridges/examples/Transfer.Wrela");
    let evidence = inspect(&mut w, src.as_bytes(), "laws").metadata;
    assert_eq!(evidence["laws"][1]["name"], "dye_closed");
    assert_eq!(evidence["laws"][1]["proved"], true);
    let component = |w: &mut OracleWorker, text: &str| {
        inspect(w, text.as_bytes(), "laws").metadata["laws"][0]["modularTransferComponent"]
            .as_bool()
            .unwrap()
    };
    assert!(component(&mut w, src));
    assert!(!component(&mut w, &src.replace("100;", "101;")));
    assert!(!component(&mut w, &src.replace("= 20;", "= 21;")));
    assert!(!component(
        &mut w,
        &src.replace(
            "for (u, v): Edge { flux heat[u -> v] = if u < v { 1 } else { 0 }; }",
            "for c: Cell { shear heat[c] += 1; }"
        )
    ));
    let mut proved = |text: &str| {
        let result = inspect(&mut w, text.as_bytes(), "laws").metadata;
        assert_eq!(result["laws"][0]["name"], "closed");
        result["laws"][0]["proved"].as_bool().unwrap()
    };
    assert!(proved(src));
    assert!(!proved(&src.replace("100;", "101;")));
    assert!(!proved(&src.replace("shear age[c]", "shear heat[c]")));
    assert!(!proved(&src.replace("heat[c]) == 100", "dye[c]) == 100")));
    assert!(!proved(&src.replace("= 20;", "= 21;")));
    assert!(!proved(&src.replace("== 100", "!= 100")));
    assert!(!proved(&src.replace(
        "for (u, v): Edge { flux heat[u -> v] = if u < v { 1 } else { 0 }; }",
        "for c: Cell { shear heat[c] += 1; }"
    )));
    assert!(proved(src));
    let mut world = World::load(&mut w, src.as_bytes()).unwrap();
    assert_eq!(world.read_probe("variation").unwrap(), 2000);
    assert_eq!(world.check_par(1).unwrap()["laws"]["closed"], true);
    assert_eq!(world.read_probe("variation").unwrap(), 2002);
    assert_eq!(world.read_field::<i32>("age", 0).unwrap(), 1);
    assert_eq!(world.read_field::<i32>("dye", 0).unwrap(), 12);
}

#[test]
fn contract_recovered_endpoint_does_not_erase_a_law_violation() {
    let path = std::env::temp_dir().join(format!("blink-{}.Wrela", std::process::id()));
    let src = source(35, 1, "^=").replace("i32 = 1", "i32 = 0").replace(
        "probe total",
        "law stays_zero { reduce(+, 0, for i: I => x[i]) == 0; } probe total",
    );
    let mut w = worker();
    let mut continuation = World::load(&mut w, src.as_bytes()).unwrap();
    assert_eq!(continuation.check_par(1).unwrap()["lawViolation"], true);
    let resumed = continuation.cross_check(1).unwrap();
    assert_eq!(resumed["laws"]["stays_zero"], true);
    assert_eq!(resumed["lawViolation"], true);
    assert_eq!(
        resumed["lawHistory"]["stays_zero"],
        serde_json::json!({"samples":2,"firstFailedStep":1})
    );
    assert_eq!(resumed["lawMonitor"]["stays_zero"]["samples"], 1);
    let idle = continuation.run(0).unwrap();
    assert_eq!(idle["lawViolation"], true);
    assert_eq!(idle["lawHistory"]["stays_zero"]["firstFailedStep"], 1);
    assert_eq!(idle["lawMonitor"]["stays_zero"]["samples"], 0);
    std::fs::write(&path, src).unwrap();
    let run = |ticks, target| {
        Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&path)
            .args(["--ticks", ticks, "--verify", target])
            .output()
            .unwrap()
    };
    assert_eq!(run("0", "par").status.code(), Some(2));
    for mode in ["par", "wasm", "hardware", "tiled"] {
        let r = run("2", mode);
        assert_eq!(
            r.status.code(),
            Some(1),
            "{}",
            String::from_utf8_lossy(&r.stderr)
        );
        let report: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        assert_eq!(report["ok"], false);
        assert_eq!(report["laws"]["stays_zero"], true);
        assert_eq!(report["lawViolation"], true);
        assert_eq!(
            report["lawMonitor"]["stays_zero"],
            serde_json::json!({"samples":2,"firstFailedStep":1})
        );
        assert_eq!(report["checkedSteps"], 2);
    }
    std::fs::remove_file(path).unwrap();
}

// Signed division now has a word lowering. Its fixed-point counterpart
// must still report the exact failing operation on each shared route.
fn division_boundary(
    w: &mut OracleWorker,
    program: &str,
    numerator: &str,
    divisor: u32,
    stages: &[&str],
) {
    let expr = format!("{numerator} / {divisor}");
    assert!(program.contains(&expr));
    let fixed = format!("to_fix16({numerator}) / to_fix16({divisor})");
    let bad = program.replace(&expr, &format!("to_i32({fixed})"));
    for stage in stages {
        let good = inspect(w, program.as_bytes(), stage);
        assert!(!good.artifact.is_empty(), "{stage}: {}", good.metadata);
        let rejected = inspect(w, bad.as_bytes(), stage);
        let d = &rejected.metadata["blocked"];
        assert!(rejected.artifact.is_empty());
        assert_eq!(d["code"], "E9110");
        assert_eq!(d["operation"], "/");
        assert_eq!(d["mode"], "fix16.8");
        assert!(d["reason"].is_string());
        let lo = d["byteStart"].as_u64().unwrap() as usize;
        let hi = d["byteEnd"].as_u64().unwrap() as usize;
        assert_eq!(&bad[lo..hi], fixed);
    }
}

#[test]
fn contract_ordered_columns_round_trip_and_detect_a_wrong_shader() {
    let mut w = worker();
    let ctx = GpuContext::acquire().unwrap();
    let src = include_str!("../../../cartridges/bench_v2/phase31_rev_physics.Wrela");
    let reversed = src.replace(
        "shear vel[i] += accel[i];\n      shear pos[i] += vel[i];",
        "shear pos[i] += vel[i];\n      shear vel[i] += accel[i];",
    );
    for (code, expected) in [(src, [60, 92]), (reversed.as_str(), [48, 68])] {
        let mut world = World::load(&mut w, code.as_bytes()).unwrap();
        for total in expected {
            assert_eq!(world.cross_check(1).unwrap()["rewindChecked"], true);
            assert_eq!(world.read_probe("total_pos").unwrap(), total);
        }
    }
    let negative = source(35, 1, "+=").replace("+= 1;", "+= -1;");
    let ssa = inspect(&mut w, negative.as_bytes(), "ssa").metadata;
    assert_eq!(ssa["simdLoops"], 1);
    assert_eq!(ssa["candidateLoops"], 1);
    assert_eq!(ssa["usedForEmission"], false);
    let divided = src.replace("+= vel[i]", "+= vel[i] / 2");
    division_boundary(&mut w, &divided, "vel[i]", 2, &["wasm"]);

    for n in [1usize, 4, 35, 515] {
        let base = src.replace("fin(4)", &format!("fin({n})"));
        let fused = base.replace(
            "probe total_pos",
            "tune generic { integrate: fuse; } probe total_pos",
        );
        let mut previous = None;
        for (code, count) in [(&base, 2), (&fused, 1)] {
            let code = code.as_bytes();
            let abi = inspect(&mut w, code, "abi").metadata;
            let wasm = inspect(&mut w, code, "wasm");
            let shader = inspect(&mut w, code, "wgsl");
            assert_eq!(wasm.metadata["route"], "orderedColumns");
            assert_eq!(
                inspect(&mut w, code, "par").metadata["referenceKernels"],
                serde_json::json!([])
            );
            assert_eq!(wasm.metadata["wasmModelProof"], true);
            assert_eq!(
                wasm.metadata["wasmTheorem"],
                "WrelaVerify.ExecutionPlan.ordered_wasm"
            );
            let scalar = inspect(&mut w, code, "wasm-scalar");
            assert_eq!(scalar.metadata["baseline"], "scalar");
            assert_eq!(scalar.metadata["route"], "wordRegions");
            assert_eq!(scalar.metadata["simdLoops"], 0);
            assert_eq!(scalar.metadata["audit"], true);
            assert_ne!(wasm.artifact, scalar.artifact);
            assert_eq!(scalar.metadata["wasmModelProof"], false);
            assert!(scalar.metadata["wasmTheorem"].is_null());
            assert_eq!(shader.metadata["wgslExecutionProof"], true);
            assert_eq!(
                shader.metadata["wgslTheorem"],
                "WrelaVerify.ExecutionPlan.ordered_execution"
            );
            let tiled = inspect(&mut w, code, "sram");
            assert_eq!(tiled.metadata["wasmModelProof"], false);
            assert!(tiled.metadata["wasmTheorem"].is_null());
            assert_eq!(tiled.metadata["wgslExecutionProof"], false);
            assert!(tiled.metadata["wgslTheorem"].is_null());
            assert_eq!(shader.metadata["dispatchesBeforeFusion"], 2);
            assert_eq!(shader.metadata["dispatches"], count);
            assert_eq!(wasm.metadata["simdLoops"], if n < 4 { 0 } else { 2 });
            if let Some(bytes) = previous {
                assert_ne!(bytes, shader.artifact);
            }
            previous = Some(shader.artifact.clone());
            let manifest = || CartridgeManifest::parse(&abi).unwrap();
            let layout = manifest().layout();
            let host = WrelaHost::with_layout(layout.into()).unwrap();
            let mut cpu = host
                .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
                .unwrap();
            let mut baseline = host
                .instantiate_cartridge(&scalar.artifact, &scalar.metadata, manifest())
                .unwrap();
            let text = std::str::from_utf8(&shader.artifact).unwrap();
            let gpu =
                WrelaGpuSession::new(ctx.clone(), text, &shader.metadata, manifest()).unwrap();
            let off = abi["columns"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["name"] == "field.accel")
                .unwrap()["off"]
                .as_u64()
                .unwrap() as usize;
            let mut frame = w
                .request_bytes(Operation::RunV2, code, &0u32.to_le_bytes())
                .unwrap()
                .artifact;
            let acceleration = |i: usize| [i32::MAX, i32::MIN, 3, -7, 0][i % 5];
            for i in 0..n {
                frame[off + 4 * i..off + 4 * i + 4].copy_from_slice(&acceleration(i).to_le_bytes());
            }
            let initial = &frame[..layout.state_bytes];
            cpu.state_mut().copy_from_slice(initial);
            baseline.state_mut().copy_from_slice(initial);
            gpu.write_state(initial).unwrap();
            let mut req = 2u32.to_le_bytes().to_vec();
            req.extend_from_slice(&frame);
            let r = w
                .request_bytes(Operation::CrossCheckV2, code, &req)
                .unwrap();
            assert!(r.accepted, "{}", r.metadata);
            assert_eq!(r.metadata["rewindChecked"], true);
            let expected = &r.artifact[..layout.state_bytes];
            for tick in 1..=2 {
                cpu.step_v2(1_000_000).unwrap();
                baseline.step_v2(1_000_000).unwrap();
                assert_eq!(cpu.state(), baseline.state(), "n={n} tick={tick}");
            }
            gpu.run(2);
            assert!(cpu.state() == expected);
            assert!(gpu.read_state().unwrap() == expected);
            for i in 0..n {
                assert_eq!(
                    cpu.read_field::<i32>("pos", i).unwrap(),
                    14i32.wrapping_add(acceleration(i).wrapping_mul(3))
                );
            }
            if count == 1 && n == 35 {
                let wrong = text.replacen("cur +", "cur -", 1);
                assert_ne!(wrong, text);
                let mut metadata = shader.metadata.clone();
                metadata["artifactHash"] = wrela_host::abi::fingerprint(wrong.as_bytes()).into();
                let mutant =
                    WrelaGpuSession::new(ctx.clone(), &wrong, &metadata, manifest()).unwrap();
                mutant.write_state(initial).unwrap();
                mutant.run(2);
                assert!(mutant.read_state().unwrap() != expected);
            }
        }
    }
}

#[test]
fn contract_driven_transport_matches_a_coordinate_stencil_in_every_cell() {
    let mut w = worker();
    let path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let src = w
        .link_file(&path, &std::fs::read(&path).unwrap())
        .unwrap()
        .artifact;
    let abi = inspect(&mut w, &src, "abi").metadata;
    let manifest = CartridgeManifest::parse(&abi).unwrap();
    let mut frame = w
        .request_bytes(Operation::RunV2, &src, &0u32.to_le_bytes())
        .unwrap()
        .artifact;
    let fields = [("heat", 16), ("light", 32), ("sound", 8), ("scent", 4)];
    // Sign changes, a nonzero remainder, and the full signed-word span.
    let value = |i: usize, mean: i32| match i {
        0 => i32::MAX,
        1 => i32::MIN + 2 * mean + 1,
        _ if i % 2 == 0 => mean + 129,
        _ => mean - 129,
    };
    for (name, mean) in fields {
        let column = format!("field.{name}");
        let off = abi["columns"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == column)
            .unwrap()["off"]
            .as_u64()
            .unwrap() as usize;
        for i in 0..64 {
            frame[off + i * 4..off + i * 4 + 4].copy_from_slice(&value(i, mean).to_le_bytes());
        }
    }
    let mut req = 1u32.to_le_bytes().to_vec();
    req.extend_from_slice(&frame);
    let r = w.request_bytes(Operation::CheckParV2, &src, &req).unwrap();
    assert!(r.accepted, "{}", r.metadata);
    assert_eq!(r.metadata["lawViolation"], false);
    let next = &r.artifact[..manifest.layout().state_bytes];
    let direct = w
        .request_bytes(Operation::CrossCheckV2, &src, &req)
        .unwrap();
    assert!(direct.accepted, "{}", direct.metadata);
    assert_eq!(direct.metadata["scheduledParSteps"], 1);
    assert_memory(1, "scheduled frame", &direct.artifact, &r.artifact);
    let wasm = inspect(&mut w, &src, "wasm");
    let host = WrelaHost::with_layout(manifest.layout().into()).unwrap();
    let mut cpu = host
        .instantiate_cartridge(
            &wasm.artifact,
            &wasm.metadata,
            CartridgeManifest::parse(&abi).unwrap(),
        )
        .unwrap();
    let ctx = GpuContext::acquire().unwrap();
    let mut device = |stage| {
        let shader = inspect(&mut w, &src, stage);
        WrelaGpuSession::new(
            ctx.clone(),
            std::str::from_utf8(&shader.artifact).unwrap(),
            &shader.metadata,
            CartridgeManifest::parse(&abi).unwrap(),
        )
        .unwrap()
    };
    let gpu = device("wgsl");
    let tile = device("sram");
    let initial = &frame[..manifest.layout().state_bytes];
    cpu.state_mut().copy_from_slice(initial);
    gpu.write_state(initial).unwrap();
    tile.write_state(initial).unwrap();
    cpu.step_v2(u64::MAX).unwrap();
    gpu.run(1);
    tile.run(1);
    assert_memory(1, "driven Wasmtime", cpu.state(), next);
    assert_memory(1, "driven Metal", &gpu.read_state().unwrap(), next);
    assert_memory(1, "driven midpoint", &tile.read_midpoint().unwrap(), next);
    let mut second = 1u32.to_le_bytes().to_vec();
    second.extend_from_slice(&r.artifact);
    let later = w
        .request_bytes(Operation::CrossCheckV2, &src, &second)
        .unwrap();
    assert!(later.accepted, "{}", later.metadata);
    let expected = &later.artifact[..manifest.layout().state_bytes];
    cpu.step_v2(u64::MAX).unwrap();
    gpu.run(1);
    assert_memory(2, "driven Wasmtime", cpu.state(), expected);
    assert_memory(2, "driven Metal", &gpu.read_state().unwrap(), expected);
    assert_memory(2, "driven pair", &tile.read_state().unwrap(), expected);
    // Decode Morton coordinates independently and visit each unordered pair once.
    let coord = |i: usize, axis: usize| ((i >> axis) & 1) | ((i >> (axis + 2)) & 2);
    for (shift, (name, mean)) in fields.into_iter().enumerate() {
        let initial: Vec<_> = (0..64).map(|i| i64::from(value(i, mean))).collect();
        let mut expected = initial.clone();
        for i in 0..64 {
            for j in 0..i {
                if (0..3).all(|a| coord(i, a).abs_diff(coord(j, a)) <= 1) {
                    let transfer = (initial[i] - initial[j]) / (32 << shift);
                    expected[i] -= transfer;
                    expected[j] += transfer;
                }
            }
        }
        let energy = |v: &[i64]| {
            v.iter()
                .map(|&x| (i128::from(x) - i128::from(mean)).pow(2))
                .sum::<i128>()
        };
        assert!(energy(&expected) < energy(&initial));
        for (i, x) in expected.into_iter().enumerate() {
            assert_eq!(
                manifest.read_field::<i32>(next, name, i).unwrap(),
                i32::try_from(x).unwrap(),
                "{name}[{i}]"
            );
        }
    }
}

#[test]
fn contract_exact_scanout_checks_the_full_scene_range() {
    let ctx = GpuContext::acquire().unwrap();
    let mut w = worker();
    let scene = |body: &str| {
        format!(
            "world Pixel {{
        index I = fin(1); clock fast = @1x; field x[I] : i32 = 1;
        shape ball(p: vec3<fix16>) -> fix16 {{ eval({body}, p); }}
    }}"
        )
    };
    let mut failures = vec![];
    for (x, y, z) in [
        (0, 0, -1024),
        (256, 0, -1024),
        (32768, 0, -1024),
        (65535, 0, -1024),
        (65536, 0, -1024),
        (65537, 0, -1024),
        (65538, 0, -1024),
        (131072, 0, -1024),
        (-65536, 0, -1024),
        (46341, 46341, -1024),
        (65536, 0, 65536),
    ] {
        let code = scene(&format!("sphere(128) @ move({x}, {y}, {z})"));
        let mut render = |mode| {
            w.request(
                Operation::Scanout,
                code.as_bytes(),
                &format!("ball\n1\n1\n{mode}"),
            )
            .unwrap()
        };
        let reference = render("reference");
        let shader = render("wgsl");
        assert!(
            reference.accepted && shader.accepted,
            "{x} {y} {z} {}",
            shader.metadata
        );
        let gpu = wrela_gpu::Scanout::new(ctx.clone(), &shader.artifact, &shader.metadata).unwrap();
        gpu.render(None).unwrap();
        let pixels = gpu.read_rgb().unwrap();
        assert_eq!(
            reference.artifact,
            if x == 0 { [42, 42, 66] } else { [24, 36, 64] }
        );
        if pixels != reference.artifact
            || reference.metadata["frameHash"] != wrela_host::fnv1a_64(&pixels)
        {
            failures.push(((x, y, z), pixels, reference.artifact));
        }
    }
    assert!(failures.is_empty(), "incorrect exact pixels {failures:?}");
    let code = scene("sphere(128) @ move(65536, 0, -1024)");
    for (x, expected) in [(0, [24, 36, 64]), (65536, [42, 42, 66])] {
        let mut render = |mode| {
            w.request(
                Operation::Scanout,
                code.as_bytes(),
                &format!("ball\n1\n1\n{mode}\n{x}\n0\n0"),
            )
            .unwrap()
        };
        let reference = render("reference");
        let shader = render("wgsl");
        let gpu = wrela_gpu::Scanout::new(ctx.clone(), &shader.artifact, &shader.metadata).unwrap();
        gpu.render(None).unwrap();
        let pixels = gpu.read_rgb().unwrap();
        assert_eq!(reference.artifact, expected);
        assert_eq!(pixels, expected);
        assert_eq!(
            reference.metadata["frameHash"],
            wrela_host::fnv1a_64(&pixels)
        );
    }
    for expr in [
        "sphere(128) @ move(-2147483648,0,0)",
        "(sphere(128) @ move(800000,0,0)) @ move(800000,0,0)",
        "sphere(128) @ rotor(150,1,1,1) @ move(500000,0,0)",
        "box(2,2,2) @ rep(2147483647,1,1)",
    ] {
        let r = w
            .request(
                Operation::Scanout,
                scene(expr).as_bytes(),
                "ball\n1\n1\nwgsl",
            )
            .unwrap();
        assert!(
            !r.accepted && r.artifact.is_empty(),
            "unexpected shader for {expr}"
        );
        assert_eq!(r.metadata["code"], "E9101", "{expr} {}", r.metadata);
    }
}

#[test]
fn contract_word_regions_keep_entering_and_current_reads_distinct() {
    let dir = std::env::temp_dir().join(format!("region-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("Novel.Wrela");
    let run = |code: &str, ticks: u32| {
        std::fs::write(&path, code).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&path)
            .args(["--ticks", &ticks.to_string(), "--verify", "hardware"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let result: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(result["hardwareExecuted"], true);
        assert_eq!(result["checkedSteps"], ticks);
        assert_eq!(result["route"], "wordRegions");
        assert_eq!(result["wasmModelProof"], false);
        assert_eq!(result["rewindChecked"], false);
        result
    };
    let code = r#"world Novel {
        index I = fin(35); clock slow = @16x;
        field x[I] : i32 = 1;
        field y[I] : i32 = 3;
        dynamics advance @slow (locality: 0, rewind: landauer) {
            for i: I {
                let increment = if (to_i32(i) & 1) == 0 { 4 } else { -2 };
                shear y[i] += increment;
                shear x[i] += y[i] - prev y[i];
            }
        }
        probe total { reduce(+, 0, for i: I => x[i]); }
    }"#;
    let result = run(code, 17);
    assert_eq!(result["probes"]["total"], 35 + 2 * (18 * 4 - 17 * 2));
    assert_eq!(result["regions"][0]["period"], 16);
    assert!(result["regions"][0]["reused"].as_u64().unwrap() > 0);
    let different = run(&code.replace("prev y[i]", "y[i]"), 17);
    assert_eq!(different["probes"]["total"], 35);
    let transfer = include_str!("../../../cartridges/examples/Transfer.Wrela");
    let grid = transfer
        .replace("fin(5)", "morton2d(2)")
        .replace("== 100;", "== 80;")
        .replace("== 50;", "== 40;");
    let flux = run(&grid, 1);
    assert_eq!(flux["regions"][0]["directedEdges"], 12);
    // Four fully connected Morton cells. A consecutive-edge shortcut gives 1602.
    assert_eq!(
        flux["probes"]["variation"],
        17 * 17 + 19 * 19 + 21 * 21 + 23 * 23
    );
    let big = run(&source(4101, 3, "+="), 1);
    assert_eq!(big["probes"]["total"], 4101 * 4);
    assert_eq!(big["loopBudget"], 4101);
    assert_eq!(big["simdLoops"], 1);
    assert_eq!(result["simdLoops"], 0);
    let vector = code.replace(
        "if (to_i32(i) & 1) == 0 { 4 } else { -2 }",
        "((x[i] * 5) & 255) | 1",
    );
    let two = run(&vector, 17);
    assert_eq!(two["simdLoops"], 1);
    assert_eq!(two["probes"]["total"], 35 * (1 + 5 + 31));
    let fit = include_str!("../../../cartridges/bench_v2/controls/rev_ad_fit.Wrela");
    let spectral = include_str!("../../../cartridges/bench_v2/rev_ad_fit.Wrela");
    let small = spectral.replace("fin(16)", "fin(5)");
    let projected = run(&small, 2);
    assert_eq!(projected["probes"]["loss"], 64740);
    assert_eq!(projected["simdLoops"], 1);
    let fitted = run(fit, 3);
    assert_eq!(fitted["probes"]["loss"], 64);
    assert_eq!(fitted["simdLoops"], 1);
    // Adjacent columns and a scalar tail expose an end-of-strip base error.
    let novel = fit
        .replace("fin(16)", "fin(19)")
        .replace("gain[Sample] : i32 = 2", "gain[Sample] : i32 = 4");
    assert_eq!(run(&novel, 1)["probes"]["loss"], 19 * 100);
    for (program, ticks) in [
        (code, 18),
        (fit, 4),
        (spectral, 4),
        (
            include_str!("../../../cartridges/bench_v2/phase31_rev_physics.Wrela"),
            4,
        ),
    ] {
        std::fs::write(&path, program).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&path)
            .args(["--ticks", &ticks.to_string(), "--verify", "tiled"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let r: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["verified"].as_array().unwrap().len(), 6);
        assert_eq!(r["sram"]["boundariesCompared"], ticks);
    }
    let mut w = worker();
    let divided = code.replace("y[i] - prev y[i]", "if y[i] > 1 { y[i] / 2 } else { 3 }");
    division_boundary(&mut w, &divided, "y[i]", 2, &["wasm", "wgsl"]);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn contract_strict_proofs_reject_empty_and_incomplete_reports() {
    for (file, ok) in [
        ("examples/Transfer.Wrela", true),
        ("examples/Cohort.Wrela", true),
        ("showcase/SimWorld.Wrela", true),
        ("showcase/EmbodiedWorld.Wrela", true),
        ("bench_v2/phase31_rev_physics.Wrela", false),
    ] {
        let r = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("prove")
            .arg(root().join("cartridges").join(file))
            .args(["--v2", "--require-all"])
            .output()
            .unwrap();
        assert_eq!(
            r.status.success(),
            ok,
            "{file} {}",
            String::from_utf8_lossy(&r.stderr)
        );
        assert!(String::from_utf8_lossy(&r.stdout).contains("route=v2"));
    }
    // Keep the incomplete-report control on the same showcase. One wrong
    // role leaves the energy proof intact and invalidates the other law.
    let path = root().join("cartridges/showcase/SimWorld.Wrela");
    let src = std::fs::read_to_string(&path).unwrap();
    let broken = src.replace(
        "role[Agent] : hv4k = 47;",
        "role[Agent] : hv4k = at(0, 47);",
    );
    assert_ne!(src, broken);
    let mut w = worker();
    let linked = w.link_file(&path, broken.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let fixture = std::env::temp_dir().join(format!("cohort-{}.Wrela", std::process::id()));
    std::fs::write(&fixture, &linked.artifact).unwrap();
    let r = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("prove")
        .arg(&fixture)
        .args(["--v2", "--require-all"])
        .output()
        .unwrap();
    std::fs::remove_file(&fixture).unwrap();
    assert_eq!(r.status.code(), Some(1), "{r:?}");
    let text = String::from_utf8(r.stdout).unwrap();
    assert!(
        text.contains("world=SimWorld proved=1/2 route=v2"),
        "{text}"
    );
    assert!(text
        .lines()
        .any(|l| l.contains("energy_closed") && l.contains("PROVED")));
    assert!(text
        .lines()
        .any(|l| l.contains("colony_truth") && l.contains("runtime monitor only")));
    let mut world = World::load(&mut w, &linked.artifact).unwrap();
    let result = world.check_par(2).unwrap();
    assert_eq!(result["lawMonitor"]["colony_truth"]["firstFailedStep"], 1);
    assert_eq!(result["laws"]["colony_truth"], true);
    assert_eq!(result["lawViolation"], true);
    assert_eq!(result["endpointViolation"], false);
    assert_eq!(result["ok"], false);
}

#[test]
fn contract_clocked_refresh_and_snapshot_gather() {
    for (fixture, ticks, name, expected) in [
        ("Held", 6, "total", 150),
        ("Spread", 1, "variation", 248),
        ("Spread", 2, "variation", 1726),
    ] {
        let path = root().join(format!(
            "crates/wrela-cli/tests/fixtures/regions/{fixture}.Wrela"
        ));
        let out = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&path)
            .args(["--verify", "hardware", "--ticks", &ticks.to_string()])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let r: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["hardwareExecuted"], true);
        assert_eq!(r["checkedSteps"], ticks);
        assert_eq!(r["probes"][name], expected);
        if fixture == "Spread" {
            assert_eq!(r["regions"][1]["directedEdges"], 936);
            assert_eq!(r["controlDepth"], 5);
        } else {
            assert_eq!(r["regions"][2]["period"], 4);
        }
    }
    let mut w = worker();
    for bad in [
        include_str!("fixtures/regions/Spread.Wrela").replace("prev heat[u]", "heat[u]"),
        include_str!("fixtures/regions/Held.Wrela").replace("hold(x[i])", "hold(x[i] + 1)"),
    ] {
        for stage in ["wgsl", "wasm"] {
            let r = inspect(&mut w, bad.as_bytes(), stage);
            assert!(r.artifact.is_empty());
            assert_eq!(r.metadata["blocked"]["code"], "E9110");
        }
    }
}

#[test]
fn contract_split_loops_keep_each_storage_version() {
    let code = include_str!("fixtures/regions/Split.Wrela");
    let path = std::env::temp_dir().join(format!("split-{}.Wrela", std::process::id()));
    for (src, sum) in [
        (code.to_owned(), 35 * (7 + 10 + 10 + 13)),
        (code.replace("prev x[j]", "x[j]"), 35 * (10 + 10 + 13 + 13)),
    ] {
        std::fs::write(&path, src).unwrap();
        let run = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&path)
            .args(["--verify", "tiled", "--ticks", "2"])
            .output()
            .unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let r: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(r["sram"]["boundariesCompared"], 2);
        assert_eq!(r["scheduledParSteps"], 2);
        assert_eq!(r["regions"].as_array().unwrap().len(), 1);
        assert_eq!(r["probes"]["sum"], sum);
    }
    let divided = code.replace("prev x[j] + x[j]", "prev x[j] / 3");
    let mut w = worker();
    division_boundary(&mut w, &divided, "prev x[j]", 3, &["wasm", "wgsl", "sram"]);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn contract_rectangular_neighbors_preserve_unique_transfers() {
    let mut w = worker();
    let path = std::env::temp_dir().join(format!("rect-{}.Wrela", std::process::id()));
    // Index 7 is (0,1,2) on 3×4×5 and (1,0) on 5×7. Each distinct
    // neighbor receives two units, even with aliased wrapped offsets.
    for (space, radius, boundary, degree, edges) in [
        ("grid3d(3,4,5)", 1, "clamp", 17, 850),
        ("grid2d(5,7)", 1, "zero", 5, 212),
        ("grid2d(2,11)", 2, "wrap", 9, 198),
        ("fin(129)", 2, "clamp", 4, 510),
    ] {
        let src = include_str!("fixtures/regions/Spread.Wrela")
            .replace("morton3d(4)", space)
            .replace(
                "radius: 1",
                &format!("radius: {radius}, boundary: {boundary}"),
            )
            .replace("locality: 1", &format!("locality: {radius}"));
        std::fs::write(&path, &src).unwrap();
        let out = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&path)
            .args(["--verify", "tiled", "--ticks", "2"])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{space} {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let r: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
        assert_eq!(r["sram"]["boundariesCompared"], 2);
        assert_eq!(r["scheduledParSteps"], 2);
        assert_eq!(r["regions"][1]["directedEdges"], edges);
        let mut world = World::load(&mut w, src.as_bytes()).unwrap();
        world.run(1).unwrap();
        let hot = 64 - 2 * degree;
        assert_eq!(
            world.read_probe("variation").unwrap(),
            hot * hot + 4 * degree
        );
        let bad = src.replace("prev heat[u]", "heat[u]");
        for stage in ["wasm", "wgsl"] {
            let rejected = inspect(&mut w, bad.as_bytes(), stage);
            assert_eq!(rejected.metadata["blocked"]["code"], "E9110");
            assert!(rejected.artifact.is_empty());
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn contract_morton_stencil_artifacts_match_every_cell() {
    let mut w = worker();
    let src = include_bytes!("../../../cartridges/bench_v2/stencil3d_64.Wrela");
    let abi = inspect(&mut w, src, "abi").metadata;
    let manifest = || CartridgeManifest::parse(&abi).unwrap();
    let wasm = inspect(&mut w, src, "wasm");
    let shader = inspect(&mut w, src, "wgsl");
    assert_eq!(shader.metadata["scratchBinding"], 4);
    assert_eq!(wasm.metadata["simdLoops"], 1);
    let host = WrelaHost::with_layout(manifest().layout().into()).unwrap();
    let mut cpu = host
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
        .unwrap();
    let ctx = GpuContext::acquire().unwrap();
    assert!(matches!(
        ctx.info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    ));
    let pair = inspect(&mut w, src, "sram");
    assert_eq!(pair.metadata["enteringBinding"], 5);
    let tile = WrelaGpuSession::new(
        ctx.clone(),
        std::str::from_utf8(&pair.artifact).unwrap(),
        &pair.metadata,
        manifest(),
    )
    .unwrap();
    let gpu = WrelaGpuSession::new(
        ctx,
        std::str::from_utf8(&shader.artifact).unwrap(),
        &shader.metadata,
        manifest(),
    )
    .unwrap();
    let mut state = w
        .request_bytes(Operation::RunV2, src, &0u32.to_le_bytes())
        .unwrap()
        .artifact;
    state.truncate(manifest().layout().state_bytes);
    cpu.state_mut().copy_from_slice(&state);
    gpu.write_state(&state).unwrap();
    tile.write_state(&state).unwrap();
    let off = abi["columns"][0]["off"].as_u64().unwrap() as usize;
    let morton: Vec<usize> = (0..64)
        .map(|v| (0..6).map(|b| ((v >> b) & 1usize) << (3 * b)).sum())
        .collect();
    let mut values = vec![0i32; 64 * 64 * 64];
    let index = |x: usize, y: usize, z: usize| morton[x] + 2 * morton[y] + 4 * morton[z];
    for tick in 1u32..=4 {
        let now = Instant::now();
        cpu.step_v2(u64::MAX).unwrap();
        let wasm_time = now.elapsed();
        let now = Instant::now();
        gpu.run(1);
        let actual = gpu.read_state().unwrap();
        eprintln!(
            "stencil step {tick}, Wasmtime {wasm_time:?}, Metal plus readback {:?}",
            now.elapsed()
        );
        for (i, x) in values.iter_mut().enumerate() {
            *x = x.wrapping_add(if i % 2 == 0 { 64 } else { -64 });
        }
        let entry = values.clone();
        // Cartesian clipped boxes, visit each undirected edge once.
        for z in 0usize..64 {
            for y in 0usize..64 {
                for x in 0usize..64 {
                    let i = index(x, y, z);
                    for c in z.saturating_sub(1)..=(z + 1).min(63) {
                        for b in y.saturating_sub(1)..=(y + 1).min(63) {
                            for a in x.saturating_sub(1)..=(x + 1).min(63) {
                                let j = index(a, b, c);
                                if j >= i {
                                    continue;
                                }
                                let q = (entry[i].wrapping_sub(entry[j]) >> 4)
                                    .wrapping_sub(entry[j].wrapping_sub(entry[i]) >> 4);
                                values[i] = values[i].wrapping_sub(q);
                                values[j] = values[j].wrapping_add(q);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(values.iter().map(|&x| x as i64).sum::<i64>(), 0);
        assert!(values.iter().any(|&x| x != 0));
        state[..4].copy_from_slice(&tick.to_le_bytes());
        for (word, value) in state[off..].chunks_exact_mut(4).zip(&values) {
            word.copy_from_slice(&value.to_le_bytes());
        }
        let paired = if tick % 2 == 1 {
            tile.run(1);
            tile.read_midpoint().unwrap()
        } else {
            tile.read_state().unwrap()
        };
        for (name, data) in [
            ("Wasmtime", cpu.state()),
            ("Metal", actual.as_slice()),
            ("SRAM", paired.as_slice()),
        ] {
            assert_eq!(data.len(), state.len());
            if let Some(i) = data.iter().zip(&state).position(|(a, b)| a != b) {
                panic!(
                    "{name} step {tick}, byte {i} got {} expected {}",
                    data[i], state[i]
                );
            }
        }
    }
}

fn assert_memory(step: u32, label: &str, actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len(), "{label} length at {step}");
    if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
        panic!(
            "{label} step {step} byte {i} got {} expected {}",
            actual[i], expected[i]
        );
    }
}

#[test]
fn contract_contacts_use_current_hit_and_exclude_misses() {
    let mut w = worker();
    let path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let src = std::fs::read_to_string(&path).unwrap();
    let fixture = std::env::temp_dir().join(format!("ray-{}.Wrela", std::process::id()));
    // Box half-depth 24. The body advances one unit after the first observation.
    // At 88 the first sample is excluded and the second is included.
    for (z, depths, counts) in [
        (-128, [-1, -1], [0, 0]),
        (24, [0, 0], [1, 2]),
        (56, [32, 31], [1, 2]),
        (87, [63, 62], [1, 2]),
        (88, [64, 63], [0, 1]),
    ] {
        let scene = src
            .replace(
                "wall | (rocks @ move(128, 0, 128))",
                &format!("box(320, 256, 24) @ move(0, 0, {z})"),
            )
            .replace(
                "probe predicted_depth",
                concat!(
                    "probe sum_depth { reduce(+, 0, for a: Agent => Mind__depth[a]); } ",
                    "probe sum_contact { reduce(+, 0, for a: Agent => Mind__contact[a]); } ",
                    "probe predicted_depth"
                ),
            );
        let linked = w.link_file(&path, scene.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        std::fs::write(&fixture, &linked.artifact).unwrap();
        let result = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&fixture)
            .args(["--verify", "tiled", "--ticks", "2"])
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "z={z} {}",
            String::from_utf8_lossy(&result.stderr)
        );
        let r: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(r["sram"]["boundariesCompared"], 2);
        assert_eq!(r["scheduledParSteps"], 2);
        assert_eq!(r["hardwareExecuted"], true);
        let mut world = World::load(&mut w, &linked.artifact).unwrap();
        let mut depth = 0;
        for tick in 0..2 {
            world.run(1).unwrap();
            depth += depths[tick];
            assert_eq!(
                world.read_probe("sum_depth").unwrap(),
                2 * depth,
                "z={z} step {}",
                tick + 1
            );
            assert_eq!(
                world.read_probe("sum_contact").unwrap(),
                2 * counts[tick],
                "z={z} step {}",
                tick + 1
            );
            for agent in 0..2 {
                assert_eq!(
                    world.read_field::<i32>("Mind__contact", agent).unwrap(),
                    counts[tick]
                );
            }
        }
        assert_eq!(r["probes"]["sum_contact"], 2 * counts[1]);
        assert_eq!(r["probes"]["sum_depth"], 2 * depth);
    }
    std::fs::remove_file(fixture).unwrap();
}

#[test]
fn contract_real_showcases_with_changing_frames() {
    let mut w = worker();
    let ctx = GpuContext::acquire().unwrap();
    assert!(matches!(
        ctx.info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    ));
    for (name, steps) in [("SimWorld", 10), ("EmbodiedWorld", 4)] {
        let path = root().join(format!("cartridges/showcase/{name}.Wrela"));
        let linked = w.link_file(&path, &std::fs::read(&path).unwrap()).unwrap();
        assert!(linked.accepted);
        let src = &linked.artifact;
        let laws = inspect(&mut w, src, "laws").metadata;
        let entries = laws["laws"].as_array().unwrap();
        assert_eq!(
            entries
                .iter()
                .filter(|x| x["modularTransferComponent"] == true)
                .count(),
            if name == "SimWorld" { 1 } else { 4 }
        );
        assert_eq!(entries.len(), if name == "SimWorld" { 2 } else { 5 });
        for entry in entries {
            assert_eq!(
                entry["integerConservation"],
                entry["name"] != "colony_truth",
                "{entry}"
            );
        }
        if name == "EmbodiedWorld" {
            let ledger = entries
                .iter()
                .find(|x| x["name"] == "body_energy_closed")
                .unwrap();
            assert!(ledger["status"]
                .as_str()
                .unwrap()
                .contains("nonnegative integer ledger"));
        }
        assert!(entries.iter().all(|x| x["proved"] == true));
        let abi = inspect(&mut w, src, "abi").metadata;
        let manifest = || CartridgeManifest::parse(&abi).unwrap();
        let wasm = inspect(&mut w, src, "wasm");
        let gpu = inspect(&mut w, src, "wgsl");
        let host = WrelaHost::with_layout(manifest().layout().into()).unwrap();
        let mut cpu = host
            .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
            .unwrap();
        let mut metal = WrelaGpuSession::new(
            ctx.clone(),
            std::str::from_utf8(&gpu.artifact).unwrap(),
            &gpu.metadata,
            manifest(),
        )
        .unwrap();
        let mut world = World::load(&mut w, src).unwrap();
        cpu.state_mut().copy_from_slice(world.state());
        metal.write_state(world.state()).unwrap();
        let browser = std::env::temp_dir().join(format!("v2-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&browser).unwrap();
        std::fs::write(browser.join("worker.mjs"), wrela_web::BOOTSTRAP_WORKER_JS).unwrap();
        std::fs::write(browser.join("main.wasm"), &wasm.artifact).unwrap();
        std::fs::write(browser.join("initial"), world.state()).unwrap();
        let envelope =
            serde_json::json!({"manifest":abi, "wasm":wasm.metadata, "wgsl":gpu.metadata});
        std::fs::write(
            browser.join("manifest"),
            serde_json::to_vec(&envelope).unwrap(),
        )
        .unwrap();
        let mut previous = None;
        for i in 0u32..steps {
            if name == "SimWorld" {
                let mut msg = [0u8; 8];
                msg[..4].copy_from_slice(&(i % 3).to_le_bytes());
                msg[4..].copy_from_slice(&(0xabc00100 + i).to_le_bytes());
                assert!(world.push_channel("threshold_in", &msg).unwrap());
                assert!(cpu.push_channel("threshold_in", &msg).unwrap());
                assert!(metal.push_channel("threshold_in", &msg).unwrap());
            }
            let verdict = world.cross_check(1).unwrap();
            assert_eq!(verdict["checkedSteps"], 1);
            assert_eq!(verdict["scheduledParSteps"], 1);
            assert_eq!(verdict["referenceKernels"], serde_json::json!([]));
            assert!(!verdict["rawReferenceKernels"]
                .as_array()
                .unwrap()
                .is_empty());
            assert_eq!(verdict["lawViolation"], false);
            if name == "EmbodiedWorld" && i == 1 {
                assert_eq!(verdict["probes"]["predicted_depth"], 1078);
            }
            cpu.step_v2(u64::MAX).unwrap();
            metal.run(1);
            for (label, a, b) in [
                ("Wasmtime state", cpu.state(), world.state()),
                ("Wasmtime input", cpu.input(), world.input()),
                ("Wasmtime output", cpu.output(), world.output()),
                ("Metal state", &metal.read_state().unwrap(), world.state()),
                ("Metal input", &metal.read_input().unwrap(), world.input()),
                (
                    "Metal output",
                    &metal.read_output().unwrap(),
                    world.output(),
                ),
            ] {
                assert_memory(i + 1, label, a, b);
            }
            for (segment, bytes) in [
                ("state", world.state()),
                ("input", world.input()),
                ("output", world.output()),
            ] {
                std::fs::write(browser.join(format!("{segment}.{i}")), bytes).unwrap();
            }
            if name == "SimWorld" {
                let ring = &abi["channels"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|c| c["name"] == "telemetry")
                    .unwrap();
                let read = |off: usize| {
                    u32::from_le_bytes(world.output()[off..off + 4].try_into().unwrap())
                };
                let offset = |field: &str| {
                    abi["columns"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .find(|c| c["name"] == field)
                        .unwrap()["off"]
                        .as_u64()
                        .unwrap() as usize
                };
                assert_eq!(
                    read(ring["countOff"].as_u64().unwrap() as usize),
                    (i + 1).min(8)
                );
                if i < 8 {
                    assert_eq!(
                        read(offset("channel.telemetry.ring.__tag") + 4 * i as usize),
                        i % 3
                    );
                    assert_eq!(
                        read(offset("channel.telemetry.ring.__payload") + 4 * i as usize),
                        if i % 3 == 2 { i } else { 0xabc00100 + i }
                    );
                } else {
                    assert_eq!(previous.as_deref(), Some(world.output()));
                }
                previous = Some(world.output().to_vec());
            }
        }
        let node = Command::new("node").current_dir(&browser)
            .args(["--input-type=module", "-e", r#"
                import { readFileSync as read } from "node:fs";
                import assert from "node:assert/strict";
                import { instantiateV2 } from "./worker.mjs";
                const world = await instantiateV2(read("manifest","utf8"), read("main.wasm"), read("initial"));
                for (let i = 0; i < Number(process.argv[2]); ++i) {
                  if (process.argv[1] === "SimWorld") {
                    const message = Buffer.alloc(8);
                    message.writeUInt32LE(i % 3);
                    message.writeUInt32LE(0xabc00100 + i, 4);
                    assert.equal(world.pushChannel("threshold_in", message), true);
                  }
                  world.tick();
                  for (const segment of ["state","input","output"]) {
                    const got = world[segment]();
                    const expected = read(segment + "." + i);
                    assert.equal(got.length,expected.length);
                    const first = got.findIndex((x,k) => x !== expected[k]);
                    assert.equal(first,-1,segment + " step " + (i+1) + " byte " + first);
                  }
                }
            "#, name, &steps.to_string()]).output().unwrap();
        std::fs::remove_dir_all(browser).unwrap();
        assert!(
            node.status.success(),
            "{}",
            String::from_utf8_lossy(&node.stderr)
        );
    }
}

#[test]
fn contract_multiword_effects_and_ray_fields() {
    for (file, ticks, probe, expected) in [
        (
            "crates/wrela-cli/tests/fixtures/regions/Motion.Wrela",
            2,
            "altitude",
            -15,
        ),
        (
            "cartridges/bench_v2/particles_soa.Wrela",
            18,
            "altitude",
            -3,
        ),
        (
            "cartridges/bench_v2/sdf_raymarch3d.Wrela",
            2,
            "depth",
            32767,
        ),
        ("cartridges/bench_v2/hv4k_bundle.Wrela", 2, "first", 2115),
    ] {
        let r = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(root().join(file))
            .args(["--ticks", &ticks.to_string(), "--verify", "tiled"])
            .output()
            .unwrap();
        assert!(
            r.status.success(),
            "{file} {}",
            String::from_utf8_lossy(&r.stderr)
        );
        let data: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        assert_eq!(data["hardwareExecuted"], true);
        assert_eq!(data["scheduledParSteps"], ticks);
        assert_eq!(data["sram"]["boundariesCompared"], ticks);
        if file.starts_with("cartridges/") {
            assert!(data["simdLoops"].as_u64().unwrap() > 0);
        }
        assert_eq!(data["checkedSteps"], ticks);
        assert_eq!(data["probes"][probe], expected);
    }
}

#[test]
fn contract_message_transform_preserves_both_boundaries() {
    let code = include_str!("fixtures/regions/Relay.Wrela");
    let src = code.as_bytes();
    let mut w = worker();
    let abi = inspect(&mut w, src, "abi").metadata;
    let manifest = || CartridgeManifest::parse(&abi).unwrap();
    let ring = abi["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "channel.outgoing.ring")
        .unwrap()["off"]
        .as_u64()
        .unwrap() as usize;
    let wasm = inspect(&mut w, src, "wasm");
    let host = WrelaHost::with_layout(manifest().layout().into()).unwrap();
    let mut cpu = host
        .instantiate_cartridge(&wasm.artifact, &wasm.metadata, manifest())
        .unwrap();
    let ctx = GpuContext::acquire().unwrap();
    let mut session = |stage| {
        let pair = inspect(&mut w, src, stage);
        WrelaGpuSession::new(
            ctx.clone(),
            std::str::from_utf8(&pair.artifact).unwrap(),
            &pair.metadata,
            manifest(),
        )
        .unwrap()
    };
    let mut metal = session("wgsl");
    let mut tile = session("sram");
    let mut world = World::load(&mut w, src).unwrap();
    cpu.state_mut().copy_from_slice(world.state());
    metal.write_state(world.state()).unwrap();
    tile.write_state(world.state()).unwrap();
    for x in [-3i32, 5, 0, i32::MAX] {
        let bytes = x.to_le_bytes();
        assert!(world.push_channel("incoming", &bytes).unwrap());
        assert!(cpu.push_channel("incoming", &bytes).unwrap());
        assert!(metal.push_channel("incoming", &bytes).unwrap());
        assert!(tile.push_channel("incoming", &bytes).unwrap());
    }
    for i in 0..6 {
        let step = i + 1;
        assert_eq!(world.cross_check(1).unwrap()["scheduledParSteps"], 1);
        cpu.step_v2(u64::MAX).unwrap();
        metal.run(1);
        let (input, output) = if i % 2 == 0 {
            tile.run(1);
            tile.read_midpoint_io().unwrap()
        } else {
            (tile.read_input().unwrap(), tile.read_output().unwrap())
        };
        for (label, actual) in [
            ("CPU", cpu.output()),
            ("GPU", &metal.read_output().unwrap()),
            ("SRAM", &output),
        ] {
            assert_memory(step, label, actual, world.output());
        }
        for (label, actual) in [
            ("CPU", cpu.input()),
            ("GPU", &metal.read_input().unwrap()),
            ("SRAM", &input),
        ] {
            assert_memory(step, label, actual, world.input());
        }
        let expected = [10i32, 16, 1, 2147483646];
        for j in 0..usize::min(step as usize, 4) {
            assert_eq!(
                &output[ring + 4 * j..ring + 4 * j + 4],
                &expected[j].to_le_bytes()
            );
        }
    }
    drop(world);
    let divided = code.replace("x * 3", "x / 3");
    division_boundary(&mut w, &divided, "x", 3, &["wasm", "wgsl"]);
}

#[test]
fn contract_direct_proof_attaches_to_the_selected_shader_only() {
    let mut w = worker();
    let src = source(35, 19, "+=");
    let literal = inspect(&mut w, src.as_bytes(), "wgsl");
    assert_eq!(literal.metadata["route"], "constant");
    assert_eq!(literal.metadata["wgslExecutionProof"], true);
    assert_eq!(
        literal.metadata["wgslTheorem"],
        "WrelaVerify.ExecutionPlan.literal_execution"
    );
    assert!(!literal.artifact.is_empty());
    let tiled = inspect(&mut w, src.as_bytes(), "sram");
    assert!(!tiled.artifact.is_empty());
    assert_ne!(literal.artifact, tiled.artifact);
    assert_eq!(tiled.metadata["wgslExecutionProof"], false);
    assert!(tiled.metadata["wgslTheorem"].is_null());
    let mixed = src
        .replace("field x", "field y[I] : i32 = 2; field x")
        .replace("+= 19;", "+= prev y[i] + 19;");
    let word = inspect(&mut w, mixed.as_bytes(), "wgsl");
    assert_eq!(word.metadata["route"], "wordRegions");
    assert_eq!(word.metadata["wgslExecutionProof"], false);
    assert!(word.metadata["wgslTheorem"].is_null());
}
