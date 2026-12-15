//! A visitor input is consumed once even if the channels have different lengths.
use serde_json::{json, Value};
use std::process::Command;
use wrela_host::CartridgeManifest;

#[test]
fn input_order_empty_rings_and_rejected_tape_preserve_the_trace() {
    let dir = std::env::temp_dir().join(format!("wrela-input-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let fixture =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/regions/Pilot.Wrela");
    let input = dir.join("input.json");
    let trace = dir.join("commits.bin");
    let invoke = |mode: &str, data: &Value| {
        std::fs::write(&input, serde_json::to_vec(data).unwrap()).unwrap();
        Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("run")
            .arg(&fixture)
            .args(["--verify", mode, "--tape"])
            .arg(&input)
            .arg("--trace-out")
            .arg(&trace)
            .output()
            .unwrap()
    };
    let abi = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("inspect")
        .arg(&fixture)
        .args(["--stage", "abi"])
        .output()
        .unwrap();
    assert!(abi.status.success());
    let manifest = CartridgeManifest::parse(&serde_json::from_slice(&abi.stdout).unwrap()).unwrap();
    let l = manifest.layout();
    let frame = l.state_bytes + l.input_bytes + l.output_bytes;
    let event =
        |at, channel: &str, x: i32| json!({"at":at,"channel":channel,"bytes":x.to_le_bytes()});
    let inputs = json!({"version":1,"ticks":6,"events":[
        event(0,"forward",3),event(0,"forward",-1),event(0,"side",-5),event(0,"side",4),
        event(2,"forward",4),event(4,"side",9),event(4,"side",-10)
    ]});
    let mut expected = None;
    for mode in ["par", "wasm", "hardware", "tiled"] {
        let r = invoke(mode, &inputs);
        assert!(
            r.status.success(),
            "{mode} {}",
            String::from_utf8_lossy(&r.stderr)
        );
        let info: Value = serde_json::from_slice(&r.stdout).unwrap();
        assert_eq!(info["replay"]["boundaries"], 7);
        assert_eq!(info["replay"]["events"], 7);
        assert_eq!(info["replay"]["bytesPerBoundary"], frame);
        assert_eq!(info["checkedSteps"], 6);
        if mode == "tiled" {
            assert_eq!(info["sram"]["boundariesCompared"], 6);
            assert_eq!(info["verified"].as_array().unwrap().len(), 6);
            assert_eq!(info["hardwareExecuted"], true);
        }
        let bytes = std::fs::read(&trace).unwrap();
        assert_eq!(bytes.len(), 7 * frame);
        for (i, row) in bytes.chunks_exact(frame).enumerate() {
            let state = &row[..l.state_bytes];
            assert_eq!(
                manifest.read_field::<i32>(state, "x", 0).unwrap(),
                [0, -5, -1, -1, -1, 8, -2][i]
            );
            assert_eq!(
                manifest.read_field::<i32>(state, "z", 0).unwrap(),
                [0, 3, 2, 6, 6, 6, 6][i]
            );
        }
        let prev = expected.get_or_insert_with(|| bytes.clone());
        assert!(
            prev == &bytes,
            "{mode} first mismatch at {:?}",
            prev.iter().zip(&bytes).position(|(x, y)| x != y)
        );
    }
    let saved = expected.unwrap();
    for (events, why) in [
        (vec![event(3, "side", 10)], "inside a paired dispatch"),
        (vec![event(2, "side", 10), event(0, "side", 0)], "unordered"),
        (vec![event(6, "side", 10)], "event 0"),
        (vec![event(0, "side", 1); 5], "full at tick 0"),
        (vec![event(0, "unknown", 1)], "unknown input"),
        (
            vec![json!({"at":2,"channel":"forward","bytes":[3]})],
            "invalid message width",
        ),
    ] {
        let rejected = invoke("tiled", &json!({"version":1,"ticks":6,"events":events}));
        assert!(!rejected.status.success());
        let err = String::from_utf8_lossy(&rejected.stderr);
        assert!(err.contains(why), "{why} {err}");
        assert!(saved == std::fs::read(&trace).unwrap());
    }
    let late = json!({"version":1,"ticks":6,"events":[event(3,"side",10)]});
    assert!(invoke("hardware", &late).status.success());
    let bytes = std::fs::read(&trace).unwrap();
    for (i, row) in bytes.chunks_exact(frame).enumerate() {
        assert_eq!(
            manifest
                .read_field::<i32>(&row[..l.state_bytes], "x", 0)
                .unwrap(),
            if i < 4 { 0 } else { 10 }
        );
    }
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn resident_display_rejects_an_invalid_eye_without_changing_the_paused_image() {
    use wrela_gpu::{GpuContext, Scanout};
    use wrela_tune::oracle::{Operation, OracleClient};

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = root.join("cartridges/bench_v2/browser_walk.Wrela");
    let mut w = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let src = w.link_file(&path, &std::fs::read(&path).unwrap()).unwrap();
    assert!(src.accepted, "{}", src.metadata);
    let state0 = wrela_tune::world::World::load(&mut w, &src.artifact)
        .unwrap()
        .state()
        .to_vec();
    let mut fetch = |mode: &str, height: i32, pose: [i32; 7]| {
        let numbers = pose.map(|p| p.to_string()).join("\n");
        let opts = format!("gallery\n32\n{height}\n{mode}-view\n{numbers}");
        w.request(Operation::Scanout, &src.artifact, &opts).unwrap()
    };
    let seated = [0, 302, 0, 168, 0, 0, 1010];
    let turned = [449, 422, 285, -140, 711, -140, -711];
    let bad = [
        [8193, 302, 0, 168, 0, 0, 1010],
        [0, 302, -8193, 168, 0, 0, 1010],
        [0, 302, 0, 0, 0, 0, 0],
        [0, 302, 0, 1024, 1024, 1, 0],
        [0, 302, 0, i32::MIN, 0, 0, 1],
    ];
    for eye in bad {
        let reply = fetch("wgsl", 18, eye);
        assert!(!reply.accepted, "{eye:?}");
        assert_eq!(reply.metadata["code"], "E9101");
    }
    for h in [17, 33, 34] {
        assert!(!fetch("wgsl", h, seated).accepted);
    }
    let shader = fetch("wgsl", 18, seated);
    assert!(shader.accepted, "{}", shader.metadata);
    assert_eq!(shader.metadata["viewUniform"], true);
    assert_eq!(shader.artifact, fetch("wgsl", 18, turned).artifact);
    let ctx = GpuContext::acquire().unwrap();
    assert_eq!(ctx.info.backend, "Metal");
    let mut pipe = Scanout::new(ctx, &shader.artifact, &shader.metadata).unwrap();
    assert_eq!(shader.metadata["filmStateBytes"], state0.len());
    assert_eq!(
        shader.metadata["filmStateHash"],
        wrela_host::fnv1a_64(&state0)
    );
    assert!(pipe.render(None).is_err());
    pipe.set_snapshot(&state0).unwrap();
    assert!(pipe.set_snapshot(&state0[1..]).is_err());
    assert!(
        pipe.render(None).is_err(),
        "reused a stale world after a bad update"
    );
    pipe.set_snapshot(&state0).unwrap();
    let render = || {
        pipe.render(None).unwrap();
        pipe.read_rgb().unwrap()
    };
    let initial = render();
    let mut state = None;
    for pose in [seated, turned, seated] {
        let [x, y, z, a, b, c, d] = pose;
        pipe.set_eye([x, y, z], [a, b, c, d]).unwrap();
        let expected = fetch("reference", 18, pose);
        assert!(expected.accepted, "{}", expected.metadata);
        assert_eq!(expected.metadata["parIRExecuted"], true);
        let hash = expected.metadata["stateHash"].as_u64().unwrap();
        assert_eq!(*state.get_or_insert(hash), hash);
        let rgb = render();
        assert_eq!(rgb, expected.artifact);
        assert_eq!(rgb == initial, pose == seated);
        assert_eq!(expected.metadata["frameHash"], wrela_host::fnv1a_64(&rgb));
        for [x, y, z, a, b, c, d] in bad {
            assert!(pipe.set_eye([x, y, z], [a, b, c, d]).is_err());
        }
        assert_eq!(render(), rgb);
    }
    let invalid = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("inspect")
        .arg(&path)
        .args([
            "--stage",
            "observe",
            "--shape",
            "gallery",
            "--eye",
            "0,302,0,168,0,0,1010",
            "--format",
            "wht",
        ])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("sensor uses --camera"));
}
