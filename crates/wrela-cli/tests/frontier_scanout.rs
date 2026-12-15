//! Same checked plan, different execution engines. Compare full payloads
//! before reporting hash parity. The large test uses the proved strip evaluator.
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::process::Command;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn observe(file: &Path, shape: &str, width: u32, height: u32, mode: &str, extra: &[&str]) -> Value {
    let run = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("inspect")
        .arg(file)
        .args([
            "--stage",
            "observe",
            "--shape",
            shape,
            "--width",
            &width.to_string(),
            "--height",
            &height.to_string(),
            "--verify",
            mode,
        ])
        .args(extra)
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{} {shape} {width}×{height}: {}",
        file.display(),
        String::from_utf8_lossy(&run.stderr)
    );
    let report: Value = serde_json::from_slice(&run.stdout).unwrap();
    let sensor = extra.contains(&"wht");
    assert_eq!(
        report["bytesCompared"],
        width * height * if sensor { 4 } else { 3 }
    );
    assert_eq!(report["scanoutCert"], true);
    assert_eq!(report["deltaLsb"], 0);
    assert_eq!(report["adapter"]["backend"], "Metal");
    assert_eq!(report["wasmExecuted"], true);
    assert_eq!(report["wasmtime"]["binaryRoundtrip"], true);
    assert_eq!(report["wasmtime"]["rows"], height);
    assert!(report["wasmtime"]["fuel"].as_u64().unwrap() > 0);
    let digest = report["artifactHash"].as_u64().unwrap();
    assert_eq!(report["wasmtime"]["payloadHash"], digest);
    assert_eq!(report["parIRExecuted"], mode == "all");
    if mode == "all" {
        assert_eq!(report["parIRPayloadHash"], digest);
        assert!(report["stateHash"].is_u64());
    }
    if !sensor {
        assert_eq!(report["frameHash"], digest);
        assert_eq!(report["leanRows"]["rowRefinement"], true);
        assert_eq!(report["leanRows"]["count"], height);
        assert_eq!(report["leanRows"]["frameHash"], digest);
    }
    report
}

#[test]
fn observe_wasm_matches_parir_and_metal_on_odd_tails_and_signed_spectra() {
    let inputs = root().join("cartridges");
    for (path, shape, w, h) in [
        ("bench_v2/sdf_raymarch3d.Wrela", "scene", 35, 23),
        ("showcase/SimWorld.Wrela", "room", 16, 16),
        ("showcase/EmbodiedWorld.Wrela", "terrain", 64, 64),
    ] {
        let src = inputs.join(path);
        let rgb = observe(&src, shape, w, h, "all", &[]);
        assert_eq!(rgb["referenceRgbHash"], rgb["frameHash"]);
        let wht = observe(&src, shape, 16, 16, "all", &["--format", "wht"]);
        assert_eq!(wht["readbackFormat"], "wht8-i32-le");
    }
    let src = inputs.join("bench_v2/browser_walk.Wrela");
    let pose = observe(
        &src,
        "gallery",
        32,
        18,
        "all",
        &["--eye", "0,302,0,138,65,-9,1012"],
    );
    assert_eq!(pose["leanRows"]["top"], 7);
}

#[test]
fn observe_wasm_distinguishes_a_rebased_sphere_from_overflow() {
    let file = std::env::temp_dir().join(format!("wrela-remote-{}.Wrela", std::process::id()));
    let write = |x: i64| {
        std::fs::write(
            &file,
            format!(
                "world Pixel {{
      index I = fin(1); clock fast = @1x; field x[I] : i32 = 1;
      shape ball(p: vec3<fix16>) -> fix16 {{ eval(sphere(128) @ move({x}, 0, -1024), p); }}
    }}"
            ),
        )
        .unwrap()
    };
    for x in [65536, -65536] {
        write(x);
        for (camera, rgb) in [(0, [24, 36, 64]), (x, [42, 42, 66])] {
            let receipt = observe(
                &file,
                "ball",
                1,
                1,
                "all",
                &["--camera", &format!("{camera},0,0")],
            );
            assert_eq!(receipt["frameHash"], wrela_host::fnv1a_64(&rgb));
        }
    }
    write(i64::from(i32::MIN));
    let rejected = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("inspect")
        .arg(&file)
        .args([
            "--stage", "observe", "--shape", "ball", "--width", "1", "--height", "1", "--verify",
            "all",
        ])
        .output()
        .unwrap();
    std::fs::remove_file(&file).unwrap();
    assert!(!rejected.status.success());
    assert!(
        String::from_utf8_lossy(&rejected.stderr).contains("E9101"),
        "{}",
        String::from_utf8_lossy(&rejected.stderr)
    );
}

#[test]
fn observe_4k_compares_every_terrain_byte_in_order_across_the_transport_limit() {
    let src = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let d = observe(&src, "terrain", 3840, 2160, "streamed", &[]);
    assert!(d["leanRows"]["strips"].as_u64().unwrap() > 1);
    assert_eq!(d["leanRows"]["top"], 0);
    assert_eq!(d["bytesCompared"], 24_883_200);
    assert!(d.get("parIRPayloadHash").is_none());
    println!("4K terrain {d}");
}

#[test]
fn authored_film_requires_real_program_and_signed_unsigned_extrema() {
    let file = std::env::temp_dir().join(format!("wrela-film-{}.Wrela", std::process::id()));
    let source = r#"world Paint {
      index I = fin(1);
      clock fast = @1x;
      field x0[I] : i32 = 0 @world;
      shape sheet(p: vec3<fix16>) -> fix16 { eval(box(80, 30, 83), p); }
      step sheet_pixel(ox:i32,oy:i32,oz:i32,a:i32,b:i32,c:i32,d:i32,
                       x:i32,y:i32,w:i32,h:i32) -> i32 {
        let hi = max(-2147483648,x-3);
        let lo = min(2147483647,y-2);
        let low_word = min(to_u32(-1),to_u32(y+1));
        let high_word = max(to_u32(-1),to_u32(x));
        (hi+13) | ((lo+12)<<8) | ((to_i32(low_word)-to_i32(high_word))<<16)
      }
    }"#;
    std::fs::write(&file, source).unwrap();
    let report = observe(&file, "sheet", 17, 9, "all", &["--eye", "0,0,0,0,0,0,1"]);
    assert_eq!(report["authoredFilm"], true);
    assert_eq!(report["filmPlanChecked"], true);
    assert_eq!(report["filmEntry"], "sheet_pixel");
    let expected: Vec<u8> = (4..13)
        .flat_map(|y| (0..17).flat_map(move |x| [x + 10, y + 10, y + 2]))
        .collect();
    assert_eq!(report["frameHash"], wrela_host::fnv1a_64(&expected));
    let signed = observe(&file, "sheet", 16, 8, "all", &["--format", "wht"]);
    assert_eq!(signed["authoredFilm"], true);
    let sensor_rgb: Vec<u8> = (0..8)
        .flat_map(|y| (0..16).flat_map(move |x| [x + 10, y + 10, y + 2]))
        .collect();
    assert_eq!(
        signed["referenceRgbHash"],
        wrela_host::fnv1a_64(&sensor_rgb)
    );
    // A declared entry with a bad ABI must never select fixed-shape shading.
    std::fs::write(&file, source.replace("w:i32,h:i32", "w:i32")).unwrap();
    let rejected = Command::new(env!("CARGO_BIN_EXE_wrela"))
        .arg("inspect")
        .arg(&file)
        .args([
            "--stage",
            "observe",
            "--shape",
            "sheet",
            "--width",
            "17",
            "--height",
            "9",
            "--eye",
            "0,0,0,0,0,0,1",
            "--verify",
            "all",
        ])
        .output()
        .unwrap();
    std::fs::remove_file(&file).unwrap();
    assert!(!rejected.status.success());
    assert!(
        String::from_utf8_lossy(&rejected.stderr).contains("E9104"),
        "{}",
        String::from_utf8_lossy(&rejected.stderr)
    );
}

#[test]
fn authored_film_observes_the_supplied_commit_and_rejects_private_reads() {
    let folder = std::env::temp_dir().join(format!("snapshot-film-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let file = folder.join("Glass.Wrela");
    let state = folder.join("commit");
    let source = r#"world Glass {
  index Cell = fin(3);
  clock fast = @1x;
  field rock[Cell] : i32 = 15 @world;
  field tint[Cell] : i32 = at(1,31) @world;
  dynamics uplift @fast (locality: 0, rewind: none) {
    for i: Cell { store rock[i] = rock[i]+to_i32(i)+1; }
  }
  shape sheet(p: vec3<fix16>) -> fix16 { eval(box(80,30,83),p); }
  step @snapshot shade(i:idx<Cell>,u:i32) -> i32 {
    let j = index_at(i, u);
    rock[j] | (tint[j]<<8)
  }
  step @snapshot sheet_pixel(ox:i32,oy:i32,oz:i32,a:i32,b:i32,c:i32,d:i32,
               x:i32,y:i32,w:i32,h:i32,anchor:idx<Cell>) -> i32 {
    shade(anchor,x-1) | (y<<16)
  }
}"#;
    std::fs::write(&file, source).unwrap();
    let mut run = Command::new(env!("CARGO_BIN_EXE_wrela"));
    let stepped = run
        .arg("run")
        .arg(&file)
        .args(["--ticks", "3", "--verify", "wasm", "--out"])
        .arg(&state)
        .output()
        .unwrap();
    assert!(
        stepped.status.success(),
        "{}",
        String::from_utf8_lossy(&stepped.stderr)
    );
    let bytes = std::fs::read(&state).unwrap();
    let committed = ["--snapshot", state.to_str().unwrap()];
    let initial = observe(&file, "sheet", 8, 8, "all", &[]);
    let frame = observe(&file, "sheet", 8, 8, "all", &committed);
    let sensor = observe(
        &file,
        "sheet",
        8,
        8,
        "all",
        &["--format", "wht", committed[0], committed[1]],
    );
    let expected: Vec<u8> = (0..8u8)
        .flat_map(|y| {
            (0..8u8).flat_map(move |x| {
                let index = x.saturating_sub(1).min(2);
                [18 + 3 * index, if index == 1 { 31 } else { 0 }, y]
            })
        })
        .collect();
    assert_ne!(frame["frameHash"], initial["frameHash"]);
    assert_eq!(frame["frameHash"], wrela_host::fnv1a_64(&expected));
    assert_eq!(sensor["referenceRgbHash"], frame["frameHash"]);
    assert_eq!(frame["filmStateHash"], wrela_host::fnv1a_64(&bytes));
    assert_eq!(frame["filmStateHash"], frame["stateHash"]);
    assert_eq!(frame["wasmtime"]["rowPages"], 1);
    assert_eq!(frame["wasmtime"]["snapshotPages"], bytes.len() / 65536);
    let reject = |text: &str, reason: &str| {
        std::fs::write(&file, text).unwrap();
        let bad = Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("inspect")
            .arg(&file)
            .args([
                "--stage", "observe", "--shape", "sheet", "--width", "8", "--height", "8",
            ])
            .args(committed)
            .output()
            .unwrap();
        let diagnostic = String::from_utf8_lossy(&bad.stderr);
        assert!(
            !bad.status.success() && diagnostic.contains(reason),
            "{diagnostic}"
        );
    };
    // A geometry call cannot smuggle a private snapshot into the film.
    for blanket in ["@mind", "@actuator", "@sensorium"] {
        reject(
            &source.replace("= 15 @world", &format!("= 15 {blanket}")),
            "E3005",
        );
    }
    reject(&source.replace("= 15 @world", "= 15"), "E9110");
    reject(
        &source.replace("rock[i]+to_i32(i)+1", "shade(i,0)"),
        "E3005",
    );
    reject(
        &source.replace("step @snapshot shade", "step shade"),
        "E3005",
    );
    std::fs::write(&state, &bytes[1..]).unwrap();
    reject(source, "snapshot length mismatch");
    std::fs::remove_dir_all(folder).unwrap();
}

#[test]
fn exact_sphere_threshold_and_absorbing_stop() {
    // Starting x is 32767 in both samples. The second primitive
    // translates it by one. The third uses three large components
    // and its squared norm is above i32::MAX. The terminated fold
    // contributes a different byte for an initially stopped ray.
    let file = std::env::temp_dir().join(format!("ray-cut-{}.Wrela", std::process::id()));
    std::fs::write(
        &file,
        r#"world RayThreshold {
  index I = fin(1);
  field mark[I] : i32 = 1;
  clock fast = @1x;
  shape edge(p:vec3<fix16>)->fix16 { eval(sphere(32763),p); }
  shape beyond(p:vec3<fix16>)->fix16 { eval(sphere(32763) @ move(-1,0,0),p); }
  shape corner(p:vec3<fix16>)->fix16 { eval(sphere(56754),p); }
  step edge_pixel(ox:i32,oy:i32,oz:i32,a:i32,b:i32,c:i32,q:i32,x:i32,y:i32,w:i32,h:i32)->i32 {
    let small_hit=to_i32(sdf_raymarch(edge,vec3(32767,0,0),vec3(-256,0,0),3));
    let t=to_i32(sdf_raymarch(beyond,vec3(32767,0,0),vec3(-256,0,0),3));
    let u=to_i32(sdf_raymarch(corner,vec3(32767,32767,32767),vec3(-147,-147,-147),3));
    let result=repeat(max: 21, left=if x==0 { -1 } else { 4 }) {
      if left>=0 { left-3 } else { left }
    };
    (small_hit&255)|((t&255)<<8)|(((u+result+2)&255)<<16)
  }
}"#,
    )
    .unwrap();
    let rgb = observe(&file, "edge", 8, 8, "all", &["--warm-readbacks", "3"]);
    let expected: Vec<u8> = (0..64).flat_map(|i| [4, 5, u8::from(i % 8 == 0)]).collect();
    assert_eq!(rgb["frameHash"], wrela_host::fnv1a_64(&expected));
    let wht = observe(
        &file,
        "edge",
        8,
        8,
        "all",
        &["--warm-readbacks", "3", "--format", "wht"],
    );
    std::fs::remove_file(&file).unwrap();
    for sample in [rgb, wht] {
        assert_eq!(sample["warmReadbacks"]["count"], 3);
        assert_eq!(
            sample["warmReadbacks"]["samples"].as_array().unwrap().len(),
            3
        );
    }
}
