//! Phase 39, S1/E2. Independent predictions in raw Q8.8 coordinates.
//! Keep the sensor, policy and body in the actual linked showcase. Only
//! the geometry, initial body placement and explicit fault vary here.
use std::path::{Path, PathBuf};
use wrela_cli::inspect::verify_tiled;
use wrela_gpu::GpuContext;
use wrela_host::{abi::Fix16, Vec3Fix16};
use wrela_tune::{
    oracle::{OracleClient, OracleWorker},
    world::World,
};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&root().join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

#[derive(Clone, Copy, Debug)]
struct Scene {
    front: Option<i32>,
    wall: bool,
    right_agent: usize,
}

impl Scene {
    fn link(self, worker: &mut OracleWorker, wrong_ray: bool) -> Vec<u8> {
        // The empty control has no geometry ahead of either observer.
        let target = match self.front {
            Some(z) => format!("box(320, 256, 24) @ move(128, 0, {})", z + 24),
            None => "box(320, 256, 24) @ move(128, 0, -128)".to_owned(),
        };
        let scene = if self.wall {
            format!("({target}) | (box(32, 256, 8) @ move(256, 0, 24))")
        } else {
            target
        };
        let placement = format!(
            "field placed[Agent] : i32 = 0 @world;
             dynamics place @fast (locality: 0, rewind: none) {{
               for a: Agent {{
                 shear pos[a] += if to_i32(a) == {} && placed[a] == 0 {{
                   vec3(256, 0, 0)
                 }} else {{ vec3(0, 0, 0) }};
                 shear placed[a] += 1;
               }}
             }}
             dynamics sense",
            self.right_agent
        );
        let path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
        let mut src = std::fs::read_to_string(&path).unwrap();
        for (from, to) in [
            ("wall | (rocks @ move(128, 0, 128))", scene.as_str()),
            ("dynamics sense", placement.as_str()),
        ] {
            assert_eq!(src.matches(from).count(), 1, "fixture anchor {from}");
            src = src.replace(from, to);
        }
        if wrong_ray {
            // Mutate the ray entering the production expression, before the
            // decision. Both agents now trace the ray from the first origin.
            src = src.replace(
                "sdf_raymarch(terrain, pos[a],",
                "sdf_raymarch(terrain, vec3(0, 0, 0),",
            );
        }
        let linked = worker.link_file(&path, src.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        linked.artifact
    }

    fn expected(self, agent: usize, origin_z: i16) -> i16 {
        if self.wall && agent == self.right_agent {
            16 - origin_z
        } else {
            self.front
                .map(|z| z - i32::from(origin_z))
                .filter(|&depth| depth <= 16384)
                .map_or(-1, |z| z as i16)
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Sample {
    packet: [i16; 24],
    fields: std::collections::BTreeMap<String, Vec<u8>>,
    depth: i16,
    contacts: i32,
    prediction: i16,
    surprise: i32,
    command: i32,
    belief: [u32; 128],
    context: [u32; 128],
}

impl Sample {
    fn read(w: &World<'_>, a: usize) -> Self {
        Self {
            packet: w.read_field("Sense__sensorium", a).unwrap(),
            fields: w.manifest.field_row(w.state(), "Mind__", a).unwrap(),
            depth: w.read_field::<Fix16>("Mind__depth", a).unwrap().0,
            contacts: w.read_field("Mind__contact", a).unwrap(),
            prediction: w.read_field::<Fix16>("Mind__prediction", a).unwrap().0,
            surprise: w.read_field("Mind__surprise", a).unwrap(),
            command: w.read_field("Mind__command", a).unwrap(),
            belief: w.read_field("Mind__belief", a).unwrap(),
            context: w.read_field("Mind__context", a).unwrap(),
        }
    }
}

#[derive(Debug)]
struct Boundary {
    agents: [Sample; 2],
    positions: [[i16; 3]; 2],
}

impl Boundary {
    fn read(w: &World<'_>) -> Self {
        Self {
            agents: std::array::from_fn(|a| Sample::read(w, a)),
            positions: std::array::from_fn(|a| w.read_field::<Vec3Fix16>("pos", a).unwrap().0),
        }
    }

    fn check(&self, prior: &Self, scene: Scene, tick: u32) -> Result<(), String> {
        for a in 0..2 {
            let last = &prior.agents[a];
            let now = &self.agents[a];
            let expected = scene.expected(a, prior.positions[a][2]);
            let actual = now.depth.wrapping_sub(last.depth);
            if actual != expected {
                return Err(format!("EmbodiedWorld.Wrela sense sdf_raymarch tick {tick} agent {a} Mind__depth increment expected {expected} got {actual} {scene:?}"));
            }
            assert_eq!(
                now.contacts - last.contacts,
                i32::from((0..64).contains(&expected)),
                "tick {tick} agent {a} Mind__contact {scene:?}"
            );
            assert_eq!(
                now.prediction,
                last.prediction.wrapping_add(now.depth >> 1),
                "tick {tick} agent {a} Mind__prediction {scene:?}"
            );
        }
        Ok(())
    }
}

fn trace(w: &mut OracleWorker, gpu: &mut Option<GpuContext>, scene: Scene) -> Vec<[Sample; 2]> {
    let linked = scene.link(w, false);
    let mut frames: Vec<Boundary> = vec![];
    let report = verify_tiled(w, &linked, 2, gpu, |tick, world| {
        let now = Boundary::read(world);
        assert_eq!(frames.len(), tick as usize);
        if let Some(prior) = frames.last() {
            now.check(prior, scene, tick)?;
        } else {
            assert_eq!(now.agents[0], now.agents[1]);
        }
        frames.push(now);
        Ok(())
    })
    .unwrap_or_else(|error| panic!("{scene:?} {error}"));
    assert_eq!(report["ok"], true, "{report}");
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(report["hardwareExecuted"], true);
    assert_eq!(report["sram"]["boundariesCompared"], 2);
    assert_eq!(report["scheduledParSteps"], 2);
    assert_eq!(frames.len(), 3);
    assert_ne!(frames[1].positions[0], frames[1].positions[1]);
    assert!(frames[1].positions.iter().all(|pos| pos[2] == 1));
    frames.into_iter().skip(1).map(|b| b.agents).collect()
}

#[test]
fn masked_and_visible_agents_swap_places() {
    let mut w = worker();
    let mut gpu = None;
    for right_agent in 0..2 {
        let mut run = |z, wall| {
            trace(
                &mut w,
                &mut gpu,
                Scene {
                    front: z,
                    wall,
                    right_agent,
                },
            )
        };
        let near = run(Some(32), true);
        let far = run(Some(64), true);
        let open_near = run(Some(32), false);
        let open_far = run(Some(64), false);
        let empty = run(None, false);
        for t in 0..2 {
            let left = 1 - right_agent;
            assert_eq!(near[t][right_agent], far[t][right_agent]);
            assert_eq!(near[t][left], open_near[t][left]);
            assert_eq!(far[t][left], open_far[t][left]);
            assert_ne!(near[t][left].prediction, far[t][left].prediction);
            assert_ne!(
                open_near[t][right_agent].prediction,
                open_far[t][right_agent].prediction
            );
            assert_eq!(empty[t][right_agent].contacts, 0);
        }
    }
}

#[test]
fn redirected_ray_fails_at_first_sample() {
    let scene = Scene {
        front: Some(32),
        wall: true,
        right_agent: 1,
    };
    let mut w = worker();
    let linked = scene.link(&mut w, true);
    let mut world = World::load(&mut w, &linked).unwrap();
    let before = Boundary::read(&world);
    world.run(1).unwrap();
    let failure = Boundary::read(&world).check(&before, scene, 1).unwrap_err();
    eprintln!("{failure}");
    assert!(failure.contains("tick 1 agent 1 Mind__depth increment expected 16 got 32"));
}

#[test]
fn beyond_range_is_a_miss_even_on_an_exact_step() {
    let mut w = worker();
    let mut gpu = None;
    // One step directly to the target used to bypass the range limit.
    for front in [16384, 16385, 20000] {
        let scene = Scene {
            front: Some(front),
            wall: false,
            right_agent: 1,
        };
        trace(&mut w, &mut gpu, scene);
    }
}

// A direct Walsh matrix dot product. This intentionally shares neither
// the three butterfly stages in Lean nor the shader's tile exchange.
fn walsh_reference(rgb: &[u8]) -> Vec<i32> {
    let mut output = Vec::new();
    assert_eq!(rgb.len() % 24, 0);
    for row in rgb.chunks_exact(24) {
        for frequency in 0..8usize {
            let mut acc = 0;
            for (x, pixel) in row.chunks_exact(3).enumerate() {
                let luma =
                    (i32::from(pixel[0]) + 2 * i32::from(pixel[1]) + i32::from(pixel[2])) / 4;
                acc += if (x & frequency).count_ones() % 2 == 0 {
                    luma
                } else {
                    -luma
                };
            }
            output.push(acc);
        }
    }
    output
}

fn read_frame(
    w: &mut OracleWorker,
    ctx: &GpuContext,
    src: &[u8],
    size: usize,
    pos: [i16; 3],
) -> (Vec<u8>, Vec<i32>) {
    use wrela_tune::oracle::Operation;
    let [x, y, z] = pos;
    let mut fetch = |mode: &str| {
        let opts = format!(
            "terrain\n{size}\n{size}\n{mode}\n{x}\n{y}\n{}",
            i32::from(z) + 1024
        );
        let r = w.request(Operation::Scanout, src, &opts).unwrap();
        assert!(
            r.accepted && !r.artifact.is_empty(),
            "{mode}: {}",
            r.metadata
        );
        assert_eq!(r.metadata["deltaLsb"], 0);
        r
    };
    let display = fetch("reference");
    let sensor = fetch("reference-wht");
    for reply in [&display, &sensor] {
        assert_eq!(reply.metadata["parIRExecuted"], true);
        assert!(reply.metadata["stateHash"].is_u64());
        assert_eq!(
            reply.metadata["parIRPayloadHash"],
            wrela_host::fnv1a_64(&reply.artifact)
        );
    }
    assert_eq!(display.metadata["stateHash"], sensor.metadata["stateHash"]);
    let dispatch = |reply: wrela_tune::oracle::OracleReply| {
        let pipe = wrela_gpu::Scanout::new(ctx.clone(), &reply.artifact, &reply.metadata).unwrap();
        pipe.render(None).unwrap();
        pipe
    };
    let rgba = dispatch(fetch("wgsl"));
    let wht = dispatch(fetch("wgsl-wht"));
    assert!(rgba.read_wht().is_err() && wht.read_rgb().is_err());
    let rgb = rgba.read_rgb().unwrap();
    let coeffs = wht.read_wht().unwrap();
    assert_eq!(rgb.len(), size * size * 3);
    assert_eq!(coeffs.len(), size * size);
    let hash = wrela_host::fnv1a_64(&rgb);
    assert_eq!(display.metadata["frameHash"], hash);
    assert_eq!(sensor.metadata["frameHash"], hash);
    assert_eq!(rgb, display.artifact);
    assert_eq!(
        sensor.artifact,
        coeffs
            .iter()
            .flat_map(|c| c.to_le_bytes())
            .collect::<Vec<_>>()
    );
    assert_eq!(coeffs, walsh_reference(&rgb));
    (rgb, coeffs)
}

#[test]
fn hidden_referent_preserves_all_pixels_and_walsh_coefficients() {
    let mut w = worker();
    let ctx = GpuContext::acquire().unwrap();
    assert!(matches!(
        ctx.info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    ));
    let mut scene = |z, wall| {
        Scene {
            front: Some(z),
            wall,
            right_agent: 1,
        }
        .link(&mut w, false)
    };
    let near = scene(32, true);
    let far = scene(384, true);
    let open = scene(384, false);
    // Query at the positions actually reached by the real body transition.
    let mut world = World::load(&mut w, &near).unwrap();
    world.cross_check(1).unwrap();
    let [left, right] = Boundary::read(&world).positions;
    assert_eq!(left, [1, 0, 1]);
    assert_eq!(right, [257, 0, 1]);
    let before = world.state().to_owned();
    let mut observer = worker();
    for size in [16, 64] {
        let hidden = read_frame(&mut observer, &ctx, &near, size, right);
        assert_eq!(hidden, read_frame(&mut observer, &ctx, &far, size, right));
        let visible = read_frame(&mut observer, &ctx, &open, size, right);
        assert_ne!(hidden.0, visible.0);
        assert_ne!(hidden.1, visible.1);
        let exposed = read_frame(&mut observer, &ctx, &far, size, left);
        assert_ne!(
            exposed.1,
            read_frame(&mut observer, &ctx, &near, size, left).1
        );
        assert!(exposed
            .1
            .chunks_exact(8)
            .any(|c| c[1..].iter().any(|&x| x != 0)));
        assert_eq!(world.state(), before);
    }
    let bad = observer
        .request(
            wrela_tune::oracle::Operation::Scanout,
            &far,
            "terrain\n15\n16\nwgsl-wht",
        )
        .unwrap();
    assert!(!bad.accepted && bad.artifact.is_empty());
    assert_eq!(bad.metadata["code"], "E9101");
}

#[test]
fn inspect_readback_checks_rgb_and_wht_before_publishing_bytes() {
    use std::process::Command;
    let src = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let dir = std::env::temp_dir().join(format!("observation-cli-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let out = dir.join("readback");
    let run = |format: &str, width: &str| {
        Command::new(env!("CARGO_BIN_EXE_wrela"))
            .arg("inspect")
            .arg(&src)
            .args([
                "--stage", "observe", "--shape", "terrain", "--format", format, "--width", width,
                "--height", "16", "--camera", "0,0,1024", "--verify", "hardware", "--out",
            ])
            .arg(&out)
            .output()
            .unwrap()
    };
    let read = |format: &str, stride| {
        let r = run(format, "16");
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
        let info: serde_json::Value = serde_json::from_slice(&r.stdout).unwrap();
        let actual = std::fs::read(&out).unwrap();
        assert_eq!(actual.len(), 16 * 16 * stride);
        assert_eq!(info["bytesCompared"], actual.len());
        assert_eq!(info["artifactHash"], wrela_host::fnv1a_64(&actual));
        assert_eq!(info["parIRExecuted"], true);
        assert_eq!(info["parIRPayloadHash"], info["artifactHash"]);
        assert!(info["stateHash"].is_u64());
        assert!(matches!(
            info["adapter"]["deviceType"].as_str(),
            Some("IntegratedGpu" | "DiscreteGpu")
        ));
        assert_eq!(info["wgslExecutionProof"], false);
        (info, actual)
    };
    let (rgb_meta, rgb) = read("rgb", 3usize);
    let (tile_meta, bytes) = read("wht", 4usize);
    assert_eq!(tile_meta["referenceRgbHash"], rgb_meta["artifactHash"]);
    assert_eq!(tile_meta["readbackFormat"], "wht8-i32-le");
    assert_eq!(rgb_meta["readbackFormat"], "rgb8");
    assert_eq!(
        bytes,
        walsh_reference(&rgb)
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    for (format, width) in [("wht", "15"), ("garbage", "16")] {
        assert!(!run(format, width).status.success());
        assert_eq!(std::fs::read(&out).unwrap(), bytes);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn fovea_receives_observed_wht_and_rejects_wrong_zoom() {
    // Front plane at z=96. Wide ray offsets in x are 6,18,30,...,
    // crossing the edge between pixels 1 and 2. All narrow rays hit.
    // Plane light (95,108,106) gives luma 104. Sky (40,60,112)
    // gives 68. The unscaled Walsh predictions are fixed before running.
    const WIDE: [i16; 8] = [616, 0, 72, 0, 72, 0, 72, 0];
    const NARROW: [i16; 8] = [832, 0, 0, 0, 0, 0, 0, 0];
    let mut w = worker();
    let path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let source = std::fs::read_to_string(&path)
        .unwrap()
        .replace(
            "wall | (rocks @ move(128, 0, 128))",
            "box(24, 256, 16) @ move(0, 0, 112)",
        )
        .replace(
            "dynamics settle",
            r#"field zoom_pulse[Agent] : i32 = at(1, 1) @world;
               dynamics stimulate @fast (locality: 0, rewind: none) {
                 for a: Agent {
                   store Mind__command[a] = 14 + zoom_pulse[a];
                   shear zoom_pulse[a] ^= 1;
                 }
               }
               dynamics settle"#,
        );
    let redirected = source.replace("to_fix16(Body__spacing[a])", "to_fix16(2)");
    assert_ne!(source, redirected);
    let wrong = w.link_file(&path, redirected.as_bytes()).unwrap();
    assert!(wrong.accepted, "{}", wrong.metadata);
    let read = |world: &World<'_>, a| {
        world
            .read_field::<[i16; 24]>("Sense__sensorium", a)
            .unwrap()
    };
    let (wrong_packet, wrong_activation) = {
        let mut mutant = World::load(&mut w, &wrong.artifact).unwrap();
        mutant.cross_check(2).unwrap();
        assert_eq!(mutant.read_field::<i32>("Body__spacing", 0).unwrap(), 2);
        // The second command has already changed the zoom for tick 3.
        let packet = read(&mutant, 0);
        assert_eq!(packet[14] & 16, 16);
        assert_eq!(packet[..8], WIDE);
        assert_ne!(packet[..8], NARROW);
        (
            packet,
            mutant.read_field::<i32>("Mind__activation", 0).unwrap(),
        )
    };
    let standard = w.link_file(&path, source.as_bytes()).unwrap();
    assert!(standard.accepted, "{}", standard.metadata);
    let src = &standard.artifact;
    let ctx = GpuContext::acquire().unwrap();
    for (size, expected) in [(16, WIDE), (128, NARROW)] {
        let (pixels, coeffs) = read_frame(&mut w, &ctx, src, size, [0; 3]);
        let i = size / 2 * (size + 1);
        assert_eq!(coeffs[i..i + 8], expected.map(i32::from));
        assert_eq!(
            walsh_reference(&pixels[3 * i..3 * (i + 8)]),
            expected.map(i32::from)
        );
    }
    let mut boundaries = vec![];
    let report = verify_tiled(&mut w, src, 4, &mut Some(ctx), |tick, world| {
        boundaries.push(tick);
        for a in 0..2 {
            let packet = read(world, a);
            if tick == 0 {
                assert_eq!(packet, [0; 24]);
                continue;
            }
            let narrow = tick >= 2 && tick as usize % 2 == a;
            assert_eq!(
                packet[..8],
                if narrow { NARROW } else { WIDE },
                "tick {tick}, owner {a}"
            );
            if tick == 2 && a == 0 {
                assert_eq!(packet[8..], wrong_packet[8..]);
                assert_ne!(
                    world.read_field::<i32>("Mind__activation", a)?,
                    wrong_activation
                );
            }
            assert_eq!(packet[8..14], [96, 0, 0, -8, 0, 0]);
            assert_eq!(packet[14], if narrow { 31 } else { 15 });
            assert_eq!(packet[15], ((tick - 1) & 1) as i16);
            if tick % 2 == 0 {
                assert_eq!(packet[16..], [0; 8]);
            }
            assert_eq!(
                world.read_field::<i32>("Body__action", a)?,
                if tick as usize % 2 == a { 15 } else { 14 }
            );
            assert_eq!(world.read_field::<i32>("Sense__cursor", a)?, 0);
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(boundaries, [0, 1, 2, 3, 4]);
    assert_eq!(report["ok"], true, "{report}");
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(report["hardwareExecuted"], true);
    assert_eq!(report["scheduledParSteps"], 4);
    assert_eq!(report["sram"]["boundariesCompared"], 4);
}
