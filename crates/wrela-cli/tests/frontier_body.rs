//! Reference predictions measured in raw Q8.8 coordinates and integer mJ.
//! Only the test stimulus writes the command port from a lane number.
//! It sits outside the private policy. All physical work, sensor delivery,
//! and spending run on the linked, production dynamics.
use std::path::{Path, PathBuf};
use wrela_cli::inspect::verify_tiled;
use wrela_host::{abi::Fix16, Vec3Fix16};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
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

fn link(w: &mut OracleWorker, path: &Path, source: &str) -> Vec<u8> {
    let r = w.link_file(path, source.as_bytes()).unwrap();
    assert!(r.accepted, "{}: {}", path.display(), r.metadata);
    r.artifact
}

const EMBODIED: &str = include_str!("../../../cartridges/showcase/EmbodiedWorld.Wrela");
const TONAL: i32 = 0x76543210;

fn stimulate(w: &mut OracleWorker, source: &str, lanes: usize, stimulus: &str) -> Vec<u8> {
    assert_eq!(source.matches("index Agent = fin(2);").count(), 1);
    assert_eq!(source.matches("dynamics settle").count(), 1);
    assert_eq!(source.matches("== 480;").count(), 1);
    let src = source
        .replace("== 480;", &format!("== {};", 240 * lanes))
        .replace(
            "index Agent = fin(2);",
            &format!("index Agent = fin({lanes});"),
        )
        .replace(
            "dynamics settle",
            &format!(
                r#"field pulse[Agent] : i32 = 0 @world;
        dynamics stimulate @fast (locality: 0, rewind: none) {{
          for a: Agent {{
            {stimulus}
            shear pulse[a] += 1;
          }}
        }}
        dynamics settle"#
            ),
        );
    link(
        w,
        &root().join("cartridges/showcase/EmbodiedWorld.Wrela"),
        &src,
    )
}

fn word(w: &World<'_>, name: &str, a: usize) -> i32 {
    w.read_field::<i32>(name, a).unwrap()
}
fn position(w: &World<'_>, name: &str, a: usize) -> [i16; 3] {
    w.read_field::<Vec3Fix16>(name, a).unwrap().0
}
fn ledger(w: &World<'_>, a: usize) -> [i32; 4] {
    [
        "Body__charge",
        "Body__reserve",
        "Body__heat",
        "Body__acoustic",
    ]
    .map(|name| word(w, name, a))
}

fn all_paths(report: &serde_json::Value, steps: u32) {
    assert_eq!(report["ok"], true, "{report}");
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(report["hardwareExecuted"], true);
    assert_eq!(report["scheduledParSteps"], steps);
    assert_eq!(report["sram"]["boundariesCompared"], steps);
}

const THRUST: [[i16; 2]; 8] = [
    [1, 1],
    [1, 0],
    [1, -1],
    [0, -1],
    [-1, -1],
    [-1, 0],
    [-1, 1],
    [0, 1],
];
// Price and acoustic part for the unit-strength stimulus.
const PRICE: [i32; 21] = [
    1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 1, 1, 4, 2, 2, 2, 5, 2, 4,
];
const SOUND: [i32; 21] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 3, 0, 3,
];

#[test]
fn body_schema_swaps_axes_and_rejects_a_duplicated_axis() {
    let mut worker = worker();
    let mut gpu = None;
    let path = root().join("cartridges/examples/Thrust.Wrela");
    let original = std::fs::read_to_string(&path).unwrap();
    for bad in [true, false] {
        let code = if bad {
            original.replace("Body__schema[a] == 1", "Body__schema[a] == 2")
        } else {
            original.clone()
        };
        let src = link(&mut worker, &path, &code);
        let report = verify_tiled(&mut worker, &src, 2, &mut gpu, |tick, w| {
            let t = tick as i16;
            assert_eq!(
                position(w, "position", 0),
                if bad { [t, 0, 0] } else { [0, 0, t] }
            );
            assert_eq!(position(w, "position", 1), [t, 0, 0]);
            Ok(())
        })
        .unwrap();
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["ok"], !bad);
        assert_eq!(
            report["lawMonitor"]["separated"]["firstFailedStep"].as_u64(),
            bad.then_some(1)
        );
        assert_eq!(
            report["lawMonitor"]["paid"]["firstFailedStep"],
            serde_json::Value::Null
        );
        assert_eq!(report["probes"]["east"], if bad { 4 } else { 2 });
    }
}

#[test]
fn bounded_steering_changes_the_hit_and_never_silently_clips() {
    let mut worker = worker();
    let mut gpu = None;
    let original = include_str!("../../../cartridges/examples/Gaze.Wrela");
    for (aim, want) in [
        ("at(0, 128)", [-1, -1]),
        ("at(0, 256)", [56, -1]),
        ("at(1, 256)", [-1, 56]),
    ] {
        let src = original.replace("at(0, 256)", aim);
        let report = verify_tiled(&mut worker, src.as_bytes(), 2, &mut gpu, |tick, w| {
            for (i, expected) in want.iter().enumerate() {
                assert_eq!(
                    w.read_field::<Fix16>("depth", i).unwrap().0,
                    if tick == 0 { 0 } else { *expected },
                    "tick {tick} eye {i}"
                );
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["ok"], want.contains(&56));
        assert_eq!(
            report["lawMonitor"]["visible"]["firstFailedStep"].as_u64(),
            (!want.contains(&56)).then_some(1)
        );
    }
    for unsafe_axis in ["lateral", "clamp(lateral, -257, 256)", "257"] {
        let src = original.replace("clamp(lateral, -256, 256)", unsafe_axis);
        let r = worker
            .request(Operation::Inspect, src.as_bytes(), "wgsl")
            .unwrap();
        let block = &r.metadata["blocked"];
        assert!(r.artifact.is_empty());
        assert_eq!(block["code"], "E9110");
        assert_eq!(
            &src[block["byteStart"].as_u64().unwrap() as usize
                ..block["byteEnd"].as_u64().unwrap() as usize],
            unsafe_axis
        );
    }
}

#[test]
fn every_command_has_a_paid_physical_effect() {
    let mut worker = worker();
    let mut gpu = None;
    let mut observed = [false; 21];
    // For release the hand must already hold the handle. For wide zoom
    // the first pulse selects the fovea. The follow-up thrust distinguishes
    // grasp, release and a contact impulse from setting a flag.
    for (start, lanes) in [(0, 11), (11, 10)] {
        let stimulus = format!(
            r#"
            let id = to_i32(a) + {start};
            let pre = if id == 10 {{ 9 }} else {{ if id == 15 {{ 14 }} else {{ 0 }} }};
            let follow = if id >= 9 && id <= 11 {{ 1 }} else {{ 0 }};
            store Mind__command[a] = if pulse[a] == 0 {{ pre }} else {{ if pulse[a] == 1 {{ id }} else {{ follow }} }};
            store Mind__force[a] = 1;
            store Mind__aperture[a] = 6;
            store Mind__tilt[a] = 0;
            store Mind__distance[a] = 128;
            store Mind__voice[a] = {TONAL};
        "#
        );
        let src = stimulate(&mut worker, EMBODIED, lanes, &stimulus);
        let mut accounts = vec![[48, 192, 0, 0]; lanes];
        let mut boundaries = vec![];
        let report = verify_tiled(&mut worker, &src, 4, &mut gpu, |tick, w| {
            boundaries.push(tick);
            for (a, budget) in accounts.iter_mut().enumerate() {
                let id = a + start;
                let cmd = match (tick, id) {
                    (1, 10) => 9,
                    (1, 15) => 14,
                    (2, _) => id,
                    (3.., 9..=11) => 1,
                    _ => 0,
                };
                if tick != 0 {
                    let recovered = if cmd == 0 { 4 } else { 0 };
                    budget[0] += recovered - PRICE[cmd];
                    budget[1] -= recovered;
                    budget[2] += PRICE[cmd] - SOUND[cmd];
                    budget[3] += SOUND[cmd];
                }
                assert_eq!(
                    word(w, "Body__action", a),
                    cmd as i32,
                    "action tick {tick} id {id}"
                );
                assert_eq!(ledger(w, a), *budget, "ledger tick {tick} id {id}");
                assert!(budget.iter().all(|&x| x >= 0) && budget.iter().sum::<i32>() == 240);
                if tick == 2 {
                    observed[id] = true;
                    match id {
                        0 => {
                            assert_eq!(position(w, "pos", a), [0; 3]);
                            assert_eq!(budget[0], 54);
                        }
                        1..=8 => {
                            let [x, z] = THRUST[id - 1];
                            assert_eq!(position(w, "pos", a), [x, 0, z], "position command {id}");
                            assert_eq!(position(w, "vel", a), [x, 0, z], "velocity command {id}");
                        }
                        9 => assert_eq!(word(w, "Body__grip", a), 6),
                        10 => assert_eq!(word(w, "Body__grip", a), 0),
                        11 => assert_eq!(position(w, "Body__handle", a), [0, 0, 1]),
                        12 | 13 => {
                            assert_eq!(word(w, "Body__gaze", a), if id == 12 { 32 } else { -32 })
                        }
                        14 | 15 => {
                            assert_eq!(word(w, "Body__spacing", a), if id == 14 { 1 } else { 2 })
                        }
                        16..=19 => {} // see receipt on tick 3
                        20 => {
                            assert_eq!(word(w, "Body__emission", a), 1);
                            assert_eq!(word(w, "Body__modes", a), TONAL);
                            assert_eq!(word(w, "Body__pointing", a), 128);
                        }
                        _ => unreachable!(),
                    }
                }
                if tick == 3 {
                    if (9..=11).contains(&id) {
                        assert_eq!(position(w, "pos", a), [1, 0, 1]);
                        let handle = match id {
                            9 => [1, 0, 1],
                            10 => [0; 3],
                            _ => [0, 0, 1],
                        };
                        assert_eq!(position(w, "Body__handle", a), handle, "after command {id}");
                    }
                    let packet = w.read_field::<[i16; 24]>("Sense__sensorium", a)?;
                    assert_eq!(packet[15], 0, "expected active senses at tick 3");
                    for (verb, name, value) in [
                        (16, "Mind__electric", 96),
                        (17, "Mind__temperature", word(w, "heat", 7)),
                        (18, "Mind__echo", 360),
                        (19, "Mind__odour", word(w, "scent", 7)),
                    ] {
                        assert!(value > 0, "missing positive control {name}");
                        let bit = 64 << (verb - 16);
                        assert_eq!(packet[14] & bit != 0, id == verb, "validity {id} {verb}");
                        assert_eq!(
                            i32::from(packet[verb]),
                            if id == verb { value } else { 0 },
                            "packet {name} after command {id}"
                        );
                        assert_eq!(
                            word(w, name, a),
                            if id == verb { value } else { 0 },
                            "{name} after command {id}"
                        );
                    }
                    assert_eq!(word(w, "Body__emission", a), 0);
                    assert_eq!(word(w, "Body__modes", a), 0);
                }
                if tick == 4 {
                    for name in [
                        "Mind__electric",
                        "Mind__temperature",
                        "Mind__echo",
                        "Mind__odour",
                    ] {
                        assert_eq!(word(w, name, a), 0, "stale {name} after command {id}");
                    }
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(boundaries, [0, 1, 2, 3, 4]);
        all_paths(&report, 4);
    }
    assert_eq!(observed, [true; 21]);
}

const AUDIBLE: &str = include_str!("../../../cartridges/examples/Audibility.Wrela");

#[test]
fn packed_segment_gate_and_redirected_speaker() {
    let mut worker = worker();
    let mut gpu = None;
    let sealed = AUDIBLE.replace("move(32, 8, 0)", "move(32, 0, 0)");
    // The wall control on its own would also pass with a broken receiver.
    // Feed both ends from the near side and require the silence law to fail.
    let silent = sealed.replace("== 23;", "== 0;");
    let wrong = silent.replace("pos[b]", "pos[a]");
    for (src, samples, valid) in [
        (AUDIBLE.to_owned(), vec![23, 0], true),
        (sealed, vec![0, 0], false),
        (silent, vec![0, 0], true),
        (wrong, vec![23, 0], false),
        // Negative initial payload, odd packed tail and a different speaker.
        (
            AUDIBLE
                .replace("fin(2)", "fin(3)")
                .replace("at(1, 23)", "at(2, 4294967279)")
                .replace("== 23;", "== -34;"),
            vec![-17, -17, 0],
            true,
        ),
    ] {
        let mut trace = vec![];
        let report = verify_tiled(&mut worker, src.as_bytes(), 2, &mut gpu, |tick, w| {
            trace.push(tick);
            for (a, sample) in samples.iter().enumerate() {
                assert_eq!(
                    word(w, "heard", a),
                    if tick == 0 { 0 } else { *sample },
                    "tick {tick} receiver {a}"
                );
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(trace, [0, 1, 2]);
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["scheduledParSteps"], 2);
        assert_eq!(report["sram"]["boundariesCompared"], 2);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
        assert_eq!(report["ok"], valid, "{report}");
        assert_eq!(
            report["lawMonitor"]["received"]["firstFailedStep"].as_u64(),
            (!valid).then_some(1)
        );
    }
    let race = AUDIBLE.replace(
        "store heard[a]",
        "store pos[a] = vec3(1, 0, 0); store heard[a]",
    );
    let r = worker
        .request(Operation::Inspect, race.as_bytes(), "ssa")
        .unwrap();
    let block = &r.metadata["blocked"];
    assert_eq!(block["code"], "E9110", "{}", r.metadata);
    assert!(
        block["reason"]
            .as_str()
            .unwrap()
            .contains("written by this loop"),
        "{block}"
    );
    assert_eq!(
        &race[block["byteStart"].as_u64().unwrap() as usize
            ..block["byteEnd"].as_u64().unwrap() as usize],
        "pos[b]"
    );
    verify_tiled(&mut worker, race.as_bytes(), 2, &mut gpu, |_, _| {
        panic!("race dispatched")
    })
    .expect_err("packed alias must fail before dispatch");
}

type Snapshot = std::collections::BTreeMap<String, Vec<u8>>;

fn hearing_trial(
    w: &mut OracleWorker,
    gpu: &mut Option<wrela_gpu::GpuContext>,
    programs: &mut wrela_cli::inspect::WatchPrograms,
    nonce: u32,
    target: u32,
    present: bool,
    intercept: bool,
) -> Vec<Vec<Snapshot>> {
    // Listener 1 is behind a wall. 2 and 3 straddle radius 4. Listener
    // 4 has a clear path to the speaker but the slab halfway along the
    // diagonal to the indicated point is opaque. 5 is a nearby control.
    let scene = format!(
        "(box(8, 32, 32) @ move(-256, 0, 0)) | (box(16, 32, 8) @ move(256, 0, {}))",
        target / 2
    );
    let scene = if intercept {
        // Only the speaker-to-point path is blocked for listeners 2 and 5.
        format!("({scene}) | (box(2, 2, 2) @ move(0, 0, {}))", target / 2)
    } else {
        scene
    };
    let mount = format!(
        r#"field stimulus[Agent] : i32 = at(0, {nonce}) @world;
        field enabled[Agent] : i32 = at(0, {}) @world;
        field forced[Agent] : i32 = 0 @world;
        dynamics mount @fast (locality: 0, rewind: none) {{
          for a: Agent {{
            let x = match to_i32(a) {{ 1 => -512; 4 => 512; _ => 0; }};
            let y = match to_i32(a) {{ 2 => 1024; 3 => 1025; 5 => 64; _ => 0; }};
            store pos[a] = vec3(to_fix16(x), to_fix16(y), 0);
          }}
        }}
        dynamics sense"#,
        u8::from(present)
    );
    // External actuator fixture only. Retain every listener's unmodified
    // private proposal, but keep its body still and quiet for the trial.
    let world = EMBODIED
        .replace("wall | (rocks @ move(128, 0, 128))", &scene)
        .replace("dynamics sense", &mount)
        .replace(
            "Body__floor_guard(Mind__command[a]",
            "Body__floor_guard(forced[a]",
        );
    let controls = format!(
        r#"let emit = enabled[a] == 1 && (pulse[a] == 0 || pulse[a] == 2);
        store forced[a] = if emit {{ 20 }} else {{ 0 }};
        store Mind__distance[a] = if emit {{ if pulse[a] == 0 {{ {target} }} else {{ 0 }} }} else {{ Mind__distance[a] }};
        store Mind__voice[a] = if emit {{ stimulus[a] }} else {{ Mind__voice[a] }};"#
    );
    let src = stimulate(w, &world, 6, &controls);
    let mut history = vec![];
    let observe = |tick: u32, step: &World<'_>| {
        assert_eq!(history.len(), tick as usize);
        let paid = present && (tick == 1 || tick == 3);
        assert_eq!(word(step, "Body__emission", 0), i32::from(paid));
        assert_eq!(
            word(step, "Body__modes", 0) as u32,
            if paid { nonce } else { 0 }
        );
        assert_eq!(
            word(step, "Body__pointing", 0) as u32,
            if paid && tick == 1 { target } else { 0 }
        );
        let mut rows = vec![];
        for a in 0..6 {
            let open = match a {
                2 | 5 => (!intercept && tick == 2) || tick == 4,
                4 => tick == 4,
                _ => false,
            };
            assert_eq!(
                word(step, "Mind__heard", a) as u32,
                if present && open { nonce } else { 0 },
                "tick {tick} receiver {a} pressure at target {target}, nonce {nonce:#x}"
            );
            assert_eq!(ledger(step, a).iter().sum::<i32>(), 240);
            let mut fields = step.manifest.field_row(step.state(), "Mind__", a)?;
            assert_eq!(fields["field.Mind__belief"].len(), 512);
            fields.extend(step.manifest.field_row(step.state(), "Sense__", a)?);
            let packet = step.read_field::<[i16; 24]>("Sense__sensorium", a)?;
            if tick > 0 {
                assert_eq!(packet[15], ((tick - 1) & 1) as i16);
                if tick % 2 == 0 {
                    for j in 0..8 {
                        let expected = if present && open {
                            // Extract one signed nibble independently of the source shifts.
                            let low = ((nonce >> (4 * j)) & 15) as i16;
                            if low >= 8 {
                                low - 16
                            } else {
                                low
                            }
                        } else {
                            0
                        };
                        assert_eq!(
                            packet[16 + j],
                            expected,
                            "pressure {j} tick {tick} agent {a}"
                        );
                    }
                }
            }
            fields.extend(step.manifest.field_row(step.state(), "Body__", a)?);
            fields.extend(step.manifest.field_row(step.state(), "pos", a)?);
            fields.extend(step.manifest.field_row(step.state(), "vel", a)?);
            rows.push(fields);
        }
        history.push(rows);
        Ok(())
    };
    let result = if std::env::var_os("WRELA_COLD_CHECKS").is_some() {
        verify_tiled(w, &src, 4, gpu, observe)
    } else {
        programs.compare(w, &src, 4, gpu, observe)
    }
    .unwrap();
    all_paths(&result, 4);
    assert_eq!(history.len(), 5);
    history
}

#[test]
fn hearing_requires_paid_range_and_both_referent_paths() {
    use std::hash::{BuildHasher, RandomState};
    let seed: u64 = std::env::var("WRELA_HEARING_SEED")
        .map(|s| s.parse().unwrap())
        .unwrap_or_else(|_| RandomState::new().hash_one("acoustic-visibility"));
    eprintln!("replay with WRELA_HEARING_SEED={seed}");
    let target = 192 + ((seed >> 17) as u32 & 127) * 2;
    let left = seed as u32 | 1;
    let mut right = (seed >> 32) as u32 | 1;
    if (right ^ left ^ ((right ^ left) >> 16)) & 65535 == 0 {
        right ^= 2;
    }
    let mut w = worker();
    let mut gpu = None;
    let mut programs = wrela_cli::inspect::WatchPrograms::default();
    for (present, intercept) in [(true, false), (true, true), (false, false)] {
        let one = hearing_trial(
            &mut w,
            &mut gpu,
            &mut programs,
            left,
            target,
            present,
            intercept,
        );
        let two = hearing_trial(
            &mut w,
            &mut gpu,
            &mut programs,
            right,
            target,
            present,
            intercept,
        );
        for tick in 0..=4 {
            for a in 1..6 {
                let reached = present
                    && match a {
                        2 | 5 => tick == 4 || (!intercept && tick >= 2),
                        4 => tick == 4,
                        _ => false,
                    };
                let x = &one[tick][a];
                let y = &two[tick][a];
                if reached {
                    if tick == 2 || a == 4 || intercept {
                        assert_ne!(
                            x["field.Mind__activation"], y["field.Mind__activation"],
                            "disconnected receiver {a} at tick {tick}"
                        );
                    }
                } else {
                    assert!(x.keys().eq(y.keys()));
                    for (col, bytes) in x {
                        assert_eq!(
                            bytes, &y[col],
                            "first leak in {col} tick {tick} receiver {a} seed {seed}"
                        );
                    }
                }
            }
        }
    }
}
#[test]
fn layer_a_reads_current_same_owner_charge_on_audio_page() {
    use wrela_host::{CartridgeManifest, WrelaHost};
    use wrela_tune::world::{
        live::{Live, Plan},
        tape::Tape,
    };

    let client =
        OracleClient::discover(Some(&root().join("spec/.lake/build/bin/wrela-oracle"))).unwrap();
    let fresh = "Moral__layer_a_floor(base_cmd, lane24(sample, 12))";
    let old = "Moral__layer_a_floor(base_cmd, cur_energy)";
    for (name, compare_stale) in [("EmbodiedFrontier", true), ("FrontierWorld", false)] {
        let path = root().join(format!("cartridges/showcase/{name}.Wrela"));
        let source = std::fs::read_to_string(&path).unwrap();
        assert_eq!(source.matches(fresh).count(), 1);
        for stale in [false, true].into_iter().filter(|a| !*a || compare_stale) {
            // Only the constitution's final energy input differs. This is
            // a falsifier, not a new sensor or host-injected motor command.
            let arm = if stale {
                source.replace(fresh, old)
            } else {
                source.clone()
            };
            let mut compiler = client.spawn_worker().unwrap();
            let src = link(&mut compiler, &path, &arm);
            let isolation = compiler
                .request(Operation::Inspect, &src, "isolation")
                .unwrap();
            assert_eq!(isolation.metadata["privateHistory"], true);
            assert_eq!(
                isolation.metadata["actuatorEgress"]["paidHandoff"]["proved"],
                true
            );
            let abi = compiler.request(Operation::Inspect, &src, "abi").unwrap();
            let artifact = compiler.request(Operation::Inspect, &src, "wasm").unwrap();
            assert!(abi.accepted && artifact.accepted);
            let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
            let mut vm = WrelaHost::with_layout(manifest.layout().into())
                .unwrap()
                .instantiate_cartridge(&artifact.artifact, &artifact.metadata, manifest)
                .unwrap();

            let events = if name == "FrontierWorld" {
                (0..18u32)
                    .map(|at| {
                        serde_json::json!({"at":at,"channel":"env_drive",
                    "bytes":(8u32 | 43<<8 | 245<<16).to_le_bytes()})
                    })
                    .collect::<Vec<_>>()
            } else {
                vec![]
            };
            let tape: Tape =
                serde_json::from_value(serde_json::json!({"version":1,"ticks":18,"events":events}))
                    .unwrap();
            let plan = Plan {
                linked: &src,
                dependencies: arm.as_bytes(),
                tape: &tape,
                detectors: &[],
            };
            let mut authority = client.spawn_worker().unwrap();
            let mut live = Live::start(&mut authority, plan).unwrap();
            vm.state_mut().copy_from_slice(live.world().state());
            vm.input_mut().copy_from_slice(live.world().input());
            vm.output_mut().copy_from_slice(live.world().output());
            let mut healthy_paid_audio = false;
            for tick in 1..=18u32 {
                let entering = [0, 1, 2, 3].map(|i| ledger(live.world(), i));
                let receipt = live
                    .advance_receipted(|events, candidate| {
                        for e in events {
                            assert!(vm.push_channel(&e.channel, &e.bytes).unwrap());
                        }
                        vm.step_v2(2_000_000).map_err(|e| e.to_string())?;
                        assert!(
                            vm.state() == candidate.state()
                                && vm.input() == candidate.input()
                                && vm.output() == candidate.output()
                        );
                        Ok(())
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(receipt.boundary(), u64::from(tick));
                let w = live.world();
                for (a, [charge, reserve, ..]) in entering.into_iter().enumerate() {
                    let packet: [i16; 24] = w.read_field("Sense__sensorium", a).unwrap();
                    let action = word(w, "Body__action", a);
                    let after = ledger(w, a);
                    assert_eq!(i32::from(packet[12]), charge);
                    if !stale && charge <= 5 {
                        assert_eq!(action, 0);
                    }
                    if packet[15] == 1 && charge > 5 && action > 0 {
                        healthy_paid_audio = true;
                        assert!(charge - after[0] > 0);
                    }
                    if name == "EmbodiedFrontier" && tick == 18 && a == 0 {
                        assert_eq!((charge, packet[15], word(w, "Mind__energy", a)), (5, 1, 8));
                        assert_eq!(action, if stale { 15 } else { 0 });
                        assert_eq!(
                            charge + reserve - after[0] - after[1],
                            if stale { 2 } else { 1 }
                        );
                    }
                }
            }
            assert!(
                healthy_paid_audio,
                "{name} must not pass by refusing every action"
            );
        }
    }
}
