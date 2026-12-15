//! Lifetime of a raw sample, and projection of all old vector components.
use std::path::Path;
use wrela_cli::inspect::verify_tiled;
use wrela_host::Vec3Fix16;
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};

const PACKET: &str = include_str!("../../../cartridges/examples/Packet.Wrela");

fn worker() -> OracleWorker {
    let worker =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    OracleClient::discover(Some(&worker))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

#[test]
fn store_requires_irreversible_scope_and_keeps_blanket() {
    let mut worker = worker();
    for (old, replacement, code) in [
        ("rewind: none", "rewind: landauer", "E3008"),
        ("store signal[a] =", "shear signal[a] +=", "E3008"),
        (
            "store command[a] = signal[a];",
            "store command[a] = command[a];",
            "E3005",
        ),
        (
            "store command[a] = signal[a];",
            "store signal[a] = 0;",
            "E3005",
        ),
        (
            "store command[a] = signal[a];",
            "for b: Agent { store command[b] = signal[a]; }",
            "E3005",
        ),
        (
            "store command[a] = signal[a];",
            "for b: Agent { store command[a] = signal[b]; }",
            "E3005",
        ),
        (
            "store command[a] = signal[a];",
            "store absent[a] = 1;",
            "E3002",
        ),
        (
            "store command[a] = signal[a];",
            "store command[a] = true;",
            "E3001",
        ),
    ] {
        let source = PACKET.replace(old, replacement);
        let r = worker
            .request(Operation::Check, source.as_bytes(), "")
            .unwrap();
        assert!(!r.accepted, "accepted {replacement}");
        assert_eq!(r.metadata["code"], code, "{replacement} {}", r.metadata);
        let start = r.metadata["byteStart"].as_u64().unwrap() as usize;
        let end = r.metadata["byteEnd"].as_u64().unwrap() as usize;
        assert!(!source[start..end].is_empty(), "{replacement}");
    }
}

#[test]
fn next_packet_must_replace_the_previous_one() {
    let mut worker = worker();
    let mut gpu = None;
    for initial in [3, 5] {
        let mut samples = vec![];
        let source = PACKET.replace("= 3 @sensorium", &format!("= {initial} @sensorium"));
        let report = verify_tiled(&mut worker, source.as_bytes(), 4, &mut gpu, |tick, w| {
            samples.push(tick);
            let next = if tick % 2 == 0 { initial } else { 7 - initial };
            for a in 0..2 {
                assert_eq!(
                    w.read_field::<i32>("signal", a).unwrap(),
                    next,
                    "signal tick {tick} agent {a}"
                );
                assert_eq!(
                    w.read_field::<i32>("command", a).unwrap(),
                    if tick == 0 { 0 } else { next },
                    "command tick {tick} agent {a}"
                );
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(samples, [0, 1, 2, 3, 4]);
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
        assert_eq!(report["scheduledParSteps"], 4);
    }
}

#[test]
fn simultaneous_rhs_and_ordered_stores_on_odd_length_columns() {
    let src = r#"world Rotate {
      index I = fin(3);
      clock fast = @1x;
      field axis[I] : vec3<fix16> = 0;
      field z[I] : fix16 = 0;
      dynamics turn @fast (locality: 0, rewind: none) {
        for a: I {
          store axis[a] = vec3(to_fix16(to_i32(a) + 1), -2, 9);
          store axis[a] = vec3((axis[a]).z, (axis[a]).x, (axis[a]).y);
          store z[a] = (axis[a]).z;
        }
      }
    }"#;
    let report = verify_tiled(&mut worker(), src.as_bytes(), 2, &mut None, |tick, w| {
        if tick != 0 {
            for i in 0..3 {
                assert_eq!(
                    w.read_field::<Vec3Fix16>("axis", i).unwrap().0,
                    [9, i as i16 + 1, -2]
                );
                assert_eq!(
                    w.read_field::<wrela_host::abi::Fix16>("z", i).unwrap().0,
                    -2
                );
            }
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(report["hardwareExecuted"], true);
}

const RECEIVER: &str = include_str!("../../../cartridges/examples/Receiver.Wrela");

#[test]
fn receipt_and_aliasing_are_distinct_obligations() {
    let mut worker = worker();
    let mut gpu = None;
    for (source, expected) in [
        (RECEIVER.to_owned(), [23, 0]),
        (RECEIVER.replace("at(2, 23)", "at(3, 23)"), [0, 23]),
        (RECEIVER.replace("to_i32(a) + 2", "2"), [23, 23]),
    ] {
        let bad = expected == [23, 23];
        let mut boundaries = vec![];
        let report = verify_tiled(&mut worker, source.as_bytes(), 2, &mut gpu, |tick, w| {
            boundaries.push(tick);
            for (i, m) in expected.iter().enumerate() {
                let want = if tick == 0 { 0 } else { *m };
                assert_eq!(
                    w.read_field::<i32>("signal", i).unwrap(),
                    want,
                    "sample tick {tick} agent {i}"
                );
                assert_eq!(
                    w.read_field::<i32>("command", i).unwrap(),
                    if want == 0 { 0 } else { 17 },
                    "command tick {tick} agent {i}"
                );
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(boundaries, [0, 1, 2]);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["ok"], !bad);
        assert_eq!(report["probes"]["sent"], if bad { 34 } else { 17 });
        assert_eq!(
            report["lawMonitor"]["distinct"]["firstFailedStep"].as_u64(),
            bad.then_some(1)
        );
        assert_eq!(report["lawMonitor"]["conserved"]["samples"], 2);
        let r = worker
            .request(Operation::Inspect, source.as_bytes(), "laws")
            .unwrap();
        assert!(r.accepted, "{}", r.metadata);
        assert_eq!(r.metadata["laws"][0]["proved"], true, "{}", r.metadata);
    }
    let race = RECEIVER
        .replace("c: Cell, value", "c: Agent, value")
        .replace("heat[c] } else", "signal[c] } else");
    for src in [race.clone(), race.replace("signal[c]", "prev signal[c]")] {
        let r = worker
            .request(Operation::Inspect, src.as_bytes(), "ssa")
            .unwrap();
        let block = &r.metadata["blocked"];
        assert_eq!(r.metadata["usedForEmission"], false, "{}", r.metadata);
        assert_eq!(block["code"], "E9110");
        assert!(
            block["reason"]
                .as_str()
                .unwrap()
                .contains("written by this loop"),
            "{block}"
        );
        assert_eq!(
            &src[block["byteStart"].as_u64().unwrap() as usize
                ..block["byteEnd"].as_u64().unwrap() as usize],
            "signal[c]"
        );
        let result = verify_tiled(&mut worker, src.as_bytes(), 2, &mut gpu, |_, _| {
            panic!("race dispatched")
        });
        let error = result
            .expect_err("race must be rejected before dispatch")
            .to_string();
        assert!(
            error.contains("E9110") && error.contains("written by this loop"),
            "{error}"
        );
        for stage in ["wasm", "wasm-scalar", "wgsl", "sram"] {
            let b = worker
                .request(Operation::Inspect, src.as_bytes(), stage)
                .unwrap();
            // Inspection itself returns the diagnostic. Emission must fail.
            assert!(b.accepted, "lost {stage} diagnostic {}", b.metadata);
            assert_eq!(b.metadata["stage"], stage);
            assert_eq!(b.metadata["exactLowering"], false);
            assert_eq!(&b.metadata["blocked"], block);
            assert!(
                b.artifact.is_empty(),
                "unexpected {stage} artifact {}",
                b.metadata
            );
        }
    }
}

#[test]
fn resident_storage_is_limited_by_bytes_and_handles_many_columns() {
    let mut worker = worker();
    let mut gpu = None;
    let fixture = |fields, lanes| {
        let mut src = format!("world Columns {{ index I = fin({lanes}); clock fast = @1x;\n");
        for i in 0..fields {
            src += &format!("field x{i}[I] : i32 = {i};\n");
        }
        src += "dynamics bump @fast (locality: 0, rewind: none) { for i: I {\n";
        for i in 0..fields {
            src += &format!("store x{i}[i] = x{i}[i] + {};\n", i + 1);
        }
        src += "} } }";
        src
    };
    for (fields, lanes) in [(32, 2), (50, 3), (32, 128)] {
        let src = fixture(fields, lanes);
        let r = worker
            .request(Operation::Inspect, src.as_bytes(), "sram")
            .unwrap();
        assert!(r.accepted, "{}", r.metadata);
        let text = std::str::from_utf8(&r.artifact).unwrap();
        assert_eq!(text.matches("var<workgroup>").count(), 1);
        let verdict = verify_tiled(&mut worker, src.as_bytes(), 2, &mut gpu, |tick, world| {
            for i in 0..fields {
                let col = format!("x{i}");
                let expected = i as i32 + (i + 1) as i32 * tick as i32;
                for j in 0..lanes {
                    assert_eq!(
                        world.read_field::<i32>(&col, j).unwrap(),
                        expected,
                        "tick {tick} field {col} lane {j}"
                    );
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(verdict["sram"]["sharedBytes"], fields * lanes * 4);
        assert_eq!(verdict["sram"]["boundariesCompared"], 2);
        assert_eq!(verdict["hardwareExecuted"], true);
        assert_eq!(verdict["verified"].as_array().unwrap().len(), 6);
    }
    let too_big = fixture(32, 129);
    let r = worker
        .request(Operation::Inspect, too_big.as_bytes(), "sram")
        .unwrap();
    assert!(!r.accepted && r.artifact.is_empty(), "{}", r.metadata);
    assert_eq!(r.metadata["code"], "E9113");
    assert!(r.metadata["message"].as_str().unwrap().contains("16 KiB"));
}

// A policy may pass the language's blanket check while the world writes
// its command before or after the policy. The source proof must refuse it.
#[test]
fn private_history_protects_every_commit_and_rejects_world_injection() {
    let mut worker = worker();
    let extra = "dynamics bypass @fast (locality: 0, rewind: none) {
        for a: Agent { store command[a] = 7; }
    }";
    for (source, expected) in [
        (PACKET.to_owned(), true),
        (PACKET.replace("fin(2)", "fin(3)"), true),
        (
            PACKET.replace("dynamics forward", &format!("{extra} dynamics forward")),
            false,
        ),
        (
            PACKET.replace("law bounded", &format!("{extra} law bounded")),
            false,
        ),
        (PACKET.replace("blanket(a)", ""), false),
        (
            PACKET.replace(
                "store command[a] = signal[a];",
                "store command[a] = prev signal[a];",
            ),
            false,
        ),
    ] {
        let r = worker
            .request(Operation::Inspect, source.as_bytes(), "isolation")
            .unwrap();
        assert!(r.accepted, "{source} {}", r.metadata);
        assert_eq!(
            r.metadata["privateHistory"], expected,
            "{source} {}",
            r.metadata
        );
        assert_eq!(r.metadata["physicalDependencies"], false);
        assert_eq!(r.metadata["packetFields"], serde_json::json!(["signal"]));
        assert_eq!(
            r.metadata["privateAndIntentFields"],
            serde_json::json!(["command"])
        );
    }
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/showcase/EmbodiedWorld.Wrela");
    let original = std::fs::read_to_string(&root).unwrap();
    for (source, expected) in [
        (original.clone(), true),
        (
            original.replace(
                "dynamics settle",
                &format!(
                    "{} dynamics settle",
                    extra.replace("command[a]", "Mind__forecast[a]")
                ),
            ),
            false,
        ),
    ] {
        let linked = worker.link_file(&root, source.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let r = worker
            .request(Operation::Inspect, &linked.artifact, "isolation")
            .unwrap();
        assert!(r.accepted, "{}", r.metadata);
        assert_eq!(r.metadata["privateHistory"], expected);
        assert_eq!(r.metadata["owners"], 2);
        assert_eq!(r.metadata["policy"], "policy");
        for field in ["Mind__command", "Mind__forecast", "Mind__belief"] {
            assert!(r.metadata["privateAndIntentFields"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f == field));
        }
        assert_eq!(
            r.metadata["packetFields"],
            serde_json::json!(["Sense__sensorium"])
        );
        for field in ["Mind__depth", "Mind__contact", "Mind__energy"] {
            assert!(r.metadata["privateAndIntentFields"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f == field));
        }
    }
}

const SENSOR: &str = include_str!("../../../cartridges/examples/SensorPacket.Wrela");

#[test]
fn packet_codec_preserves_signed_lanes_and_copy_boundaries() {
    let mut w = worker();
    let mut gpu = None;
    let read_old = SENSOR
        .replace(
            "field retained",
            "field old[Agent] : i32 = 0 @mind; field retained",
        )
        .replace(
            "let bits",
            "store old[a] = lane24(prev retained[a], 0); let bits",
        );
    for (src, fault, prior) in [
        (SENSOR.to_owned(), false, false),
        (
            SENSOR.replace("lane24(retained[a], 1)", "lane24(retained[a], 2)"),
            true,
            false,
        ),
        (read_old, false, true),
    ] {
        let proof = w
            .request(Operation::Inspect, src.as_bytes(), "isolation")
            .unwrap();
        assert_eq!(
            proof.metadata["privateHistory"], !prior,
            "{}",
            proof.metadata
        );
        let mut times = vec![];
        let mut previous = [[0i16; 24]; 3];
        let result = verify_tiled(&mut w, src.as_bytes(), 4, &mut gpu, |tick, world| {
            times.push(tick);
            for (index, old) in previous.iter_mut().enumerate() {
                let mut expected = [0i16; 24];
                if tick > 0 {
                    let input = if index == 1 { 0x12345678u32 } else { 0 };
                    let raw = if tick % 2 == 0 { input ^ 65535 } else { input };
                    expected[0] = raw as i16;
                    expected[1] = (raw >> 16) as i16;
                    for j in 2..22 {
                        expected[j] = if j % 2 == 0 { j as i16 } else { -(j as i16) };
                    }
                    expected[22] = i16::MIN;
                    expected[23] = i16::MAX;
                }
                if prior {
                    assert_eq!(world.read_field::<i32>("old", index)?, i32::from(old[0]));
                }
                for field in ["sensorium", "retained"] {
                    let actual = world.read_field::<[i16; 24]>(field, index)?;
                    assert_eq!(actual, expected, "{field} tick {tick} agent {index}");
                    let bytes = world.manifest.field_row(world.state(), field, index)?;
                    let packed = expected
                        .into_iter()
                        .flat_map(i16::to_le_bytes)
                        .collect::<Vec<_>>();
                    assert_eq!(bytes[&format!("field.{field}")], packed);
                }
                assert_eq!(
                    world.read_field::<i32>("command", index)?,
                    i32::from(index == 1 && tick > 0 && !fault),
                    "tick {tick} agent {index}"
                );
                *old = expected;
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(times, [0, 1, 2, 3, 4]);
        assert_eq!(result["ok"], !fault);
        assert_eq!(
            result["lawMonitor"]["single"]["firstFailedStep"].as_u64(),
            fault.then_some(1)
        );
        assert_eq!(result["hardwareExecuted"], true);
        assert_eq!(result["verified"].as_array().unwrap().len(), 6);
        assert_eq!(result["scheduledParSteps"], 4);
        assert_eq!(result["sram"]["boundariesCompared"], 4);
    }
}

#[test]
fn packet_projection_guards_and_table_conflict() {
    let mut w = worker();
    for (old, new, code) in [
        ("-21, -32768, 32767", "-32768, 32767", "E3001"),
        ("lo16(x)", "x", "E3001"),
        ("lane24(retained[a], 1)", "lane24(retained[a], 24)", "E3004"),
        (
            "lane24(retained[a], 1)",
            "lane24(retained[a], to_i32(a))",
            "E3004",
        ),
        ("lane24(retained[a], 1)", "lane24(retained[a], -1)", "E3004"),
        (
            "store retained[a] = sensorium[a];",
            "for b: Agent { store retained[a] = sensorium[b]; }",
            "E3005",
        ),
        (
            "world SensorPacket {",
            "world SensorPacket { step lo16(x:i32) -> i32 { x }",
            "E3003",
        ),
    ] {
        let src = SENSOR.replace(old, new);
        assert_ne!(src, SENSOR);
        let r = w.request(Operation::Check, src.as_bytes(), "").unwrap();
        assert!(!r.accepted, "{new}");
        assert_eq!(r.metadata["code"], code, "{new} {}", r.metadata);
        assert!(
            r.metadata["byteStart"].as_u64().unwrap() < r.metadata["byteEnd"].as_u64().unwrap()
        );
    }
    let conflict = SENSOR
        .replace(
            "field stimulus",
            "htable seen[cap: 4, probe: 4] : u32 -> u32; field stimulus",
        )
        .replace(
            "store stimulus[a] = x ^ 65535;",
            "let ok = ht_put(seen, to_u32(a), to_u32(x));",
        );
    let r = w
        .request(Operation::Inspect, conflict.as_bytes(), "ssa")
        .unwrap();
    assert_eq!(r.metadata["blocked"]["code"], "E9110", "{}", r.metadata);
    assert_eq!(
        r.metadata["blocked"]["reason"],
        "Separate table and field stores"
    );
    verify_tiled(&mut w, conflict.as_bytes(), 2, &mut None, |_, _| {
        panic!("conflict dispatched")
    })
    .expect_err("a guard would also govern the earlier packet commit");
}

#[test]
fn optical_sampling_is_a_world_capability() {
    const LENS: &str = include_str!("../../../cartridges/examples/Fovea.Wrela");
    let mut w = worker();
    for (src, code) in [
        (LENS.replace("lane8(optical[a], 2)", "lane8(optical[a], 8)"),"E3004"),
        (LENS.replace("lane8(optical[a], 2)", "lane8(optical[a], spacing[a])"),"E3004"),
        (LENS.replace("sdf_luma8(wall,", "sdf_luma8(optical,"),"E3005"),
        (LENS.replace("shape wall", "step forbidden(x:i32) -> fiber8<i16> { sdf_luma8(wall, vec3(0,0,0), vec3(0,0,1), x) } shape wall"),"E3005"),
        (LENS
            .replace("field luma[Agent] : fiber8<i16> = 0 @world;", "field luma[Agent] : fiber8<i16> = 0 @mind;")
            .replace("dynamics sense @fast", "dynamics sense @fast blanket(a)")
            .replace("2 - spacing[a]", "1"),"E3005"),
    ] {
        assert_ne!(src,LENS);
        let r = w.request(Operation::Check, src.as_bytes(), "").unwrap();
        assert!(!r.accepted, "{src}");
        assert_eq!(r.metadata["code"],code,"{src} {}",r.metadata);
        assert!(r.metadata["byteStart"].as_u64().unwrap() < r.metadata["byteEnd"].as_u64().unwrap());
    }
}

#[test]
fn failed_table_insert_keeps_prior_vector_stream() {
    const STREAM: &str = r#"
world Stream {
  index Slot = fin(3);
  clock fast = @1x;
  field cue[Slot] : hv4k = 7;
  field trace[Slot] : hv4k = 0;
  htable distances[cap: 1, probe: 1] : u32 -> u32;
  dynamics bind @fast (locality: 0, rewind: none) {
    for i: Slot {
      shear trace[i] ^= cue[i];
      let ok = ht_put(distances, to_u32(i), hamming(trace[i], cue[i]));
    }
  }
  probe first { ht_get(distances, 0); }
  probe missing { ht_get(distances, 1); }
  probe total { reduce(+, 0, for i: Slot => hamming(trace[i], cue[i])); }
}
"#;
    let mut worker = worker();
    let mut gpu = None;
    for ticks in [2, 4] {
        let mut visited = Vec::new();
        let result = verify_tiled(
            &mut worker,
            STREAM.as_bytes(),
            ticks,
            &mut gpu,
            |tick, world| {
                visited.push(tick);
                for lane in 0..3 {
                    let cue = world.read_field::<[u32; 128]>("cue", lane)?;
                    let trace = world.read_field::<[u32; 128]>("trace", lane)?;
                    assert_eq!(cue.iter().map(|v| v.count_ones()).sum::<u32>(), 2115);
                    assert_eq!(trace, if tick % 2 == 1 { cue } else { [0; 128] });
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(visited, (0..=ticks).collect::<Vec<_>>());
        assert_eq!(result["verified"].as_array().unwrap().len(), 6);
        assert_eq!(result["hardwareExecuted"], true);
        assert_eq!(result["probes"]["first"], 2115);
        assert_eq!(result["probes"]["missing"], 0);
        assert_eq!(result["probes"]["total"], 6345);
    }
    // Reading the current vector after the stream is legal. A pre-write
    // capture cannot be substituted by a read of those same addresses.
    let stale = STREAM
        .replace("shear trace", "let saved = trace[i]; shear trace")
        .replacen("hamming(trace[i], cue[i])", "hamming(saved, cue[i])", 1);
    let check = worker
        .request(Operation::Inspect, stale.as_bytes(), "ssa")
        .unwrap();
    assert_eq!(
        check.metadata["blocked"]["reason"], "Captured vector crosses a write",
        "{}",
        check.metadata
    );
    verify_tiled(&mut worker, stale.as_bytes(), 2, &mut gpu, |_, _| {
        panic!("stale capture dispatched")
    })
    .expect_err("the pre-write snapshot was not retained");
}

#[test]
fn controller_cannot_hide_scene_queries_in_steps() {
    let mut w = worker();
    let base = r#"world ShapeScope {
  index Agent = fin(2);
  clock fast = @1x;
  field depths[Agent] : fix16 = 0 @mind;
  shape wall(p: vec3<fix16>) -> fix16 { eval(box(24,256,16) @ move(0,0,112), p); }
  step nested(x: i32) -> fix16 { query(x) }
  step query(x: i32) -> fix16 { wall(vec3(0,0,0)) }
  dynamics think @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent { store depths[a] = CALL; }
  }
}"#;
    for (call, path) in [
        ("wall(vec3(0,0,0))", "wall"),
        (
            "sdf_raymarch(wall, vec3(0,0,0), vec3(0,0,256), 32)",
            "sdf_raymarch",
        ),
        ("query(0)", "query → wall"),
        ("nested(0)", "nested → query → wall"),
    ] {
        let source = base.replace("CALL", call);
        let r = w.request(Operation::Check, source.as_bytes(), "").unwrap();
        assert!(!r.accepted, "{call}");
        assert_eq!(r.metadata["code"], "E3005", "{call} {}", r.metadata);
        assert!(r.metadata.to_string().contains(path), "{}", r.metadata);
        let start = r.metadata["byteStart"].as_u64().unwrap() as usize;
        let end = r.metadata["byteEnd"].as_u64().unwrap() as usize;
        assert_eq!(&source[start..end], call);
        let permitted = source.replace(" blanket(a)", "").replace("@mind", "@world");
        let r = w
            .request(Operation::Check, permitted.as_bytes(), "")
            .unwrap();
        assert!(r.accepted, "{call} {}", r.metadata);
    }
}

#[test]
fn dense_gather_and_signed_euclidean_division() {
    const TRANSFER: &str = include_str!("../../../cartridges/examples/DenseTransfer.Wrela");
    let mut w = worker();
    for bad in [
        TRANSFER.replace("index_at(c,i-1)", "index_at(0,i-1)"),
        TRANSFER.replace("index Cell = fin(64);", "pool Cell = active(max: 64);"),
    ] {
        let r = w.request(Operation::Check, bad.as_bytes(), "").unwrap();
        assert!(!r.accepted, "{bad}");
        assert_eq!(r.metadata["code"], "E3004", "{}", r.metadata);
        assert!(r.metadata.to_string().contains("index_at"));
    }
    let edge = [i32::MIN, i32::MAX, -19, 19, -2, -1, 0, 1];
    let mut seen = 0;
    let result = verify_tiled(&mut w, TRANSFER.as_bytes(), 2, &mut None, |tick, world| {
        if tick == 0 {
            return Ok(());
        }
        for i in 0usize..64 {
            let a = i64::from(edge[i % 8]);
            let b = i64::from(edge[i / 8]);
            let q = a.checked_div_euclid(b).unwrap_or(0) as i32;
            let r = a.checked_rem_euclid(b).unwrap_or(0) as i32;
            let read = |name| world.read_field::<i32>(name, i);
            assert_eq!(read("q")?, q, "{a}/{b}");
            assert_eq!(read("r")?, r, "{a}%{b}");
            let (ua, ub) = (a as u32, b as u32);
            assert_eq!(
                world.read_field::<u32>("uq", i)?,
                ua.checked_div(ub).unwrap_or(0),
                "{ua}/{ub}"
            );
            assert_eq!(
                world.read_field::<u32>("ur", i)?,
                ua.checked_rem(ub).unwrap_or(0),
                "{ua}%{ub}"
            );
            assert_eq!(read("absolute")?, a.abs() as i32);
            assert_eq!(read("prior")?, 2 * i.saturating_sub(1) as i32 + 1);
            assert_eq!(read("after")?, 2 * (i + 1).min(63) as i32 + 1);
            seen += 1;
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, 128);
    assert_eq!(result["verified"].as_array().unwrap().len(), 6);
    assert_eq!(result["hardwareExecuted"], true);
}

#[test]
fn paired_cut_forwards_an_odd_partial_workgroup_and_held_rows() {
    const ROWS: &str = include_str!("../../../cartridges/examples/RelayRows.Wrela");
    let mut w = worker();
    // A simultaneous local dependency cannot make a cross-workgroup
    // gather from the final producer safe at a workgroup-only barrier.
    let hazard = ROWS
        .replace(
            "= signal[c]",
            "= signal[c] + echo[index_at(c,256-to_i32(c))]",
        )
        .replace("locality: 0", "locality: 256");
    let stale = w
        .request(Operation::Inspect, hazard.as_bytes(), "sram")
        .unwrap();
    assert!(!stale.accepted);
    assert_eq!(stale.metadata["code"], "E9113");
    let bad = ROWS.replace("= signal[c]", "= signal[index_at(c,0)]");
    assert_ne!(ROWS, bad);
    let rejected = w
        .request(Operation::Inspect, bad.as_bytes(), "sram")
        .unwrap();
    assert!(!rejected.accepted);
    assert!(
        rejected
            .metadata
            .to_string()
            .contains("lane-local consumer"),
        "{}",
        rejected.metadata
    );
    let mut device = None;
    for (force, respond) in [(1, 1), (1, 4), (4, 1), (4, 4)] {
        let mut src = ROWS.to_owned();
        if force == 4 {
            src = src.replace("force @fast", "force @slow");
        }
        if respond == 4 {
            src = src.replace("respond @fast", "respond @slow");
        }
        let mixed = force != respond;
        if mixed {
            let r = w.request(Operation::Check, src.as_bytes(), "").unwrap();
            assert!(!r.accepted);
            assert_eq!(r.metadata["code"], "E3006");
            src = include_str!("../../../cartridges/examples/ClockRelay.Wrela").to_owned();
            if force == 4 {
                src = src
                    .replace("force @fast", "force @slow")
                    .replace("reflect @fast", "reflect @slow")
                    .replace("respond @slow", "respond @fast");
            }
        }
        let mut drive = [0; 257];
        let mut echo = [0; 257];
        let mut signal = [0; 257];
        let mut seen = 0;
        let report = verify_tiled(&mut w, src.as_bytes(), 6, &mut device, |tick, world| {
            if tick > 0 {
                let held_echo = echo;
                if (tick - 1) % force == 0 {
                    for i in 0..257 {
                        drive[i] = signal[i] + i as i32 + 3;
                        if mixed {
                            echo[256 - i] = drive[i];
                        }
                    }
                }
                if (tick - 1) % respond == 0 {
                    if !mixed {
                        echo = drive;
                    }
                    for i in 0..257 {
                        signal[i] = if mixed { held_echo[i] } else { drive[256 - i] } + 5;
                    }
                }
            }
            for i in 0..257 {
                for (k, a) in [("drive", &drive), ("echo", &echo), ("signal", &signal)] {
                    assert_eq!(
                        world.read_field::<i32>(k, i)?,
                        a[i],
                        "{force}/{respond} {tick} {k}[{i}]"
                    );
                }
            }
            seen += 1;
            Ok(())
        })
        .unwrap();
        assert_eq!(seen, 7);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
        assert_eq!(
            report["sram"]["pairedCut"]["sharedPass"],
            if mixed { 4 } else { 1 }
        );
        assert_eq!(
            report["sram"]["sharedBytes"],
            if mixed { 1024 } else { 2048 }
        );
    }
}
