//! Private predictions are made before the delivery that scores them.
//! This oracle observes only committed packets and does wider arithmetic
//! than the cartridge. Never read a candidate gain to predict a later one.
use std::path::{Path, PathBuf};
use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::GpuContext;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const SMALL: &str = include_str!("../../../cartridges/showcase/Forecast.Wrela");
const MIND: &str = include_str!("../../../cartridges/showcase/AgentMindV2.Wrela");
const WIDE: [i16; 8] = [616, 0, 72, 0, 72, 0, 72, 0];
const NARROW: [i16; 8] = [832, 0, 0, 0, 0, 0, 0, 0];
type Packet = [i16; 24];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&root().join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn link(w: &mut OracleWorker, src: &str, module: &str) -> Vec<u8> {
    let files = serde_json::json!({"AgentMindV2.Wrela":module});
    let linked = w
        .request(Operation::Link, src.as_bytes(), &files.to_string())
        .unwrap();
    assert!(
        linked.accepted && !linked.artifact.is_empty(),
        "{}",
        linked.metadata
    );
    linked.artifact
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Serial {
    packed: Packet,
    lag: Packet,
    next: Packet,
    loss: i32,
}

fn rounded(x: i64, scale: i64) -> i64 {
    // Nearest integer, breaking ties upwards, including negative ties.
    let q = x.div_euclid(scale);
    q + i64::from(x.rem_euclid(scale) * 2 >= scale)
}

impl Serial {
    fn advance(&mut self, packet: Packet) {
        let old = *self;
        self.lag = packet;
        self.loss = 0;
        self.next = [0; 24];
        if packet[14] & 1 == 0 {
            return;
        }
        for (i, &x) in packet[..8].iter().enumerate() {
            let x = i64::from(x);
            let y = i64::from(old.next[i]);
            assert!(x.abs() <= 2040 && y.abs() <= 2040);
            self.loss += i32::try_from((x - y).pow(2)).unwrap();
            let q = i64::from(old.packed[i]);
            let h = i64::from(old.packed[8 + i]);
            let w = i64::from(old.packed[16 + i]);
            let derivative = if old.next[14] & 1 == 1 && y.abs() < 2040 {
                (y - x) * h
            } else {
                0
            };
            let gain = (w + rounded(-derivative, 4096).clamp(-32, 32)).clamp(0, 512);
            let average = q + x - rounded(q, 16);
            let feature = x - rounded(average, 16);
            assert!(average.abs() <= 32640 && feature.abs() <= 4080);
            self.packed[i] = average as i16;
            self.packed[8 + i] = feature as i16;
            self.packed[16 + i] = gain as i16;
            self.next[i] =
                (rounded(average, 16) + rounded(feature * gain, 256)).clamp(-2040, 2040) as i16;
        }
        self.next[8..14].copy_from_slice(&packet[8..14]);
        self.next[14] = packet[14] & 31;
        self.next[15] = 1 - packet[15];
        if old.lag[14] & 1 != 0 && old.lag[15] == self.next[15] {
            self.next[14] |= old.lag[14] & 0x3fe0;
            self.next[16..].copy_from_slice(&old.lag[16..]);
        }
    }

    fn observed(w: &World<'_>, owner: usize) -> Result<Self, String> {
        Ok(Self {
            packed: w.read_field("Mind__filters", owner)?,
            lag: w.read_field("Mind__previous_packet", owner)?,
            next: w.read_field("Mind__predicted_sensorium", owner)?,
            loss: w.read_field("Mind__optical_loss", owner)?,
        })
    }

    fn check(&self, actual: &Serial, tick: u32, owner: usize) -> Result<(), String> {
        for (name, expected, got) in [
            ("filters", self.packed, actual.packed),
            ("predicted_sensorium", self.next, actual.next),
            ("previous_packet", self.lag, actual.lag),
        ] {
            if let Some(i) = (0..24).find(|&i| expected[i] != got[i]) {
                return Err(format!(
                    "tick {tick} owner {owner} Mind__{name} lane {i} expected {} got {}",
                    expected[i], got[i]
                ));
            }
        }
        if self.loss != actual.loss {
            return Err(format!(
                "tick {tick} owner {owner} Mind__optical_loss expected {} got {}",
                self.loss, actual.loss
            ));
        }
        Ok(())
    }
}

#[derive(Default)]
struct Trial {
    programs: WatchPrograms,
    gpu: Option<GpuContext>,
}

impl Trial {
    fn run(
        &mut self,
        w: &mut OracleWorker,
        src: &[u8],
        packet_field: &str,
        steps: u32,
        mut check: impl FnMut(u32, usize, Packet, &Serial, &Serial) -> Result<(), String>,
    ) -> serde_json::Value {
        let policy = w.request(Operation::Inspect, src, "isolation").unwrap();
        assert!(
            policy.accepted && policy.metadata["privateHistory"] == true,
            "{}",
            policy.metadata
        );
        assert_eq!(
            policy.metadata["packetFields"],
            serde_json::json!([packet_field])
        );
        assert_eq!(policy.metadata["owners"], 2);
        let mut expected = [Serial::default(); 2];
        let mut boundaries = 0;
        let verdict = self
            .programs
            .compare(w, src, steps, &mut self.gpu, |tick, world| {
                assert_eq!(tick, boundaries);
                boundaries += 1;
                for (a, memory) in expected.iter_mut().enumerate() {
                    let obs: Packet = world.read_field(packet_field, a)?;
                    if tick > 0 {
                        memory.advance(obs);
                    } else {
                        assert_eq!(obs, [0; 24]);
                    }
                    let actual = Serial::observed(world, a)?;
                    check(tick, a, obs, memory, &actual)?;
                }
                Ok(())
            })
            .unwrap();
        assert_eq!(boundaries, steps + 1);
        assert_eq!(verdict["checkedSteps"], steps);
        assert_eq!(verdict["scheduledParSteps"], steps);
        assert_eq!(verdict["hardwareExecuted"], true);
        assert_eq!(verdict["verified"].as_array().unwrap().len(), 6);
        assert_eq!(verdict["sram"]["boundariesCompared"], steps);
        verdict
    }
}

#[test]
fn private_prediction_scores_the_prior_and_rejects_reversed_learning() {
    let mut w = worker();
    let mut trial = Trial::default();
    let broken = MIND.replace("w + change", "w - change");
    assert_ne!(broken, MIND);
    let source = link(&mut w, SMALL, &broken);
    let bad = trial.run(
        &mut w,
        &source,
        "sensorium",
        2,
        |tick, a, _, serial, actual| {
            if tick < 2 {
                return serial.check(actual, tick, a);
            }
            assert_eq!(serial.loss, actual.loss);
            assert_eq!(
                serial.check(actual, tick, a).unwrap_err(),
                format!("tick 2 owner {a} Mind__filters lane 16 expected 32 got 0")
            );
            assert_eq!(actual.next[0], [75, 101][a]);
            Ok(())
        },
    );
    assert_eq!(bad["ok"], false);
    assert_eq!(bad["lawMonitor"]["learned"]["firstFailedStep"], 2);
    assert_eq!(bad["probes"]["optical_loss"], 954796);
    assert_eq!(bad["probes"]["predicted_dc"], 176);
    let src = link(&mut w, SMALL, MIND);
    let good = trial.run(
        &mut w,
        &src,
        "sensorium",
        12,
        |tick, a, obs, serial, actual| {
            serial.check(actual, tick, a)?;
            if tick > 0 {
                assert_eq!(obs[..8], [WIDE, NARROW][a])
            }
            match tick {
                1 => {
                    assert_eq!(actual.next[0], [39, 52][a]);
                    let copy = Serial {
                        next: obs,
                        ..*actual
                    };
                    let err = serial.check(&copy, tick, a).unwrap_err();
                    assert!(err.contains("predicted_sensorium lane 0"), "{err}");
                }
                2 => assert_eq!(actual.next[0], [143, 192][a]),
                12 => assert_eq!(actual.next[0], [564, 802][a]),
                _ => {}
            }
            Ok(())
        },
    );
    assert_eq!(good["ok"], true);
    assert_eq!(
        good["lawMonitor"]["learned"],
        serde_json::json!({"samples":12,"firstFailedStep":null})
    );
    assert_eq!(good["probes"]["optical_loss"], 8512);
    assert_eq!(good["probes"]["predicted_dc"], 1366);
}

#[test]
fn missing_delivery_preserves_weights_and_clears_the_trace_input() {
    let mut w = worker();
    let world = SMALL.replace("store sensorium[a] = pack24(",
        "store sensorium[a] = if deliveries[a] == 2 { pack24(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0) } else { pack24(")
        .replace("0,0,0,0,0,0,0,0);","0,0,0,0,0,0,0,0) };");
    assert_ne!(world, SMALL);
    let src = link(&mut w, &world, MIND);
    let mut kept = [[0; 24]; 2];
    let v = Trial::default().run(
        &mut w,
        &src,
        "sensorium",
        6,
        |tick, a, packet, serial, actual| {
            serial.check(actual, tick, a)?;
            match tick {
                2 => kept[a] = actual.packed,
                3 => {
                    assert_eq!(packet, [0; 24]);
                    assert_eq!(actual.packed, kept[a]);
                    assert_eq!(actual.next, [0; 24]);
                    assert_eq!(actual.loss, 0);
                }
                4 => assert_eq!(actual.packed[16..], kept[a][16..]),
                5 => assert_ne!(actual.packed[16], kept[a][16]),
                _ => {}
            }
            Ok(())
        },
    );
    assert_eq!(v["ok"], true);
}

#[test]
fn moving_showcase_scores_each_owners_next_packet() {
    let mut w = worker();
    let path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let source = w.link_file(&path, &std::fs::read(&path).unwrap()).unwrap();
    assert!(source.accepted, "{}", source.metadata);
    let mut histories = [vec![], vec![]];
    let r = Trial::default().run(
        &mut w,
        &source.artifact,
        "Sense__sensorium",
        8,
        |tick, a, obs, serial, actual| {
            serial.check(actual, tick, a)?;
            histories[a].push(obs);
            if tick > 0 {
                assert_ne!(actual.next[15], obs[15])
            }
            Ok(())
        },
    );
    assert_eq!(r["ok"], true);
    for h in &histories {
        assert!(h[1..].windows(2).any(|p| p[0][..14] != p[1][..14]));
        assert!(h[1..].iter().any(|p| p[16..] != [0; 8]));
    }
    assert_ne!(histories[0], histories[1]);
}

fn decode(coefficients: &[i16]) -> Vec<u8> {
    // Walsh matrix multiplication is independent of the staged butterfly.
    assert_eq!(coefficients.len(), 8);
    (0..8_usize)
        .flat_map(|i| {
            let sum: i64 = coefficients
                .iter()
                .enumerate()
                .map(|(j, &value)| {
                    if (i & j).count_ones() % 2 == 0 {
                        i64::from(value)
                    } else {
                        -i64::from(value)
                    }
                })
                .sum();
            [sum.div_euclid(8).clamp(0, 255) as u8; 3]
        })
        .collect()
}

#[test]
fn signed_packet_lens_checks_both_octets_and_padded_rows() {
    let mut w = worker();
    let gpu = GpuContext::acquire().unwrap();
    let mut input = Vec::new();
    let mut expected = Vec::new();
    for row in 0..13 {
        for half in 0..2 {
            let block = match (row, half) {
                (0, 0) => WIDE,
                (0, 1) => NARROW,
                (1, 0) => [i16::MIN; 8],
                (1, 1) => [i16::MAX; 8],
                (2, 0) => [7, -5, 9, 10, -3, 4, -8, -5],
                (2, 1) => [2040, 3, 18, 4, 1, 0, 0, 0],
                (3..=10, _) => std::array::from_fn(|k| {
                    if k + 3 == row {
                        if half == 0 {
                            800
                        } else {
                            -1000
                        }
                    } else {
                        0
                    }
                }),
                _ => std::array::from_fn(|k| {
                    ((row * 761 + half * 43 + k * 239) % 4096) as i16 - 2048
                }),
            };
            input.extend(block.into_iter().flat_map(i16::to_le_bytes));
            expected.extend(decode(&block));
        }
    }
    let frame = wrela_cli::inspect::compare_spectra(&mut w, gpu.clone(), &input).unwrap();
    assert_eq!(frame.artifact, expected);
    assert_eq!(frame.metadata["frameHash"], wrela_host::fnv1a_64(&expected));
    assert_eq!(
        frame.metadata["wasmtime"]["payloadHash"],
        frame.metadata["frameHash"]
    );
    assert_eq!(frame.metadata["bytesCompared"], 13 * 16 * 3);
    assert_eq!(frame.metadata["sharedBytes"], 768);
    assert_eq!(frame.metadata["hardwareExecuted"], true);
    assert_eq!(frame.metadata["wasmExecutionProof"], false);
    assert_eq!(frame.metadata["wgslExecutionProof"], false);
    assert!(frame.metadata["scanoutCert"].is_null());
    for bad in [
        &input[..0],
        &input[..16],
        &input[..input.len() - 1],
        &vec![0; 32 * 8193][..],
    ] {
        assert!(wrela_cli::inspect::compare_spectra(&mut w, gpu.clone(), bad).is_err());
        let rejected = w.request(Operation::PacketLens, bad, "reference").unwrap();
        assert!(!rejected.accepted && rejected.artifact.is_empty());
    }
    let shader = w.request(Operation::PacketLens, &input, "wgsl").unwrap();
    input[2] ^= 1;
    assert!(
        wrela_gpu::Scanout::from_spectra(gpu, &shader.artifact, &shader.metadata, &input).is_err()
    );
}

#[test]
fn lens_aligns_forecasts_with_the_next_commit_and_preserves_state() {
    use std::process::Command;
    let path = root().join("cartridges/showcase/Forecast.Wrela");
    let out = std::env::temp_dir().join(format!("wrela-lens-{}.rgb", std::process::id()));
    let cli = env!("CARGO_BIN_EXE_wrela");
    let lens = |owner: &str, name: &str| {
        Command::new(cli)
            .arg("inspect")
            .arg(&path)
            .args([
                "--stage",
                "lens",
                "--owner",
                owner,
                "--prediction",
                name,
                "--filters",
                "Mind__filters",
                "--loss",
                "Mind__optical_loss",
                "--verify",
                "tiled",
                "--ticks",
                "4",
                "--out",
            ])
            .arg(&out)
            .output()
            .unwrap()
    };
    let mut worker = worker();
    let source = link(&mut worker, SMALL, MIND);
    let mut world = World::load(&mut worker, &source).unwrap();
    let mut expected = [vec![], vec![]];
    for _ in 0..4 {
        for (a, image) in expected.iter_mut().enumerate() {
            image.extend(decode(
                &world
                    .read_field::<Packet>("Mind__predicted_sensorium", a)
                    .unwrap()[..8],
            ));
        }
        world.cross_check(1).unwrap();
        for (a, image) in expected.iter_mut().enumerate() {
            image.extend(decode(
                &world.read_field::<Packet>("sensorium", a).unwrap()[..8],
            ));
        }
    }
    assert_ne!(expected[0], expected[1]);
    for (a, image) in expected.iter().enumerate() {
        let run = lens(&a.to_string(), "Mind__predicted_sensorium");
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let m: serde_json::Value = serde_json::from_slice(&run.stdout).unwrap();
        assert_eq!(m["run"]["stateHash"], wrela_host::fnv1a_64(world.state()));
        assert_eq!(m["run"]["sram"]["boundariesCompared"], 4);
        assert_eq!(m["owner"], a);
        assert_eq!(m["replay"]["ticks"], 4);
        assert_eq!(m["replay"]["deliveries"], 4);
        assert_eq!(m["replay"]["horizon"], 1);
        assert!(m["replay"]["maxAbsGradientQ8"].as_u64().unwrap() > 0);
        assert!(m["replay"]["opticalLoss"].as_u64().unwrap() > 0);
        assert_eq!(m["left"]["firstTick"], 0);
        assert_eq!(m["left"]["lastTick"], 3);
        assert_eq!(m["right"]["firstTick"], 1);
        assert_eq!(m["right"]["lastTick"], 4);
        assert_eq!(m["frameHash"], wrela_host::fnv1a_64(image));
        assert_eq!(&std::fs::read(&out).unwrap(), image);
        assert_eq!(image[..24], [0; 24]);
        assert_ne!(image[24..48], [0; 24]);
    }
    for (owner, name) in [
        ("2", "Mind__predicted_sensorium"),
        ("0", "sensorium"),
        ("1", "Mind__voice"),
    ] {
        let run = lens(owner, name);
        assert!(!run.status.success());
        assert!(String::from_utf8_lossy(&run.stderr).contains("isolated owner"));
        assert_eq!(std::fs::read(&out).unwrap(), expected[1]);
    }
    std::fs::remove_file(out).unwrap();
}

#[test]
fn changing_the_private_predictor_reaches_a_later_intent() {
    let mut w = worker();
    let path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let original = std::fs::read_to_string(&path).unwrap();
    let frozen = original.replace(
        "Mind__learn(Mind__filters[a], prediction, sample)",
        "Mind__filters[a]",
    );
    assert_ne!(frozen, original);
    let mut trial = Trial::default();
    let mut histories = [vec![], vec![]];
    {
        let history = &mut histories[0];
        let linked = w.link_file(&path, original.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let mut seen = [Serial::default(); 2];
        let verdict = trial
            .programs
            .compare(
                &mut w,
                &linked.artifact,
                6,
                &mut trial.gpu,
                |tick, world| {
                    for (a, state) in seen.iter_mut().enumerate() {
                        let packet: Packet = world.read_field("Sense__sensorium", a)?;
                        if tick > 0 {
                            state.advance(packet)
                        }
                        state.check(&Serial::observed(world, a)?, tick, a)?;
                    }
                    history.push(intent(world)?);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(verdict["ok"], true);
        assert_eq!(verdict["sram"]["boundariesCompared"], 6);
    }
    let linked = w.link_file(&path, frozen.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let r = trial
        .programs
        .compare(&mut w, &linked.artifact, 6, &mut trial.gpu, |_, world| {
            histories[1].push(intent(world)?);
            Ok(())
        })
        .unwrap();
    assert_eq!(r["ok"], true);
    assert_eq!(r["sram"]["boundariesCompared"], 6);
    let [normal, stale] = histories;
    for t in 0..=2 {
        assert_eq!(normal[t].0, stale[t].0, "different stimulus at {t}");
        assert_eq!(
            normal[t].1, stale[t].1,
            "intent changed before prediction error at {t}"
        );
    }
    assert_ne!(normal[2].2, stale[2].2, "learning disconnected from error");
    assert!(
        normal[3..].iter().zip(&stale[3..]).any(|(a, b)| a.1 != b.1),
        "error never influenced a raw actuator"
    );
}

fn intent(w: &World<'_>) -> Result<(Vec<Packet>, Vec<i32>, Vec<i32>), String> {
    let mut stimulus = vec![];
    let mut ports = vec![];
    let mut scores = vec![];
    for a in 0..2 {
        stimulus.push(w.read_field("Sense__sensorium", a)?);
        scores.push(w.read_field("Mind__optical_loss", a)?);
        for name in ["command", "force", "aperture", "tilt", "distance", "voice"] {
            ports.push(w.read_field(&format!("Mind__{name}"), a)?);
        }
    }
    Ok((stimulus, ports, scores))
}

#[test]
fn online_replay_rejects_the_first_wrong_lane_even_after_recovery() {
    let mut worker = worker();
    let src = link(&mut worker, SMALL, MIND);
    let mut world = World::load(&mut worker, &src).unwrap();
    let mut trace = vec![];
    let mut loss = 0i32;
    let mut max_gradient = 0;
    let mut prior = Serial::default();
    for tick in 0..=4 {
        if tick != 0 {
            world.cross_check(1).unwrap();
        }
        let obs: Packet = world.read_field("sensorium", 0).unwrap();
        let state = Serial::observed(&world, 0).unwrap();
        for i in 0..8 {
            let error = i32::from(prior.next[i]) - i32::from(obs[i]);
            max_gradient = max_gradient.max((error * i32::from(prior.packed[8 + i])).abs());
        }
        for packet in [obs, state.packed, state.next] {
            trace.extend(packet.into_iter().flat_map(i16::to_le_bytes));
        }
        loss += state.loss;
        trace.extend(state.loss.to_le_bytes());
        prior = state;
    }
    drop(world);
    assert_eq!(trace.len(), 5 * 148);
    for (offset, reason) in [
        (48, "tick 0 average lane 0"),
        (148 + 64 + 14, "tick 1 feature lane 7"),
        (2 * 148 + 80, "tick 2 gain lane 0 expected 32 got 33"),
        (
            2 * 148 + 96,
            "tick 2 prediction lane 0 expected 143 got 142",
        ),
        (2 * 148 + 124, "tick 2 optical validity"),
        (2 * 148 + 144, "tick 2 optical loss"),
        (2 * 148 + 28, "Invalid optical input at tick 2 lane 0"),
    ] {
        let mut faulty = trace.clone();
        faulty[offset] ^= 1;
        let r = worker.request(Operation::ReplayGain, &faulty, "").unwrap();
        assert!(
            !r.accepted
                && r.artifact.is_empty()
                && r.metadata["message"].as_str().unwrap().contains(reason),
            "{}",
            r.metadata
        );
    }
    for bad in [&trace[..148], &trace[..trace.len() - 1]] {
        assert!(
            !worker
                .request(Operation::ReplayGain, bad, "")
                .unwrap()
                .accepted
        );
    }
    let r = worker.request(Operation::ReplayGain, &trace, "").unwrap();
    assert!(r.accepted, "{}", r.metadata);
    assert_eq!(r.metadata["opticalLoss"], loss);
    assert_eq!(r.metadata["maxAbsGradientQ8"], max_gradient);
    assert_eq!(r.metadata["recordHash"], wrela_host::fnv1a_64(&trace));
}

/// Independent matrix product, full sort, and a reference state per owner.
/// Only the arriving packet enters the recurrence. No index or coefficient
/// read back from the candidate may seed a later expectation.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Columns {
    rows: [i32; 8],
    selected: [usize; 2],
}

impl Columns {
    fn advance(&mut self, observed: Packet, prior: Packet) -> i32 {
        if observed[14] & 1 == 0 {
            return 0;
        }
        let errors: [i32; 8] = std::array::from_fn(|j: usize| {
            let mut sum = 0i64;
            for i in 0..8 {
                let d = i64::from(observed[i]) - i64::from(prior[i]);
                sum += if (i & j).count_ones() % 2 == 0 { d } else { -d };
            }
            sum.div_euclid(8) as i32 - self.rows[j]
        });
        let mut order: [usize; 8] = std::array::from_fn(|i| i);
        order.sort_by_key(|&i| (std::cmp::Reverse(errors[i].unsigned_abs()), i));
        self.selected = [order[0], order[1]];
        for j in self.selected {
            self.rows[j] += errors[j].div_euclid(4);
        }
        errors[order[0]] + errors[order[1]].div_euclid(2)
    }

    fn read(world: &World<'_>, a: usize) -> Result<Self, String> {
        use wrela_host::abi::Index;
        Ok(Self {
            rows: world.read_field("Mind__columns", a)?,
            selected: [
                world.read_field::<Index>("Mind__winner", a)?.0 as usize,
                world.read_field::<Index>("Mind__runner", a)?.0 as usize,
            ],
        })
    }
}

#[test]
fn local_competition_is_signed_sparse_and_reaches_the_body() {
    let mut worker = worker();
    let path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let text = std::fs::read_to_string(&path).unwrap();
    let mut trial = Trial::default();
    let mut batches = Vec::new();
    for variant in ["duplicate", "live", "disconnected"] {
        let src = match variant {
            "duplicate" => text.replace(
                "lane8_i32(ranked, 1), Mind__runner",
                "lane8_i32(ranked, 0), Mind__runner",
            ),
            "disconnected" => text.replace("lead + (following >> 1)", "0"),
            _ => text.clone(),
        };
        assert_eq!(src == text, variant == "live");
        let linked = worker.link_file(&path, src.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let inspect = |w: &mut OracleWorker, stage| {
            let x = w
                .request(Operation::Inspect, &linked.artifact, stage)
                .unwrap();
            assert!(x.accepted, "{}", x.metadata);
            x.metadata
        };
        let proof = inspect(&mut worker, "isolation");
        assert_eq!(proof["privateHistory"], true);
        for name in ["Mind__columns", "Mind__winner", "Mind__runner"] {
            assert!(proof["privateAndIntentFields"]
                .as_array()
                .unwrap()
                .iter()
                .any(|f| f == name));
        }
        let plan = inspect(&mut worker, "par");
        let policy = plan["regions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["name"] == "policy")
            .unwrap();
        let blocks = policy["laneBlocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0]["kernel"], "parLinearOp.fwht");
        assert_eq!(blocks[1]["kernel"], "parTopK");
        assert_eq!(blocks[1]["k"], 2);
        assert!(blocks
            .iter()
            .all(|b| b["owner"] == "a" && b["count"].as_u64().unwrap() > 0));
        let mut reference = [Columns::default(); 2];
        let mut prediction = [Serial::default(); 2];
        let mut history = vec![];
        let ticks = if variant == "duplicate" { 2 } else { 6 };
        let r = trial.programs.compare(
            &mut worker,
            &linked.artifact,
            ticks,
            &mut trial.gpu,
            |tick, world| {
                let (stimulus, ports, _) = intent(world)?;
                for a in 0..2 {
                    if tick != 0 {
                        reference[a].advance(stimulus[a], prediction[a].next);
                        prediction[a].advance(stimulus[a]);
                    }
                    let got = Columns::read(world, a)?;
                    if got != reference[a] {
                        return Err(format!(
                            "column mismatch at {tick} owner {a}: {got:?} expected {:?}",
                            reference[a]
                        ));
                    }
                }
                history.push((stimulus, ports, reference));
                Ok(())
            },
        );
        if variant == "duplicate" {
            let err = r.unwrap_err();
            assert!(
                err.to_string().contains("column mismatch at 1 owner 0"),
                "{err}"
            );
            continue;
        }
        let r = r.unwrap();
        assert_eq!(r["ok"], true);
        assert_eq!(r["sram"]["boundariesCompared"], ticks);
        assert_eq!(history.len(), ticks as usize + 1);
        batches.push(history);
    }
    let (normal, disconnected) = (&batches[0], &batches[1]);
    assert_ne!(normal[1].2, normal[0].2);
    assert!(normal
        .windows(2)
        .any(|p| p[0].2[0].selected != p[1].2[0].selected));
    assert!(normal.iter().any(|p| p.2[0] != p.2[1]));
    assert_eq!(normal[..2], disconnected[..2]);
    assert_eq!(normal[2].0, disconnected[2].0);
    assert_ne!(normal[2].1, disconnected[2].1);
}

#[path = "support/private_memory.rs"]
mod private_memory;
