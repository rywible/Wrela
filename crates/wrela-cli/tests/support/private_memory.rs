//! Reconstruct each owner from the single packet port. No readback of
//! latent state is used as a future input, even on a rejected mutation.
use super::{intent, root, worker, Columns, Operation, Packet, Serial, Trial, World};
use wrela_host::abi::{HTable8, Q15};

const EMPTY: HTable8 = HTable8 {
    occupied: 0,
    keys: [0; 8],
    values: [0; 8],
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct State {
    table: HTable8,
    phase: [i16; 2],
    belief: [u32; 128],
}

impl State {
    fn read(w: &World<'_>, a: usize) -> Result<Self, String> {
        Ok(Self {
            table: w.read_field("Mind__associations", a)?,
            phase: [
                w.read_field::<Q15>("Mind__phase_x", a)?.0,
                w.read_field::<Q15>("Mind__phase_y", a)?.0,
            ],
            belief: w.read_field("Mind__belief", a)?,
        })
    }
}

const INITIAL: State = State {
    table: EMPTY,
    phase: [0; 2],
    belief: [0; 128],
};

fn projection() -> [u32; 128] {
    std::array::from_fn(|i| {
        let seed = 17u64 + 2_654_435_761 * i as u64;
        wrela_host::fnv1a_64(&seed.to_le_bytes()) as u32
    })
}

// Bit coordinates instead of the wordwise two-shift implementation.
fn rotate(basis: &[u32; 128], shift: i32) -> [u32; 128] {
    let mut result = [0; 128];
    for bit in 0..4096 {
        if (basis[bit / 32] >> (bit % 32)) & 1 == 1 {
            let to = (bit + shift as usize) % 4096;
            result[to / 32] |= 1u32 << (to % 32);
        }
    }
    result
}

fn recall(t: &mut HTable8, key: i32, image: i32) -> Option<i32> {
    let first = wrela_host::fnv1a_64(&key.to_le_bytes()) as usize % 8;
    for j in (first..8).chain(0..first) {
        if t.occupied & (1 << j) == 0 {
            t.occupied |= 1 << j;
            t.keys[j] = key;
            t.values[j] = image;
            return None;
        }
        if t.keys[j] == key {
            return Some(std::mem::replace(&mut t.values[j], image));
        }
    }
    None
}

fn sat(x: i64) -> i64 {
    x.clamp(-32768, 32767)
}

fn integrate(n: i64, drive: i32) -> i16 {
    let rotated = sat((23170 * n).div_euclid(32768));
    sat((3 * rotated).div_euclid(4) + sat(i64::from(drive) * 32)) as i16
}

struct Expected {
    state: State,
    columns: Columns,
    prediction: Serial,
    contacts: i32,
    changed_hits: usize,
}

impl Expected {
    fn empty() -> Self {
        Self {
            state: INITIAL,
            columns: Columns::default(),
            prediction: Serial::default(),
            contacts: 0,
            changed_hits: 0,
        }
    }

    fn advance(&mut self, observation: Packet, basis: &[u32; 128]) {
        let p = observation.map(i32::from);
        let image = self.columns.advance(observation, self.prediction.next);
        self.prediction.advance(observation);
        if p[14] & 1 == 0 {
            return;
        }
        if p[14] & 2 != 0 && (0..64).contains(&p[8]) {
            self.contacts += 1;
        }
        let motion = p[9..14].iter().fold(0, |x, b| x ^ b);
        let mut page = 0;
        if p[15] == 1 {
            for j in 0..4 {
                page += ((p[16 + j] ^ p[20 + j]) & 15) * 16_i32.pow(j as u32);
            }
        } else {
            for v in &p[16..] {
                page ^= v;
            }
        }
        let phase = self.contacts ^ motion ^ page ^ p[14] ^ (self.prediction.loss / 32) ^ image;
        let cue = rotate(basis, phase & 4095);
        let mut novelty = -2048;
        for (word, mask) in self.state.belief.iter_mut().zip(cue) {
            *word ^= mask;
            novelty += word.count_ones() as i32;
        }
        let key = (p[14] & 22) * 32 + p[0].div_euclid(128).rem_euclid(32);
        let last = recall(&mut self.state.table, key, image);
        if last.is_none() {
            novelty = 0;
        }
        let drive = last.map_or(0, |prev| image - prev);
        self.changed_hits += usize::from(drive != 0);
        let [x, y] = self.state.phase.map(i64::from);
        self.state.phase = [integrate(x - y, drive), integrate(x + y, novelty)];
    }
}

#[derive(PartialEq, Eq, Debug)]
struct Boundary {
    packets: Vec<Packet>,
    ports: Vec<i32>,
    action: [i32; 2],
    states: [State; 2],
}

#[test]
fn replay_owner_tables_traces_and_phasors() {
    let mut w = worker();
    let mut trial = Trial::default();
    let path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let text = std::fs::read_to_string(&path).unwrap();
    let basis = projection();
    let mut baseline: Vec<Boundary> = Vec::new();
    for (variant, old, new) in [
        (
            "wrong",
            "ht8_put(bank, key, image)",
            "ht8_put(bank, key, image + 1)",
        ),
        (
            "off",
            "let power = Body__charge[a] > 0;",
            "let power = false;",
        ),
        ("live", "", ""),
        ("recall", "image - recalled", "0"),
        (
            "trace",
            "hamming(Mind__belief[a], cue)",
            "hamming(cue, cue)",
        ),
        (
            "rotation",
            "let turn = q15_raw(23170);",
            "let turn = q15_raw(0);",
        ),
    ] {
        let src = text.replace(old, new);
        assert_eq!(text == src, variant == "live");
        let link = w.link_file(&path, src.as_bytes()).unwrap();
        assert!(link.accepted, "{variant}: {}", link.metadata);
        let isolation = w
            .request(Operation::Inspect, &link.artifact, "isolation")
            .unwrap();
        assert!(isolation.accepted, "{}", isolation.metadata);
        assert_eq!(isolation.metadata["privateHistory"], true);
        assert_eq!(
            isolation.metadata["packetFields"],
            serde_json::json!(["Sense__sensorium"])
        );
        assert_eq!(
            isolation.metadata["privateTables"],
            serde_json::json!(["Mind__associations"])
        );
        let mut expect = [Expected::empty(), Expected::empty()];
        let mut seen = Vec::new();
        let ticks = if variant == "wrong" || variant == "off" {
            2
        } else {
            12
        };
        let report = trial.programs.compare(&mut w,&link.artifact,ticks,&mut trial.gpu,|tick,world| {
            let (packets,ports,_) = intent(world)?;
            let mut states = [INITIAL;2];
            let mut action = [0;2];
            for a in 0..2 {
                assert_eq!(world.read_field::<[u32;128]>("Mind__context",a)?,basis);
                if tick > 0 { expect[a].advance(packets[a],&basis); }
                action[a] = world.read_field("Body__action",a)?;
                states[a] = State::read(world,a)?;
                if variant == "off" {
                    assert_eq!(packets[a][14] & 1,0);
                    assert_eq!(expect[a].state,INITIAL);
                }
                if matches!(variant,"wrong"|"off"|"live") {
                    let want = &expect[a].state;
                    let actual = &states[a];
                    if want != actual {
                        let component = if want.table != actual.table { "table" }
                            else if want.phase != actual.phase { "phase" } else { "belief" };
                        return Err(format!("{component} mismatch at {tick} owner {a} in {variant}: expected {:?}, got {:?}",
                            want.phase,actual.phase));
                    }
                }
            }
            seen.push(Boundary{packets,ports,action,states});
            Ok(())
        });
        if variant == "wrong" {
            let err = report.unwrap_err();
            assert!(
                err.to_string().contains("table mismatch at 1 owner 0"),
                "{err}"
            );
            continue;
        }
        let r = report.unwrap();
        assert_eq!(r["ok"], true);
        assert_eq!(r["hardwareExecuted"], true);
        assert_eq!(r["verified"].as_array().unwrap().len(), 6);
        assert_eq!(r["sram"]["boundariesCompared"], ticks);
        assert_eq!(seen.len(), ticks as usize + 1);
        if variant == "off" {
            continue;
        }
        if variant == "live" {
            assert!(expect.iter().all(|e| e.changed_hits > 0));
            assert!(seen.iter().any(|s| s.states[0].table != s.states[1].table));
            baseline = seen;
            continue;
        }
        let different = |f: fn(&Boundary, &Boundary) -> bool| {
            baseline
                .iter()
                .zip(&seen)
                .position(|(a, b)| f(a, b))
                .unwrap_or_else(|| panic!("{variant} never changed result"))
        };
        let latent = different(|a, b| a.states != b.states);
        let port = different(|a, b| a.ports != b.ports);
        let action = different(|a, b| a.action != b.action);
        assert_eq!(port, latent + 1, "{variant}");
        assert!(action >= port);
        for (a, b) in baseline.iter().zip(&seen).take(port + 1) {
            assert_eq!(a.packets, b.packets, "{variant}");
        }
        eprintln!(
            "{variant} differs in state at {latent}, intent at {port}, paid action at {action}"
        );
    }
}
