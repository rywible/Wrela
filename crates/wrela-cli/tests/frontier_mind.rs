//! Phase 39 AgentMindV2 & EmbodiedWorld causal-intervention suite.
//! Reconstructs Benna-Fusi 4-tier cascade, DirectColReadout + internal AD,
//! symbolic subgoal timeout/replanning, and Layers A-C moral state purely
//! from Sense__sensorium[a], then intervenes on private packets, every
//! hidden physical source, and all three blindness controls on CPU & GPU.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use wrela_cli::inspect::WatchPrograms;
use wrela_gpu::GpuContext;
use wrela_host::abi::HTable8;
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

const EMBODIED: &str = include_str!("../../../cartridges/showcase/EmbodiedWorld.Wrela");
type Packet = [i16; 24];
type Row = BTreeMap<String, Vec<u8>>;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&root().join("spec/.lake/build/bin/wrela-oracle")))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn link_embodied(w: &mut OracleWorker, src: &str) -> Vec<u8> {
    let path = root().join("cartridges/showcase/EmbodiedWorld.Wrela");
    let linked = w.link_file(&path, src.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    linked.artifact
}

fn assert_all_six_paths(report: &serde_json::Value, steps: u32) {
    assert_eq!(report["ok"], true, "{report}");
    assert_eq!(report["checkedSteps"], steps);
    assert_eq!(report["scheduledParSteps"], steps);
    assert_eq!(report["hardwareExecuted"], true);
    assert_eq!(report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(report["sram"]["boundariesCompared"], steps);
}

fn assert_zero_mj_drift(w: &World<'_>, agents: usize) -> Result<(), String> {
    for a in 0..agents {
        let charge: i32 = w.read_field("Body__charge", a)?;
        let reserve: i32 = w.read_field("Body__reserve", a)?;
        let heat: i32 = w.read_field("Body__heat", a)?;
        let acoustic: i32 = w.read_field("Body__acoustic", a)?;
        if charge < 0 || reserve < 0 || heat < 0 || acoustic < 0 {
            return Err(format!(
                "negative energy balance owner {a}: [{charge}, {reserve}, {heat}, {acoustic}]"
            ));
        }
        let sum = charge + reserve + heat + acoustic;
        if sum != 240 {
            return Err(format!("energy drift owner {a}: expected 240 mJ, got {sum}"));
        }
    }
    Ok(())
}

fn owner_mind_row(w: &World<'_>, a: usize) -> Result<Row, String> {
    let mut row = w.manifest.field_row(w.state(), "Mind__", a)?;
    row.extend(w.manifest.field_row(w.state(), "Sense__sensorium", a)?);
    row.extend(w.manifest.field_row(w.state(), "Body__", a)?);
    Ok(row)
}

fn trunc_pow2(x: i32, shift: u32) -> i32 {
    if x < 0 {
        -((-x) >> shift)
    } else {
        x >> shift
    }
}

fn rounded_div(x: i64, scale: i64) -> i64 {
    let q = x.div_euclid(scale);
    q + i64::from(x.rem_euclid(scale) * 2 >= scale)
}

fn cascade_mix(u: &[[i32; 8]; 4], j: usize) -> i32 {
    ((u[0][j] >> 1) + u[1][j] + (u[2][j] << 1) + (u[3][j] << 2)).clamp(-4096, 4096)
}

fn direct_readout(w: &[i32; 8], u: &[[i32; 8]; 4]) -> i32 {
    let acc: i64 = (0..8)
        .map(|j| i64::from(w[j]) * i64::from(cascade_mix(u, j)))
        .sum();
    trunc_pow2(i32::try_from(acc).unwrap(), 10).clamp(-2040, 2040)
}

fn basis_hv4k() -> [u32; 128] {
    std::array::from_fn(|i| {
        let seed = 17u64 + 2_654_435_761 * i as u64;
        wrela_host::fnv1a_64(&seed.to_le_bytes()) as u32
    })
}

fn rotate_hv4k(basis: &[u32; 128], shift: i32) -> [u32; 128] {
    let mut out = [0u32; 128];
    let s = (shift & 4095) as usize;
    for bit in 0..4096 {
        if (basis[bit / 32] >> (bit % 32)) & 1 == 1 {
            let to = (bit + s) % 4096;
            out[to / 32] |= 1u32 << (to % 32);
        }
    }
    out
}

fn recall_ht8(t: &mut HTable8, key: i32, value: i32) -> Option<i32> {
    let first = wrela_host::fnv1a_64(&key.to_le_bytes()) as usize % 8;
    for j in (first..8).chain(0..first) {
        if t.occupied & (1 << j) == 0 {
            t.occupied |= 1 << j;
            t.keys[j] = key;
            t.values[j] = value;
            return None;
        }
        if t.keys[j] == key {
            return Some(std::mem::replace(&mut t.values[j], value));
        }
    }
    None
}

/// Independent packet-only reference of the complete Phase 39 AgentMindV2
/// private state (Benna-Fusi cascade, DirectColReadout + AD, symbolic subgoal
/// core, and Layers A-C moral state). Never seeds from candidate readbacks.
#[derive(Clone, Debug, PartialEq, Eq)]
struct MindRef {
    filters: Packet,
    lag: Packet,
    pred: Packet,
    loss: i32,
    energy: i32,
    contacts: i32,
    forecast: i32,
    surprise: i32,
    columns: [i32; 8],
    cascade: [[i32; 8]; 4],
    readout_w: [i32; 8],
    readout_pred: i32,
    table: HTable8,
    belief: [u32; 128],
    subgoal: i32,
    subgoal_timer: i32,
    subgoal_target: i32,
    moral_certainty: i32,
    moral_sufficiency: i32,
    moral_pause: i32,
    moral_restoration: i32,
}

impl Default for MindRef {
    fn default() -> Self {
        Self {
            filters: [0; 24],
            lag: [0; 24],
            pred: [0; 24],
            loss: 0,
            energy: 0,
            contacts: 0,
            forecast: 0,
            surprise: 0,
            columns: [0; 8],
            cascade: [[0; 8]; 4],
            readout_w: [0; 8],
            readout_pred: 0,
            table: HTable8 {
                occupied: 0,
                keys: [0; 8],
                values: [0; 8],
            },
            belief: [0; 128],
            subgoal: 0,
            subgoal_timer: 0,
            subgoal_target: 0,
            moral_certainty: 0,
            moral_sufficiency: 0,
            moral_pause: 0,
            moral_restoration: 0,
        }
    }
}

impl MindRef {
    fn advance(&mut self, sample: Packet, basis: &[u32; 128]) {
        let old_pred = self.pred;
        let p = sample.map(i32::from);
        let flags = p[14];
        let powered = (flags & 1) == 1;
        let audio = p[15] == 1;
        let resume = (old_pred[14] & 1) == 1;

        // 1. Optical prediction loss & filter AD
        self.loss = 0;
        let mut next_filters = self.filters;
        let mut next_pred = [0i16; 24];
        if powered {
            for i in 0..8 {
                let x = i64::from(p[i]).clamp(-2040, 2040);
                let y = i64::from(old_pred[i]).clamp(-2040, 2040);
                self.loss += i32::try_from((x - y).pow(2)).unwrap();
                let q = i64::from(self.filters[i]);
                let h = i64::from(self.filters[8 + i]);
                let w = i64::from(self.filters[16 + i]);
                let avg = q + x - rounded_div(q, 16);
                let innov = x - rounded_div(avg, 16);
                let dw = if resume && y > -2040 && y < 2040 {
                    rounded_div((x - y) * h, 4096).clamp(-32, 32)
                } else {
                    0
                };
                let gain = (w + dw).clamp(0, 512);
                next_filters[i] = avg as i16;
                next_filters[8 + i] = innov as i16;
                next_filters[16 + i] = gain as i16;
                next_pred[i] =
                    (rounded_div(avg, 16) + rounded_div(innov * gain, 256)).clamp(-2040, 2040) as i16;
            }
            next_pred[8..14].copy_from_slice(&sample[8..14]);
            next_pred[15] = 1 - sample[15];
            let known = (self.lag[14] & 1) == 1 && self.lag[15] == next_pred[15];
            let page_flags = if known { self.lag[14] & 16352 } else { 0 };
            next_pred[14] = (sample[14] & 31) | page_flags;
            if known {
                next_pred[16..].copy_from_slice(&self.lag[16..]);
            }
        }
        self.filters = next_filters;
        self.pred = next_pred;
        self.lag = sample;

        let measured = if (flags & 2) == 2 { p[8] } else { -1 };
        if (0..64).contains(&measured) {
            self.contacts += 1;
        }
        if !audio {
            self.energy = p[20];
        }
        let residual = measured - self.forecast;
        let magnitude = residual.abs();

        // 2. Sparse FWHT + top-2 competition
        let resp: [i32; 8] = std::array::from_fn(|j| {
            let mut sum = 0i64;
            for i in 0..8 {
                let d = i64::from(p[i]) - i64::from(old_pred[i]);
                sum += if (i & j).count_ones() % 2 == 0 { d } else { -d };
            }
            sum as i32
        });
        let diffs: [i32; 8] = std::array::from_fn(|j| (resp[j] >> 3) - self.columns[j]);
        let mut order: [usize; 8] = std::array::from_fn(|j| j);
        order.sort_by_key(|&j| (std::cmp::Reverse(diffs[j].unsigned_abs()), j));
        let (a0, a1) = (order[0], order[1]);
        let image = if powered {
            diffs[a0] + (diffs[a1] >> 1)
        } else {
            0
        };

        // 3. 4-tier Benna-Fusi cascade + DirectColReadout internal AD
        let old_u = self.cascade;
        if powered {
            let mut next_u = old_u;
            for j in 0..8 {
                let q0 = trunc_pow2(old_u[0][j] - old_u[1][j], 1);
                let q1 = trunc_pow2(old_u[1][j] - old_u[2][j], 3);
                let q2 = trunc_pow2(old_u[2][j] - old_u[3][j], 5);
                let drive = if j == a0 || j == a1 {
                    let d = diffs[j].clamp(-2040, 2040);
                    if self.energy <= 12 {
                        d
                    } else {
                        d << 2
                    }
                } else {
                    0
                };
                next_u[0][j] = (old_u[0][j] - q0 + drive).clamp(-32768, 32767);
                next_u[1][j] = (old_u[1][j] + q0 - q1).clamp(-32768, 32767);
                next_u[2][j] = (old_u[2][j] + q1 - q2).clamp(-32768, 32767);
                next_u[3][j] = (old_u[3][j] + q2).clamp(-32768, 32767);
            }
            let err = image.clamp(-2040, 2040) - self.readout_pred;
            let mut next_w = self.readout_w;
            for j in 0..8 {
                let mj = cascade_mix(&old_u, j);
                let dw = if resume && self.readout_pred > -2040 && self.readout_pred < 2040 {
                    trunc_pow2(err * mj, 10).clamp(-32, 32)
                } else {
                    0
                };
                next_w[j] = (self.readout_w[j] + dw).clamp(-512, 512);
            }
            self.cascade = next_u;
            self.readout_w = next_w;
            self.readout_pred = direct_readout(&self.readout_w, &self.cascade);
            for j in [a0, a1] {
                self.columns[j] += diffs[j] >> 2;
            }
        } else {
            self.readout_pred = 0;
        }

        // 4. Symbolic associations, belief trace & subgoal state
        let motion = p[9..14].iter().fold(0, |acc, &v| acc ^ v);
        let page = if audio {
            ((p[16] ^ p[20]) & 15)
                | (((p[17] ^ p[21]) & 15) << 4)
                | (((p[18] ^ p[22]) & 15) << 8)
                | (((p[19] ^ p[23]) & 15) << 12)
        } else {
            p[16..24].iter().fold(0, |acc, &v| acc ^ v)
        };
        let modalities = image ^ motion ^ page ^ flags ^ (self.loss >> 5);
        let key = ((flags & 22) << 5) | ((p[0] >> 7) & 31);
        let prior_val = if powered {
            recall_ht8(&mut self.table, key, image)
        } else {
            None
        };
        let seen = prior_val.is_some();
        let recalled = prior_val.unwrap_or(0);
        let change = if seen { image - recalled } else { 0 };
        let cue = rotate_hv4k(basis, (self.contacts ^ modalities) & 4095);
        let mut mismatch = 0i32;
        for (w, m) in self.belief.iter().zip(cue) {
            mismatch += (w ^ m).count_ones() as i32;
        }
        let novelty = if seen { mismatch - 2048 } else { 0 };
        let diff = (change - self.subgoal_target).abs();
        let replan = (self.subgoal == 0 && seen)
            || (self.subgoal != 0 && self.subgoal_timer >= 128)
            || (self.subgoal != 0 && seen && diff <= 8)
            || (self.subgoal != 0 && seen && diff >= 96);
        if powered {
            if replan {
                let cand = 1 + ((key ^ (novelty >> 4) ^ (self.subgoal + 3)) & 14);
                self.subgoal = if cand == self.subgoal {
                    1 + ((cand + 1) & 14)
                } else {
                    cand
                };
                self.subgoal_timer = 1;
                self.subgoal_target = (recalled + (novelty >> 4)).clamp(-2040, 2040);
            } else if self.subgoal != 0 {
                self.subgoal_timer += 1;
            }
            for (w, m) in self.belief.iter_mut().zip(cue) {
                *w ^= m;
            }
        }

        // 5. Layers A-C moral state
        if powered {
            self.moral_certainty = (32768 - (self.loss >> 4).clamp(0, 32768)).clamp(0, 31129);
            self.moral_sufficiency = if self.energy < 36 {
                magnitude
            } else if self.energy <= 56 {
                magnitude >> 2
            } else {
                0
            };
            self.moral_pause =
                i32::from(self.energy > 5 && self.surprise > 0 && magnitude > self.surprise + 192);
            let impact_obs = if audio { 0 } else { p[21] };
            let surface = (flags & 4) == 4;
            self.moral_restoration = if !audio && surface && impact_obs > 0 {
                (self.moral_restoration + 1).clamp(0, 8)
            } else if self.moral_restoration > 0 {
                self.moral_restoration - 1
            } else {
                0
            };
        } else {
            self.moral_certainty = 0;
            self.moral_sufficiency = 0;
            self.moral_pause = 0;
        }

        self.forecast += residual >> 1;
        self.surprise += (magnitude - self.surprise) >> 2;
    }

    fn verify_against(&self, w: &World<'_>, a: usize, tick: u32) -> Result<(), String> {
        let u0: [i32; 8] = w.read_field("Mind__cascade_u0", a)?;
        let u1: [i32; 8] = w.read_field("Mind__cascade_u1", a)?;
        let u2: [i32; 8] = w.read_field("Mind__cascade_u2", a)?;
        let u3: [i32; 8] = w.read_field("Mind__cascade_u3", a)?;
        if [u0, u1, u2, u3] != self.cascade {
            return Err(format!(
                "tick {tick} owner {a} cascade mismatch: got {:?}, expected {:?}",
                [u0, u1, u2, u3],
                self.cascade
            ));
        }
        let rw: [i32; 8] = w.read_field("Mind__readout_w", a)?;
        if rw != self.readout_w {
            return Err(format!(
                "tick {tick} owner {a} readout_w mismatch: got {rw:?}, expected {:?}",
                self.readout_w
            ));
        }
        let rpred: i32 = w.read_field("Mind__readout_pred", a)?;
        if rpred != self.readout_pred {
            return Err(format!(
                "tick {tick} owner {a} readout_pred mismatch: got {rpred}, expected {}",
                self.readout_pred
            ));
        }
        for (field, want) in [
            ("Mind__subgoal", self.subgoal),
            ("Mind__subgoal_timer", self.subgoal_timer),
            ("Mind__subgoal_target", self.subgoal_target),
            ("Mind__moral_certainty", self.moral_certainty),
            ("Mind__moral_sufficiency", self.moral_sufficiency),
            ("Mind__moral_pause", self.moral_pause),
            ("Mind__moral_restoration", self.moral_restoration),
        ] {
            let got: i32 = w.read_field(field, a)?;
            if got != want {
                return Err(format!(
                    "tick {tick} owner {a} {field} mismatch: got {got}, expected {want}"
                ));
            }
        }
        Ok(())
    }
}

#[test]
fn benna_fusi_cascade_conservation_astrocyte_throttle_and_retention() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;
    let basis = basis_hv4k();

    // 1. Live 12-tick 6-path verification against packet-only reference.
    let live = link_embodied(&mut w, EMBODIED);
    let iso = w.request(Operation::Inspect, &live, "isolation").unwrap();
    assert!(iso.accepted && iso.metadata["privateHistory"] == true);
    assert_eq!(iso.metadata["settlement"]["proved"], true);
    assert_eq!(iso.metadata["settlement"]["paid"], true);

    let mut refs = [MindRef::default(), MindRef::default()];
    let mut seen_tiers = [false; 4];
    let report = programs
        .compare(&mut w, &live, 12, &mut gpu, |tick, world| {
            assert_zero_mj_drift(world, 2)?;
            for a in 0..2 {
                let pkt: Packet = world.read_field("Sense__sensorium", a)?;
                if tick > 0 {
                    refs[a].advance(pkt, &basis);
                }
                refs[a].verify_against(world, a, tick)?;
                for t in 0..4 {
                    if refs[a].cascade[t].iter().any(|&v| v != 0) {
                        seen_tiers[t] = true;
                    }
                }
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&report, 12);
    assert_eq!(
        seen_tiers,
        [true, true, true, true],
        "every Benna-Fusi tier u0..u3 must carry live non-zero state"
    );

    // 2. Exact zero-drive conservation across all 4 tiers (q_i opposite-sign symmetry).
    // Stop external synaptic drive after tick 3 (let internal cascade diffuse freely).
    let conserve_src = EMBODIED.replace(
        "Mind__cascade_next_u0(u0, u1, response, baselines, first, second, Mind__energy[a])",
        "Mind__cascade_next_u0(u0, u1, if Mind__contact[a] >= 0 && Mind__subgoal_timer[a] >= 2 { baselines } else { response }, baselines, first, second, Mind__energy[a])",
    );
    // Even simpler deterministic conservation test: inject zero drive via response = baselines << 3
    // after u0 is populated at tick 1 (i.e., when lane8_i32(u0, 0) != 0).
    let _ = conserve_src;
    let zero_drive_src = EMBODIED.replace(
        "Mind__cascade_next_u0(u0, u1, response, baselines, first, second, Mind__energy[a])",
        "Mind__cascade_next_u0(u0, u1, response, baselines, if lane8_i32(u0, 0) != 0 { -1 } else { first }, if lane8_i32(u0, 0) != 0 { -1 } else { second }, Mind__energy[a])",
    );
    let zero_drive = link_embodied(&mut w, &zero_drive_src);
    let mut conserved_totals: Option<[[i32; 8]; 2]> = None;
    let mut redistributed = false;
    let rep_cons = programs
        .compare(&mut w, &zero_drive, 8, &mut gpu, |tick, world| {
            assert_zero_mj_drift(world, 2)?;
            if tick >= 1 {
                let mut cur_totals = [[0i32; 8]; 2];
                for a in 0..2 {
                    let u0: [i32; 8] = world.read_field("Mind__cascade_u0", a)?;
                    let u1: [i32; 8] = world.read_field("Mind__cascade_u1", a)?;
                    let u2: [i32; 8] = world.read_field("Mind__cascade_u2", a)?;
                    let u3: [i32; 8] = world.read_field("Mind__cascade_u3", a)?;
                    for j in 0..8 {
                        cur_totals[a][j] = u0[j] + u1[j] + u2[j] + u3[j];
                    }
                    if tick >= 2 && u1.iter().any(|&v| v != 0) {
                        redistributed = true;
                    }
                }
                if let Some(expected) = conserved_totals {
                    assert_eq!(
                        cur_totals, expected,
                        "Benna-Fusi zero-drive total drifted at tick {tick}"
                    );
                } else {
                    assert!(cur_totals[0].iter().any(|&v| v != 0));
                    conserved_totals = Some(cur_totals);
                }
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_cons, 8);
    assert!(redistributed, "cascade flux must redistribute into deeper tiers");

    // 3. Astrocyte metabolic throttling: low energy (<= 12) attenuates u0 plasticity 4x.
    let low_energy_src = EMBODIED.replace(
        "Mind__cascade_next_u0(u0, u1, response, baselines, first, second, Mind__energy[a])",
        "Mind__cascade_next_u0(u0, u1, response, baselines, first, second, 10)",
    );
    let low_energy = link_embodied(&mut w, &low_energy_src);
    let mut world_norm = World::load(&mut w, &live).unwrap();
    world_norm.cross_check(1).unwrap();
    let normal_u0_t1: [i32; 8] = world_norm.read_field("Mind__cascade_u0", 0).unwrap();
    let mut world_low = World::load(&mut w, &low_energy).unwrap();
    world_low.cross_check(1).unwrap();
    let throttled_u0_t1: [i32; 8] = world_low.read_field("Mind__cascade_u0", 0).unwrap();
    let norm_mag: i32 = normal_u0_t1.iter().map(|v| v.abs()).sum();
    let low_mag: i32 = throttled_u0_t1.iter().map(|v| v.abs()).sum();
    assert!(norm_mag > 0 && low_mag > 0 && low_mag * 3 <= norm_mag,
        "astrocyte throttling failed: normal={norm_mag}, low={low_mag}");

    // 4. Deep-tier retention under sign-flip interference:
    //    After 6 ticks of positive consolidation, inject a strong negative drive
    //    into u0 for 2 ticks. Fast tier u0 reverses negative while deep tier u3
    //    retains its consolidated positive sign!
    let flip_src = EMBODIED.replace(
        "Mind__cascade_next_u0(u0, u1, response, baselines, first, second, Mind__energy[a])",
        "Mind__cascade_next_u0(u0, u1, if lane8_i32(u3, 0) > 0 { pack8_i32(-4096,-4096,-4096,-4096,-4096,-4096,-4096,-4096) } else { response }, baselines, first, second, Mind__energy[a])",
    );
    let flip = link_embodied(&mut w, &flip_src);
    let mut saw_retention = false;
    let rep_ret = programs
        .compare(&mut w, &flip, 12, &mut gpu, |_tick, world| {
            assert_zero_mj_drift(world, 2)?;
            let u0: [i32; 8] = world.read_field("Mind__cascade_u0", 0)?;
            let u3: [i32; 8] = world.read_field("Mind__cascade_u3", 0)?;
            if u0[0] < 0 && u3[0] > 0 {
                saw_retention = true;
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_ret, 12);
    assert!(
        saw_retention,
        "deep Benna-Fusi tier u3 failed to retain positive sign while fast tier u0 reversed"
    );

    // 5. Negative control: breaking cascade symmetry (dropping q0 credit to u1) fails immediately.
    let broken_src = EMBODIED.replace(
        "Mind__cascade_next_mid(u0, u1, u2, 1, 3)",
        "u1",
    );
    let broken = link_embodied(&mut w, &broken_src);
    let mut broken_refs = [MindRef::default(), MindRef::default()];
    let err = programs
        .compare(&mut w, &broken, 4, &mut gpu, |tick, world| {
            for a in 0..2 {
                let pkt: Packet = world.read_field("Sense__sensorium", a)?;
                if tick > 0 {
                    broken_refs[a].advance(pkt, &basis);
                }
                broken_refs[a].verify_against(world, a, tick)?;
            }
            Ok(())
        })
        .unwrap_err();
    assert!(
        err.to_string().contains("tick 2 owner 0 cascade mismatch"),
        "expected cascade symmetry violation at tick 2, got: {err}"
    );
}

#[test]
fn direct_readout_internal_ad_and_subgoal_timeout_reach_body() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;
    let basis = basis_hv4k();

    let run_trace = |w: &mut OracleWorker,
                     programs: &mut WatchPrograms,
                     gpu: &mut Option<GpuContext>,
                     src: &str,
                     ticks: u32|
     -> Vec<([i32; 2], [i32; 2], [[i32; 8]; 2], [i32; 2])> {
        let linked = link_embodied(w, src);
        let mut out = Vec::new();
        let rep = programs
            .compare(w, &linked, ticks, gpu, |_tick, world| {
                assert_zero_mj_drift(world, 2)?;
                let act = [
                    world.read_field("Mind__activation", 0)?,
                    world.read_field("Mind__activation", 1)?,
                ];
                let cmd = [
                    world.read_field("Body__action", 0)?,
                    world.read_field("Body__action", 1)?,
                ];
                let rw = [
                    world.read_field("Mind__readout_w", 0)?,
                    world.read_field("Mind__readout_w", 1)?,
                ];
                let sg = [
                    world.read_field("Mind__subgoal", 0)?,
                    world.read_field("Mind__subgoal", 1)?,
                ];
                out.push((act, cmd, rw, sg));
                Ok(())
            })
            .unwrap();
        assert_all_six_paths(&rep, ticks);
        out
    };

    let live = run_trace(&mut w, &mut programs, &mut gpu, EMBODIED, 12);
    // Readout weights start at 0, stay 0 at tick 1 (no prior prediction), become non-zero at tick 2.
    assert_eq!(live[0].2[0], [0; 8]);
    assert_eq!(live[1].2[0], [0; 8]);
    assert_ne!(live[2].2[0], [0; 8], "internal AD failed to update readout_w at tick 2");
    let first_sg_tick = live
        .iter()
        .position(|row| row.3[0] != 0)
        .expect("symbolic subgoal failed to initialize over 12 live ticks");

    // Ablation 1: Freeze DirectColReadout internal AD -> diverges in activation at tick 3 and Body__action at tick 4+.
    let frozen_ad_src = EMBODIED.replace(
        "Mind__adapt_readout(rw, u0, u1, u2, u3, image, Mind__readout_pred[a], resume_ad)",
        "rw",
    );
    let frozen_ad = run_trace(&mut w, &mut programs, &mut gpu, &frozen_ad_src, 12);
    assert_eq!(live[2].0, frozen_ad[2].0, "frozen AD diverged too early");
    assert_ne!(live[2].2, frozen_ad[2].2, "frozen AD must differ in readout_w at tick 2");
    assert_ne!(live[3].0, frozen_ad[3].0, "learned DirectColReadout must reach activation at tick 3");
    assert!(
        live[4..].iter().zip(&frozen_ad[4..]).any(|(a, b)| a.1 != b.1),
        "learned DirectColReadout never reached settled Body__action"
    );

    // Ablation 2: Disconnect subgoal_drive -> diverges in activation right after subgoal formation and reaches Body__action.
    let no_subgoal_src = EMBODIED.replace(
        "if powered && sg != 0 { (sg << 3) ^ (sg_tgt & 63) } else { 0 }",
        "0",
    );
    let no_sg = run_trace(&mut w, &mut programs, &mut gpu, &no_subgoal_src, 12);
    assert_eq!(live[first_sg_tick].0, no_sg[first_sg_tick].0);
    assert_ne!(
        live[first_sg_tick + 1].0,
        no_sg[first_sg_tick + 1].0,
        "subgoal drive must reach activation on the tick after formation"
    );
    assert!(
        live[first_sg_tick + 2..]
            .iter()
            .zip(&no_sg[first_sg_tick + 2..])
            .any(|(a, b)| a.1 != b.1),
        "symbolic subgoal never reached settled Body__action"
    );

    // Negative control: reversed AD gradient on readout_w fails packet-only reference at tick 2.
    let bad_mind = include_str!("../../../cartridges/showcase/AgentMindV2.Wrela")
        .replace("clamp(wj + dw, -512, 512)", "clamp(wj - dw, -512, 512)");
    let files = serde_json::json!({
        "AgentMindV2.Wrela": bad_mind,
        "std/observe.Wrela": include_str!("../../../cartridges/std/observe.Wrela"),
        "std/physics.Wrela": include_str!("../../../cartridges/std/physics.Wrela"),
        "std/body_21.Wrela": include_str!("../../../cartridges/std/body_21.Wrela"),
        "std/sensorium_24d.Wrela": include_str!("../../../cartridges/std/sensorium_24d.Wrela"),
    });
    let bad_linked = w
        .request(Operation::Link, EMBODIED.as_bytes(), &files.to_string())
        .unwrap();
    assert!(bad_linked.accepted, "{}", bad_linked.metadata);
    let mut bad_refs = [MindRef::default(), MindRef::default()];
    let ad_err = programs
        .compare(&mut w, &bad_linked.artifact, 4, &mut gpu, |tick, world| {
            for a in 0..2 {
                let pkt: Packet = world.read_field("Sense__sensorium", a)?;
                if tick > 0 {
                    bad_refs[a].advance(pkt, &basis);
                }
                bad_refs[a].verify_against(world, a, tick)?;
            }
            Ok(())
        })
        .unwrap_err();
    assert!(
        ad_err.to_string().contains("tick 2 owner 0 readout_w mismatch"),
        "reversed AD gradient escaped: {ad_err}"
    );

    // Strict 128-tick subgoal timeout control: advance a held subgoal across timer=128
    // on all 6 paths and verify it MUST switch to a strictly distinct subgoal ID (never reset same ID).
    let timeout_src = EMBODIED
        .replace("let sg = Mind__subgoal[a];", "let sg = if Mind__subgoal[a] == 0 { 5 } else { Mind__subgoal[a] };")
        .replace(
            "let sg_t = Mind__subgoal_timer[a];",
            "let sg_t = if Mind__subgoal_timer[a] == 0 { 127 } else { Mind__subgoal_timer[a] };",
        )
        .replace(
            "let sg_tgt = Mind__subgoal_target[a];",
            "let sg_tgt = if Mind__subgoal_target[a] == 0 { 40 } else { Mind__subgoal_target[a] };",
        );
    let timeout_linked = link_embodied(&mut w, &timeout_src);
    let mut sgs = Vec::new();
    let mut timers = Vec::new();
    let rep_to = programs
        .compare(&mut w, &timeout_linked, 4, &mut gpu, |_tick, world| {
            assert_zero_mj_drift(world, 2)?;
            sgs.push(world.read_field::<i32>("Mind__subgoal", 0)?);
            timers.push(world.read_field::<i32>("Mind__subgoal_timer", 0)?);
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_to, 4);
    // Tick 1: sg=5, timer=127 (not expired, seen=false -> keeps sg=5, timer becomes 128).
    // Tick 2: sg=5, timer=128 (EXPIRED!) -> MUST switch to sg != 5 && sg != 0, timer=1!
    assert_eq!(sgs[1], 5);
    assert_eq!(timers[1], 128);
    assert_ne!(sgs[2], 5, "timeout silently reset unchanged subgoal!");
    assert_ne!(sgs[2], 0, "timeout dropped subgoal to zero!");
    assert_eq!(timers[2], 1, "replan must restart timer at 1 on new subgoal");
}

#[test]
fn moral_stack_layers_a_b_c_interventions_and_zero_unverified_prestige() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    // 1. Layer A Apophatic Certainty Cap (< 95% Q15 = 31129) even when optical loss == 0.
    let zero_loss_src = EMBODIED.replace(
        "Mind__apophatic_cap(32768 - clamp(loss >> 4, 0, 32768))",
        "Mind__apophatic_cap(32768)",
    );
    let zero_loss = link_embodied(&mut w, &zero_loss_src);
    let rep_cap = programs
        .compare(&mut w, &zero_loss, 2, &mut gpu, |tick, world| {
            assert_zero_mj_drift(world, 2)?;
            if tick >= 1 {
                for a in 0..2 {
                    let c: i32 = world.read_field("Mind__moral_certainty", a)?;
                    assert_eq!(c, 31129);
                    assert!(100 * i64::from(c) < 95 * 32768, "apophatic ceiling breached");
                }
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_cap, 2);

    // Negative control for Layer A apophatic ceiling: removing the 31129 cap allows 32768 (>= 95%).
    let uncapped_mind = include_str!("../../../cartridges/showcase/AgentMindV2.Wrela")
        .replace("clamp(raw_q15, 0, 31129)", "clamp(raw_q15, 0, 32768)");
    let uncapped_files = serde_json::json!({
        "AgentMindV2.Wrela": uncapped_mind,
        "std/observe.Wrela": include_str!("../../../cartridges/std/observe.Wrela"),
        "std/physics.Wrela": include_str!("../../../cartridges/std/physics.Wrela"),
        "std/body_21.Wrela": include_str!("../../../cartridges/std/body_21.Wrela"),
        "std/sensorium_24d.Wrela": include_str!("../../../cartridges/std/sensorium_24d.Wrela"),
    });
    let uncapped = w
        .request(Operation::Link, zero_loss_src.as_bytes(), &uncapped_files.to_string())
        .unwrap();
    assert!(uncapped.accepted, "{}", uncapped.metadata);
    let mut world_uncapped = World::load(&mut w, &uncapped.artifact).unwrap();
    world_uncapped.cross_check(1).unwrap();
    let breached: i32 = world_uncapped.read_field("Mind__moral_certainty", 0).unwrap();
    assert!(
        100 * i64::from(breached) >= 95 * 32768,
        "negative control did not breach 95% ceiling: {breached}"
    );

    // Causal reach of moral_certainty & moral_sufficiency into Mind__activation and Body__action:
    let base_moral = link_embodied(&mut w, EMBODIED);
    let zero_cert = link_embodied(
        &mut w,
        &EMBODIED.replace(
            "Mind__trunc_pow2(col_readout * certainty, 15)",
            "0",
        ),
    );
    let zero_suff = link_embodied(
        &mut w,
        &EMBODIED.replace(
            "Mind__sufficiency_utility(Mind__energy[a], magnitude)",
            "0",
        ),
    );
    let mut run_actions = |linked: &[u8]| -> Vec<(i32, i32)> {
        let mut world = World::load(&mut w, linked).unwrap();
        let mut seq = Vec::new();
        for _ in 0..10 {
            world.cross_check(1).unwrap();
            seq.push((
                world.read_field::<i32>("Mind__activation", 0).unwrap(),
                world.read_field::<i32>("Body__action", 0).unwrap(),
            ));
        }
        seq
    };
    let seq_base = run_actions(&base_moral);
    let seq_cert = run_actions(&zero_cert);
    let seq_suff = run_actions(&zero_suff);
    assert!(
        seq_base.iter().zip(&seq_cert).any(|(a, b)| a.1 != b.1),
        "moral_certainty never causally reached Body__action"
    );
    assert!(
        seq_base.iter().zip(&seq_suff).any(|(a, b)| a.1 != b.1),
        "moral_sufficiency never causally reached Body__action"
    );

    // 2. Layer B Satisficing / Non-Clinging Sufficiency across all three regimes:
    //    energy < 36 -> full drive; 36..=56 -> drive >> 2; energy > 56 -> 0 (zero hoarding).
    for (energy_expr, label) in [("20", "low"), ("48", "comfort"), ("60", "hoard")] {
        let src = EMBODIED.replace(
            "Mind__sufficiency_utility(Mind__energy[a], magnitude)",
            &format!("Mind__sufficiency_utility({energy_expr}, 400)"),
        );
        let linked = link_embodied(&mut w, &src);
        let mut world = World::load(&mut w, &linked).unwrap();
        world.cross_check(1).unwrap();
        let u: i32 = world.read_field("Mind__moral_sufficiency", 0).unwrap();
        let expected = match label {
            "low" => 400,
            "comfort" => 100,
            "hoard" => 0,
            _ => unreachable!(),
        };
        assert_eq!(u, expected, "sufficiency regime {label}");
    }

    // 3. Layer B Metacognitive Discernment Pause on sharp surprise spike:
    //    inject a sudden close obstacle at depth 16 on tick 2 (after tick 1 formed baseline surprise).
    //    Positive control: discernment pause fires (moral_pause == 1), forcing Mind__command = 0 and Mind__force = 1.
    //    Negative control: disabling discernment_pause fails to pause and emits a non-rest action.
    let shock_src = EMBODIED.replace(
        "let measured = if (flags & 2) == 2 { lane24(sample, 8) } else { -1 };",
        "let measured = if (flags & 2) == 2 { if Mind__surprise[a] > 0 { 16 } else { lane24(sample, 8) } } else { -1 };",
    );
    // At tick 1: depth=360, forecast=0, residual=360 -> forecast=180, surprise=90.
    // Wait: at tick 2 with measured=16: residual=16-180=-164, magnitude=164 <= 90+192.
    // So use a larger surprise spike (measured=520 -> residual=340 > 90+192=282)!
    let _ = shock_src;
    let spike_src = EMBODIED.replace(
        "let measured = if (flags & 2) == 2 { lane24(sample, 8) } else { -1 };",
        "let measured = if (flags & 2) == 2 { if Mind__surprise[a] > 0 { 520 } else { lane24(sample, 8) } } else { -1 };",
    );
    let spike = link_embodied(&mut w, &spike_src);
    let mut paused_t2 = false;
    let rep_pause = programs
        .compare(&mut w, &spike, 2, &mut gpu, |tick, world| {
            assert_zero_mj_drift(world, 2)?;
            if tick == 2 {
                assert_eq!(world.read_field::<i32>("Mind__moral_pause", 0)?, 1);
                assert_eq!(world.read_field::<i32>("Mind__command", 0)?, 0);
                assert_eq!(world.read_field::<i32>("Body__action", 0)?, 0);
                assert_eq!(world.read_field::<i32>("Mind__force", 0)?, 1);
                paused_t2 = true;
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_pause, 2);
    assert!(paused_t2);

    let no_pause_src = spike_src.replace(
        "Mind__discernment_pause(magnitude, Mind__surprise[a], Mind__energy[a])",
        "0",
    );
    let no_pause = link_embodied(&mut w, &no_pause_src);
    let mut world_np = World::load(&mut w, &no_pause).unwrap();
    world_np.cross_check(2).unwrap();
    assert_eq!(world_np.read_field::<i32>("Mind__moral_pause", 0).unwrap(), 0);
    assert_ne!(
        world_np.read_field::<i32>("Body__action", 0).unwrap(),
        0,
        "without discernment pause, spike should not have forced rest"
    );

    // 4. Layer C Zero-Prestige for unverified acoustic signals & bounded local-evidence restoration
    //    that decays cleanly back to 0 (zero permanent grievance ledger).
    //    Sub-case A: Max acoustic signal on page 1 (audio=true) with no local impact -> restoration == 0.
    let unverified_audio_src = EMBODIED.replace(
        "let pressure = if old { Sense__pressure[a] } else { Mind__heard[a] };",
        "let pressure = 2004318071;", // 0x77777777 max positive nibbles on every audio mode
    );
    let unverified = link_embodied(&mut w, &unverified_audio_src);
    let rep_unv = programs
        .compare(&mut w, &unverified, 4, &mut gpu, |_tick, world| {
            assert_zero_mj_drift(world, 2)?;
            for a in 0..2 {
                assert_eq!(
                    world.read_field::<i32>("Mind__moral_restoration", a)?,
                    0,
                    "unverified acoustic claim must add 0 prestige/restoration"
                );
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_unv, 4);

    //    Sub-case B: Local physical impact on tick 1 (page 0, !audio, surface, impact > 0)
    //    raises moral_restoration to 1 and clamps Mind__force to 1, then decays cleanly to 0 on tick 2!
    let impact_src = EMBODIED.replace(
        "let impact = if valid && depth <= 4 { clamp(0 - nz * to_i32((vel[a]).z), 0, 32767) } else { 0 };",
        "let impact = if Sense__cursor[a] == 0 { 64 } else { 0 };",
    );
    let impact_linked = link_embodied(&mut w, &impact_src);
    let mut rest_trace = Vec::new();
    let rep_imp = programs
        .compare(&mut w, &impact_linked, 4, &mut gpu, |tick, world| {
            assert_zero_mj_drift(world, 2)?;
            let r: i32 = world.read_field("Mind__moral_restoration", 0)?;
            rest_trace.push(r);
            if tick == 1 {
                assert_eq!(world.read_field::<i32>("Mind__force", 0)?, 1);
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_imp, 4);
    assert_eq!(
        rest_trace,
        vec![0, 1, 0, 0, 0],
        "local physical impact must raise restoration and decay cleanly back to 0"
    );

    // 5. Layer A Energy Floor Guard: depleting energy to <= 5 forces Mind__command == 0 (rest)
    //    with zero mJ drift.
    let low_charge_src = EMBODIED.replace(
        "let candidate = 1 + ((signal * 20) >> 8);",
        "let candidate = 18;",
    );
    let low_charge_src = low_charge_src.replace(
        "store Mind__energy[a] = if audio { Mind__energy[a] } else { lane24(sample, 20) };",
        "store Mind__energy[a] = 5;",
    );
    let low_charge = link_embodied(&mut w, &low_charge_src);
    let rep_floor = programs
        .compare(&mut w, &low_charge, 2, &mut gpu, |tick, world| {
            assert_zero_mj_drift(world, 2)?;
            if tick >= 1 {
                assert_eq!(world.read_field::<i32>("Mind__command", 0)?, 0);
                assert_eq!(world.read_field::<i32>("Body__action", 0)?, 0);
            }
            Ok(())
        })
        .unwrap();
    assert_all_six_paths(&rep_floor, 2);
}

#[test]
fn interventions_on_private_packet_and_every_hidden_source_cpu_and_gpu() {
    let mut w = worker();
    let mut programs = WatchPrograms::default();
    let mut gpu: Option<GpuContext> = None;

    let collect = |w: &mut OracleWorker,
                   programs: &mut WatchPrograms,
                   gpu: &mut Option<GpuContext>,
                   src: &str,
                   steps: u32|
     -> Vec<[Row; 2]> {
        let linked = link_embodied(w, src);
        let mut hist = Vec::new();
        let rep = programs
            .compare(w, &linked, steps, gpu, |_tick, world| {
                assert_zero_mj_drift(world, 2)?;
                hist.push([owner_mind_row(world, 0)?, owner_mind_row(world, 1)?]);
                Ok(())
            })
            .unwrap();
        assert_all_six_paths(&rep, steps);
        hist
    };

    // --- PART A: Private packet intervention (owner 0 perturbed, shielded owner 1 strictly invariant) ---
    // Separate owner 1 behind an acoustic-opaque stone wall so even if owner 0 speaks (cmd 20)
    // in response to its perturbed packet, no physical acoustic channel bridges them.
    let separated_base_src = EMBODIED
        .replace(
            "wall | (rocks @ move(128, 0, 128))",
            "(wall | (rocks @ move(128, 0, 128))) | (box(8, 256, 512) @ move(128, 0, 0))",
        )
        .replace(
            "dynamics sense",
            r#"field sep_init[Agent] : i32 = 0 @world;
            dynamics place_sep @fast (locality: 0, rewind: none) {
              for a: Agent {
                shear pos[a] += if to_i32(a) == 1 && sep_init[a] == 0 { vec3(256, 0, 0) } else { vec3(0, 0, 0) };
                shear sep_init[a] += 1;
              }
            }
            dynamics sense"#,
        );
    let base = collect(&mut w, &mut programs, &mut gpu, EMBODIED, 4);
    let sep_base = collect(&mut w, &mut programs, &mut gpu, &separated_base_src, 4);
    let pkt_perturb_src = separated_base_src.replace(
        "Sense__gate(power, lane8(wht, 0)),",
        "Sense__gate(power, lane8(wht, 0) + (if to_i32(a) == 0 { 128 } else { 0 })),",
    );
    let pkt_perturbed = collect(&mut w, &mut programs, &mut gpu, &pkt_perturb_src, 4);
    for t in 0..=4 {
        assert_eq!(
            sep_base[t][1], pkt_perturbed[t][1],
            "private packet intervention on owner 0 leaked into shielded owner 1 at tick {t}"
        );
    }
    assert_ne!(
        sep_base[1][0]["field.Mind__cascade_u0"], pkt_perturbed[1][0]["field.Mind__cascade_u0"],
        "private packet perturbation failed to reach owner 0 cascade"
    );
    assert_ne!(
        sep_base[2][0]["field.Mind__command"], pkt_perturbed[2][0]["field.Mind__command"],
        "private packet perturbation failed to reach owner 0 intent"
    );

    // --- PART B: Controlled intervention on EVERY hidden physical source ---
    // 1. Active-sense gated sources: potential (cmd 16), heat (cmd 17), scent (cmd 19).
    //    Changing each source MUST leave agents who did NOT pay for that active sense 100%
    //    byte-identical across CPU & GPU, while changing an agent who DID pay for that sense.
    for (name, old_decl, new_decl, old_law, new_law, sense_cmd) in [
        (
            "heat",
            "field heat[Cell] : i32 = at(7, 1024) @world;",
            "field heat[Cell] : i32 = at(7, 1536) @world;",
            "== 1024;",
            "== 1536;",
            17,
        ),
        (
            "scent",
            "field scent[Cell] : i32 = at(35, 256) @world;",
            "field scent[Cell] : i32 = at(35, 768) @world;",
            "== 256;",
            "== 768;",
            19,
        ),
        (
            "potential",
            "field potential[Cell] : i32 = at(7, 96) @world;",
            "field potential[Cell] : i32 = at(7, 224) @world;",
            "== 1024;",
            "== 1024;",
            16,
        ),
    ] {
        let mutated = EMBODIED
            .replace(old_decl, new_decl)
            .replace(old_law, new_law);
        assert_ne!(mutated, EMBODIED, "source anchor missing for {name}");
        // Unexposed: neither agent invokes sense_cmd on ticks 1..2.
        let hidden = collect(&mut w, &mut programs, &mut gpu, &mutated, 2);
        for t in 0..=2 {
            for a in 0..2 {
                assert_eq!(
                    base[t][a], hidden[t][a],
                    "hidden source {name} leaked into unexposed owner {a} at tick {t}"
                );
            }
        }
        // Exposed positive control: owner 0 executes paid active sense_cmd on tick 1 (received on page 0 at tick 3),
        // owner 1 stays resting (cmd 0).
        let with_sense = |src: &str| {
            src.replace(
                "dynamics settle",
                &format!(
                    r#"field trig[Agent] : i32 = 0 @world;
                    dynamics force_sense @fast (locality: 0, rewind: none) {{
                      for a: Agent {{
                        store Mind__command[a] = if to_i32(a) == 0 && trig[a] == 1 {{ {sense_cmd} }} else {{ 0 }};
                        shear trig[a] += 1;
                      }}
                    }}
                    dynamics settle"#
                ),
            )
        };
        let exp_a = collect(&mut w, &mut programs, &mut gpu, &with_sense(EMBODIED), 4);
        let exp_b = collect(&mut w, &mut programs, &mut gpu, &with_sense(&mutated), 4);
        // For scent (source at cell 35, diffuses to cell 7 on tick 1 -> sampled on tick 3):
        // Owner 0 MUST observe the change at tick 3, while resting owner 1 stays 100% byte-identical!
        assert_ne!(
            exp_a[3][0]["field.Sense__sensorium"], exp_b[3][0]["field.Sense__sensorium"],
            "paid active sense {sense_cmd} failed to detect changed {name}"
        );
        for t in 0..=4 {
            assert_eq!(
                exp_a[t][1], exp_b[t][1],
                "changed {name} leaked into resting owner 1 at tick {t}"
            );
        }
    }

    // 2. Passive local media sources (light, sound):
    //    Changing a distant cell (cell 63 = (3,3,3), distance 2 from agent cell 7 = (1,1,1))
    //    cannot reach agent at tick 1 (locality 1 diffusion -> 100% byte-identical at tick 1),
    //    whereas changing agent's local cell 7 DOES change Sense__sensorium & Mind__activation at tick 1!
    for (name, old_decl, far_decl, near_decl, old_law, new_law) in [
        (
            "light",
            "field light[Cell] : i32 = at(14, 2048) @world;",
            "field light[Cell] : i32 = at(63, 2048) @world;",
            "field light[Cell] : i32 = at(7, 2048) @world;",
            "== 2048;",
            "== 2048;",
        ),
        (
            "sound",
            "field sound[Cell] : i32 = at(21, 512) @world;",
            "field sound[Cell] : i32 = at(63, 512) @world;",
            "field sound[Cell] : i32 = at(7, 512) @world;",
            "== 512;",
            "== 512;",
        ),
    ] {
        let far_a = EMBODIED.replace(old_decl, far_decl).replace(old_law, new_law);
        let far_b = EMBODIED
            .replace(old_decl, &far_decl.replace("2048", "4096").replace("512", "1024"))
            .replace(
                old_law,
                if name == "light" { "== 4096;" } else { "== 1024;" },
            );
        let h_far_a = collect(&mut w, &mut programs, &mut gpu, &far_a, 2);
        let h_far_b = collect(&mut w, &mut programs, &mut gpu, &far_b, 2);
        for a in 0..2 {
            assert_eq!(
                h_far_a[1][a], h_far_b[1][a],
                "distant hidden {name} leaked past locality-1 lightcone at tick 1"
            );
        }
        let near_a = EMBODIED.replace(old_decl, near_decl);
        let near_b = EMBODIED
            .replace(old_decl, &near_decl.replace("2048", "4096").replace("512", "1024"))
            .replace(
                old_law,
                if name == "light" { "== 4096;" } else { "== 1024;" },
            );
        let h_near_a = collect(&mut w, &mut programs, &mut gpu, &near_a, 2);
        let h_near_b = collect(&mut w, &mut programs, &mut gpu, &near_b, 2);
        assert_ne!(
            h_near_a[1][0]["field.Sense__sensorium"], h_near_b[1][0]["field.Sense__sensorium"],
            "local {name} failed to reach Sense__sensorium"
        );
        assert_ne!(
            h_near_a[1][0]["field.Mind__activation"], h_near_b[1][0]["field.Mind__activation"],
            "local {name} failed to reach Mind__activation"
        );
    }

    // --- PART C: Three Canonical Blindness Controls on CPU & GPU (all 6 paths, 0 mJ drift) ---
    // Control 1: Empty-Room (no target ahead, muted emitter with varied hidden vocal payload)
    // Control 2: Stone-Wall Occluded (opaque wall shields owner 1 from target depth & speaker nonce)
    // Control 3: Out-of-Range (target at z=20000 > 16384 AND speaker at y=1025 > 1024 radius)
    let blind_world = |scene: &str, place_y1: i32, place_x1: i32, emit0: i32, nonce: i32| -> String {
        EMBODIED
            .replace("wall | (rocks @ move(128, 0, 128))", scene)
            .replace(
                "dynamics sense",
                &format!(
                    r#"field placed[Agent] : i32 = 0 @world;
                    dynamics mount @fast (locality: 0, rewind: none) {{
                      for a: Agent {{
                        store pos[a] = if to_i32(a) == 1 {{ vec3({place_x1}, {place_y1}, 0) }} else {{ vec3(0, 0, 0) }};
                      }}
                    }}
                    dynamics sense"#
                ),
            )
            .replace(
                "dynamics settle",
                &format!(
                    r#"field step_n[Agent] : i32 = 0 @world;
                    dynamics drive_blind @fast (locality: 0, rewind: none) {{
                      for a: Agent {{
                        let talk = to_i32(a) == 0 && {emit0} == 1 && step_n[a] == 0;
                        store Mind__command[a] = if talk {{ 20 }} else {{ 0 }};
                        store Mind__voice[a] = if talk {{ {nonce} }} else {{ 0 }};
                        store Mind__distance[a] = 0;
                        shear step_n[a] += 1;
                      }}
                    }}
                    dynamics settle"#
                ),
            )
    };

    // 1. Empty-Room: no forward geometry, emitter disabled (emit0 = 0), hidden vocal nonce varied.
    let empty_a = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world("box(320, 256, 24) @ move(0, 0, -256)", 64, 0, 0, 0x13572468),
        4,
    );
    let empty_b = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world("box(320, 256, 24) @ move(0, 0, -256)", 64, 0, 0, 0x76543210),
        4,
    );
    for t in 0..=4 {
        assert_eq!(empty_a[t][1], empty_b[t][1], "Empty-Room leaked at tick {t}");
    }

    // 2. Stone-Wall Occluded: opaque wall at x=256, z=24 shields owner 1 (at x=256, y=0) from
    //    both the far target (z=64 vs z=384) and speaker 0 (at x=0, y=0) emitting different nonces!
    //    Meanwhile open control (no wall) MUST show owner 1 detecting the changes!
    let wall_a = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world(
            "(box(320, 256, 24) @ move(128, 0, 88)) | (box(32, 256, 8) @ move(256, 0, 24)) | (box(8, 256, 256) @ move(128, 0, 0))",
            0,
            256,
            1,
            0x13572468,
        ),
        4,
    );
    let wall_b = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world(
            "(box(320, 256, 24) @ move(128, 0, 408)) | (box(32, 256, 8) @ move(256, 0, 24)) | (box(8, 256, 256) @ move(128, 0, 0))",
            0,
            256,
            1,
            0x76543210,
        ),
        4,
    );
    for t in 0..=4 {
        assert_eq!(
            wall_a[t][1], wall_b[t][1],
            "Stone-Wall Occluded leaked into owner 1 at tick {t}"
        );
    }
    // Positive control without the stone wall: owner 1 detects target + vocal changes.
    let open_a = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world("box(320, 256, 24) @ move(128, 0, 88)", 0, 256, 1, 0x13572468),
        4,
    );
    let open_b = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world("box(320, 256, 24) @ move(128, 0, 408)", 0, 256, 1, 0x76543210),
        4,
    );
    assert_ne!(open_a[1][1]["field.Sense__sensorium"], open_b[1][1]["field.Sense__sensorium"]);
    assert_ne!(open_a[2][1]["field.Mind__activation"], open_b[2][1]["field.Mind__activation"]);

    // 3. Out-of-Range: target beyond 16,384 raymarch limit (z=17000 vs z=20000) AND owner 1
    //    at y=1025 (1 quantum beyond acoustic radius 1024) while speaker 0 varies vocal nonce!
    //    Positive control at y=1024 (in range) MUST hear the difference!
    let oor_a = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world("box(320, 256, 24) @ move(0, 1025, 17024)", 1025, 0, 1, 0x13572468),
        4,
    );
    let oor_b = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world("box(320, 256, 24) @ move(0, 1025, 20024)", 1025, 0, 1, 0x76543210),
        4,
    );
    for t in 0..=4 {
        assert_eq!(
            oor_a[t][1], oor_b[t][1],
            "Out-of-Range leaked into owner 1 at tick {t}"
        );
    }
    let in_range_a = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world("box(320, 256, 24) @ move(0, 1024, 17024)", 1024, 0, 1, 0x13572468),
        4,
    );
    let in_range_b = collect(
        &mut w,
        &mut programs,
        &mut gpu,
        &blind_world("box(320, 256, 24) @ move(0, 1024, 20024)", 1024, 0, 1, 0x76543210),
        4,
    );
    assert_ne!(
        in_range_a[2][1]["field.Sense__sensorium"], in_range_b[2][1]["field.Sense__sensorium"],
        "in-range positive control at y=1024 failed to hear speaker 0"
    );
    assert_ne!(
        in_range_a[2][1]["field.Mind__activation"], in_range_b[2][1]["field.Mind__activation"],
        "in-range positive control failed to update Mind__activation"
    );
}
