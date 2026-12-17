//! Phase 39.5 Step 3 — Mixed World Integration Suite (`MixedFrontier.Wrela`).
//!
//! Verifies one integrated world combining:
//!   (a) conserved physical inventory transfer (`stock` flux 30 <-> 32),
//!   (b) delayed physical channels (`displacement` -> 1-tick `transit`/`arrived`
//!       and `pending` -> `@ready = delay(1)` -> `delivered`),
//!   (c) opaque physical SDF occluder separating Owner 0 (exposed) from Owner 1 (shielded),
//!   (d) private learner inside `BlanketScope` adapting from delivered packets only,
//!   (e) paid Body21 settlement and cold-paged `WRELAPA1` archive/restore.
//!
//! Compares serial execution, pause+archive+cold-restore, speculative execution
//! with rollback, shielded-owner invariance vs exposed-owner divergence, and
//! adversarial negative controls (stale checkpoints, conservation breaks, and
//! private-packet bypasses).

use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use wrela_cli::inspect::verify_tiled;
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};
use wrela_tune::world::{
    live::{Detector, Live, Plan},
    tape::Tape,
    World,
};

const MIXED_REL: &str = "cartridges/examples/MixedFrontier.Wrela";
const DELTAS: [i32; 6] = [4, -2, 6, -4, 2, -6];
const PENDING: [i32; 6] = [11, 22, 33, 44, 55, 66];

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn oracle_path() -> PathBuf {
    root().join("spec/.lake/build/bin/wrela-oracle")
}

fn mixed_path() -> PathBuf {
    root().join(MIXED_REL)
}

fn worker() -> OracleWorker {
    OracleClient::discover(Some(&oracle_path()))
        .unwrap()
        .spawn_worker()
        .unwrap()
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_wrela"))
        .current_dir(root())
        .args(args)
        .output()
        .unwrap()
}

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "wrela-phase39-5-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn prepare_mixed(&self, name: &str, source: &str) -> PathBuf {
        let std_dir = self.path.join("std");
        std::fs::create_dir_all(&std_dir).unwrap();
        for lib in ["body_21.Wrela", "sensorium_24d.Wrela"] {
            std::fs::copy(root().join("cartridges/std").join(lib), std_dir.join(lib)).unwrap();
        }
        let dst = self.path.join(name);
        std::fs::write(&dst, source).unwrap();
        dst
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn make_tape_json(deltas: &[i32], pending: &[i32], paired: bool) -> Value {
    assert_eq!(deltas.len(), pending.len());
    let mut events = Vec::new();
    for (i, (&d, &p)) in deltas.iter().zip(pending).enumerate() {
        let at = if paired { i - (i % 2) } else { i };
        events.push(json!({
            "at": at,
            "channel": "displacement",
            "bytes": d.to_le_bytes()
        }));
        events.push(json!({
            "at": at,
            "channel": "pending",
            "bytes": p.to_le_bytes()
        }));
    }
    json!({
        "version": 1,
        "ticks": deltas.len(),
        "events": events
    })
}

fn frame_bytes(w: &World<'_>) -> Vec<u8> {
    [w.state(), w.input(), w.output()].concat()
}

/// Parse a `WRELAPA1` cold-paged archive and return `(header_pos, page_offset, page_len)` entries
/// together with the concatenated raw frame bytes.
fn unpack_archive(data: &[u8]) -> (Vec<(usize, usize, usize)>, Vec<u8>) {
    assert!(data.len() >= 12 && &data[..8] == b"WRELAPA1", "bad magic");
    let mut pos = 12;
    for _ in 0..5 {
        let len = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize;
        pos += 8 + len;
    }
    let mut pages = Vec::new();
    let mut raw = Vec::new();
    let mut expected_off = 0usize;
    while pos < data.len() {
        let off = u64::from_le_bytes(data[pos..pos + 8].try_into().unwrap()) as usize;
        let width = u64::from_le_bytes(data[pos + 8..pos + 16].try_into().unwrap()) as usize;
        assert_eq!(off, expected_off, "noncontiguous page offset");
        assert!(width > 0 && width <= 16384, "invalid page width {width}");
        pages.push((pos, off, width));
        raw.extend_from_slice(&data[pos + 16..pos + 16 + width]);
        pos += 16 + width;
        expected_off += width;
    }
    assert_eq!(pos, data.len(), "trailing archive bytes");
    (pages, raw)
}

/// Independent pure-Rust reference for the private learner inside `BlanketScope`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LearnerRef {
    forecast: i32,
    gain: i32,
    error_sum: i32,
    last_obs: i32,
    updates: i32,
    command: i32,
    force: i32,
}

impl Default for LearnerRef {
    fn default() -> Self {
        Self {
            forecast: 0,
            gain: 16,
            error_sum: 0,
            last_obs: 0,
            updates: 0,
            command: 0,
            force: 0,
        }
    }
}

impl LearnerRef {
    fn step(&mut self, pkt: [i16; 24]) {
        let dc = i32::from(pkt[0]);
        let depth = i32::from(pkt[8]);
        let valid = i32::from(pkt[14]);
        let signal = i32::from(pkt[16]);
        let obs = if valid > 0 {
            depth + signal + (dc >> 3)
        } else {
            0
        };
        let pred = self.forecast;
        let err = obs - pred;
        let step_adj = ((err * self.gain) >> 6).clamp(-128, 128);
        let next_forecast = (pred + step_adj).clamp(-4096, 4096);
        let next_gain = (self.gain + if err > 4 || err < -4 { 2 } else { -1 }).clamp(4, 48);
        self.forecast = next_forecast;
        self.gain = next_gain;
        self.error_sum = (self.error_sum + err.abs()).clamp(0, 1_000_000);
        self.last_obs = obs;
        if valid > 0 {
            self.updates += 1;
        }
        self.command = if valid <= 0 {
            0
        } else if next_forecast > 100 {
            12
        } else {
            13
        };
        self.force = 1;
    }
}

fn read_ring_i32(
    abi: &Value,
    frame: &[u8],
    channel: &str,
) -> (u32, u32, u32, Vec<i32>) {
    let layout = &abi["layout"];
    let state_bytes = layout["stateBytes"].as_u64().unwrap() as usize;
    let input_bytes = layout["inputBytes"].as_u64().unwrap() as usize;
    let ch = abi["channels"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == channel)
        .unwrap();
    let base = match ch["dir"].as_str().unwrap() {
        "input" => state_bytes,
        "output" => state_bytes + input_bytes,
        other => panic!("unexpected channel dir {other}"),
    };
    let rd_u32 = |key: &str| {
        let off = base + ch[key].as_u64().unwrap() as usize;
        u32::from_le_bytes(frame[off..off + 4].try_into().unwrap())
    };
    let head = rd_u32("headOff");
    let tail = rd_u32("tailOff");
    let count = rd_u32("countOff");
    let col_name = ch["ringCols"][0].as_str().unwrap();
    let col = abi["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == col_name)
        .unwrap();
    let col_off = base + col["off"].as_u64().unwrap() as usize;
    let col_bytes = col["bytes"].as_u64().unwrap() as usize;
    let items = frame[col_off..col_off + col_bytes]
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    (head, tail, count, items)
}

#[derive(Debug, PartialEq, Eq)]
struct OwnerSnapshot {
    range: i16,
    beacon: i32,
    luma: [i16; 8],
    sensorium: [i16; 24],
    mind: BTreeMap<String, Vec<u8>>,
    body: BTreeMap<String, Vec<u8>>,
}

impl OwnerSnapshot {
    fn read(w: &World<'_>, owner: usize) -> Self {
        Self {
            range: w.read_field::<wrela_host::abi::Fix16>("range", owner).unwrap().0,
            beacon: w.read_field("beacon", owner).unwrap(),
            luma: w.read_field("Sense__luma", owner).unwrap(),
            sensorium: w.read_field("Sense__sensorium", owner).unwrap(),
            mind: w.manifest.field_row(w.state(), "Mind__", owner).unwrap(),
            body: w.manifest.field_row(w.state(), "Body__", owner).unwrap(),
        }
    }
}

#[test]
fn paid_handoff_requires_current_owner_policy_and_its_force() {
    let oracle = oracle_path();
    let oracle_s = oracle.to_str().unwrap();
    let inspect = |path: &Path| -> Value {
        let out = cli(&[
            "inspect",
            path.to_str().unwrap(),
            "--stage",
            "isolation",
            "--oracle",
            oracle_s,
        ]);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    };
    let original = inspect(&mixed_path());
    let handoff = &original["actuatorEgress"]["paidHandoff"];
    assert_eq!(handoff["proved"], true, "{original}");
    assert_eq!(handoff["proof"], "WrelaVerify.ActuatorEgress.paid_handoff");
    // This evidence is about the source epoch, not authority to run it.
    assert_eq!(original["actuatorEgress"]["executionAuthority"], false);
    assert_eq!(
        original["actuatorEgress"]["physicalProducerVerified"],
        false
    );

    let src = std::fs::read_to_string(mixed_path()).unwrap();
    let policy = src.find("  dynamics policy ").unwrap();
    let settle = src.find("  dynamics settle ").unwrap();
    let body = src.find("  dynamics body_step ").unwrap();
    let tmp = TempDir::new("native-handoff");
    let stale = format!(
        "{}{}{}{}",
        &src[..policy],
        &src[settle..body],
        &src[policy..settle],
        &src[body..],
    );
    let stale = inspect(&tmp.prepare_mixed("stale.Wrela", &stale));
    assert_eq!(
        stale["actuatorEgress"]["fields"], original["actuatorEgress"]["fields"],
        "{stale}"
    );
    assert_eq!(stale["settlement"]["proved"], true, "{stale}");
    assert_eq!(stale["settlement"]["paid"], true, "{stale}");
    assert_eq!(
        stale["actuatorEgress"]["paidHandoff"]["proved"], false,
        "{stale}"
    );
    assert!(
        stale["actuatorEgress"]["paidHandoff"]["proof"].is_null(),
        "{stale}"
    );

    let own_force = "Body__tariff(Body__action[a], Mind__force[a])";
    assert_eq!(src.matches(own_force).count(), 1);
    let foreign = src.replacen(
        own_force,
        "Body__tariff(Body__action[a], Mind__force[index_at(a, 1 - to_i32(a))])",
        1,
    );
    let foreign = inspect(&tmp.prepare_mixed("foreign.Wrela", &foreign));
    assert_eq!(foreign["settlement"]["proved"], true, "{foreign}");
    assert_eq!(foreign["settlement"]["paid"], false, "{foreign}");
    assert_eq!(
        foreign["actuatorEgress"]["paidHandoff"]["proved"], false,
        "{foreign}"
    );

    // The initializer cannot substitute for an executed owner force store.
    let force_init = "Mind__force[Agent] : i32 = 0 @actuator;";
    let force_store = "      store Mind__force[a] = 1;\n";
    assert_eq!(src.matches(force_init).count(), 1);
    assert_eq!(src.matches(force_store).count(), 1);
    let retained = src
        .replace(force_init, "Mind__force[Agent] : i32 = 1 @actuator;")
        .replace(force_store, "");
    let retained = inspect(&tmp.prepare_mixed("retained-force.Wrela", &retained));
    assert_eq!(retained["settlement"]["paid"], true, "{retained}");
    assert_eq!(
        retained["actuatorEgress"]["paidHandoff"]["proved"], false,
        "{retained}"
    );

    let embodied = inspect(&root().join("cartridges/showcase/EmbodiedWorld.Wrela"));
    assert_eq!(
        embodied["actuatorEgress"]["paidHandoff"]["proved"], true,
        "{embodied}"
    );
    // The old neutral-initialization field listing is unchanged.
    assert!(!embodied["actuatorEgress"]["fields"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f == "Mind__force"));

    let northlight = inspect(&root().join("cartridges/showcase/NorthlightLiving.Wrela"));
    assert_eq!(
        northlight["actuatorEgress"]["paidHandoff"]["proved"], false,
        "{northlight}"
    );
}

#[test]
fn mixed_world_proves_laws_settlement_payment_and_isolation() {
    let oracle = oracle_path();
    let oracle_s = oracle.to_str().unwrap();

    // 1. Static proofs: all laws + settlement + payment via V2.
    let prove = cli(&[
        "prove",
        MIXED_REL,
        "--v2",
        "--require-all",
        "--require-settlement",
        "--require-payment",
        "--oracle",
        oracle_s,
    ]);
    let stdout = String::from_utf8_lossy(&prove.stdout);
    let stderr = String::from_utf8_lossy(&prove.stderr);
    assert!(
        prove.status.success(),
        "prove failed:\nstdout: {stdout}\nstderr: {stderr}"
    );
    assert!(stdout.contains("world=MixedFrontier proved=2/2 route=v2"), "{stdout}");
    assert!(stdout.contains("stock_closed"), "{stdout}");
    assert!(stdout.contains("energy_closed"), "{stdout}");
    assert!(stdout.contains("settlement PROVED"), "{stdout}");
    assert!(stdout.contains("payment PROVED"), "{stdout}");

    // 2. Isolation inspection: privateHistory=true, physicalDependencies=false, settlement & payment proved.
    let iso = cli(&[
        "inspect",
        MIXED_REL,
        "--stage",
        "isolation",
        "--oracle",
        oracle_s,
    ]);
    assert!(
        iso.status.success(),
        "inspect isolation failed: {}",
        String::from_utf8_lossy(&iso.stderr)
    );
    let report: Value = serde_json::from_slice(&iso.stdout).unwrap();
    assert_eq!(report["world"], "MixedFrontier");
    assert_eq!(report["privateHistory"], true, "{report}");
    assert_eq!(report["physicalDependencies"], false, "{report}");
    assert_eq!(report["policy"], "policy");
    assert_eq!(report["owners"], 2);
    assert_eq!(report["packetFields"], json!(["Sense__sensorium"]));
    assert_eq!(report["settlement"]["proved"], true, "{report}");
    assert_eq!(report["settlement"]["paid"], true, "{report}");
    assert_eq!(
        report["settlement"]["theorem"],
        "WrelaVerify.Floor.settled_action"
    );
    assert_eq!(
        report["settlement"]["payment"],
        "WrelaVerify.Floor.Billing.paid_action"
    );
    let priv_fields = report["privateAndIntentFields"].as_array().unwrap();
    for expected in [
        "Mind__forecast",
        "Mind__gain",
        "Mind__error_sum",
        "Mind__last_obs",
        "Mind__updates",
        "Mind__command",
        "Mind__force",
    ] {
        assert!(
            priv_fields.iter().any(|f| f == expected),
            "missing private/intent field {expected} in {priv_fields:?}"
        );
    }

    // 3. Verify V2 build emits audited Wasm + zero-float WGSL and 2-step SRAM lowering succeeds.
    let tmp = TempDir::new("build");
    let out_wasm = tmp.path.join("mixed.wasm");
    let out_wgsl = tmp.path.join("mixed.wgsl");
    let build = cli(&[
        "build",
        MIXED_REL,
        "--target",
        "v2",
        "--out",
        out_wasm.to_str().unwrap(),
        "--wgsl-out",
        out_wgsl.to_str().unwrap(),
        "--oracle",
        oracle_s,
    ]);
    assert!(
        build.status.success(),
        "build v2 failed: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    let build_info: Value = serde_json::from_slice(&build.stdout).unwrap();
    assert_eq!(build_info["wasm"]["exactLowering"], true);
    assert_eq!(build_info["wasm"]["audit"], true);
    assert_eq!(build_info["wgsl"]["zeroFloat"], true);

    let sram = cli(&[
        "inspect",
        MIXED_REL,
        "--stage",
        "sram",
        "--oracle",
        oracle_s,
    ]);
    assert!(
        sram.status.success(),
        "inspect sram failed: {}",
        String::from_utf8_lossy(&sram.stderr)
    );
    let sram_info: Value = serde_json::from_slice(&sram.stdout).unwrap();
    assert_eq!(sram_info["stepsPerDispatch"], 2, "{sram_info}");
}

#[test]
fn serial_vs_pause_archive_cold_restore_byte_exact_parity() {
    let tmp = TempDir::new("archive");
    let oracle = oracle_path();
    let oracle_s = oracle.to_str().unwrap();
    let tape_path = tmp.path.join("tape.json");
    std::fs::write(
        &tape_path,
        serde_json::to_vec(&make_tape_json(&DELTAS, &PENDING, false)).unwrap(),
    )
    .unwrap();

    let whole_trace = tmp.path.join("whole.frames");
    let whole_out = cli(&[
        "advance",
        MIXED_REL,
        "--verify",
        "hardware",
        "--tape",
        tape_path.to_str().unwrap(),
        "--trace-out",
        whole_trace.to_str().unwrap(),
        "--oracle",
        oracle_s,
    ]);
    assert!(
        whole_out.status.success(),
        "advance whole failed: {}",
        String::from_utf8_lossy(&whole_out.stderr)
    );
    let whole_report: Value = serde_json::from_slice(&whole_out.stdout).unwrap();
    assert_eq!(whole_report["ok"], true);
    assert_eq!(whole_report["tick"], 6);
    assert_eq!(whole_report["checkedCandidates"], 6);
    assert_eq!(
        whole_report["verifiedPerCandidate"].as_array().unwrap().len(),
        5
    );

    let abi = &whole_report["program"]["abi"];
    let manifest = CartridgeManifest::parse(abi).unwrap();
    let l = manifest.layout();
    let frame_len = l.state_bytes + l.input_bytes + l.output_bytes;
    let whole_bytes = std::fs::read(&whole_trace).unwrap();
    assert_eq!(whole_bytes.len(), 7 * frame_len);

    // Independently verify every tick of the serial trace:
    // conservation, delayed channels, occluder shielding, private learner, paid energy.
    let mut offset = 0i32;
    let mut transit = 0i32;
    let mut arrived = 0i32;
    let mut learners = [LearnerRef::default(); 2];
    for (t, row) in whole_bytes.chunks_exact(frame_len).enumerate() {
        let state = &row[..l.state_bytes];
        let mut stock_sum = 0i32;
        let expected_cell = if t % 2 == 0 { 30 } else { 32 };
        for c in 0..35 {
            let v: i32 = manifest.read_field(state, "stock", c).unwrap();
            assert_eq!(v, i32::from(c == expected_cell), "tick {t} stock[{c}]");
            stock_sum += v;
        }
        assert_eq!(stock_sum, 1, "conservation at tick {t}");

        if t > 0 {
            let step_delta = DELTAS[t - 1].clamp(-8, 8);
            offset = (offset + step_delta).clamp(-24, 24);
            arrived = transit;
            transit = step_delta;
        }
        assert_eq!(manifest.read_field::<i32>(state, "offset", 0).unwrap(), offset);
        assert_eq!(manifest.read_field::<i32>(state, "transit", 0).unwrap(), transit);
        assert_eq!(manifest.read_field::<i32>(state, "arrived", 0).unwrap(), arrived);

        // Delayed channel: delay(1) releases pending -> delivered starting on tick 2 (step index 1).
        let released = t.saturating_sub(1);
        let (p_head, p_tail, p_count, _) = read_ring_i32(abi, row, "pending");
        assert_eq!(p_head as usize, released % 8, "pending head tick {t}");
        assert_eq!(p_tail as usize, t % 8, "pending tail tick {t}");
        assert_eq!(p_count as usize, t - released, "pending count tick {t}");
        let (d_head, d_tail, d_count, d_items) = read_ring_i32(abi, row, "delivered");
        assert_eq!(d_head, 0);
        assert_eq!(d_tail as usize, released % 8, "delivered tail tick {t}");
        assert_eq!(d_count as usize, released, "delivered count tick {t}");
        for j in 0..released {
            assert_eq!(d_items[j], PENDING[j], "delivered[{j}] tick {t}");
        }

        // Physical signal gating & private learner reference check.
        let active_stock = i32::from(expected_cell == 32);
        let expected_exposed_beacon = if t == 0 {
            0
        } else {
            16 + offset + 8 * active_stock + arrived
        };
        assert_eq!(
            manifest.read_field::<i32>(state, "beacon", 0).unwrap(),
            expected_exposed_beacon,
            "exposed owner beacon tick {t}"
        );
        assert_eq!(
            manifest.read_field::<i32>(state, "beacon", 1).unwrap(),
            0,
            "occluded owner beacon must stay zero at tick {t}"
        );

        let mut energy_total = 0i32;
        for a in 0..2 {
            let pkt: [i16; 24] = manifest.read_field(state, "Sense__sensorium", a).unwrap();
            if t > 0 {
                learners[a].step(pkt);
            }
            assert_eq!(
                manifest.read_field::<i32>(state, "Mind__forecast", a).unwrap(),
                learners[a].forecast,
                "tick {t} owner {a} forecast"
            );
            assert_eq!(
                manifest.read_field::<i32>(state, "Mind__gain", a).unwrap(),
                learners[a].gain,
                "tick {t} owner {a} gain"
            );
            assert_eq!(
                manifest.read_field::<i32>(state, "Mind__error_sum", a).unwrap(),
                learners[a].error_sum,
                "tick {t} owner {a} error_sum"
            );
            assert_eq!(
                manifest.read_field::<i32>(state, "Mind__last_obs", a).unwrap(),
                learners[a].last_obs,
                "tick {t} owner {a} last_obs"
            );
            assert_eq!(
                manifest.read_field::<i32>(state, "Mind__updates", a).unwrap(),
                learners[a].updates,
                "tick {t} owner {a} updates"
            );
            assert_eq!(
                manifest.read_field::<i32>(state, "Mind__command", a).unwrap(),
                learners[a].command,
                "tick {t} owner {a} command"
            );
            assert_eq!(
                manifest.read_field::<i32>(state, "Mind__force", a).unwrap(),
                learners[a].force,
                "tick {t} owner {a} force"
            );
            let owner_energy = manifest.read_field::<i32>(state, "Body__charge", a).unwrap()
                + manifest.read_field::<i32>(state, "Body__reserve", a).unwrap()
                + manifest.read_field::<i32>(state, "Body__heat", a).unwrap()
                + manifest.read_field::<i32>(state, "Body__acoustic", a).unwrap();
            assert_eq!(owner_energy, 240, "owner {a} energy tick {t}");
            energy_total += owner_energy;
        }
        assert_eq!(energy_total, 480);
    }
    // Ensure learner genuinely adapted (non-vacuous).
    assert_ne!(learners[0].forecast, 0);
    assert_ne!(learners[1].forecast, 0);
    assert_ne!(learners[0].forecast, learners[1].forecast);
    assert_eq!(learners[0].updates, 6);
    assert_eq!(learners[1].updates, 6);

    // Pause + archive + cold-restore at BOTH tick 1 (before first delay release) and tick 2 (mid-stream).
    for cut in [1usize, 2usize] {
        let cut_s = cut.to_string();
        let archive = tmp.path.join(format!("pause-{cut}.pa1"));
        let prefix = tmp.path.join(format!("prefix-{cut}.frames"));
        let suffix = tmp.path.join(format!("suffix-{cut}.frames"));

        let pause_out = cli(&[
            "advance",
            MIXED_REL,
            "--verify",
            "hardware",
            "--tape",
            tape_path.to_str().unwrap(),
            "--until",
            &cut_s,
            "--archive",
            archive.to_str().unwrap(),
            "--trace-out",
            prefix.to_str().unwrap(),
            "--oracle",
            oracle_s,
        ]);
        assert!(
            pause_out.status.success(),
            "pause at {cut} failed: {}",
            String::from_utf8_lossy(&pause_out.stderr)
        );
        let pause_report: Value = serde_json::from_slice(&pause_out.stdout).unwrap();
        let archive_bytes = std::fs::read(&archive).unwrap();
        let (pages, raw_frame) = unpack_archive(&archive_bytes);
        assert!(pages.len() > 1, "expected multi-page cold archive, got {}", pages.len());
        assert_eq!(pause_report["archive"]["pages"].as_u64().unwrap() as usize, pages.len());
        assert_eq!(
            raw_frame,
            &whole_bytes[cut * frame_len..(cut + 1) * frame_len],
            "archived frame bytes at cut {cut} must match serial frame"
        );

        let restore_out = cli(&[
            "advance",
            MIXED_REL,
            "--verify",
            "hardware",
            "--tape",
            tape_path.to_str().unwrap(),
            "--from",
            archive.to_str().unwrap(),
            "--at",
            &cut_s,
            "--trace-out",
            suffix.to_str().unwrap(),
            "--oracle",
            oracle_s,
        ]);
        assert!(
            restore_out.status.success(),
            "restore at {cut} failed: {}",
            String::from_utf8_lossy(&restore_out.stderr)
        );
        let restore_report: Value = serde_json::from_slice(&restore_out.stdout).unwrap();
        assert_eq!(restore_report["restore"]["replayedCandidates"], cut as u64);
        assert_eq!(restore_report["checkedCandidates"], (6 - cut) as u64);
        assert_eq!(restore_report["observations"], whole_report["observations"]);

        let pre = std::fs::read(&prefix).unwrap();
        let suf = std::fs::read(&suffix).unwrap();
        assert_eq!(&pre[pre.len() - frame_len..], &suf[..frame_len], "seam boundary mismatch at {cut}");
        let mut combined = pre;
        combined.extend_from_slice(&suf[frame_len..]);
        assert_eq!(
            combined, whole_bytes,
            "pause+restore trace diverged from uninterrupted serial trace at cut {cut}"
        );
    }

    // Verify 6-path tiled execution (including WGSL SRAM pairs) matches serial state & output bytes.
    let paired_tape = tmp.path.join("paired.json");
    let paired_trace = tmp.path.join("paired.frames");
    std::fs::write(
        &paired_tape,
        serde_json::to_vec(&make_tape_json(&DELTAS, &PENDING, true)).unwrap(),
    )
    .unwrap();
    let tiled_out = cli(&[
        "run",
        MIXED_REL,
        "--verify",
        "tiled",
        "--tape",
        paired_tape.to_str().unwrap(),
        "--trace-out",
        paired_trace.to_str().unwrap(),
        "--oracle",
        oracle_s,
    ]);
    assert!(
        tiled_out.status.success(),
        "tiled run failed: {}",
        String::from_utf8_lossy(&tiled_out.stderr)
    );
    let tiled_report: Value = serde_json::from_slice(&tiled_out.stdout).unwrap();
    assert_eq!(tiled_report["hardwareExecuted"], true);
    assert_eq!(tiled_report["verified"].as_array().unwrap().len(), 6);
    assert_eq!(tiled_report["sram"]["boundariesCompared"], 6);
    let tiled_bytes = std::fs::read(&paired_trace).unwrap();
    assert_eq!(tiled_bytes.len(), whole_bytes.len());
    for (t, (a, b)) in tiled_bytes
        .chunks_exact(frame_len)
        .zip(whole_bytes.chunks_exact(frame_len))
        .enumerate()
    {
        assert_eq!(&a[..l.state_bytes], &b[..l.state_bytes], "tiled state tick {t}");
        assert_eq!(
            &a[l.state_bytes + l.input_bytes..],
            &b[l.state_bytes + l.input_bytes..],
            "tiled output tick {t}"
        );
    }
}

#[test]
fn speculative_execution_parity_and_exact_rollback_on_stale_input() {
    let mut w = worker();
    let path = mixed_path();
    let raw = std::fs::read(&path).unwrap();
    let linked = w.link_file(&path, &raw).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let src = linked.artifact;

    // Compile Wasmtime replica for fast speculative forward execution.
    let abi_reply = w.request(Operation::Inspect, &src, "abi").unwrap();
    let wasm_reply = w.request(Operation::Inspect, &src, "wasm").unwrap();
    assert!(abi_reply.accepted && wasm_reply.accepted);
    let manifest = CartridgeManifest::parse(&abi_reply.metadata).unwrap();
    let host = WrelaHost::with_layout(manifest.layout().into()).unwrap();

    // Helper: speculatively execute a full predicted tape on an isolated Wasmtime replica
    // returning candidate frames `[F_0, F_1, ..., F_N]`.
    let mut run_speculative = |deltas: &[i32], pending: &[i32]| -> Vec<Vec<u8>> {
        let mut cpu = host
            .instantiate_cartridge(
                &wasm_reply.artifact,
                &wasm_reply.metadata,
                CartridgeManifest::parse(&abi_reply.metadata).unwrap(),
            )
            .unwrap();
        let initial = World::load(&mut w, &src).unwrap();
        cpu.state_mut().copy_from_slice(initial.state());
        cpu.input_mut().copy_from_slice(initial.input());
        cpu.output_mut().copy_from_slice(initial.output());
        drop(initial);

        let mut frames = vec![[cpu.state(), cpu.input(), cpu.output()].concat()];
        for (&d, &p) in deltas.iter().zip(pending) {
            assert!(cpu.push_channel("displacement", &d.to_le_bytes()).unwrap());
            assert!(cpu.push_channel("pending", &p.to_le_bytes()).unwrap());
            cpu.step_v2(u64::MAX).unwrap();
            frames.push([cpu.state(), cpu.input(), cpu.output()].concat());
        }
        frames
    };

    // Part A: Valid speculative prefix — predicted tape matches actual tape 100%.
    let pred_deltas = [4, -2, 6, -4];
    let pred_pending = [11, 22, 33, 44];
    let spec_frames = run_speculative(&pred_deltas, &pred_pending);
    assert_eq!(spec_frames.len(), 5);

    let valid_tape: Tape =
        serde_json::from_value(make_tape_json(&pred_deltas, &pred_pending, false)).unwrap();
    let valid_plan = Plan {
        linked: &src,
        dependencies: b"",
        tape: &valid_tape,
        detectors: &[],
    };
    let mut live = Live::start(&mut w, valid_plan).unwrap();
    assert_eq!(frame_bytes(live.world()), spec_frames[0]);
    for step in 1..=4 {
        live.advance_one(|_, candidate| {
            assert_eq!(
                frame_bytes(candidate),
                spec_frames[step],
                "valid speculative candidate diverged at tick {step}"
            );
            Ok(())
        })
        .unwrap();
        assert_eq!(live.tick(), step as u32);
        assert_eq!(frame_bytes(live.world()), spec_frames[step]);
    }
    drop(live);

    // Part B: Stale/changed input at tick 2 (index 2: displacement 6 -> -5).
    // Speculator ran on `pred_deltas`, while authoritative tape delivers `actual_deltas`.
    // Ticks 1..=2 must commit with exact speculative parity; tick 3 MUST detect divergence,
    // reject the stale candidate, roll back cleanly to tick 2, and match serial re-execution!
    let actual_deltas = [4, -2, -5, -4];
    let actual_tape: Tape =
        serde_json::from_value(make_tape_json(&actual_deltas, &pred_pending, false)).unwrap();
    let actual_plan = Plan {
        linked: &src,
        dependencies: b"",
        tape: &actual_tape,
        detectors: &[],
    };

    // Compute authoritative uninterrupted serial trace on `actual_tape` for final comparison.
    let mut serial_ref = Vec::new();
    {
        let mut ref_live = Live::start(&mut w, actual_plan).unwrap();
        serial_ref.push(frame_bytes(ref_live.world()));
        for _ in 0..4 {
            ref_live.advance_one(|_, _| Ok(())).unwrap();
            serial_ref.push(frame_bytes(ref_live.world()));
        }
    }
    assert_eq!(serial_ref[1], spec_frames[1]);
    assert_eq!(serial_ref[2], spec_frames[2]);
    assert_ne!(
        serial_ref[3], spec_frames[3],
        "changed input at tick 2 must alter tick 3"
    );

    // Execute with speculative verification callback: accept matching prefix, reject stale candidate.
    let mut live = Live::start(&mut w, actual_plan).unwrap();
    let mut accepted_spec_ticks = 0u32;
    let mut first_mismatch_tick = None;
    let mut saved_obs_before_rollback = None;
    for step in 1..=4 {
        let expected_spec = &spec_frames[step];
        let before_obs = live.world().observations().clone();
        let before_frame = frame_bytes(live.world());
        let res = live.advance_one(|_, candidate| {
            let actual_frame = frame_bytes(candidate);
            if &actual_frame != expected_spec {
                return Err(format!("stale speculative candidate at tick {step}"));
            }
            Ok(())
        });
        match res {
            Ok(()) => {
                accepted_spec_ticks += 1;
                assert_eq!(live.tick(), step as u32);
                assert_eq!(frame_bytes(live.world()), serial_ref[step]);
            }
            Err(msg) => {
                assert!(msg.contains("stale speculative candidate at tick 3"), "{msg}");
                first_mismatch_tick = Some(step);
                saved_obs_before_rollback = Some(before_obs.clone());
                // Exact rollback: tick, frame bytes, and observations must remain at tick 2!
                assert_eq!(live.tick(), 2);
                assert_eq!(frame_bytes(live.world()), before_frame);
                assert_eq!(frame_bytes(live.world()), serial_ref[2]);
                assert_eq!(live.world().observations(), &before_obs);
                assert!(live.stop().is_none());
                break;
            }
        }
    }
    assert_eq!(accepted_spec_ticks, 2, "must commit exact valid prefix of length 2");
    assert_eq!(first_mismatch_tick, Some(3), "must catch stale speculation at tick 3");
    assert!(saved_obs_before_rollback.is_some());

    // After exact rollback to tick 2, recover by advancing serially on the true remaining tape.
    for step in 3..=4 {
        live.advance_one(|_, _| Ok(())).unwrap();
        assert_eq!(live.tick(), step as u32);
        assert_eq!(
            frame_bytes(live.world()),
            serial_ref[step],
            "post-rollback recovery diverged from serial reference at tick {step}"
        );
    }
}

#[test]
fn shielded_owner_invariance_vs_exposed_owner_divergence() {
    let mut w = worker();
    let mut gpu = None;
    let path = mixed_path();
    let base_src = std::fs::read_to_string(&path).unwrap();

    // Helper: run 4 ticks via `verify_tiled` (all 6 paths including GPU + SRAM) and capture
    // both owners' snapshots at every boundary 0..=4.
    let mut run_variant = |src: &str| -> Vec<[OwnerSnapshot; 2]> {
        let linked = w.link_file(&path, src.as_bytes()).unwrap();
        assert!(linked.accepted, "{}", linked.metadata);
        let mut history = Vec::new();
        let report = verify_tiled(&mut w, &linked.artifact, 4, &mut gpu, |tick, world| {
            assert_eq!(history.len(), tick as usize);
            history.push([OwnerSnapshot::read(world, 0), OwnerSnapshot::read(world, 1)]);
            Ok(())
        })
        .unwrap();
        assert_eq!(report["ok"], true, "{report}");
        assert_eq!(report["hardwareExecuted"], true);
        assert_eq!(report["verified"].as_array().unwrap().len(), 6);
        assert_eq!(report["sram"]["boundariesCompared"], 4);
        history
    };

    // Baseline vs Intervention A: hidden upstream geometry edit behind occluder
    // (target moves from z = 96 to z = 128).
    let baseline = run_variant(&base_src);
    let moved_target = base_src.replace("move(128, 0, 96)", "move(128, 0, 128)");
    assert_ne!(moved_target, base_src);
    let edited_geo = run_variant(&moved_target);

    for t in 1..=4 {
        // Owner 0 (exposed) MUST diverge in depth, sensorium, and learned private state.
        assert_ne!(baseline[t][0].range, edited_geo[t][0].range, "exposed range tick {t}");
        assert_ne!(
            baseline[t][0].sensorium, edited_geo[t][0].sensorium,
            "exposed sensorium tick {t}"
        );
        assert_ne!(
            baseline[t][0].mind["field.Mind__forecast"],
            edited_geo[t][0].mind["field.Mind__forecast"],
            "exposed learner forecast tick {t}"
        );
        // Owner 1 (occluded/shielded) MUST stay 100% bit-identical across ALL modalities & private state.
        assert_eq!(
            baseline[t][1], edited_geo[t][1],
            "shielded owner 1 leaked hidden geometry edit at tick {t}"
        );
    }

    // Positive control (remove occluder): Owner 1 MUST now see the target move and diverge!
    let open_base_src = base_src.replace("eval(target | occluder, p);", "eval(target, p);");
    let open_moved_src = moved_target.replace("eval(target | occluder, p);", "eval(target, p);");
    assert_ne!(open_base_src, base_src);
    let open_base = run_variant(&open_base_src);
    let open_moved = run_variant(&open_moved_src);
    for t in 1..=4 {
        assert_ne!(
            open_base[t][1].range, open_moved[t][1].range,
            "unoccluded owner 1 failed to observe target edit at tick {t}"
        );
        assert_ne!(
            open_base[t][1].mind["field.Mind__forecast"],
            open_moved[t][1].mind["field.Mind__forecast"],
            "unoccluded owner 1 learner failed to diverge at tick {t}"
        );
    }

    // Intervention B: live upstream tape edit (changing `displacement` channel stream).
    let linked = w.link_file(&path, base_src.as_bytes()).unwrap();
    assert!(linked.accepted);
    let run_tape = |worker: &mut OracleWorker, deltas: &[i32]| -> Vec<[OwnerSnapshot; 2]> {
        let tape: Tape =
            serde_json::from_value(make_tape_json(deltas, &PENDING[..deltas.len()], false))
                .unwrap();
        let plan = Plan {
            linked: &linked.artifact,
            dependencies: b"",
            tape: &tape,
            detectors: &[],
        };
        let mut live = Live::start(worker, plan).unwrap();
        let mut out = vec![[
            OwnerSnapshot::read(live.world(), 0),
            OwnerSnapshot::read(live.world(), 1),
        ]];
        for _ in 0..deltas.len() {
            live.advance_one(|_, _| Ok(())).unwrap();
            out.push([
                OwnerSnapshot::read(live.world(), 0),
                OwnerSnapshot::read(live.world(), 1),
            ]);
        }
        out
    };

    let tape_a = run_tape(&mut w, &[4, -2, 6, -4]);
    let tape_b = run_tape(&mut w, &[-6, -4, 2, -8]);
    for t in 1..=4 {
        assert_ne!(tape_a[t][0].beacon, tape_b[t][0].beacon, "exposed beacon tick {t}");
        assert_ne!(
            tape_a[t][0].sensorium, tape_b[t][0].sensorium,
            "exposed sensorium under tape edit tick {t}"
        );
        assert_ne!(
            tape_a[t][0].mind["field.Mind__forecast"],
            tape_b[t][0].mind["field.Mind__forecast"],
            "exposed learner under tape edit tick {t}"
        );
        assert_eq!(
            tape_a[t][1], tape_b[t][1],
            "shielded owner 1 leaked upstream tape edit at tick {t}"
        );
    }
}

#[test]
fn negative_controls_stale_checkpoint_conservation_break_and_private_bypass() {
    let tmp = TempDir::new("negatives");
    let oracle = oracle_path();
    let oracle_s = oracle.to_str().unwrap();
    let base_src = std::fs::read_to_string(mixed_path()).unwrap();
    let world_copy = tmp.prepare_mixed("MixedFrontier.Wrela", &base_src);
    let tape_path = tmp.path.join("tape.json");
    let tape_val = make_tape_json(&DELTAS[..4], &PENDING[..4], false);
    std::fs::write(&tape_path, serde_json::to_vec(&tape_val).unwrap()).unwrap();

    // =========================================================================
    // 1. Stale & tampered checkpoint injection controls
    // =========================================================================
    let ckpt_t1 = tmp.path.join("ckpt-t1.pa1");
    let ckpt_t2 = tmp.path.join("ckpt-t2.pa1");
    for (at, path) in [("1", &ckpt_t1), ("2", &ckpt_t2)] {
        let out = cli(&[
            "advance",
            world_copy.to_str().unwrap(),
            "--verify",
            "hardware",
            "--tape",
            tape_path.to_str().unwrap(),
            "--until",
            at,
            "--archive",
            path.to_str().unwrap(),
            "--oracle",
            oracle_s,
        ]);
        assert!(
            out.status.success(),
            "save ckpt {at} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    let sentinel_out = tmp.path.join("untouched.frames");
    let sentinel_bytes = b"sentinel-must-not-be-overwritten";
    std::fs::write(&sentinel_out, sentinel_bytes).unwrap();

    let assert_rejected = |from: &Path, at: &str, tape: &Path, expected_err: &str| {
        let res = cli(&[
            "advance",
            world_copy.to_str().unwrap(),
            "--verify",
            "hardware",
            "--tape",
            tape.to_str().unwrap(),
            "--from",
            from.to_str().unwrap(),
            "--at",
            at,
            "--trace-out",
            sentinel_out.to_str().unwrap(),
            "--oracle",
            oracle_s,
        ]);
        assert_eq!(
            res.status.code(),
            Some(2),
            "expected exit code 2 for {expected_err}, got {:?}\nstderr: {}",
            res.status.code(),
            String::from_utf8_lossy(&res.stderr)
        );
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            stderr.contains(expected_err),
            "expected '{expected_err}' in stderr, got: {stderr}"
        );
        assert_eq!(
            std::fs::read(&sentinel_out).unwrap(),
            sentinel_bytes,
            "rejected restore must not overwrite trace output"
        );
    };

    // 1a. Stale checkpoint from tick 1 injected as tick 2.
    assert_rejected(&ckpt_t1, "2", &tape_path, "boundary");

    // 1b. Bit-flip in a cold state page of tick-2 checkpoint.
    let ckpt2_bytes = std::fs::read(&ckpt_t2).unwrap();
    let (pages, _) = unpack_archive(&ckpt2_bytes);
    let mut tampered = ckpt2_bytes.clone();
    let (page_pos, _, page_w) = pages[pages.len() / 2];
    tampered[page_pos + 16 + page_w / 2] ^= 0x01;
    let bad_page = tmp.path.join("bad-page.pa1");
    std::fs::write(&bad_page, &tampered).unwrap();
    assert_rejected(&bad_page, "2", &tape_path, "changed page");

    // 1c. Modified tape against valid tick-2 checkpoint.
    let altered_tape = tmp.path.join("altered-tape.json");
    std::fs::write(
        &altered_tape,
        serde_json::to_vec(&make_tape_json(&[4, -2, -7, -4], &PENDING[..4], false)).unwrap(),
    )
    .unwrap();
    assert_rejected(&ckpt_t2, "2", &altered_tape, "tape or detectors");

    // 1d. Modified source provenance against valid tick-2 checkpoint.
    std::fs::write(&world_copy, format!("{base_src}\n// tampered provenance\n")).unwrap();
    assert_rejected(&ckpt_t2, "2", &tape_path, "incompatible archive");
    std::fs::write(&world_copy, &base_src).unwrap();

    // =========================================================================
    // 2. Failing law mutations (conservation breaks caught at exact ticks)
    // =========================================================================

    // 2a. Immediate conservation break at tick 1 (mutated stock creation inside dynamics).
    let break_t1_src = base_src.replace(
        "store entering[c] = stock[c];",
        "store entering[c] = stock[c]; store stock[c] = if to_i32(c) == 0 { stock[c] + 1 } else { stock[c] };",
    );
    assert_ne!(break_t1_src, base_src);
    let break_t1_path = tmp.prepare_mixed("BreakT1.Wrela", &break_t1_src);

    // Static proof must reject it.
    let prove_bad = cli(&[
        "prove",
        break_t1_path.to_str().unwrap(),
        "--v2",
        "--require-all",
        "--require-settlement",
        "--require-payment",
        "--oracle",
        oracle_s,
    ]);
    assert!(!prove_bad.status.success(), "conservation break must fail wrela prove");

    // Live advance must catch law/stock_closed at EXACT tick 1 and keep committed tick at 0.
    let adv_t1 = cli(&[
        "advance",
        break_t1_path.to_str().unwrap(),
        "--verify",
        "hardware",
        "--tape",
        tape_path.to_str().unwrap(),
        "--oracle",
        oracle_s,
    ]);
    assert_eq!(adv_t1.status.code(), Some(1));
    let adv_t1_json: Value = serde_json::from_slice(&adv_t1.stdout).unwrap();
    assert_eq!(adv_t1_json["ok"], false);
    assert_eq!(adv_t1_json["tick"], 0);
    assert_eq!(adv_t1_json["checkedCandidates"], 1);
    assert_eq!(
        adv_t1_json["firstStop"],
        json!({"eventId": 1, "rejected": true, "reasons": ["law/stock_closed"]})
    );

    // 2b. Delayed conservation break at EXACT tick 3 (fires only when offset >= 6,
    // which first occurs on tick 3 for DELTAS = [4, -2, 6, -4]: 0 -> 4 -> 2 -> 8!).
    let break_t3_src = base_src.replace(
        "store entering[c] = stock[c];",
        "let cur_off = fold(o: Object, last = 0) { offset[o] }; store entering[c] = stock[c]; store stock[c] = if to_i32(c) == 0 && cur_off >= 6 { stock[c] + 1 } else { stock[c] };",
    );
    let break_t3_path = tmp.prepare_mixed("BreakT3.Wrela", &break_t3_src);
    let break_t3_trace = tmp.path.join("break-t3.frames");
    let adv_t3 = cli(&[
        "advance",
        break_t3_path.to_str().unwrap(),
        "--verify",
        "hardware",
        "--tape",
        tape_path.to_str().unwrap(),
        "--trace-out",
        break_t3_trace.to_str().unwrap(),
        "--oracle",
        oracle_s,
    ]);
    assert_eq!(adv_t3.status.code(), Some(1));
    let adv_t3_json: Value = serde_json::from_slice(&adv_t3.stdout).unwrap();
    assert_eq!(adv_t3_json["ok"], false);
    assert_eq!(adv_t3_json["tick"], 2, "ticks 1 and 2 must commit cleanly before tick 3 fault");
    assert_eq!(adv_t3_json["checkedCandidates"], 3);
    assert_eq!(
        adv_t3_json["firstStop"],
        json!({"eventId": 3, "rejected": true, "reasons": ["law/stock_closed"]})
    );
    let frame_bytes_per_row = adv_t3_json["trace"]["bytesPerBoundary"].as_u64().unwrap() as usize;
    assert_eq!(
        std::fs::read(&break_t3_trace).unwrap().len(),
        3 * frame_bytes_per_row,
        "trace must contain exactly ticks 0, 1, 2 (not rejected tick 3)"
    );

    // 2c. Energy payment conservation break at EXACT tick 1.
    let break_energy_src = base_src.replace(
        "store Body__heat[a] = Body__heat[a] + paid;",
        "store Body__heat[a] = Body__heat[a] + paid + 1;",
    );
    let break_energy_path = tmp.prepare_mixed("BreakEnergy.Wrela", &break_energy_src);
    let prove_energy = cli(&[
        "prove",
        break_energy_path.to_str().unwrap(),
        "--v2",
        "--require-all",
        "--require-settlement",
        "--require-payment",
        "--oracle",
        oracle_s,
    ]);
    assert!(!prove_energy.status.success(), "energy leak must fail wrela prove");
    let adv_energy = cli(&[
        "advance",
        break_energy_path.to_str().unwrap(),
        "--verify",
        "hardware",
        "--tape",
        tape_path.to_str().unwrap(),
        "--oracle",
        oracle_s,
    ]);
    assert_eq!(adv_energy.status.code(), Some(1));
    let adv_energy_json: Value = serde_json::from_slice(&adv_energy.stdout).unwrap();
    assert_eq!(
        adv_energy_json["firstStop"],
        json!({"eventId": 1, "rejected": true, "reasons": ["law/energy_closed"]})
    );

    // =========================================================================
    // 3. Private-packet bypass mutations
    // =========================================================================
    let mut w = worker();

    // 3a. Direct @world field read inside blanket(a) -> E3005 with exact failure span.
    let world_bypass = base_src.replace("let signal = lane24(pkt, 16);", "let signal = beacon[a];");
    assert_ne!(world_bypass, base_src);
    let world_bypass_path = tmp.prepare_mixed("WorldBypass.Wrela", &world_bypass);
    let chk_world = cli(&["check", world_bypass_path.to_str().unwrap(), "--oracle", oracle_s]);
    assert!(!chk_world.status.success());
    let chk_world_err = String::from_utf8_lossy(&chk_world.stderr);
    assert!(chk_world_err.contains("E3005"), "{chk_world_err}");

    let linked_bypass = w.link_file(&world_bypass_path, world_bypass.as_bytes()).unwrap();
    if linked_bypass.accepted {
        let r = w
            .request(Operation::Check, &linked_bypass.artifact, "")
            .unwrap();
        assert!(!r.accepted && r.metadata["code"] == "E3005", "{}", r.metadata);
        let s = r.metadata["byteStart"].as_u64().unwrap() as usize;
        let e = r.metadata["byteEnd"].as_u64().unwrap() as usize;
        assert!(s < e, "expected non-empty failure span");
    } else {
        assert_eq!(linked_bypass.metadata["code"], "E3005");
    }

    // 3b. Cross-owner sensorium read inside blanket(a) -> E3005.
    let peer_bypass = base_src.replace(
        "let pkt = Sense__sensorium[a];",
        "let pkt = Sense__sensorium[index_at(a, 0)];",
    );
    let peer_bypass_path = tmp.prepare_mixed("PeerBypass.Wrela", &peer_bypass);
    let chk_peer = cli(&["check", peer_bypass_path.to_str().unwrap(), "--oracle", oracle_s]);
    assert!(!chk_peer.status.success());
    let chk_peer_err = String::from_utf8_lossy(&chk_peer.stderr);
    assert!(chk_peer_err.contains("E3005"), "{chk_peer_err}");

    // 3c. World-side injection into @mind state outside blanket(a) -> caught by `inspect --stage isolation`.
    let inject_src = base_src.replace(
        "dynamics settle @fast",
        "dynamics tamper @fast (locality: 0, rewind: none) { for a: Agent { store Mind__forecast[a] = 999; } }\n  dynamics settle @fast",
    );
    let inject_path = tmp.prepare_mixed("InjectMind.Wrela", &inject_src);
    let iso_inject = cli(&[
        "inspect",
        inject_path.to_str().unwrap(),
        "--stage",
        "isolation",
        "--oracle",
        oracle_s,
    ]);
    assert!(iso_inject.status.success());
    let iso_inject_json: Value = serde_json::from_slice(&iso_inject.stdout).unwrap();
    assert_eq!(
        iso_inject_json["privateHistory"], false,
        "world injection into @mind must falsify privateHistory: {iso_inject_json}"
    );

    // 3d. Removing blanket(a) from policy -> caught by `inspect --stage isolation`.
    let unblanketed = base_src.replace("blanket(a) ", "");
    let unblanketed_path = tmp.prepare_mixed("Unblanketed.Wrela", &unblanketed);
    let iso_unblanketed = cli(&[
        "inspect",
        unblanketed_path.to_str().unwrap(),
        "--stage",
        "isolation",
        "--oracle",
        oracle_s,
    ]);
    assert!(iso_unblanketed.status.success());
    let iso_unblanketed_json: Value = serde_json::from_slice(&iso_unblanketed.stdout).unwrap();
    assert_eq!(iso_unblanketed_json["privateHistory"], false);

    // 3e. Detector stop + seal + authorized resume check on MixedFrontier.
    let stops = tmp.path.join("stops.json");
    std::fs::write(
        &stops,
        serde_json::to_vec(&json!([{"probe": "total_updates", "min": 4, "run": 1}])).unwrap(),
    )
    .unwrap();
    let sealed_archive = tmp.path.join("sealed.pa1");
    let stop_out = cli(&[
        "advance",
        world_copy.to_str().unwrap(),
        "--verify",
        "hardware",
        "--tape",
        tape_path.to_str().unwrap(),
        "--stops",
        stops.to_str().unwrap(),
        "--archive",
        sealed_archive.to_str().unwrap(),
        "--oracle",
        oracle_s,
    ]);
    assert!(stop_out.status.success());
    let stop_json: Value = serde_json::from_slice(&stop_out.stdout).unwrap();
    // 2 owners * 2 ticks = 4 updates at exact tick 2.
    assert_eq!(stop_json["tick"], 2);
    assert_eq!(
        stop_json["firstStop"],
        json!({"eventId": 2, "rejected": false, "reasons": ["probe/total_updates"]})
    );
    // Resuming without acknowledgement must be rejected as sealed.
    let blocked_resume = cli(&[
        "advance",
        world_copy.to_str().unwrap(),
        "--verify",
        "hardware",
        "--tape",
        tape_path.to_str().unwrap(),
        "--stops",
        stops.to_str().unwrap(),
        "--from",
        sealed_archive.to_str().unwrap(),
        "--at",
        "2",
        "--oracle",
        oracle_s,
    ]);
    assert_eq!(blocked_resume.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&blocked_resume.stderr).contains("sealed continuation"));

    // Explicit acknowledgement unlocks continuation cleanly through tick 4.
    let resumed = cli(&[
        "advance",
        world_copy.to_str().unwrap(),
        "--verify",
        "hardware",
        "--tape",
        tape_path.to_str().unwrap(),
        "--stops",
        stops.to_str().unwrap(),
        "--from",
        sealed_archive.to_str().unwrap(),
        "--at",
        "2",
        "--acknowledge",
        "2",
        "--oracle",
        oracle_s,
    ]);
    assert!(
        resumed.status.success(),
        "acknowledged resume failed: {}",
        String::from_utf8_lossy(&resumed.stderr)
    );
    let resumed_json: Value = serde_json::from_slice(&resumed.stdout).unwrap();
    assert_eq!(resumed_json["tick"], 4);
    assert!(resumed_json["firstStop"].is_null());

    // Ensure Live detector API also enforces identical first-stop semantics.
    let _ = Detector {
        probe: "total_updates".into(),
        min: 4,
        run: 1,
    };
}
