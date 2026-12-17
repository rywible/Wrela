//! Opt-in development audit, not language or autonomy qualification.
//!
//! Uses actual paid loopback acoustics, the live sleep route and the same
//! compiled optimizer as an exact decay-only rival. Generated binary cues
//! are ASCII bytes, not world truth supplied to the learner by the host.

use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use wrela_cli::dialogue_cmd::{CompiledNorthlightBundle, NorthlightWrelaBackend, http_json_request};
use wrela_gpu::mind_gpu::{
    ParADWasmRunner, WrelaComputeBackend, eval_compiled_mup_bytes, mup_hidden_radius,
};
use wrela_host::wmind04_io::{BYTE_VOCAB, Wmind04Checkpoint, load_wmind04_slabs};
use wrela_web::dialogue_server::{DialogueSessionServer, MoveResponse, SleepResponse, TalkResponse};

const SLOTS: [&str; 3] = [
    "resident_0_hearth.wmind",
    "resident_1_terrace.wmind",
    "resident_2_alcove.wmind",
];
const LONG_BYTES: usize = 104;
const SLEEP_LR_Q12: i32 = 1024;

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scratch() -> Scratch {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("wrela_long_memory_{}_{nonce}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    Scratch(dir)
}

fn post<T: DeserializeOwned>(addr: SocketAddr, path: &str, json: Value) -> T {
    let (status, body) = http_json_request(addr, "POST", path, Some(&json.to_string())).unwrap();
    assert_eq!(status, 200, "{path}: {body}");
    serde_json::from_str(&body).unwrap()
}

fn session(bundle: &CompiledNorthlightBundle) -> DialogueSessionServer {
    let backend = NorthlightWrelaBackend::new(bundle, false, None).unwrap();
    DialogueSessionServer::start("127.0.0.1:0", Box::new(backend)).unwrap()
}

fn save(addr: SocketAddr, dir: &Path, keep: bool) -> [Wmind04Checkpoint; 3] {
    let response: Value = post(addr, "/api/checkpoint/save", json!({"dir":dir}));
    assert_eq!(response["ok"], true);
    let saved = SLOTS.map(|name| load_wmind04_slabs(&dir.join(name)).unwrap());
    if !keep {
        std::fs::remove_dir_all(dir).unwrap();
    }
    saved
}

fn speak(addr: SocketAddr, payload: &[u8], audible: bool) -> Vec<u8> {
    let response: TalkResponse =
        post(addr, "/api/talk", json!({"text": std::str::from_utf8(payload).unwrap()}));
    assert!(response.ok);
    let emitted: Vec<_> = response.emitted_tokens.iter().map(|t| u8::from_str_radix(&t.symbol, 16).unwrap()).collect();
    assert_eq!(emitted, payload);
    assert_eq!(response.speaker_energy_cost_mj, 8 * payload.len() as u64);
    let arrival = &response.resident_outcomes[0].acoustic_arrival;
    let heard: Vec<_> = arrival.received_tokens.iter()
        .map(|p| u8::from_str_radix(&p.token.symbol, 16).unwrap()).collect();
    if audible {
        assert_eq!(heard, emitted);
        assert!(arrival.received_tokens.iter().all(|p| p.received_energy_uj >= 40));
    } else {
        assert!(arrival.out_of_range && heard.is_empty());
    }
    heard
}

fn sleep(addr: SocketAddr, ticks: usize, episodes: usize, trained: usize) {
    let response: SleepResponse = post(addr, "/api/sleep", json!({"ticks":ticks, "resident_id":0}));
    assert!(response.ok);
    assert_eq!(response.reports.len(), 1);
    let r = &response.reports[0];
    assert_eq!((r.resident_id, r.episodes_replayed as usize, r.trainer_batches_completed as usize),
        (0, episodes, trained));
}

// Same paid alphabet and fixed terminal cue in all four combinations.
// Evaluation changes early cue positions and uses new filler seeds. The
// binary relation is the instructor's problem, never a resident answer.
fn packet(mut seed: u32, early_at: usize, middle_at: usize, early: usize, middle: usize) -> Vec<u8> {
    assert!(early < 2 && middle < 2 && early_at < middle_at && middle_at < LONG_BYTES - 2);
    let mut bytes: Vec<u8> = (0..LONG_BYTES).map(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        b"mnop"[((seed >> 18) & 3) as usize]
    }).collect();
    bytes[early_at] = b"ab"[early];
    bytes[middle_at] = b"cd"[middle];
    bytes[LONG_BYTES - 2] = b'z';
    bytes[LONG_BYTES - 1] = b"xy"[early ^ middle];
    bytes
}

fn score(
    cpu: &mut WrelaComputeBackend, ck: &Wmind04Checkpoint, bytes: &[u8],
) -> (i32, i32, bool) {
    // The true terminal target is not an input into this forward pass.
    // Both candidate targets use exactly the same final compiled logit row.
    let framed: Vec<_> = std::iter::once(2).chain(bytes.iter().copied()).collect();
    let ev = eval_compiled_mup_bytes(cpu, ck, &framed, 128, false).unwrap();
    assert_eq!(ev.total_tokens, bytes.len());
    assert_eq!(ev.last_logits.len(), BYTE_VOCAB);
    let target = bytes[bytes.len() - 1];
    let other = if target == b'x' { b'y' } else { b'x' };
    let logits: Vec<_> = ev.last_logits.iter().copied().cycle().take(2 * BYTE_VOCAB).collect();
    let (_, ce) = cpu.softmax_ce_salient(&logits, &[i32::from(target), i32::from(other)], 2).unwrap();
    (ce[0], ce[1], ev.last_logits[target as usize] > ev.last_logits[other as usize])
}

// Use the actual emitted planner rather than infer event counts from the
// allocated width. The unbroken episode has one reset before its first sample.
fn deep_observable_count(cpu: &mut WrelaComputeBackend, heard: &[u8]) -> usize {
    let mut tape: Vec<i32> = std::iter::once(0x102).chain(heard.iter().copied().map(i32::from)).collect();
    let mut active = 0;
    for level in 0..3 {
        let lower = tape.len();
        let config = [0, 0, 1, lower as u32, 0, 0, 0, 0, 0, 0, 0, 0];
        let (record, _) = cpu.dispatch("clock_tape4_plan_main", "parad_clock_tape4_plan",
            &config, &tape, &[], None, None, 1 + 10 * lower, 0, 1, 1).unwrap();
        active = usize::try_from(record[0]).unwrap();
        assert!(active > 0 && active * 4 <= lower);
        if level == 2 {
            assert!(record[1..=lower].iter().any(|&parent| parent >= 0),
                "a last-tick completion without a causal consumer would only test decay");
        }
        tape = record[1 + lower..1 + lower + active].to_vec();
    }
    active
}

// Exact current upper-band optimizer replay with zero supplied cotangent,
// not a host implementation of the optimizer. One real >84 and <128 row
// episode commits exactly one deep sample. Cold import ensures all solver
// momentum starts at zero in both actual training and this counterfactual.
fn decay_only_deep(
    cpu: &mut WrelaComputeBackend, before: &Wmind04Checkpoint, heard: &[u8],
) -> Wmind04Checkpoint {
    let framed: Vec<_> = std::iter::once(2).chain(heard.iter().copied()).chain(std::iter::once(3)).collect();
    let eval = eval_compiled_mup_bytes(cpu, before, &framed, 128, false).unwrap();
    assert_eq!(eval.total_tokens, heard.len() + 1);
    let deep_active = deep_observable_count(cpu, heard);
    assert_eq!(deep_active, 1);
    let mut rival = before.clone();
    let (ds, dd) = (before.cfg.d_slow, before.cfg.d_deep);
    let lr = SLEEP_LR_Q12 / 2;
    for (slab, fan_in, shift, step, radius) in [
        (&mut rival.cas_slow_to_deep, ds, 8, 2, mup_hidden_radius(1024, ds)),
        (&mut rival.cas_deep_to_slow, dd, 7, 1, mup_hidden_radius(256, dd)),
    ] {
        let n = slab.len();
        cpu.mup_benna_fusi_momentum(slab, &mut vec![0; n], &vec![0; n], lr,
            deep_active, fan_in, shift, step, radius, eval.mean_bpb_q12, true).unwrap();
    }
    rival
}

// Opt in: cargo test -p wrela-cli --test northlight_paid_replay \
// northlight_long_paid_replay_has_a_decay_only_control -- --ignored --nocapture
#[test]
#[ignore = "fresh checked CPU oracle, long actual paid dialogue and independent lag controls"]
fn northlight_long_paid_replay_has_a_decay_only_control() {
    let scratch = scratch();
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let warm_session = session(&bundle);
    let warm_addr = warm_session.local_addr();
    speak(warm_addr, b"amnbocpdxyzxyabcdnopm", true);
    sleep(warm_addr, 2, 1, 2); // One independent physical episode, two replays.
    let warm_path = scratch.0.join("warm");
    let warm = save(warm_addr, &warm_path, true);
    assert!(warm[0].cas_byte_head.u0.iter().any(|&w| w != 0));
    drop(warm_session);

    let audible = session(&bundle);
    let far = session(&bundle);
    let (a, f) = (audible.local_addr(), far.local_addr());
    for addr in [a, f] {
        let response: Value = post(addr, "/api/checkpoint/load", json!({"dir":warm_path}));
        assert_eq!(response["ok"], true);
    }
    std::fs::remove_dir_all(&warm_path).unwrap();
    for (addr, step) in [(a, [0; 3]), (f, [5000, 0, 6000])] {
        for i in 1..=4 {
            let pose: MoveResponse = post(addr, "/api/move", json!({"delta_mm":step}));
            assert_eq!(pose.position_mm, [i * step[0], 8000, i * step[2]]);
        }
    }
    let lessons: Vec<_> = (0..4).map(|i| packet(0x1133_af43 + 47 * i as u32, 3, 39, i / 2, i % 2)).collect();
    let mut admitted = Vec::new();
    let mut cpu = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&bundle.parad_wasm).unwrap());
    for (i, payload) in lessons.iter().enumerate() {
        admitted.push(speak(a, payload, true));
        assert!(speak(f, payload, false).is_empty());
        if i == 0 {
            sleep(a, 1, 1, 1);
            sleep(f, 1, 0, 0);
            let observed = save(a, &scratch.0.join("one"), false);
            let blocked = save(f, &scratch.0.join("blocked"), false);
            assert!(blocked == warm);
            assert!(observed[1..] == warm[1..]);
            let passive = decay_only_deep(&mut cpu, &warm[0], &admitted[0]);
            let deep_changed = [
                observed[0].cas_slow_to_deep != passive.cas_slow_to_deep,
                observed[0].cas_deep_to_slow != passive.cas_deep_to_slow,
            ];
            // Report whole-slab deviations, never claim every changed weight
            // is learning. Fixed-point underflow can leave these identical
            // even if hidden optimizer momentum would differ.
            eprintln!("one paid episode: {} actual bytes, deep up/down differ from exact decay-only: {deep_changed:?}", admitted[0].len());
        }
    }
    sleep(a, 3, 3, 3);
    sleep(f, 3, 0, 0);
    let learned = save(a, &scratch.0.join("learned"), false);
    let blocked = save(f, &scratch.0.join("blocked_again"), false);
    assert!(blocked == warm && learned[1..] == warm[1..]);

    let mut bigram = [0u32; BYTE_VOCAB];
    let mut unigram = [0u32; BYTE_VOCAB];
    for bytes in &admitted {
        for &b in bytes { unigram[b as usize] += 1; }
        for w in bytes.windows(2) {
            if w[0] == b'z' { bigram[w[1] as usize] += 1; }
        }
    }
    assert_eq!(bigram[b'x' as usize], bigram[b'y' as usize]);
    assert_eq!(unigram[b'x' as usize], unigram[b'y' as usize]);
    let mut ce = [[0i64; 2]; 2];
    let mut strict_correct = [0usize; 2];
    let mut contexts = 0;
    for (offset, (first, second)) in [(6, 47), (9, 53), (13, 58)].into_iter().enumerate() {
        assert!(LONG_BYTES - 1 - first > 84);
        for middle in 0..2 {
            let left = packet(0xfe31_98a2 + offset as u32, first, second, 0, middle);
            let right = packet(0xfe31_98a2 + offset as u32, first, second, 1, middle);
            assert_eq!(&left[first+1..LONG_BYTES-1], &right[first+1..LONG_BYTES-1]);
            assert!(left[LONG_BYTES-1] != right[LONG_BYTES-1]);
            for probe in [&left, &right] {
                assert!(!lessons.contains(probe));
                for (arm, ck) in [&warm[0], &learned[0]].into_iter().enumerate() {
                    let (correct, counterfactual, ranks) = score(&mut cpu, ck, probe);
                    ce[arm][0] += i64::from(correct);
                    ce[arm][1] += i64::from(counterfactual);
                    strict_correct[arm] += usize::from(ranks);
                }
                contexts += 1;
            }
        }
    }
    // No pass threshold for CE, rank, or learned lag dependence.
    let kt = (2 * bigram[b'x' as usize] + 1, 2 * bigram.iter().sum::<u32>() + BYTE_VOCAB as u32);
    eprintln!("{contexts} new delayed contexts: CE Q12 sums [warm, replay] × [correct, alternate] {ce:?}; strict wins {strict_correct:?}; exact last-byte KT rival ties {kt:?}");
}
