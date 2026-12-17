//! Public development discriminator. Do not use this exposed corpus to tune
//! a candidate or claim independently held-out language competence.

use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use wrela_cli::dialogue_cmd::{
    CompiledNorthlightBundle, NorthlightWrelaBackend, http_json_request,
};
use wrela_web::dialogue_server::{
    DialogueSessionServer, MoveResponse, SleepResponse, TalkResponse, TokenDto, VillageInfoDto,
    VisitorReplyDisposition,
};

const REPLAY_PASSES: [usize; 2] = [16, 16];
const WORDS: [&[u8]; 2] = [b"sings", b"hums"];
const OWNER: u32 = 0;
const MOVE_STEPS: i32 = 4;
const VISITOR_TARIFF_MJ: u64 = 8;

#[derive(Clone, Copy)]
struct Probe {
    carrier: usize,
    noun: usize,
}

const PROBE_ORDER: [Probe; 4] = [
    Probe {
        carrier: 0,
        noun: 0,
    },
    Probe {
        carrier: 1,
        noun: 1,
    },
    Probe {
        carrier: 1,
        noun: 0,
    },
    Probe {
        carrier: 0,
        noun: 1,
    },
];

#[derive(Clone, Copy)]
struct Arm {
    name: &'static str,
    relation: usize,
    far_training: bool,
    replay: bool,
}

const ARMS: [Arm; 4] = [
    Arm {
        name: "relation-a",
        relation: 0,
        far_training: false,
        replay: true,
    },
    Arm {
        name: "relation-b",
        relation: 1,
        far_training: false,
        replay: true,
    },
    Arm {
        name: "receipt-only",
        relation: 0,
        far_training: false,
        replay: false,
    },
    Arm {
        name: "paid-inaudible",
        relation: 0,
        far_training: true,
        replay: true,
    },
];

fn training(relation: usize) -> Vec<String> {
    let mut rows = Vec::new();
    for lead in [
        "under a clear sky",
        "at the cold river",
        "near the broken wall",
        "past the low cloud",
    ] {
        for (i, noun) in ["cedar", "alder"].into_iter().enumerate() {
            let v = std::str::from_utf8(WORDS[i ^ relation]).unwrap();
            rows.push(format!(
                "{lead}, the {noun} marker stands until the bell {v} once."
            ));
        }
    }
    rows
}

fn prompt(Probe { carrier, noun }: Probe) -> String {
    let lead = ["behind the empty hall", "across the high valley"][carrier];
    let n = ["cedar", "alder"][noun];
    format!("{lead}, the {n} marker waits until the bell")
}

fn word_counts(rows: &[String], n: usize) -> BTreeMap<&[u8], usize> {
    let mut counts = BTreeMap::new();
    for row in rows {
        for window in row.as_bytes().windows(n) {
            *counts.entry(window).or_default() += 1;
        }
    }
    counts
}

fn request<T: DeserializeOwned>(addr: SocketAddr, endpoint: &str, value: Option<Value>) -> T {
    let body = value.map(|v| v.to_string());
    let (status, raw) = http_json_request(
        addr,
        if body.is_some() { "POST" } else { "GET" },
        endpoint,
        body.as_deref(),
    )
    .unwrap_or_else(|_| panic!("{endpoint}: local dialogue transport error"));
    assert_eq!(status, 200, "{endpoint}: request failed");
    serde_json::from_str(&raw).unwrap_or_else(|_| panic!("{endpoint}: invalid local response"))
}

fn decode<'a>(tokens: impl IntoIterator<Item = &'a TokenDto>) -> Vec<u8> {
    tokens
        .into_iter()
        .map(|t| {
            assert_eq!(t.symbol.len(), 2, "invalid receipt byte encoding");
            u8::from_str_radix(&t.symbol, 16).expect("invalid receipt byte")
        })
        .collect()
}

#[derive(Clone, PartialEq, Eq)]
struct Custody {
    hashes: Vec<String>,
    journals: Vec<usize>,
}

fn custody(addr: SocketAddr) -> Custody {
    let state: VillageInfoDto = request(addr, "/api/village", None);
    assert!(!state.checkpoints.is_empty());
    for (i, c) in state.checkpoints.iter().enumerate() {
        assert_eq!(c.resident_id as usize, i);
    }
    Custody {
        hashes: state
            .checkpoints
            .iter()
            .map(|c| c.state_hash_hex.clone())
            .collect(),
        journals: state
            .checkpoints
            .iter()
            .map(|c| c.byte_latent.journal_episodes)
            .collect(),
    }
}

fn visit(addr: SocketAddr, delta: [i32; 3], from: [i32; 3]) {
    for step in 1..=MOVE_STEPS {
        let pose: MoveResponse = request(addr, "/api/move", Some(json!({"delta_mm": delta})));
        assert!(pose.ok);
        assert_eq!(
            pose.position_mm,
            std::array::from_fn(|i| from[i] + step * delta[i])
        );
    }
}

fn talk(addr: SocketAddr, text: &str, query: bool, hear: bool) -> TalkResponse {
    let sent = if query {
        format!("?{text}")
    } else {
        text.to_owned()
    };
    let t: TalkResponse = request(addr, "/api/talk", Some(json!({"text": sent})));
    assert!(t.ok);
    assert!(
        decode(&t.emitted_tokens) == text.as_bytes(),
        "visitor pulse custody mismatch"
    );
    assert_eq!(
        t.speaker_energy_cost_mj,
        VISITOR_TARIFF_MJ * text.len() as u64
    );
    let owner = &t.resident_outcomes[OWNER as usize];
    assert_eq!(owner.resident_id, OWNER);
    let a = &owner.acoustic_arrival;
    let heard = decode(a.received_tokens.iter().map(|x| &x.token));
    if hear {
        assert!(
            heard == text.as_bytes(),
            "audible receiver pulse custody mismatch"
        );
        assert!(!a.out_of_range);
        assert!(a.received_tokens.iter().all(|x| x.received_energy_uj > 0));
    } else {
        assert!(
            heard.is_empty() && a.out_of_range,
            "far control was not physically inaudible"
        );
    }
    t
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FirstWord {
    A,
    B,
    Other,
    Silent,
}

fn first_word(reply: &[u8]) -> FirstWord {
    if reply.is_empty() {
        return FirstWord::Silent;
    }
    let start = reply
        .iter()
        .position(|x| !x.is_ascii_whitespace())
        .unwrap_or(reply.len());
    let end = start
        + reply[start..]
            .iter()
            .take_while(|x| x.is_ascii_alphabetic())
            .count();
    match &reply[start..end] {
        w if w.eq_ignore_ascii_case(WORDS[0]) => FirstWord::A,
        w if w.eq_ignore_ascii_case(WORDS[1]) => FirstWord::B,
        _ => FirstWord::Other,
    }
}

fn expected(probe: Probe, arm: Arm) -> FirstWord {
    if (probe.noun ^ arm.relation) == 0 {
        FirstWord::A
    } else {
        FirstWord::B
    }
}

struct ResultArm {
    initial: Custody,
    paid_train_mj: u64,
    paid_probe_mj: u64,
    batches_finished: usize,
    replay_changed_owner_digest: bool,
    observed: [FirstWord; PROBE_ORDER.len()],
    unique: usize,
    visitor_bytes: usize,
    elapsed: Duration,
}

fn run(bundle: &CompiledNorthlightBundle, arm: Arm, rows: &[String]) -> ResultArm {
    let started = Instant::now();
    // Always a virgin local session. No owner checkpoint or pretrain path is
    // selected by this assay, and no private weights, drafts or logits read.
    let backend = NorthlightWrelaBackend::new(bundle, false, None).unwrap();
    let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(backend)).unwrap();
    let addr = server.local_addr();
    let initial = custody(addr);
    assert!(initial.journals.iter().all(|&n| n == 0));
    let near = [0, 8_000, 0];
    let far_delta = [5_000, 0, 6_000];
    let stay = [0; 3];
    visit(addr, if arm.far_training { far_delta } else { stay }, near);

    let mut paid_train_mj = 0;
    for (i, text) in rows.iter().enumerate() {
        paid_train_mj += talk(addr, text, false, !arm.far_training).speaker_energy_cost_mj;
        // This is an exposure validity requirement, never a reply score. If
        // a peer conversation adds audible receipts, the trial is confounded,
        // not a failed resident. Do not erase journals or suppress the peers.
        let n = custody(addr).journals[OWNER as usize];
        assert_eq!(
            n,
            if arm.far_training { 0 } else { i + 1 },
            "confounded {} owner exposure: another episode entered the journal",
            arm.name
        );
    }
    let before = custody(addr);
    let mut batches_finished = 0;
    if arm.replay {
        for &ticks in &REPLAY_PASSES {
            let res: SleepResponse = request(
                addr,
                "/api/sleep",
                Some(json!({"resident_id": OWNER, "ticks": ticks})),
            );
            assert!(res.ok);
            assert_eq!(res.reports.len(), 1);
            let r = &res.reports[0];
            assert_eq!(r.resident_id, OWNER);
            assert_eq!(
                r.episodes_replayed,
                if arm.far_training { 0 } else { rows.len() }
            );
            assert_eq!(
                r.trainer_batches_completed,
                if arm.far_training { 0 } else { ticks }
            );
            batches_finished += r.trainer_batches_completed;
        }
    }
    let after = custody(addr);
    assert!(after.journals == before.journals);
    assert!(
        after.hashes[1..] == before.hashes[1..],
        "unselected owner state changed"
    );
    let changed = before.hashes[OWNER as usize] != after.hashes[OWNER as usize];
    if arm.far_training || !arm.replay {
        assert!(!changed, "negative replay control changed its owner digest");
    }

    // Restore the far training arm to the same real audible query location.
    // Each arm makes the same number of move requests, no teleports.
    let far_end = std::array::from_fn(|i| near[i] + MOVE_STEPS * far_delta[i]);
    if arm.far_training {
        visit(addr, far_delta.map(|x| -x), far_end);
    } else {
        visit(addr, stay, near);
    }
    let mut unique = BTreeSet::new();
    let mut visitor_bytes = 0;
    let mut paid_probe_mj = 0;
    let observed = PROBE_ORDER.map(|p| {
        let result = talk(addr, &prompt(p), true, true);
        paid_probe_mj += result.speaker_energy_cost_mj;
        // The trial reads only actual visitor-decoded pulses, not display
        // candidates and not whether an inaudible resident privately spoke.
        let o = &result.resident_outcomes[OWNER as usize];
        let reply = decode(&o.response_tokens);
        assert_eq!(
            o.reply_disposition,
            Some(VisitorReplyDisposition::from_decoded_pulses(reply.len()))
        );
        visitor_bytes += reply.len();
        if !reply.is_empty() {
            unique.insert(reply.clone());
        }
        assert!(
            custody(addr) == after,
            "evaluation query contaminated owner replay/control state"
        );
        first_word(&reply)
    });
    ResultArm {
        initial,
        paid_train_mj,
        paid_probe_mj,
        batches_finished,
        replay_changed_owner_digest: changed,
        observed,
        unique: unique.len(),
        visitor_bytes,
        elapsed: started.elapsed(),
    }
}

#[derive(Debug, Eq, PartialEq)]
struct Crossover {
    matched_prompts: [usize; 2],
    complete_carriers: [usize; 2],
}

fn crossover(a: [FirstWord; PROBE_ORDER.len()], b: [FirstWord; PROBE_ORDER.len()]) -> Crossover {
    let mut mapped = [[false; 2]; 2];
    let mut swapped = [[false; 2]; 2];
    for (i, p) in PROBE_ORDER.into_iter().enumerate() {
        let (x, y) = (expected(p, ARMS[0]), expected(p, ARMS[1]));
        assert_ne!(x, y);
        mapped[p.carrier][p.noun] = a[i] == x && b[i] == y;
        swapped[p.carrier][p.noun] = a[i] == y && b[i] == x;
    }
    let counts = |group: [[bool; 2]; 2]| {
        (
            group.iter().flatten().filter(|&&ok| ok).count(),
            group.iter().filter(|pair| pair[0] && pair[1]).count(),
        )
    };
    let (correct, complete_correct) = counts(mapped);
    let (reversed, complete_reversed) = counts(swapped);
    Crossover {
        matched_prompts: [correct, reversed],
        complete_carriers: [complete_correct, complete_reversed],
    }
}

fn verify_crossover_accounting() {
    let classes = [
        FirstWord::A,
        FirstWord::B,
        FirstWord::Other,
        FirstWord::Silent,
    ];
    for a in classes {
        for b in classes {
            assert_eq!(
                crossover([a; PROBE_ORDER.len()], [b; PROBE_ORDER.len()]).complete_carriers,
                [0, 0],
                "a cue-blind default, even if different between arms, cannot earn carrier crossover"
            );
        }
    }
    let a = PROBE_ORDER.map(|p| expected(p, ARMS[0]));
    let b = PROBE_ORDER.map(|p| expected(p, ARMS[1]));
    assert_eq!(
        crossover(a, b),
        Crossover {
            matched_prompts: [4, 0],
            complete_carriers: [2, 0]
        }
    );
    assert_eq!(
        crossover(b, a),
        Crossover {
            matched_prompts: [0, 4],
            complete_carriers: [0, 2]
        }
    );
}

/// WRELA_ORACLE=/path/to/wrela-oracle cargo test -p wrela-cli \
///   --test northlight_paid_replay northlight_paid_acoustic_continuation_report \
///   -- --ignored --nocapture
fn balanced_acoustic_rows() -> [Vec<String>; 2] {
    let rows = [training(0), training(1)];
    for n in 1..=20 {
        assert!(
            word_counts(&rows[0], n) == word_counts(&rows[1], n),
            "opposite training arms must share short-range counts for n={n}"
        );
    }
    for p in PROBE_ORDER {
        let prefix = prompt(p);
        assert!(rows.iter().flatten().all(|row| !row.contains(&prefix)));
        assert!(prefix.len() <= 128);
    }
    verify_crossover_accounting();
    rows
}

#[test]
fn acoustic_controls_exclude_probes_and_reject_constant_crossover() {
    let _ = balanced_acoustic_rows();
}

#[test]
#[ignore = "four matched local CPU worlds; compiles checked artifacts, runs real paid talk/sleep and disjoint paid queries"]
fn northlight_paid_acoustic_continuation_report() {
    let rows = balanced_acoustic_rows();
    let bundle = CompiledNorthlightBundle::compile(None).expect("compile local Northlight bundle");
    let results = ARMS.map(|arm| run(&bundle, arm, &rows[arm.relation]));
    let first = &results[0];
    let expected_train_cost =
        VISITOR_TARIFF_MJ * rows[0].iter().map(|t| t.len() as u64).sum::<u64>();
    let expected_probe_cost = VISITOR_TARIFF_MJ
        * PROBE_ORDER
            .iter()
            .map(|&p| prompt(p).len() as u64)
            .sum::<u64>();
    for (arm, out) in ARMS.iter().zip(&results) {
        assert!(
            out.initial == first.initial,
            "experimental arms must start at the same owner digests"
        );
        assert_eq!(out.paid_train_mj, expected_train_cost);
        assert_eq!(out.paid_probe_mj, expected_probe_cost);
        let correct = out
            .observed
            .iter()
            .zip(PROBE_ORDER)
            .filter(|&(w, p)| *w == expected(p, *arm))
            .count();
        let opposite = out
            .observed
            .iter()
            .zip(PROBE_ORDER)
            .filter(|&(w, p)| {
                *w == expected(
                    p,
                    Arm {
                        relation: arm.relation ^ 1,
                        ..*arm
                    },
                )
            })
            .count();
        let silence = out
            .observed
            .iter()
            .filter(|&&w| w == FirstWord::Silent)
            .count();
        let other = PROBE_ORDER.len() - correct - opposite - silence;
        eprintln!(
            "acoustic continuation {}: training/probe visitor mJ {}/{}, replay batches {}, replay changed owner digest {}, heard {} bytes across {} distinct nonempty visitor replies; first-word correct/other-map/other/silent {correct}/{opposite}/{other}/{silence} of {}, wall {:.1}s",
            arm.name,
            out.paid_train_mj,
            out.paid_probe_mj,
            out.batches_finished,
            out.replay_changed_owner_digest,
            out.visitor_bytes,
            out.unique,
            PROBE_ORDER.len(),
            out.elapsed.as_secs_f64(),
        );
    }
    let paired = crossover(results[0].observed, results[1].observed);
    eprintln!(
        "paired crossover (both relations correct / both reversed): {:?} of {} disjoint prompts, {:?} of 2 novel carriers at both nouns. Constant replies cannot earn carrier credit. No accuracy gate or conversation claim. Replay batches are not calibrated guest-world energy.",
        paired.matched_prompts,
        PROBE_ORDER.len(),
        paired.complete_carriers
    );
}
