//! Opt-in Northlight physics-to-replay and byte-pair development controls.
//! Learners run only the emitted checked Wasm used by production. Reference
//! likelihood arithmetic counts actual decoded arrivals, not scripted outputs.

use std::path::{Path, PathBuf};
use wrela_cli::dialogue_cmd::{CompiledNorthlightBundle, NorthlightWrelaBackend, http_json_request};
use wrela_web::dialogue_server::{DialogueSessionServer, SleepResponse, TalkResponse};

// Opt in: cargo test -p wrela-cli --test northlight_paid_replay \
//   northlight_paid_byte_replay_likelihood_control -- --ignored --nocapture
// This is a small development discriminator, not language or ordered-generalization
// qualification. Actual trained scores are observations, never pass thresholds.
#[test]
#[ignore = "runs fresh oracle compilation and a matched paid CPU replay experiment"]
fn northlight_paid_byte_replay_likelihood_control() {
    paid_byte_controls(false);
}

#[test]
#[ignore = "runs two independent eight-episode physical CPU learning arms"]
fn northlight_paid_opposite_mapping_control() {
    paid_byte_controls(true);
}

fn paid_byte_controls(opposite_mapping: bool) {
    use serde::de::DeserializeOwned;
    use std::net::SocketAddr;
    use wrela_gpu::mind_gpu::{ParADWasmRunner, WrelaComputeBackend, eval_compiled_mup_bytes};
    use wrela_host::wmind04_io::{BYTE_VOCAB, Wmind04Checkpoint, load_wmind04_slabs};
    use wrela_web::dialogue_server::MoveResponse;

    const SLOTS: [&str; 3] = [
        "resident_0_hearth.wmind",
        "resident_1_terrace.wmind",
        "resident_2_alcove.wmind",
    ];

    struct Scratch(PathBuf);
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }
    fn scratch() -> Scratch {
        let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("wrela_paid_byte_ce_{}_{nonce}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        Scratch(dir)
    }
    fn post<T: DeserializeOwned>(addr: SocketAddr, path: &str, json: serde_json::Value) -> T {
        let (code, body) = http_json_request(addr, "POST", path, Some(&json.to_string())).unwrap();
        assert_eq!(code, 200, "{path}: {body}");
        serde_json::from_str(&body).unwrap()
    }
    fn save(addr: SocketAddr, dir: &Path) -> [Wmind04Checkpoint; 3] {
        let response: serde_json::Value = post(addr, "/api/checkpoint/save", serde_json::json!({"dir": dir}));
        assert_eq!(response["ok"], true);
        let saved = SLOTS.map(|file| load_wmind04_slabs(&dir.join(file)).unwrap());
        std::fs::remove_dir_all(dir).unwrap();
        saved
    }

    // Matched marginals: every input symbol occurs once per block and maps to
    // one output symbol. Shift all output labels to make a counterfactual with
    // identical counts. This test construction never enters resident code.
    fn packets(mut seed: u32, count: usize, shift: usize) -> Vec<String> {
        (0..count).map(|_| {
            let mut packet = String::new();
            for _ in 0..3 {
                let mut order = [0, 1, 2, 3];
                for i in (1..4).rev() {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    order.swap(i, ((seed >> 16) as usize) % (i + 1));
                }
                for i in order {
                    packet.push(char::from(b"abcd"[i]));
                    packet.push(char::from(b"mnop"[(i + shift) % 4]));
                }
            }
            packet
        }).collect()
    }
    let train = packets(0x47c5_2b1f, 4, 0);
    let held = packets(0x172e_a537, 4, 0);
    let permuted = packets(0x172e_a537, 4, 1);
    assert!(held.iter().chain(&permuted).all(|probe| !train.contains(probe)));
    assert!(held.iter().zip(&permuted).all(|(a, b)| a != b));

    let scratch = scratch();
    let bundle = CompiledNorthlightBundle::compile(None).unwrap();
    let run = |name: &str, far: bool, train: &[String]| {
        let base = scratch.0.join(name);
        std::fs::create_dir(&base).unwrap();
        let backend = NorthlightWrelaBackend::new(&bundle, false, Some(base.clone())).unwrap();
        let server = DialogueSessionServer::start("127.0.0.1:0", Box::new(backend)).unwrap();
        let addr = server.local_addr();
        // Match the number of world movement requests; the far arm walks
        // inside the same authored chart in bounded steps, never teleports.
        let delta = if far { [5_000, 0, 6_000] } else { [0; 3] };
        for step in 1..=4 {
            let pose: MoveResponse =
                post(addr, "/api/move", serde_json::json!({"delta_mm": delta}));
            assert_eq!(pose.position_mm, [step * delta[0], 8_000, step * delta[2]]);
        }
        let mut journal = Vec::new();
        let mut paid = 0;
        for text in train {
            let talk: TalkResponse = post(addr, "/api/talk", serde_json::json!({"text": text}));
            assert!(talk.ok);
            let emitted: Vec<_> = talk.emitted_tokens.iter().map(|t| u8::from_str_radix(&t.symbol, 16).unwrap()).collect();
            assert_eq!(emitted, text.as_bytes());
            assert_eq!(talk.speaker_energy_cost_mj, 8 * text.len() as u64);
            paid += talk.speaker_energy_cost_mj;
            let arrival = &talk.resident_outcomes[0].acoustic_arrival;
            let heard: Vec<_> = arrival.received_tokens.iter()
                .map(|t| u8::from_str_radix(&t.token.symbol, 16).unwrap()).collect();
            if far {
                assert!(arrival.out_of_range && heard.is_empty());
            } else {
                assert_eq!(heard, emitted);
                assert!(arrival.received_tokens.iter().all(|pulse| pulse.received_energy_uj >= 40));
                journal.push(heard);
            }
        }
        // The no-replay snapshot has precisely the same acoustic history as
        // the trained snapshot. “No training” here does not mean “no sound.”
        let before = save(addr, &base.join("no_replay"));
        let sleep: SleepResponse = post(addr, "/api/sleep", serde_json::json!({"resident_id": 0, "ticks": train.len()}));
        assert!(sleep.ok);
        assert_eq!(sleep.reports.len(), 1);
        assert_eq!(sleep.reports[0].resident_id, 0);
        assert_eq!(sleep.reports[0].episodes_replayed as usize, journal.len());
        assert_eq!(sleep.reports[0].trainer_batches_completed as usize, journal.len());
        let after = save(addr, &base.join("after_replay"));
        assert!(before[1..] == after[1..], "untargeted WMIND04 snapshot changed");
        if far {
            assert!(before == after, "out-of-range emission changed a full WMIND04 checkpoint");
        }
        (before, after, journal, paid)
    };
    if opposite_mapping {
        // This seed pair and final-block probe mask are selected independently
        // of the earlier likelihood pilot. Each last block covers all four cues.
        let original = packets(0x9327_a1cb, 8, 0);
        let shifted = packets(0x9327_a1cb, 8, 1);
        let (left0, left, left_heard, left_paid) = run("natural", false, &original);
        let (right0, right, right_heard, right_paid) = run("shifted", false, &shifted);
        assert!(left0 == right0, "opposite arms must start from identical full checkpoints");
        assert_eq!(left_paid, right_paid);

        // Exact Krichevsky-Trofimov first-order conditionals, fitted from
        // actually decoded adjacent pairs. Episode boundaries add no pair.
        let fit = |episodes: &[Vec<u8>]| {
            let mut counts = vec![[0u32; BYTE_VOCAB]; BYTE_VOCAB];
            let mut hist = [0u32; BYTE_VOCAB];
            for episode in episodes {
                for &b in episode { hist[b as usize] += 1; }
                for pair in episode.windows(2) { counts[pair[0] as usize][pair[1] as usize] += 1; }
            }
            (counts, hist)
        };
        let (left_bigram, left_hist) = fit(&left_heard);
        let (right_bigram, right_hist) = fit(&right_heard);
        assert_eq!(left_hist, right_hist, "training must have identical byte marginals");
        let kt = |table: &[[u32; BYTE_VOCAB]], cue: u8, response: u8| {
            let row = &table[cue as usize];
            (2 * row[response as usize] + 1, 2 * row.iter().sum::<u32>() + BYTE_VOCAB as u32)
        };

        let probe_a = packets(0xcb13_826f, 4, 0);
        let probe_b = packets(0xcb13_826f, 4, 1);
        assert!(probe_a.iter().chain(&probe_b).all(|x| !original.contains(x) && !shifted.contains(x)));
        let mut cpu = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&bundle.parad_wasm).unwrap());
        let mut totals = [[0i64; 2]; 2];
        let mut rank_wins = [[0u64; 2]; 2];
        let mut count = 0u64;
        let mut bigram_ratios = std::collections::BTreeSet::new();
        for (a, b) in probe_a.iter().zip(&probe_b) {
            let (a, b) = (a.as_bytes(), b.as_bytes());
            // Context histories come from both mappings. Each comparison
            // changes only the target (never what the resident gets to see).
            for target in ((a.len() - 7)..a.len()).step_by(2) {
                let cue = a[target - 1];
                assert_eq!(cue, b[target - 1]);
                assert_ne!(a[target], b[target]);
                let kl = kt(&left_bigram, cue, a[target]);
                let kl_alt = kt(&left_bigram, cue, b[target]);
                let kr = kt(&right_bigram, cue, b[target]);
                let kr_alt = kt(&right_bigram, cue, a[target]);
                assert_eq!(kl, kr);
                assert_eq!(kl_alt, kr_alt);
                assert_eq!(kl.1, kl_alt.1);
                assert!(kl.0 > kl_alt.0, "establish independent conditional signal, not a frequency shortcut");
                bigram_ratios.insert((kl, kl_alt));
                for history in [a, b] {
                    let framed: Vec<u8> = std::iter::once(0x02).chain(history[..=target].iter().copied()).collect();
                    for (arm, mind) in [&left[0], &right[0]].into_iter().enumerate() {
                        let row = eval_compiled_mup_bytes(&mut cpu, mind, &framed, 128, false).unwrap();
                        assert_eq!(row.total_tokens, target + 1);
                        assert_eq!(row.last_logits.len(), BYTE_VOCAB);
                        let labels = [i32::from(a[target]), i32::from(b[target])];
                        let both_rows: Vec<_> = row.last_logits.iter().copied().cycle().take(2 * BYTE_VOCAB).collect();
                        let (_, ce) = cpu.softmax_ce_salient(&both_rows, &labels, 2).unwrap();
                        assert_eq!(ce.len(), labels.len());
                        for col in 0..2 {
                            totals[arm][col] += i64::from(ce[col]);
                            let other = 1 - col;
                            rank_wins[arm][col] += u64::from(row.last_logits[labels[col] as usize] > row.last_logits[labels[other] as usize]);
                        }
                    }
                    count += 1;
                }
            }
        }
        // Only the direction reverses. No trained score or rank-count cutoff,
        // and no requirement to beat the stronger exact-rational bigram rival.
        assert!(totals[0][0] < totals[0][1], "natural replay did not prefer its paired label: {totals:?}");
        assert!(totals[1][1] < totals[1][0], "shifted replay did not prefer its paired label: {totals:?}");
        eprintln!("synthetic opposite mappings, {count} contexts/arm: CE Q12 sums {totals:?}; strict rank wins {rank_wins:?}; exact KT (own, alternate) {bigram_ratios:?}");
        // Explicit test-artifact output. This path never exports an existing
        // user session, and creating a new directory refuses to overwrite data.
        if let Some(path) = std::env::var_os("WRELA_PAID_REPLAY_EXPORT_DIR") {
            let out = PathBuf::from(path);
            std::fs::create_dir(&out).expect("fixture export requires a new output directory");
            use wrela_host::wmind04_io::save_wmind04_slabs_atomic;
            save_wmind04_slabs_atomic(&left[0], &out.join("natural.wmind")).unwrap();
            save_wmind04_slabs_atomic(&right[0], &out.join("shifted.wmind")).unwrap();
            std::fs::write(out.join("parad.wasm"), &bundle.parad_wasm).unwrap();
            std::fs::write(out.join("parad.wgsl"), bundle.parad_wgsl.as_bytes()).unwrap();
        }
        return;
    }
    let (no_replay, replay, journal, paid) = run("audible", false, &train);
    let (far_before, far_after, far_journal, far_paid) = run("far", true, &train);
    assert_eq!(paid, far_paid);
    assert!(far_journal.is_empty());
    assert!(no_replay == far_before, "control arms did not start from identical complete checkpoints");

    // The independent KT rival's exact factored likelihood includes the same
    // EOS framing target as compiled CE. EOS here is an ABI label, not another
    // material pulse. No log approximation or model arithmetic in Rust.
    let mut count = [0u32; BYTE_VOCAB];
    for episode in &journal {
        for b in episode.iter().copied().chain(std::iter::once(0x03)) {
            count[b as usize] += 1;
        }
    }
    let denom = 2 * count.iter().sum::<u32>() + BYTE_VOCAB as u32;
    let numerators = count.map(|n| 2 * n + 1);
    assert_eq!(numerators.iter().sum::<u32>(), denom);
    let factors = |packet: &str| {
        let mut fs: Vec<_> = packet.bytes().chain(std::iter::once(0x03)).map(|b| numerators[b as usize]).collect();
        fs.sort_unstable();
        fs
    };
    let mut cpu = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&bundle.parad_wasm).unwrap());
    let mut score = |mind: &Wmind04Checkpoint, payload: &str| {
        let framed: Vec<u8> = std::iter::once(0x02).chain(payload.bytes()).chain(std::iter::once(0x03)).collect();
        let ev = eval_compiled_mup_bytes(&mut cpu, mind, &framed, 128, false).unwrap();
        assert_eq!(ev.total_tokens, payload.len() + 1);
        assert!(ev.mean_bpb_q12 >= 0 && ev.top1_hits <= ev.total_tokens);
        ev.mean_bpb_q12
    };
    for (i, (a, b)) in held.iter().zip(&permuted).enumerate() {
        // Count target bytes independently, so equal learned-frequency weights
        // alone cannot hide a change of marginal distribution.
        let histogram = |p: &str| {
            let mut hist = [0u32; BYTE_VOCAB];
            for byte in p.bytes() { hist[byte as usize] += 1; }
            hist
        };
        assert_eq!(histogram(a), histogram(b));
        assert_eq!(factors(a), factors(b), "KT must have exactly the same likelihood on paired order controls");
        let a0 = score(&no_replay[0], a);
        let b0 = score(&no_replay[0], b);
        assert_eq!((a0, b0), (score(&far_after[0], a), score(&far_after[0], b)));
        let a1 = score(&replay[0], a);
        let b1 = score(&replay[0], b);
        eprintln!("pair {i}: model CE Q12 no-replay={a0}/{b0}, replay={a1}/{b1}; KT numerator factors {:?} over {denom} each", factors(a));
    }
}

#[path = "support/northlight_long_memory.rs"]
mod northlight_long_memory;

#[path = "support/northlight_acoustic_continuation.rs"]
mod northlight_acoustic_continuation;
