//! Actual checked ParAD imports and both emitted tape backends.
//! CPU execution + WGSL structural validation are mandatory. If
//! WRELA_CLOCK_TAPE_GPU=1, this same transcript also executes real WGSL
//! and fails if no physical adapter is available.

use std::path::Path;
use wrela_gpu::mind_gpu::{dispatch_2d_wg64, ParADGpuTrainer, ParADWasmRunner};
use wrela_gpu::{validate_wgsl_zero_float, GpuContext};
use wrela_tune::oracle::{Operation, OracleClient};

#[path = "support/parad_deltanet_forward.rs"]
mod deltanet_forward;
#[path = "support/parad_delta_read_credit.rs"]
mod delta_read_credit;
#[path = "support/parad_paid_reply_frame.rs"]
mod paid_reply_frame;

const SOURCE: &str = r#"
import "std/mind_trainer.Wrela" as MindTrainer;
import "std/byte_latent_mind.Wrela" as ByteLatentMind;
world ParADDialogueWorld {
  clock fast = @1x;
  index Agent = fin(8);
  field h[Agent] : i32 = 0 @mind;
  field u[Agent] : i32 = 16 @mind;
  dynamics policy @fast blanket(a) (locality: 0, rewind: none) {
    for a: Agent { shear h[a] += clamp(u[a], 0, 32767); }
  }
  probe loss_probe { reduce(+, 0, for a: Agent => h[a]); }
}
"#;

fn emitted_targets(cpu: &str, gpu: &str) -> (Vec<u8>, String) {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let oracle = root.join("spec/.lake/build/bin/wrela-oracle");
    let mut worker = OracleClient::discover(None)
        .or_else(|_| OracleClient::discover(Some(&oracle)))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let anchor = root.join("cartridges/showcase/EmbodiedFrontier.Wrela");
    let linked = worker.link_file(&anchor, SOURCE.as_bytes()).unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let mut inspect = |target| {
        let mode = format!("parad:{target}:Agent:loss_probe:4");
        let reply = worker.request(Operation::Inspect, &linked.artifact, &mode).unwrap();
        assert!(reply.accepted, "{}", reply.metadata);
        assert_eq!(reply.metadata["adMode"], "agentInternal");
        reply.artifact
    };
    (inspect(cpu), String::from_utf8(inspect(gpu)).unwrap())
}

fn emitted() -> (Vec<u8>, String) {
    emitted_targets("wasm", "wgsl")
}

#[derive(Default)]
struct Events {
    children: Vec<Vec<usize>>,
    consumers: Vec<Vec<usize>>,
    route: Vec<i32>,
    upper: Vec<i32>,
}

// Independent test oracle: chronological lists of real events, no batch
// capacity/address layout or reused production route helpers.
fn oracle(meta: &[i32]) -> Events {
    let mut events = Events::default();
    let mut current = Vec::new();
    let mut previous = None;
    let mut cold = true;
    for (i, &event) in meta.iter().enumerate() {
        if event & 256 != 0 {
            current.clear();
            previous = None;
            cold = true;
        }
        if event & 512 != 0 {
            events.route.push(-1);
            continue;
        }
        events.route.push(previous.map_or(-1, |ix: usize| ix as i32));
        if let Some(ix) = previous {
            events.consumers[ix].push(i);
        }
        current.push(i);
        if current.len() == 4 {
            previous = Some(events.children.len());
            events.children.push(std::mem::take(&mut current));
            events.consumers.push(Vec::new());
            events.upper.push(if cold { 256 } else { 0 });
            cold = false;
        }
    }
    events
}

#[test]
fn compiled_fixed_clock_tape_counts_only_real_events_and_transposes_actual_edges() {
    let (wasm, wgsl) = emitted();
    let audit = validate_wgsl_zero_float(&wgsl).unwrap();
    assert!(audit.zero_float_certified);
    assert!(audit.workgroup_shared_bytes <= 16_384);
    let mut cpu = ParADWasmRunner::new(&wasm).unwrap();
    let gpu = std::env::var("WRELA_CLOCK_TAPE_GPU").is_ok_and(|x| x == "1").then(|| {
        let ctx = GpuContext::acquire().expect("requested real WGSL execution needs a physical GPU");
        assert!(matches!(ctx.info.device_type.as_str(), "IntegratedGpu" | "DiscreteGpu"));
        ParADGpuTrainer::new(ctx, &wgsl).unwrap()
    });
    let mut run = |entry, cfg: [u32; 12], input: &[i32], aux: &[i32],
                   weights: Option<&[i32]>, words, lanes| {
        let w = format!("parad_{entry}");
        let g = format!("{entry}_main");
        assert!(audit.entry_points.contains(&g));
        let (got, _) = cpu.dispatch_compiled(&w, &cfg, input, aux, weights, None, words, 0).unwrap();
        if let Some(gpu) = &gpu {
            let (gx, gy) = dispatch_2d_wg64(lanes);
            let (device, _) =
                gpu.dispatch_compiled(&g, &cfg, input, aux, weights, None, words, 0, gx, gy).unwrap();
            assert_eq!(device, got, "{entry}");
        }
        got
    };
    const B: usize = 3;
    const D: usize = 3;
    for t in [1, 3, 4, 5, 11, 12, 17, 32, 64, 65, 129] {
        let rows = (0..B).flat_map(|b| (0..t).map(move |i| {
            if i == 0 { 256 }
            else if b == 1 && i % 19 == 18 { 768 }
            else if (b == 1 && i % 13 == 5) || (b == 2 && i > t * 3 / 5) { 512 }
            else if b == 1 && i % 23 == 8 { i as i32 | 256 }
            else { i as i32 }
        })).collect::<Vec<_>>();
        let refs: Vec<_> = rows.chunks_exact(t).map(oracle).collect();
        let u = refs.iter().map(|r| r.upper.len()).max().unwrap();
        let rec = 1 + 10 * t;
        let cfg = [D as u32, u as u32, B as u32, t as u32, 0, 0, 0, 0, 0, 0, 0, 2];
        let tape = run("clock_tape4_plan", cfg, &rows, &[], None, B * rec, B);
        for (batch, r) in refs.iter().enumerate() {
            let record = &tape[batch * rec..(batch + 1) * rec];
            let count = r.upper.len();
            assert_eq!(record[0], count as i32);
            assert_eq!(&record[1..1+t], r.route);
            assert_eq!(&record[1+t..1+t+count], r.upper);
            assert!(record[1+t+count..1+2*t].iter().all(|v| *v == 512));
            for (id, xs) in r.children.iter().enumerate() {
                assert_eq!(xs.len(), 4);
                assert_eq!(record[1+2*t+4*id..1+2*t+4*(id+1)], xs.iter().map(|i| *i as i32).collect::<Vec<_>>());
                let mut inv: Vec<_> = r.consumers[id].iter().map(|i| *i as i32).collect();
                inv.resize(4, -1);
                assert_eq!(record[1+6*t+4*id..1+6*t+4*(id+1)], inv);
            }
        }
        let xs: Vec<_> = (0..B*t*D).map(|i| (i % 23) as i32 * 100 - 900).collect();
        let us: Vec<_> = (0..B*u*D).map(|i| (i % 47) as i32 * 320 - 9999).collect();
        let pg: Vec<_> = (0..B*u*D).map(|i| (i % 31) as i32 * 16 - 240).collect();
        let gd: Vec<_> = (0..B*t*D).map(|i| (i % 19) as i32 * 16 - 112).collect();
        for (entry, input, width) in [
            ("clock_tape4_pool", &xs, u), ("clock_tape4_broadcast", &us, t),
            ("clock_tape4_pullback", &gd, u), ("clock_tape4_pool_pullback", &pg, t),
        ] {
            let n = B * width * D;
            if n == 0 { continue; } // actual zero events, no optimizer or dummy row
            let values = run(entry, cfg, input, &tape, None, n, n);
            for (batch, r) in refs.iter().enumerate() {
                for row in 0..width {
                    for d in 0..D {
                        let lower = |x: &[i32], i| x[(batch*t+i)*D+d];
                        let upper = |x: &[i32], i| x[(batch*u+i)*D+d];
                        let expected = match entry {
                            "clock_tape4_pool" => r.children.get(row).map_or(0, |group| {
                                (group.iter().map(|&i| lower(&xs,i)).sum::<i32>() / 4) >> 2
                            }),
                            "clock_tape4_broadcast" => {
                                let p = r.route[row];
                                if p < 0 { 0 } else { upper(&us,p as usize) >> 2 }
                            }
                            "clock_tape4_pullback" => r.consumers.get(row).map_or(0, |receivers| {
                                receivers.iter().map(|&i| lower(&gd,i)).sum::<i32>() >> 2
                            }),
                            _ => r.children.iter().position(|group| group.contains(&row))
                                .map_or(0, |i| (upper(&pg,i) / 4) >> 2),
                        };
                        assert_eq!(values[(batch*width+row)*D+d], expected, "{entry} {batch}:{row}:{d}");
                    }
                }
            }
        }
    }
    let malformed = [256, 0, 0, 0, 0, 1024, 0];
    let t = malformed.len();
    let bad = run("clock_tape4_plan", [0,0,1,t as u32,0,0,0,0,0,0,0,0],
        &malformed, &[], None, 1+10*t, 1);
    let mut empty = vec![-1; 1+10*t];
    empty[1+t..1+2*t].fill(512);
    // Even a bad word after a successful provisional commit leaves the
    // exact neutral descriptor, not partially usable routes.
    assert_eq!(bad, empty);
    let good = [256, 7, 0, 8, 0, 768, 5];
    let isolated = run("clock_tape4_plan", [0,0,1,t as u32,0,0,0,0,0,0,0,0],
        &good, &[], None, 1+10*t, 1);
    let pair: Vec<_> = malformed.into_iter().chain(good).collect();
    let mixed = run("clock_tape4_plan", [0,0,2,t as u32,0,0,0,0,0,0,0,0],
        &pair, &[], None, 2*(1+10*t), 2);
    assert_eq!(&mixed[..1+10*t], empty);
    assert_eq!(&mixed[1+10*t..], isolated);
    assert_eq!(isolated[0], 1);
    let cfg = [1,0,1,3,0,0,0,0,0,0,0,0];
    let weights: Option<&[i32]> = Some(&[16384]);
    assert_eq!(
        run("s4_fast_episode_fwd", cfg, &[400, 222, 100], &[256, 512, 0], weights, 3, 1),
        [200, 0, 150],
    );
    assert_eq!(
        run("s4_fast_episode_fwd", cfg, &[400, 222, 100], &[256, 768, 0], weights, 3, 1),
        [200, 0, 50],
    );
    // The padded cotangent is inert; a clear must cut even a nonzero future gradient.
    let keep = run("s4_fast_episode_bwd", cfg, &[400,222,100], &[256,512,0], weights, 6, 1);
    let clear = run("s4_fast_episode_bwd", cfg, &[400,222,100], &[256,768,0], weights, 6, 1);
    assert_eq!([keep[1], keep[4], clear[1], clear[4]], [0; 4]);
    assert_eq!(keep[0], 225);
    assert_eq!(clear[0], 200);
}
