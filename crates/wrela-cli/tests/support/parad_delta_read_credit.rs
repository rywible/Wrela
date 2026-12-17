//! Actual checked artifact transports only. All finite differences use
// a separately executed perturbed forward, not a clone of model math.
use wrela_gpu::mind_gpu::{
    ParADGpuTrainer, ParADWasmRunner, WrelaComputeBackend, dispatch_2d_wg64,
};
use wrela_gpu::{GpuContext, validate_wgsl_zero_float};
const RK: usize = 32;
const REC: usize = 544;
#[derive(Clone)]
struct Frame {
    b: usize,
    t: usize,
    qkv: Vec<i32>,
    meta: Vec<i32>,
}
impl Frame {
    fn zeros(b: usize, t: usize) -> Self {
        Self {
            b,
            t,
            qkv: vec![0; 3 * b * t * RK],
            meta: vec![0; b * t],
        }
    }
    fn put(&mut self, plane: usize, b: usize, t: usize, c: usize, val: i32) {
        self.qkv[(plane * self.b * self.t + b * self.t + t) * RK + c] = val;
    }
    fn add_query(&mut self, b: usize, t: usize, c: usize, add: i32) {
        self.qkv[(b * self.t + t) * RK + c] += add;
    }
    fn run(&self, v: &mut WrelaComputeBackend, tape: bool) -> (Vec<i32>, Vec<i32>) {
        let total = self.b * self.t;
        let header = [
            32,
            0,
            self.b as u32,
            self.t as u32,
            (total * 96) as u32,
            total as u32,
            (total * REC) as u32,
            (total * RK) as u32,
            0,
            0,
            0,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(self.b * RK);
        v.dispatch(
            if tape {
                "deltanet_episode_read_tape_main"
            } else {
                "deltanet_episode_fwd_main"
            },
            if tape {
                "parad_deltanet_episode_read_tape"
            } else {
                "parad_deltanet_episode_fwd"
            },
            &header,
            &self.qkv,
            &self.meta,
            None,
            None,
            total * RK,
            if tape { total * REC } else { 0 },
            gx,
            gy,
        )
        .unwrap()
    }
    fn pull(&self, v: &mut WrelaComputeBackend, tape: &[i32], dy: &[i32]) -> Vec<i32> {
        let total = self.b * self.t;
        let hdr = [
            32,
            0,
            self.b as u32,
            self.t as u32,
            (total * RK) as u32,
            0,
            (total * REC) as u32,
            (total * RK) as u32,
            0,
            0,
            0,
            0,
        ];
        let (gx, gy) = dispatch_2d_wg64(total * RK);
        v.dispatch(
            "deltanet_episode_read_pull_main",
            "parad_deltanet_episode_read_pull",
            &hdr,
            dy,
            &[],
            Some(tape),
            None,
            total * RK,
            0,
            gx,
            gy,
        )
        .unwrap()
        .0
    }
}

fn structure() -> Frame {
    let mut f = Frame::zeros(2, 5);
    f.meta[0] = 0x100;
    f.meta[3] = 0x100;
    f.meta[5] = 0x100;
    for (i, sgn) in [(0, 1i32), (1, -1)] {
        f.put(1, i, 0, 0, 4096);
        f.put(1, i, 0, 1, -8192);
        f.put(2, i, 0, 0, 8192 * sgn);
        f.put(2, i, 0, 1, -4096 * sgn);
        f.put(0, i, 1, 0, 4096);
        f.put(0, i, 2, 0, 16384);
        f.put(0, i, 2, 1, if i == 0 { -8379 } else { -8378 });
        f.put(1, i, 3, 0, 4096);
        f.put(1, i, 3, 1, -8192);
        f.put(2, i, 3, 0, 8192 * sgn);
        f.put(2, i, 3, 1, -4096 * sgn);
        f.put(0, i, 3, 0, 4096);
        f.put(0, i, 4, 0, 4096);
    }
    f
}
fn algebra(v: &mut WrelaComputeBackend) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let f = structure();
    let y0 = f.run(v, false).0;
    let (y, tape) = f.run(v, true);
    assert_eq!(y, y0);
    let mut dy = vec![0; f.b * f.t * RK];
    dy[RK] = 4096;
    dy[RK + 1] = -8192;
    dy[2 * RK] = 4096; // true exactly positive clipped boundary: gate is zero.
    dy[3 * RK] = 4096; // true fresh reset: no old pre-write state.
    dy[4 * RK] = 4096; // post-reset row sees its own new episode.
    dy[6 * RK] = 4096;
    dy[6 * RK + 1] = -8192;
    dy[7 * RK] = -8192; // opposite negative knot.
    let dq = f.pull(v, &tape, &dy);
    assert_eq!(&y[RK..RK + 2], &[2048, -1024]);
    assert_eq!(&dq[RK..RK + 2], &[4096, -8192]);
    assert_eq!(y[2 * RK], 16384);
    assert_eq!(y[7 * RK], -16384);
    assert_eq!(tape[2 * REC + 512], 16384);
    assert_eq!(tape[7 * REC + 512], -16384);
    assert!(dq[2 * RK..4 * RK].iter().all(|&x| x == 0));
    assert!(dq[7 * RK..8 * RK].iter().all(|&x| x == 0));
    assert_eq!(y[4 * RK], 2048);
    assert_eq!(dq[4 * RK], 2048);
    let score = |frame: &[i32]| {
        frame
            .iter()
            .zip(&dy)
            .map(|(&a, &b)| a as i64 * b as i64)
            .sum::<i64>()
    };
    let initial = score(&y);
    for (owner, row) in [(0, 1), (0, 3), (0, 4), (1, 1)] {
        for step in [4096, -4096] {
            for inc in [0, 1, 2, 7, 31] {
                let mut p = f.clone();
                p.add_query(owner, row, inc, step);
                let perturbed = p.run(v, false).0;
                let pos = (owner * f.t + row) * RK;
                assert_eq!(&perturbed[..pos], &y[..pos]);
                assert_eq!(
                    &perturbed[pos + RK..],
                    &y[pos + RK..],
                    "changing a query affected a different row"
                );
                assert_eq!(
                    score(&perturbed) - initial,
                    dq[pos + inc] as i64 * step as i64
                );
            }
        }
    }
    let mut p = f.clone();
    p.add_query(0, 2, 0, -4096);
    assert_ne!(
        p.run(v, false).0[2 * RK],
        y[2 * RK],
        "knot has real one-sided growth; chosen seam is zero"
    );
    let mut p = f.clone();
    p.add_query(0, 2, 0, 4096);
    assert_eq!(
        p.run(v, false).0[2 * RK],
        y[2 * RK],
        "at upper rail outward direction is flat"
    );
    let mut alt = f.clone();
    alt.put(2, 0, 0, 0, -12288);
    let (ys, ts) = alt.run(v, true);
    assert_ne!(&ys[RK..2 * RK], &y[RK..2 * RK]);
    assert_eq!(
        &ys[3 * RK..],
        &y[3 * RK..],
        "true reset excludes older episodes"
    );
    assert_eq!(&ts[3 * REC..], &tape[3 * REC..]);
    let mut foreign = tape.clone();
    let (lo, hi) = foreign.split_at_mut(f.t * REC);
    lo.swap_with_slice(hi);
    let dr = f.pull(v, &foreign, &dy);
    assert_ne!(
        dr, dq,
        "different owner tape must not be passed by a production bridge"
    );
    (y, tape, dq)
}

fn dense_fixture(
    v: &mut WrelaComputeBackend,
    b: usize,
    t: usize,
) -> (Vec<i32>, Vec<i32>, Vec<i32>) {
    let mut f = Frame::zeros(b, t);
    f.qkv.iter_mut().enumerate().for_each(|(n, x)| {
        *x = (((n as u32).wrapping_mul(31873) ^ ((n / RK) as u32).wrapping_mul(54019)) % 32769)
            as i32
            - 16384
    });
    for a in 0..b {
        for r in 0..t {
            f.meta[a * t + r] = ((a * 101 + r * 37) & 255) as i32
                | if r == 0 || r == 7 || r == 64 { 256 } else { 0 };
        }
    }
    let (out, tape) = f.run(v, true);
    assert_eq!(out, f.run(v, false).0);
    let grad: Vec<_> = (0..b * t * RK)
        .map(|i| {
            if i % 17 == 0 {
                -16384
            } else {
                (((i * 367) % 32769) as i32) - 16384
            }
        })
        .collect();
    let pull = f.pull(v, &tape, &grad);
    assert!(pull.iter().any(|&x| x != 0));
    for row in 0..b * t {
        if f.meta[row] & 256 != 0 {
            assert!(pull[row * RK..(row + 1) * RK].iter().all(|&x| x == 0));
        }
    }
    (out, tape, pull)
}
fn malformed_count(v: &mut WrelaComputeBackend) {
    let header = [32, 0, 1, 1, 96, 1, 543, 32, 0, 0, 0, 0];
    let existing_tape = [123i32; 544];
    let stale_scratch = [971i32; 32];
    // This worker has already executed the real forward/adjoint tests.
    // Do not interpret prior output or a decline as another observation.
    let denied = v.dispatch(
        "deltanet_episode_read_tape_main",
        "parad_deltanet_episode_read_tape",
        &header,
        &[0i32; 96],
        &[0],
        Some(&existing_tape),
        Some(&stale_scratch),
        32,
        544,
        1,
        1,
    );
    if v.is_gpu() {
        // WGSL returns before writes; the returned storage is still stale.
        let (out, tape) = denied.unwrap();
        assert_eq!(out, stale_scratch);
        assert_eq!(tape, existing_tape);
    } else {
        // Wasm denies with a nonzero result and the runner returns no arrays.
        assert!(denied.unwrap_err().to_string().contains("non-zero return"));
    }
    // A matched, accepted call on the same worker must replace old scratch.
    let (out, tape) = structure().run(v, true);
    assert_eq!(out[RK], 2048);
    assert_eq!(tape[2 * REC + 512], 16384);
}

fn clip_gate(backend: &mut WrelaComputeBackend) -> Vec<i32> {
    let cfg = [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4096, 0];
    backend
        .dispatch(
            "deltanet_clip_credit_main",
            "parad_deltanet_clip_credit",
            &cfg,
            &[37, -52, 55, 73],
            &[-4096, 4096, -4095, 4095],
            None,
            None,
            4,
            0,
            1,
            1,
        )
        .unwrap()
        .0
}

#[test]
fn checked_delta_query_credit_matches_finite_read_and_preserves_the_actual_learner() {
    let (ordinary_wasm, _) = super::emitted();
    let (wasm, wgsl) = super::emitted_targets("wasm-delta-read-credit", "wgsl-delta-read-credit");
    assert!(
        validate_wgsl_zero_float(&wgsl)
            .unwrap()
            .zero_float_certified
    );
    let mut cpu = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
    let mut ordinary = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&ordinary_wasm).unwrap());
    let exact = algebra(&mut cpu);
    assert_eq!(structure().run(&mut ordinary, false).0, exact.0);
    malformed_count(&mut cpu);
    let shapes = [(1, 9), (1, 129), (4, 154)];
    let answers: Vec<_> = shapes
        .iter()
        .map(|&(b, t)| dense_fixture(&mut cpu, b, t))
        .collect();
    assert_eq!(clip_gate(&mut cpu), [0, 0, 55, 73]);
    let frozen = exercise_bridge(&mut ordinary, &mut cpu);
    // The common clock gate requires actual hardware. The existing
    // Delta WGSL gate also accepts a software adapter for differential tests.
    let hardware = std::env::var("WRELA_CLOCK_TAPE_GPU").is_ok_and(|v| v == "1");
    if hardware || std::env::var("WRELA_DELTANET_WGSL").is_ok_and(|v| v == "1") {
        let ctx = GpuContext::acquire().expect("requested Delta WGSL execution needs an adapter");
        if hardware {
            assert!(matches!(
                ctx.info.device_type.as_str(),
                "IntegratedGpu" | "DiscreteGpu"
            ));
        }
        eprintln!(
            "Delta read-credit adapter: {} {} {}",
            ctx.info.name, ctx.info.backend, ctx.info.device_type
        );
        let mut gpu = WrelaComputeBackend::Gpu(ParADGpuTrainer::new(ctx, &wgsl).unwrap());
        assert_eq!(algebra(&mut gpu), exact);
        malformed_count(&mut gpu);
        for ((b, t), expected) in shapes.into_iter().zip(answers) {
            assert_eq!(dense_fixture(&mut gpu, b, t), expected);
        }
        assert_eq!(clip_gate(&mut gpu), [0, 0, 55, 73]);
    }
    assert!(frozen.nonzero_preprojection_dx > 0);
}
fn exercise_bridge(
    ordinary: &mut WrelaComputeBackend,
    diagnostic: &mut WrelaComputeBackend,
) -> wrela_gpu::mind_gpu::DeltaQueryCreditObservation {
    use wrela_gpu::mind_gpu::{
        WrelaTrunkMomenta, observe_compiled_delta_query_credit, run_compiled_mup_sleep_step,
    };
    use wrela_host::wmind04_io::{Wmind04Config, encode_wmind04_slabs, init_wmind04_tabula_rasa};
    // Deterministic software fixture, not a claim of lived-world learning.
    let mut model = init_wmind04_tabula_rasa(0, "dq", Wmind04Config::scale_default(718, 2048));
    let mut mom = WrelaTrunkMomenta::zeros_for(&model);
    let token: Vec<_> = (0..13)
        .map(|i| ((i * 53) % 173 + 7) | if i == 0 || i == 7 { 256 } else { 0 })
        .collect();
    let target: Vec<_> = (0..13)
        .map(|i| if i == 0 { 97 } else { (i * 41) % 173 + 5 })
        .collect();
    run_compiled_mup_sleep_step(ordinary, &mut model, &mut mom, &token, &target, 1, 13, 1024)
        .unwrap();
    let packed = encode_wmind04_slabs(&model);
    assert!(
        observe_compiled_delta_query_credit(ordinary, &model, &token, &target, 1, 13).is_err(),
        "ordinary artifact cannot silently activate the diagnostic"
    );
    let r =
        observe_compiled_delta_query_credit(diagnostic, &model, &token, &target, 1, 13).unwrap();
    assert_eq!(packed, encode_wmind04_slabs(&model));
    assert_eq!(r.rows, 13);
    assert!(r.nonzero_receiving_dy > 0 && r.nonzero_query_dq > 0 && r.nonzero_preprojection_dx > 0);
    r
}
