use super::emitted;
use wrela_gpu::mind_gpu::{
    ParADGpuTrainer, ParADWasmRunner, WrelaComputeBackend, verify_compiled_paid_reply_profile,
};
use wrela_gpu::{GpuContext, validate_wgsl_zero_float};

#[test]
fn checked_paid_reply_budget_counts_exact_origin_rows() {
    let (wasm, wgsl) = emitted();
    let audit = validate_wgsl_zero_float(&wgsl).unwrap();
    assert!(audit.zero_float_certified);
    assert!(
        audit
            .entry_points
            .iter()
            .any(|x| x == "paid_reply_frame_plan_main")
    );
    let mut backend = WrelaComputeBackend::Wasm(ParADWasmRunner::new(&wasm).unwrap());
    verify_compiled_paid_reply_profile(&mut backend).unwrap();
    let WrelaComputeBackend::Wasm(mut cpu) = backend else { unreachable!() };
    let gpu = std::env::var("WRELA_PAID_FRAME_WGSL")
        .is_ok_and(|x| x == "1")
        .then(|| {
            let ctx = GpuContext::acquire().expect("explicitly required actual WGSL adapter");
            eprintln!(
                "paid frame {} / {} / {}",
                ctx.info.name, ctx.info.backend, ctx.info.device_type
            );
            ParADGpuTrainer::new(ctx, &wgsl).unwrap()
        });
    let mut check = |input: [i32; 3], expected: [i32; 8], compare_gpu: bool| {
        let (out, _) = cpu
            .dispatch_compiled(
                "parad_paid_reply_frame_plan",
                &[0; 12],
                &input,
                &[0],
                None,
                None,
                8,
                0,
            )
            .unwrap();
        assert_eq!(out, expected, "{input:?}");
        if let Some(gpu) = gpu.as_ref().filter(|_| compare_gpu) {
            let (device, _) = gpu
                .dispatch_compiled(
                    "paid_reply_frame_plan_main",
                    &[0; 12],
                    &input,
                    &[0],
                    None,
                    None,
                    8,
                    0,
                    1,
                    1,
                )
                .unwrap();
            assert_eq!(device, expected, "{input:?}");
        }
    };
    // Exhaust the admitted domain, using an independent explicit sum
    // rather than the source's closed form. WGSL checks the edges.
    for p in 1..=128 {
        for c in 1..=24 {
            for b in 1..=4 {
                let start = p + 2;
                let rank = start + c;
                let decode = b * (0..c).map(|i| (start + i).max(8)).sum::<i32>();
                let compare_gpu = (p == 1 || p == 6 || p == 127 || p == 128)
                    && (c == 1 || c == 24)
                    && (b == 1 || b == 4);
                check(
                    [p, c, b],
                    [1, start, rank.max(8), decode, b * rank, p, c, b],
                    compare_gpu,
                );
            }
        }
    }
    for input in [
        [0, 24, 4],
        [129, 24, 4],
        [128, 0, 4],
        [128, 25, 4],
        [128, 24, 0],
        [128, 24, 5],
        [i32::MIN, 24, 4],
        [128, i32::MAX, 4],
    ] {
        check(input, [0; 8], true);
    }
}
