use super::{SOURCE, emitted};
use std::path::{Path, PathBuf};
use wrela_gpu::mind_gpu::{ParADGpuTrainer, ParADWasmRunner, dispatch_2d_wg64};
use wrela_gpu::{GpuContext, validate_wgsl_zero_float};
use wrela_tune::oracle::{Operation, OracleClient};

const K: usize = 32;

struct SourceFixture(PathBuf);

impl Drop for SourceFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn experiment(source_patch: impl FnOnce(String) -> String) -> SourceFixture {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../cartridges/std");
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!("wrela-deltanet-{}-{now}", std::process::id()));
    std::fs::create_dir(&tmp).unwrap();
    let dir = SourceFixture(tmp);
    let std_dir = dir.0.join("std");
    std::fs::create_dir(&std_dir).unwrap();
    for source in ["byte_latent_mind.Wrela", "pred_lang.Wrela"] {
        std::fs::copy(root.join(source), std_dir.join(source)).unwrap();
    }
    let name = "mind_trainer.Wrela";
    let original = std::fs::read_to_string(root.join(name)).unwrap();
    let edited = source_patch(original.clone());
    assert_ne!(original, edited, "must really alter the linked source");
    std::fs::write(std_dir.join(name), edited).unwrap();
    std::fs::write(dir.0.join("Probe.Wrela"), SOURCE).unwrap();
    dir
}

fn compile(f: &SourceFixture, expect_missing: bool) -> Option<(Vec<u8>, String)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let oracle = root.join("spec/.lake/build/bin/wrela-oracle");
    let mut worker = OracleClient::discover(None)
        .or_else(|_| OracleClient::discover(Some(&oracle)))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let linked = worker
        .link_file(&f.0.join("Probe.Wrela"), SOURCE.as_bytes())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let mut artifacts = Vec::new();
    for target in ["wasm", "wgsl"] {
        let mode = format!("parad:{target}:Agent:loss_probe:4");
        let reply = worker
            .request(Operation::Inspect, &linked.artifact, &mode)
            .unwrap();
        if expect_missing {
            assert!(!reply.accepted, "{target} accepted an unbound DeltaNet law");
            assert!(
                reply
                    .metadata
                    .to_string()
                    .contains("deltanet_episode_write")
            );
        } else {
            assert!(reply.accepted, "{target}: {}", reply.metadata);
            assert_eq!(reply.metadata["adMode"], "agentInternal");
            artifacts.push(reply.artifact);
        }
    }
    if expect_missing {
        None
    } else {
        let [wasm, wgsl] = <[Vec<u8>; 2]>::try_from(artifacts).unwrap();
        Some((wasm, String::from_utf8(wgsl).unwrap()))
    }
}

#[test]
fn compiled_deltanet_reads_before_writing_and_uses_checked_row_law() {
    let (wasm, wgsl) = emitted();
    // Apply an intentionally wrong but still typed policy to the exact
    // same standard source. Inspect the runtime output, not a source hash.
    let changed = experiment(|src| {
        src.replacen(" * 32400) >> 15", " * 0) >> 15", 1).replacen(
            "deltanet_episode_write_shift() -> i32 { 14 }",
            "deltanet_episode_write_shift() -> i32 { 15 }",
            1,
        )
    });
    let (mutant_wasm, mutant_wgsl) = compile(&changed, false).unwrap();
    let missing = experiment(|src| {
        src.replacen(
            "step deltanet_episode_write(",
            "step unused_episode_write(",
            1,
        )
    });
    assert!(compile(&missing, true).is_none());

    let b = 4usize;
    let t = 4usize;
    let mut qkv = vec![0i32; 3 * b * t * K];
    let mut meta = vec![0; b * t];
    for row in 0..b {
        meta[row * t] = 256;
        for i in 0..t {
            qkv[(row * t + i) * K] = 4096;
        }
        qkv[(b * t + row * t) * K] = 4096;
        qkv[(2 * b * t + row * t) * K] = [8192, 8192, -5, 0][row];
    }
    meta[t + 1] = 256; // same pulse, but a cold reset before any read
    let cfg = [32, 0, b as u32, t as u32, 0, 0, 0, 0, 0, 0, 0, 0];
    let n = b * t * K;
    for (label, wasm, wgsl, expected) in [
        (
            "original",
            wasm,
            wgsl,
            [[0, 2048, 2025, 2002], [0; 4], [0, -2, -2, -2], [0; 4]],
        ),
        (
            "half write / no decay mutant",
            mutant_wasm,
            mutant_wgsl,
            [[0, 1024, 0, 0], [0; 4], [0, -1, 0, 0], [0; 4]],
        ),
    ] {
        let audit = validate_wgsl_zero_float(&wgsl).unwrap();
        assert!(audit.zero_float_certified);
        let mut cpu = ParADWasmRunner::new(&wasm).unwrap();
        let (out, _) = cpu
            .dispatch_compiled(
                "parad_deltanet_episode_fwd",
                &cfg,
                &qkv,
                &meta,
                None,
                None,
                n,
                0,
            )
            .unwrap();
        for (p, expected) in expected.into_iter().flatten().enumerate() {
            assert_eq!(out[p * K], expected, "{label} at row {p}");
            assert!(out[p * K + 1..p * K + K].iter().all(|&x| x == 0));
        }
        if std::env::var("WRELA_DELTANET_WGSL").is_ok_and(|v| v == "1") {
            let ctx = GpuContext::acquire().expect("required actual WGSL adapter");
            eprintln!(
                "DeltaNet {} / {} / {}",
                ctx.info.name, ctx.info.backend, ctx.info.device_type
            );
            let dev = ParADGpuTrainer::new(ctx, &wgsl).unwrap();
            let (gx, gy) = dispatch_2d_wg64(b * K);
            let (gpu, _) = dev
                .dispatch_compiled(
                    "deltanet_episode_fwd_main",
                    &cfg,
                    &qkv,
                    &meta,
                    None,
                    None,
                    n,
                    0,
                    gx,
                    gy,
                )
                .unwrap();
            assert_eq!(gpu, out, "{label}");
        }
    }
}
