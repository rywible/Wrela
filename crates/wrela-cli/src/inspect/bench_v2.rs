//! Isolated V2 four-mode execution benchmark (`wasm-scalar`, `wasm` SIMD,
//! `wgsl` Metal untiled, `sram` Metal K-step SRAM) with zero per-tick Lean
//! verification inside the timed window and fail-closed bit-exact parity.
use super::{CartridgeManifest, GpuContext, OracleClient, Operation, World, WrelaGpuSession, WrelaHost};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;
use wrela_host::fnv1a_64;

fn median_u64(values: &[u64]) -> u64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let n = sorted.len();
    if n == 0 {
        0
    } else if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2
    }
}

fn ratio(numerator: f64, denominator: f64) -> Value {
    if denominator <= 0.0 {
        Value::Null
    } else {
        json!(((numerator / denominator) * 1000.0).round() / 1000.0)
    }
}

fn hash_frame(state: &[u8], input: &[u8], output: &[u8]) -> u64 {
    let mut combined = Vec::with_capacity(state.len() + input.len() + output.len());
    combined.extend_from_slice(state);
    combined.extend_from_slice(input);
    combined.extend_from_slice(output);
    fnv1a_64(&combined)
}

fn verify_frame_parity(
    target: &str,
    manifest: &CartridgeManifest,
    steps: u32,
    actual: (&[u8], &[u8], &[u8]),
    reference: (&[u8], &[u8], &[u8]),
) -> Result<(), String> {
    for (segment, got, exp) in [
        ("state", actual.0, reference.0),
        ("input", actual.1, reference.1),
        ("output", actual.2, reference.2),
    ] {
        super::replicas::compare_segment(manifest, target, steps, segment, got, exp)?;
    }
    Ok(())
}

/// Compile once and benchmark pure execution across scalar Wasm, v128 SIMD
/// Wasm, untiled Metal WGSL, and (when available) K=2 SRAM Metal WGSL.
pub fn bench_v2(
    path: &Path,
    oracle: Option<&Path>,
    ticks: u32,
    warmup: u32,
    repeats: u32,
) -> Result<Value, Box<dyn std::error::Error>> {
    if ticks == 0 {
        return Err("--ticks must be >= 1".into());
    }
    if repeats == 0 {
        return Err("--repeats must be >= 1".into());
    }

    let mut worker = OracleClient::discover(oracle)?.spawn_worker()?;
    let (linked, _link_inputs) = worker.link_snapshot(path, &std::fs::read(path)?, |_, _| {})?;
    if !linked.accepted || linked.artifact.is_empty() {
        return Err(format!("cannot link world: {}", linked.metadata).into());
    }
    let src = &linked.artifact;

    let t_abi = Instant::now();
    let abi = worker.request(Operation::Inspect, src, "abi")?;
    let abi_compile_us = t_abi.elapsed().as_micros() as u64;
    if !abi.accepted {
        return Err(format!("abi inspect failed: {}", abi.metadata).into());
    }

    let t_scalar = Instant::now();
    let wasm_scalar = worker.request(Operation::Inspect, src, "wasm-scalar")?;
    let scalar_compile_us = t_scalar.elapsed().as_micros() as u64;
    if !wasm_scalar.accepted || wasm_scalar.artifact.is_empty() {
        return Err(format!("wasm-scalar compile failed: {}", wasm_scalar.metadata).into());
    }
    let scalar_simd_loops = wasm_scalar.metadata["simdLoops"].as_u64().unwrap_or(u64::MAX);
    if scalar_simd_loops != 0 {
        return Err(format!(
            "wasm-scalar positive control violated: expected simdLoops=0, got {scalar_simd_loops}"
        )
        .into());
    }

    let t_simd = Instant::now();
    let wasm_simd = worker.request(Operation::Inspect, src, "wasm")?;
    let simd_compile_us = t_simd.elapsed().as_micros() as u64;
    if !wasm_simd.accepted || wasm_simd.artifact.is_empty() {
        return Err(format!("wasm SIMD compile failed: {}", wasm_simd.metadata).into());
    }
    let simd_loops = wasm_simd.metadata["simdLoops"].as_u64().unwrap_or(0);

    let t_wgsl = Instant::now();
    let wgsl = worker.request(Operation::Inspect, src, "wgsl")?;
    let wgsl_compile_us = t_wgsl.elapsed().as_micros() as u64;
    if !wgsl.accepted || wgsl.artifact.is_empty() {
        return Err(format!("wgsl compile failed: {}", wgsl.metadata).into());
    }
    let wgsl_src = std::str::from_utf8(&wgsl.artifact)?;
    wrela_gpu::validate_wgsl_zero_float(wgsl_src)?;

    let t_sram = Instant::now();
    let sram_reply = worker.request(Operation::Inspect, src, "sram")?;
    let sram_compile_us = t_sram.elapsed().as_micros() as u64;
    let (sram, sram_reason) = if sram_reply.accepted
        && !sram_reply.artifact.is_empty()
        && sram_reply.metadata["stepsPerDispatch"] == 2
    {
        if ticks % 2 != 0 {
            return Err(format!(
                "world supports K=2 SRAM pairing; use an even --ticks value (got {ticks})"
            )
            .into());
        }
        let sram_src = std::str::from_utf8(&sram_reply.artifact)?;
        wrela_gpu::validate_wgsl_zero_float(sram_src)?;
        (Some(sram_reply), Value::Null)
    } else {
        (None, sram_reply.metadata)
    };

    // Load initial persistent segments once, then release the Lean worker
    // before entering any timed execution loop.
    let (init_state, init_input, init_output, manifest) = {
        let world = World::load(&mut worker, src)?;
        (
            world.state().to_vec(),
            world.input().to_vec(),
            world.output().to_vec(),
            CartridgeManifest::parse(&abi.metadata)?,
        )
    };
    drop(worker);

    let init_hash = hash_frame(&init_state, &init_input, &init_output);
    let host_layout = manifest.layout().into();

    // 1. Wasmtime scalar setup + benchmark.
    let t_scalar_setup = Instant::now();
    let mut cpu_scalar = WrelaHost::with_layout(host_layout)?.instantiate_cartridge(
        &wasm_scalar.artifact,
        &wasm_scalar.metadata,
        CartridgeManifest::parse(&abi.metadata)?,
    )?;
    let scalar_setup_us = t_scalar_setup.elapsed().as_micros() as u64;

    if warmup > 0 {
        cpu_scalar.state_mut().copy_from_slice(&init_state);
        cpu_scalar.input_mut().copy_from_slice(&init_input);
        cpu_scalar.output_mut().copy_from_slice(&init_output);
        for _ in 0..warmup {
            cpu_scalar.step_v2(u64::MAX)?;
        }
    }
    let mut scalar_samples_us = Vec::with_capacity(repeats as usize);
    for _ in 0..repeats {
        cpu_scalar.state_mut().copy_from_slice(&init_state);
        cpu_scalar.input_mut().copy_from_slice(&init_input);
        cpu_scalar.output_mut().copy_from_slice(&init_output);
        let t0 = Instant::now();
        for _ in 0..ticks {
            cpu_scalar.step_v2(u64::MAX)?;
        }
        scalar_samples_us.push(t0.elapsed().as_micros() as u64);
    }
    let ref_state = cpu_scalar.state().to_vec();
    let ref_input = cpu_scalar.input().to_vec();
    let ref_output = cpu_scalar.output().to_vec();
    let ref_hash = hash_frame(&ref_state, &ref_input, &ref_output);
    let scalar_mem_bytes = cpu_scalar.memory_bytes();

    // 2. Wasmtime v128 SIMD setup + benchmark.
    let t_simd_setup = Instant::now();
    let mut cpu_simd = WrelaHost::with_layout(host_layout)?.instantiate_cartridge(
        &wasm_simd.artifact,
        &wasm_simd.metadata,
        CartridgeManifest::parse(&abi.metadata)?,
    )?;
    let simd_setup_us = t_simd_setup.elapsed().as_micros() as u64;

    if warmup > 0 {
        cpu_simd.state_mut().copy_from_slice(&init_state);
        cpu_simd.input_mut().copy_from_slice(&init_input);
        cpu_simd.output_mut().copy_from_slice(&init_output);
        for _ in 0..warmup {
            cpu_simd.step_v2(u64::MAX)?;
        }
    }
    let mut simd_samples_us = Vec::with_capacity(repeats as usize);
    for _ in 0..repeats {
        cpu_simd.state_mut().copy_from_slice(&init_state);
        cpu_simd.input_mut().copy_from_slice(&init_input);
        cpu_simd.output_mut().copy_from_slice(&init_output);
        let t0 = Instant::now();
        for _ in 0..ticks {
            cpu_simd.step_v2(u64::MAX)?;
        }
        simd_samples_us.push(t0.elapsed().as_micros() as u64);
    }
    verify_frame_parity(
        "wasm-simd",
        &manifest,
        ticks,
        (cpu_simd.state(), cpu_simd.input(), cpu_simd.output()),
        (&ref_state, &ref_input, &ref_output),
    )?;
    let simd_hash = hash_frame(cpu_simd.state(), cpu_simd.input(), cpu_simd.output());
    let simd_mem_bytes = cpu_simd.memory_bytes();

    // 3. Physical GPU setup (Metal / Vulkan / DX12).
    let ctx = GpuContext::acquire()?;
    if !matches!(
        ctx.info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    ) {
        return Err(format!("physical GPU required, got {:?}", ctx.info).into());
    }

    let t_gpu_setup = Instant::now();
    let mut gpu = WrelaGpuSession::new_with_cache(
        ctx.clone(),
        wgsl_src,
        &wgsl.metadata,
        CartridgeManifest::parse(&abi.metadata)?,
        None,
    )?;
    let gpu_setup_us = t_gpu_setup.elapsed().as_micros() as u64;

    if warmup > 0 {
        gpu.write_frame(&init_state, &init_input, &init_output)?;
        ctx.queue.submit(std::iter::empty());
        gpu.wait();
        gpu.run(warmup);
        gpu.wait();
    }
    let mut gpu_compute_samples_us = Vec::with_capacity(repeats as usize);
    let mut gpu_readback_samples_us = Vec::with_capacity(repeats as usize);
    let mut last_gpu_frame = None;
    for _ in 0..repeats {
        gpu.write_frame(&init_state, &init_input, &init_output)?;
        ctx.queue.submit(std::iter::empty());
        gpu.wait();
        let t0 = Instant::now();
        gpu.run(ticks);
        gpu.wait();
        gpu_compute_samples_us.push(t0.elapsed().as_micros() as u64);
        let t_rb = Instant::now();
        let frame = gpu.read_frame()?;
        gpu_readback_samples_us.push(t_rb.elapsed().as_micros() as u64);
        last_gpu_frame = Some(frame);
    }
    let gpu_frame = last_gpu_frame.ok_or("missing GPU frame")?;
    verify_frame_parity(
        "metal-untiled",
        &manifest,
        ticks,
        (gpu_frame.state(), gpu_frame.input(), gpu_frame.output()),
        (&ref_state, &ref_input, &ref_output),
    )?;
    let gpu_hash = hash_frame(gpu_frame.state(), gpu_frame.input(), gpu_frame.output());

    // 4. Optional paired K=2 SRAM GPU setup + benchmark.
    let sram_report = if let Some(ref sram_art) = sram {
        let sram_src = std::str::from_utf8(&sram_art.artifact)?;
        let t_sram_setup = Instant::now();
        let mut sram_session = WrelaGpuSession::new_with_cache(
            ctx.clone(),
            sram_src,
            &sram_art.metadata,
            CartridgeManifest::parse(&abi.metadata)?,
            None,
        )?;
        let sram_setup_us = t_sram_setup.elapsed().as_micros() as u64;

        let warmup_pairs = warmup / 2;
        if warmup_pairs > 0 {
            sram_session.write_frame(&init_state, &init_input, &init_output)?;
            ctx.queue.submit(std::iter::empty());
            sram_session.wait();
            sram_session.run(warmup_pairs);
            sram_session.wait();
        }
        let pairs = ticks / 2;
        let mut sram_compute_samples_us = Vec::with_capacity(repeats as usize);
        let mut sram_readback_samples_us = Vec::with_capacity(repeats as usize);
        let mut last_sram_frame = None;
        for _ in 0..repeats {
            sram_session.write_frame(&init_state, &init_input, &init_output)?;
            ctx.queue.submit(std::iter::empty());
            sram_session.wait();
            let t0 = Instant::now();
            sram_session.run(pairs);
            sram_session.wait();
            sram_compute_samples_us.push(t0.elapsed().as_micros() as u64);
            let t_rb = Instant::now();
            let frame = sram_session.read_frame()?;
            sram_readback_samples_us.push(t_rb.elapsed().as_micros() as u64);
            last_sram_frame = Some(frame);
        }
        let sram_frame = last_sram_frame.ok_or("missing SRAM frame")?;
        verify_frame_parity(
            "metal-sram",
            &manifest,
            ticks,
            (sram_frame.state(), sram_frame.input(), sram_frame.output()),
            (&ref_state, &ref_input, &ref_output),
        )?;
        let sram_hash = hash_frame(sram_frame.state(), sram_frame.input(), sram_frame.output());
        let compute_med = median_u64(&sram_compute_samples_us);
        let readback_med = median_u64(&sram_readback_samples_us);
        let e2e_med = compute_med + readback_med;
        let shared_pass_idx = sram_art.metadata["pairedCut"]["sharedPass"]
            .as_u64()
            .unwrap_or(0) as usize;
        let shared_bytes = sram_art.metadata["passes"][shared_pass_idx]["sharedBytes"].clone();
        Some((
            compute_med,
            e2e_med,
            json!({
                "supported": true,
                "stepsPerDispatch": 2,
                "pairs": pairs,
                "midpointInstrumentationActive": true,
                "compileUs": sram_compile_us,
                "setupUs": sram_setup_us,
                "artifactBytes": sram_art.artifact.len(),
                "storageBytes": sram_session.storage_bytes(),
                "sharedBytes": shared_bytes,
                "passes": sram_art.metadata["passes"].as_array().map(|a| a.len()).unwrap_or(0),
                "computeMedianUs": compute_med,
                "computeUsPerTick": (compute_med as f64) / (ticks as f64),
                "readbackMedianUs": readback_med,
                "endToEndMedianUs": e2e_med,
                "endToEndUsPerTick": (e2e_med as f64) / (ticks as f64),
                "computeSamplesUs": sram_compute_samples_us,
                "readbackSamplesUs": sram_readback_samples_us,
                "stateHash": sram_hash,
                "parityOk": sram_hash == ref_hash,
            }),
        ))
    } else {
        None
    };

    let scalar_med = median_u64(&scalar_samples_us);
    let simd_med = median_u64(&simd_samples_us);
    let gpu_compute_med = median_u64(&gpu_compute_samples_us);
    let gpu_readback_med = median_u64(&gpu_readback_samples_us);
    let gpu_e2e_med = gpu_compute_med + gpu_readback_med;

    let scalar_per_tick = (scalar_med as f64) / (ticks as f64);
    let simd_per_tick = (simd_med as f64) / (ticks as f64);
    let gpu_compute_per_tick = (gpu_compute_med as f64) / (ticks as f64);
    let gpu_e2e_per_tick = (gpu_e2e_med as f64) / (ticks as f64);

    let (sram_json, sram_compute_speedups, sram_e2e_speedups) = match sram_report {
        Some((sram_compute_med, sram_e2e_med, obj)) => {
            let sram_c_pt = (sram_compute_med as f64) / (ticks as f64);
            let sram_e_pt = (sram_e2e_med as f64) / (ticks as f64);
            (
                obj,
                json!({
                    "sramVsMetal": ratio(gpu_compute_per_tick, sram_c_pt),
                    "sramVsScalar": ratio(scalar_per_tick, sram_c_pt),
                    "sramVsSimd": ratio(simd_per_tick, sram_c_pt),
                }),
                json!({
                    "sramVsMetal": ratio(gpu_e2e_per_tick, sram_e_pt),
                    "sramVsScalar": ratio(scalar_per_tick, sram_e_pt),
                    "sramVsSimd": ratio(simd_per_tick, sram_e_pt),
                }),
            )
        }
        None => (
            json!({
                "supported": false,
                "compileUs": sram_compile_us,
                "reason": sram_reason,
            }),
            json!({
                "sramVsMetal": Value::Null,
                "sramVsScalar": Value::Null,
                "sramVsSimd": Value::Null,
            }),
            json!({
                "sramVsMetal": Value::Null,
                "sramVsScalar": Value::Null,
                "sramVsSimd": Value::Null,
            }),
        ),
    };

    Ok(json!({
        "ok": true,
        "route": "v2-isolated-bench",
        "source": path.display().to_string(),
        "world": abi.metadata["world"],
        "abiHash": abi.metadata["abiHash"],
        "ticks": ticks,
        "warmup": warmup,
        "repeats": repeats,
        "stateBytes": init_state.len(),
        "inputBytes": init_input.len(),
        "outputBytes": init_output.len(),
        "initHash": init_hash,
        "finalHash": ref_hash,
        "stateChanged": ref_state != init_state,
        "parityAllModesBitExact": true,
        "abiCompileUs": abi_compile_us,
        "adapter": {
            "name": ctx.info.name,
            "backend": ctx.info.backend,
            "deviceType": ctx.info.device_type,
        },
        "modes": {
            "wasmScalar": {
                "compileUs": scalar_compile_us,
                "setupUs": scalar_setup_us,
                "artifactBytes": wasm_scalar.artifact.len(),
                "memoryBytes": scalar_mem_bytes,
                "simdLoops": scalar_simd_loops,
                "computeMedianUs": scalar_med,
                "computeUsPerTick": scalar_per_tick,
                "samplesUs": scalar_samples_us,
                "stateHash": ref_hash,
                "parityOk": true,
            },
            "wasmSimd": {
                "compileUs": simd_compile_us,
                "setupUs": simd_setup_us,
                "artifactBytes": wasm_simd.artifact.len(),
                "memoryBytes": simd_mem_bytes,
                "simdLoops": simd_loops,
                "computeMedianUs": simd_med,
                "computeUsPerTick": simd_per_tick,
                "samplesUs": simd_samples_us,
                "stateHash": simd_hash,
                "parityOk": simd_hash == ref_hash,
            },
            "metalUntiled": {
                "compileUs": wgsl_compile_us,
                "setupUs": gpu_setup_us,
                "artifactBytes": wgsl.artifact.len(),
                "storageBytes": gpu.storage_bytes(),
                "passes": wgsl.metadata["passes"].as_array().map(|a| a.len()).unwrap_or(0),
                "computeMedianUs": gpu_compute_med,
                "computeUsPerTick": gpu_compute_per_tick,
                "readbackMedianUs": gpu_readback_med,
                "endToEndMedianUs": gpu_e2e_med,
                "endToEndUsPerTick": gpu_e2e_per_tick,
                "computeSamplesUs": gpu_compute_samples_us,
                "readbackSamplesUs": gpu_readback_samples_us,
                "stateHash": gpu_hash,
                "parityOk": gpu_hash == ref_hash,
            },
            "metalSram": sram_json,
        },
        "speedupsCompute": {
            "simdVsScalar": ratio(scalar_per_tick, simd_per_tick),
            "metalVsScalar": ratio(scalar_per_tick, gpu_compute_per_tick),
            "metalVsSimd": ratio(simd_per_tick, gpu_compute_per_tick),
            "sramVsMetal": sram_compute_speedups["sramVsMetal"],
            "sramVsScalar": sram_compute_speedups["sramVsScalar"],
            "sramVsSimd": sram_compute_speedups["sramVsSimd"],
        },
        "speedupsEndToEnd": {
            "simdVsScalar": ratio(scalar_per_tick, simd_per_tick),
            "metalVsScalar": ratio(scalar_per_tick, gpu_e2e_per_tick),
            "metalVsSimd": ratio(simd_per_tick, gpu_e2e_per_tick),
            "sramVsMetal": sram_e2e_speedups["sramVsMetal"],
            "sramVsScalar": sram_e2e_speedups["sramVsScalar"],
            "sramVsSimd": sram_e2e_speedups["sramVsSimd"],
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_ratio_handle_odd_even_and_zero() {
        assert_eq!(median_u64(&[30, 10, 20]), 20);
        assert_eq!(median_u64(&[40, 10, 30, 20]), 25);
        assert_eq!(median_u64(&[]), 0);
        assert_eq!(ratio(100.0, 0.0), Value::Null);
        assert_eq!(ratio(50.0, 100.0), json!(0.5));
    }

    #[test]
    fn parity_negative_control_rejects_single_byte_flip() {
        let meta = json!({
            "version": 2,
            "abiHash": 1,
            "layout": {
                "stateBytes": 128,
                "inputBytes": 64,
                "tableBytes": 64,
                "outputBytes": 64,
                "evalBytes": 64,
                "scratchBytes": 64,
                "maxAstNodes": 16
            },
            "columns": [
                {
                    "name": "field.x",
                    "seg": "state",
                    "ty": "i32",
                    "off": 64,
                    "elemBytes": 4,
                    "elemMult": 1,
                    "card": 1,
                    "bytes": 4
                }
            ],
            "channels": [],
            "probes": []
        });
        let manifest = CartridgeManifest::parse(&meta).unwrap();
        let mut base_s = vec![0u8; 128];
        base_s[64] = 0x10;
        let mut tampered_s = base_s.clone();
        tampered_s[64] ^= 0x01;
        let z = vec![0u8; 64];
        assert!(verify_frame_parity(
            "wasm-simd",
            &manifest,
            19,
            (&base_s, &z, &z),
            (&base_s, &z, &z)
        )
        .is_ok());
        let err = verify_frame_parity(
            "wasm-simd",
            &manifest,
            19,
            (&tampered_s, &z, &z),
            (&base_s, &z, &z),
        )
        .unwrap_err();
        assert_eq!(
            err,
            "wasm-simd diverged at step 19, state[64] (field.x[0] i32 +0)"
        );
        // Identical first mismatch location with completely different data.
        base_s[64] = 0xcd;
        tampered_s[64] = 0xfe;
        assert_eq!(
            verify_frame_parity(
                "wasm-simd",
                &manifest,
                19,
                (&tampered_s, &z, &z),
                (&base_s, &z, &z),
            )
            .unwrap_err(),
            err
        );
        // Ring bytes are private too, even when the ABI has no named column here.
        let mut ring = z.clone();
        ring[25] = 0xaf;
        assert_eq!(
            super::super::replicas::compare_segment(
                &manifest, "SRAM", 20, "midpoint input", &ring, &z,
            )
            .unwrap_err(),
            "SRAM diverged at step 20, midpoint input[25] (input header or padding)"
        );
    }
}
