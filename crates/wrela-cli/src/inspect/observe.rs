//! Exact observation comparisons. Only the Lean worker lowers the
//! program. The host copies and compares every returned byte.
use super::{GpuContext, OracleReply, WrelaHost};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::time::Instant;
use wrela_host::{fnv1a_64, HostConfig, ReturnVal};

type Error = Box<dyn std::error::Error>;

fn same_request(shader: &Value, other: &Value) -> Result<(), Error> {
    for key in [
        "shape",
        "authoredFilm",
        "filmEntry",
        "filmPlanChecked",
        "filmStateBytes",
        "filmStateHash",
        "filmStateOffset",
        "camera",
        "width",
        "height",
        "format",
        "deltaLsb",
        "normBits",
        "sramBudget",
        "losMaxSteps",
        "scanoutCert",
        "viewUniform",
        "filmHeight",
        "eyeLimit",
        "rotorLimit",
    ] {
        if shader[key].is_null() || other[key] != shader[key] {
            return Err(format!("mismatched scanout reference {key}").into());
        }
    }
    if other["filmPlanChecked"] != other["authoredFilm"]
        || (other["authoredFilm"] == true && other["filmEntry"] == "")
    {
        return Err("missing or unbound Wrela film".into());
    }
    if other["scanoutCert"] != true || other["deltaLsb"] != 0 {
        return Err("expected an exact scanout certificate".into());
    }
    Ok(())
}

fn dimension(info: &Value, key: &str) -> Result<usize, Error> {
    Ok(info[key]
        .as_u64()
        .filter(|x| (1..=8192).contains(x))
        .ok_or("invalid observation extent")? as usize)
}

pub(super) fn compare(
    who: &str,
    bytes: &[u8],
    reference: &[u8],
    width: usize,
    stride: usize,
) -> Result<(), Error> {
    if bytes.is_empty() || bytes.len() != reference.len() {
        return Err(format!("empty or truncated {who} observation").into());
    }
    if let Some(i) = bytes.iter().zip(reference).position(|(a, b)| a != b) {
        return Err(format!(
            "{who} observation mismatch at ({}, {}) byte {}: expected {}, got {}",
            i / stride % width,
            i / stride / width,
            i % stride,
            reference[i],
            bytes[i]
        )
        .into());
    }
    Ok(())
}

pub(super) fn run_wasm(
    wasm: OracleReply,
    sensor: bool,
    spectra: Option<&[u8]>,
    state: &[u8],
) -> Result<(Vec<u8>, Value), Error> {
    let m = &wasm.metadata;
    let width = dimension(m, "width")?;
    let height = dimension(m, "height")?;
    let row = width * 4;
    let pages = dimension(m, "memoryPages")?;
    let state_pages = state.len() / 65536;
    let row_pages = pages
        .checked_sub(state_pages)
        .ok_or("missing row storage")?;
    if state.len() % 65536 != 0
        || !(1..=2).contains(&row_pages)
        || m["filmStateBytes"].as_u64().unwrap_or(0) != state.len() as u64
        || (!state.is_empty()
            && (spectra.is_some()
                || m["filmStateHash"] != fnv1a_64(state)
                || m["filmStateOffset"] != row_pages * 65536))
    {
        return Err("invalid observation state or row storage".into());
    }
    if !wasm.accepted
        || m["artifactHash"] != fnv1a_64(&wasm.artifact)
        || m["rowBytes"] != row
        || m["entry"] != "observe"
        || m["binaryRoundtrip"] != true
    {
        return Err("invalid observation module".into());
    }
    if let Some(input) = spectra {
        if sensor
            || width != 16
            || pages != 1
            || input.len() != height * 32
            || m["stage"] != "lens"
            || m["inputOffset"] != 64
            || m["coefficientsHash"] != fnv1a_64(input)
        {
            return Err("wrong spectrum input for Wasm".into());
        }
    } else if m["stage"] == "lens" {
        return Err("missing spectrum input".into());
    }
    // One read-only module. Each independent instance overwrites its
    // row in full. A state image, when required, is separate from the
    // two-page row budget. No reference pixels are supplied.
    let started = Instant::now();
    let workers = if width * height <= 65536 {
        1
    } else {
        rayon::current_num_threads().min(8).min(height)
    };
    let host = WrelaHost::new(HostConfig {
        max_instances: workers as u32,
        max_memory_bytes: pages * 65536,
        ..HostConfig::default()
    })?;
    let program = host.compile(&wasm.artifact)?;
    let compiled = started.elapsed().as_micros() as u64;
    let stride = if sensor { 4 } else { 3 };
    let rows = height.div_ceil(workers);
    let mut bytes = vec![0u8; width * height * stride];
    let execute = Instant::now();
    let fuels = bytes
        .par_chunks_mut(rows * width * stride)
        .enumerate()
        .map(|(index, stripe)| -> Result<u64, String> {
            let mut vm = program.instantiate().map_err(|e| e.to_string())?;
            if vm.memory_bytes() != pages * 65536 {
                return Err("unexpected Wasm observation memory size".into());
            }
            let offset = row_pages * 65536;
            vm.linear_memory_mut()[offset..].copy_from_slice(state);
            let mut fuel = 0;
            for (j, dst) in stripe.chunks_exact_mut(width * stride).enumerate() {
                let y = index * rows + j;
                if let Some(data) = spectra {
                    let src = &data[y * 32..(y + 1) * 32];
                    let dst = &mut vm.linear_memory_mut()[64..128];
                    for (pair, word) in src.chunks_exact(2).zip(dst.chunks_exact_mut(4)) {
                        let coefficient = i16::from_le_bytes([pair[0], pair[1]]);
                        word.copy_from_slice(&i32::from(coefficient).to_le_bytes());
                    }
                }
                let result = vm
                    .call_args(
                        "observe",
                        &[ReturnVal::I32(y as u32)],
                        64_000_000 * (width as u64),
                    )
                    .map_err(|e| format!("observation row {y}: {e}"))?;
                if result.return_val != Some(ReturnVal::I32(0)) {
                    return Err(format!("failed observation row {y}"));
                }
                fuel += result.fuel_used;
                let raw = &vm.linear_memory()[..row];
                if sensor {
                    dst.copy_from_slice(raw);
                } else {
                    for (x, (pixel, rgb)) in
                        raw.chunks_exact(4).zip(dst.chunks_exact_mut(3)).enumerate()
                    {
                        if pixel[3] != 255 {
                            return Err(format!("missing alpha at ({x}, {y})"));
                        }
                        rgb.copy_from_slice(&pixel[..3]);
                    }
                }
            }
            if &vm.linear_memory()[offset..] != state {
                return Err("Wasm observation changed the world snapshot".into());
            }
            Ok(fuel)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let elapsed = execute.elapsed().as_micros() as u64;
    let report = json!({"moduleHash":m["artifactHash"],"rowBytes":row,"pagesPerInstance":pages,"rowPages":row_pages,"snapshotPages":state_pages,
        "wasmLocals":m["wasmLocals"],
        "instances":fuels.len(), "fuel":fuels.iter().sum::<u64>(),"compileUs":compiled,
        "executeUs":elapsed, "rows":height, "payloadHash":fnv1a_64(&bytes),
        "binaryRoundtrip":m["binaryRoundtrip"],"executionProof":m["wasmExecutionProof"]});
    Ok((bytes, report))
}

fn read_frame(pipeline: &wrela_gpu::Scanout, sensor: bool) -> Result<Vec<u8>, Error> {
    pipeline.render(None)?;
    Ok(if sensor {
        pipeline
            .read_wht()?
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect()
    } else {
        pipeline.read_rgb()?
    })
}

pub(super) fn verify(
    shader: OracleReply,
    reference: Option<OracleReply>,
    wasm: Option<OracleReply>,
    sensor: bool,
    state: &[u8],
    warm_readbacks: u16,
) -> Result<OracleReply, Error> {
    if reference.is_none() && wasm.is_none() {
        return Err("missing observation comparison".into());
    }
    if shader.metadata["filmStateBytes"] != state.len()
        || (!state.is_empty()
            && (shader.metadata["filmStateHash"] != fnv1a_64(state)
                || reference
                    .as_ref()
                    .is_some_and(|r| r.metadata["stateHash"] != fnv1a_64(state))))
    {
        return Err("snapshot disagrees with scanout request".into());
    }
    let width = dimension(&shader.metadata, "width")?;
    let height = dimension(&shader.metadata, "height")?;
    let stride = if sensor { 4 } else { 3 };
    if let Some(r) = &reference {
        same_request(&shader.metadata, &r.metadata)?;
        if !r.accepted
            || r.metadata["parIRExecuted"] != true
            || r.metadata["stateHash"].as_u64().is_none()
            || r.metadata["frameHash"].as_u64().is_none()
            || r.metadata["parIRPayloadHash"].as_u64() != Some(fnv1a_64(&r.artifact))
            || r.artifact.len() != width * height * stride
        {
            return Err("invalid ParIR scanout receipt".into());
        }
    }
    let wasm = if let Some(module) = wasm {
        same_request(&shader.metadata, &module.metadata)?;
        Some(run_wasm(module, sensor, None, state)?)
    } else {
        None
    };
    let start = Instant::now();
    let ctx = GpuContext::acquire()?;
    if !matches!(
        ctx.info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    ) {
        return Err("scanout verification requires a physical GPU".into());
    }
    let mut pipeline = wrela_gpu::Scanout::new(ctx.clone(), &shader.artifact, &shader.metadata)?;
    if !state.is_empty() {
        pipeline.set_snapshot(state)?;
    }
    let build_us = start.elapsed().as_micros() as u64;
    let start = Instant::now();
    let bytes = read_frame(&pipeline, sensor)?;
    let read_us = start.elapsed().as_micros() as u64;
    if bytes.len() != width * height * stride {
        return Err("incomplete observation".into());
    }
    let fingerprint = fnv1a_64(&bytes);
    let mut report = shader.metadata;
    report["parIRExecuted"] = reference.is_some().into();
    report["wasmExecuted"] = wasm.is_some().into();
    if let Some(r) = reference {
        compare("Metal vs ParIR", &bytes, &r.artifact, width, stride)?;
        if !sensor && r.metadata["frameHash"].as_u64() != Some(fingerprint) {
            return Err("mismatched reference frame hash".into());
        }
        report["referenceRgbHash"] = r.metadata["frameHash"].clone();
        for key in ["parIRPayloadHash", "stateHash"] {
            report[key] = r.metadata[key].clone();
        }
    }
    if let Some((pixels, receipt)) = wasm {
        compare("Metal vs Wasmtime", &bytes, &pixels, width, stride)?;
        if receipt["payloadHash"] != fingerprint {
            return Err("mismatched Wasmtime hash".into());
        }
        report["wasmtime"] = receipt;
    }
    if warm_readbacks != 0 {
        // Resubmit the exact verified input. Keep the first dispatch,
        // pipeline construction and independent reference costs separate.
        let pose = if report["viewUniform"] == true {
            Some(serde_json::from_value::<[i32; 8]>(
                report["camera"].clone(),
            )?)
        } else {
            None
        };
        let mut samples = Vec::with_capacity(usize::from(warm_readbacks));
        let start = Instant::now();
        for _ in 0..warm_readbacks {
            let one = Instant::now();
            if !state.is_empty() {
                pipeline.set_snapshot(state)?;
            }
            if let Some([x, y, z, 0, a, b, c, d]) = pose {
                pipeline.set_eye([x, y, z], [a, b, c, d])?;
            } else if pose.is_some() {
                return Err("invalid camera padding".into());
            }
            let frame = read_frame(&pipeline, sensor)?;
            let read = one.elapsed().as_micros() as u64;
            compare(
                "resident GPU vs verified frame",
                &frame,
                &bytes,
                width,
                stride,
            )?;
            samples.push((read, one.elapsed().as_micros() as u64));
        }
        let total = start.elapsed().as_micros() as u64;
        let mut ordered: Vec<_> = samples.iter().map(|(_, us)| *us).collect();
        ordered.sort_unstable();
        report["warmReadbacks"] = json!({
            "scope":"fixed verified input, snapshot and pose upload when bound, render, CPU readback, exact byte comparison",
            "sampleColumns":["throughReadbackUs", "throughComparisonUs"],
            "count":samples.len(), "samples":samples, "totalUs":total,
            "p50Us":ordered[ordered.len().div_ceil(2)-1],
            "p95Us":ordered[(ordered.len()*95).div_ceil(100)-1],
            "p99Us":ordered[(ordered.len()*99).div_ceil(100)-1],
            "maxUs":ordered.last(),
        });
    }
    report["shaderHash"] = report["artifactHash"].take();
    report["artifactHash"] = fingerprint.into();
    if !sensor {
        report["frameHash"] = fingerprint.into();
    }
    report["readbackFormat"] = (if sensor { "wht8-i32-le" } else { "rgb8" }).into();
    report["bytesCompared"] = bytes.len().into();
    report["gpuSetupUs"] = build_us.into();
    report["gpuThroughReadbackUs"] = read_us.into();
    report["adapter"] =
        json!({"name":ctx.info.name,"backend":ctx.info.backend,"deviceType":ctx.info.device_type});
    Ok(OracleReply {
        metadata: report,
        artifact: bytes,
        ..shader
    })
}

/// Verify a complete RGB readback against the theorem-backed Lean row
/// evaluator, including the centering offset of a cropped film. Large
/// observations never travel through the framed protocol as a single blob.
pub(super) fn rows(
    client: &super::OracleClient,
    worker: &mut super::OracleWorker,
    src: &[u8],
    options: impl Fn(usize, usize) -> String + Sync,
    image: &mut OracleReply,
) -> Result<(), Error> {
    let start = Instant::now();
    let info = &image.metadata;
    let width = dimension(info, "width")?;
    let height = dimension(info, "height")?;
    let film = dimension(info, "filmHeight")?;
    let top = film.checked_sub(height).ok_or("invalid crop")? / 2;
    let row_bytes = 3 * width;
    let size = 262144 / width;
    let strips = height.div_ceil(size);
    let workers = strips.min(4).min(rayon::current_num_threads());
    let group = strips.div_ceil(workers);
    let mut result = vec![0; row_bytes * height];
    let read = |vm: &mut super::OracleWorker, y: usize, dst: &mut [u8]| -> Result<(), Error> {
        let count = dst.len() / row_bytes;
        let reply = vm.request(super::Operation::Scanout, src, &options(y, count))?;
        let m = &reply.metadata;
        if !reply.accepted {
            return Err(format!("row evaluation at {y} rejected: {m}").into());
        }
        same_request(info, m)?;
        if m["rowRefinement"] != true
            || m["parIRExecuted"] != false
            || m["first"] != y
            || m["start"] != y + top
            || m["count"] != count
            || reply.artifact.len() != dst.len()
            || m["artifactHash"] != fnv1a_64(&reply.artifact)
        {
            return Err(format!("wrong strip or digest at row {y}").into());
        }
        dst.copy_from_slice(&reply.artifact);
        Ok(())
    };
    if strips == 1 {
        read(worker, 0, &mut result)?;
    } else {
        result
            .par_chunks_mut(group * size * row_bytes)
            .enumerate()
            .try_for_each(|(i, slice)| -> Result<(), String> {
                let mut vm = client.spawn_worker().map_err(|e| e.to_string())?;
                for (j, dst) in slice.chunks_mut(size * row_bytes).enumerate() {
                    read(&mut vm, (i * group + j) * size, dst).map_err(|e| e.to_string())?;
                }
                Ok(())
            })?;
    }
    compare("Metal vs Lean rows", &image.artifact, &result, width, 3)?;
    let hash = fnv1a_64(&result);
    if info["frameHash"] != hash {
        return Err("mismatched RGB strip hash".into());
    }
    image.metadata["leanRows"] = json!({
        "frameHash":hash,"top":top,"count":height,"strips":strips,"elapsedUs":start.elapsed().as_micros() as u64,
        "rowRefinement":true, "interpreter": if info["authoredFilm"]==true { "Wrela film at every pixel" } else { "quantized-ray reuse" }
    });
    Ok(())
}
