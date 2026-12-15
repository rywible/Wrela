//! Offline only. The oracle constructs both programs, lays out the
//! replicas, checks the range and decodes every derivative. The client
//! compares raw commits and transports exact, lossless integer strings.
use super::{
    CartridgeManifest, GpuContext, LoweringError, Operation, OracleReply, OracleWorker,
    WatchPrograms, WrelaGpuSession,
};
use serde_json::{json, Value};
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};

type Error = Box<dyn std::error::Error>;

fn read(worker: &mut OracleWorker, src: &[u8], key: &str) -> Result<OracleReply, Error> {
    let r = worker.request(Operation::Inspect, src, &format!("adjoint:{key}"))?;
    if !r.accepted || r.metadata["blocked"].is_object() {
        let d = if r.metadata["blocked"].is_object() {
            r.metadata["blocked"].clone()
        } else {
            r.metadata
        };
        return Err(LoweringError(d).into());
    }
    Ok(r)
}

fn compare(part: &str, index: u32, target: &str, a: &[u8], b: &[u8]) -> Result<(), Error> {
    if a != b {
        let first = a
            .iter()
            .zip(b)
            .position(|(x, y)| x != y)
            .unwrap_or(a.len().min(b.len()));
        return Err(format!("{part} at step {index}, {target} differs at byte {first}").into());
    }
    Ok(())
}

pub(super) fn verify(
    worker: &mut OracleWorker,
    src: &[u8],
    ticks: u32,
    trace: Option<&Path>,
    device: &mut Option<GpuContext>,
    programs: &mut WatchPrograms,
    mut current: impl FnMut(u32) -> Result<(), String>,
) -> Result<OracleReply, Error> {
    let total = Instant::now();
    let count = ticks
        .checked_add(1)
        .filter(|_| ticks != 0)
        .ok_or("invalid adjoint horizon")?;
    let mut reply = read(worker, src, &format!("start:{ticks}"))?;
    let rational_us = total.elapsed().as_micros() as u64;
    current(0)?;
    let data = &mut reply.metadata;
    let size = |key: &str| {
        data[key]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("missing size for {key}"))
    };
    let primal = size("primalBytes")?;
    let bytes = size("adjointBytes")?;
    let samples = size("samples")?;
    if primal.checked_add(bytes) != Some(reply.artifact.len())
        || bytes == 0
        || samples == 0
        || data["expectedRows"].as_array().map(Vec::len) != Some(samples)
        || data["inverseLaneSteps"] != (ticks as u64) * (samples as u64)
    {
        return Err("incomplete exact reverse reference".into());
    }
    let mut state = reply.artifact.split_off(primal);
    if device.is_none() {
        *device = Some(GpuContext::acquire()?);
    }
    let ctx = device.as_ref().ok_or("missing GPU context")?;
    if !matches!(
        ctx.info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    ) {
        return Err(format!("physical GPU required, got {:?}", ctx.info).into());
    }
    let abi = read(worker, src, "terminal:abi")?;
    let manifest = || CartridgeManifest::parse(&abi.metadata);
    let mut output = trace.map(File::create).transpose()?.map(BufWriter::new);
    let mut stages = Vec::new();
    for (part, steps) in [("terminal", 1), ("reverse", ticks)] {
        let setup = Instant::now();
        let artifact = |s: &str| format!("{part}:{s}");
        let simd = read(worker, src, &artifact("wasm"))?;
        let scalar = read(worker, src, &artifact("wasm-scalar"))?;
        let shader = read(worker, src, &artifact("wgsl"))?;
        current(0)?;
        if simd.metadata["audit"] != true
            || scalar.metadata["audit"] != true
            || scalar.metadata["baseline"] != "scalar"
            || scalar.metadata["simdLoops"] != 0
            || shader.metadata["zeroFloat"] != true
        {
            return Err(format!("incomplete {part} binary audit").into());
        }
        let build_us = setup.elapsed().as_micros() as u64;
        let load = Instant::now();
        let (mut cpu, reused) =
            programs
                .wasm
                .instantiate(&simd.artifact, &simd.metadata, manifest()?)?;
        let (mut plain, scalar_reused) =
            programs
                .wasm
                .instantiate(&scalar.artifact, &scalar.metadata, manifest()?)?;
        let host_us = load.elapsed().as_micros() as u64;
        let compile = Instant::now();
        let gpu = WrelaGpuSession::new_with_cache(
            ctx.clone(),
            std::str::from_utf8(&shader.artifact)?,
            &shader.metadata,
            manifest()?,
            Some(&mut programs.gpu),
        )?;
        let gpu_us = compile.elapsed().as_micros() as u64;
        if cpu.state().len() != bytes || plain.state().len() != bytes {
            return Err("adjoint layout mismatch".into());
        }
        cpu.state_mut().copy_from_slice(&state);
        plain.state_mut().copy_from_slice(&state);
        gpu.write_state(&state)?;
        let mut fuel = 0u64;
        let mut baseline_fuel = 0u64;
        let mut readback_us = 0u64;
        let run = Instant::now();
        for i in 1..=steps {
            current(i - 1)?;
            fuel = fuel
                .checked_add(cpu.step_v2(u64::MAX)?)
                .ok_or("fuel overflow")?;
            baseline_fuel = baseline_fuel
                .checked_add(plain.step_v2(u64::MAX)?)
                .ok_or("scalar fuel overflow")?;
            compare(part, i, "scalar Wasmtime", cpu.state(), plain.state())?;
            gpu.run(1);
            let read = Instant::now();
            state = gpu.read_state()?;
            readback_us += read.elapsed().as_micros() as u64;
            compare(part, i, "GPU", cpu.state(), &state)?;
            compare(part, i, "GPU input", cpu.input(), &gpu.read_input()?)?;
            compare(part, i, "GPU output", cpu.output(), &gpu.read_output()?)?;
            compare(part, i, "scalar input", cpu.input(), plain.input())?;
            compare(part, i, "scalar output", cpu.output(), plain.output())?;
            if let Some(out) = output.as_mut() {
                out.write_all(&state)?;
            }
        }
        stages.push(json!({
            "part":part,"comparedSteps":steps, "wasmFuel":fuel,"baselineFuel":baseline_fuel,
            "simdLoops":simd.metadata["simdLoops"], "dispatches":shader.metadata["dispatches"],
            "regions":simd.metadata["regions"],"wasm":simd.metadata["artifactHash"],
            "wasmScalar":scalar.metadata["artifactHash"],"wgsl":shader.metadata["artifactHash"],
            "buildUs":build_us,"wasmUs":host_us,"pipelinesUs":gpu_us,"readbackUs":readback_us,
            "runUs":run.elapsed().as_micros() as u64,"wasmReused":reused,
            "scalarReused":scalar_reused,"pipelineReused":gpu.reused_pipeline()
        }));
    }
    if let Some(out) = output.as_mut() {
        out.flush()?;
    }
    current(ticks)?;
    let decode = Instant::now();
    let mut request = b"adjoint:result\n".to_vec();
    request.extend_from_slice(&state);
    let check = worker.request_bytes(Operation::Inspect, src, &request)?;
    if !check.accepted {
        return Err(LoweringError(check.metadata).into());
    }
    if check.metadata["ticks"] != count || check.metadata["rows"] != data["expectedRows"] {
        return Err("decoded loss or per-sample gradients disagree with exact reference".into());
    }
    data.as_object_mut()
        .ok_or("missing metadata")?
        .remove("expectedRows");
    data["hardwareExecuted"] = Value::Bool(true);
    data["reverse"] = json!({
        "verified":["Wasmtime scalar","Wasmtime","GPU"], "checkedSteps":ticks,
        "replayedLaneSteps":samples as u64*ticks as u64,"rows":check.metadata["rows"],
        "stages":stages, "abi":abi.metadata, "rationalUs":rational_us,
        "traceBytes":if trace.is_some() { bytes as u64 * count as u64 } else {0},
        "adapter":{"name":ctx.info.name,"backend":ctx.info.backend,"deviceType":ctx.info.device_type},
        "decodeUs":decode.elapsed().as_micros() as u64, "totalUs":total.elapsed().as_micros() as u64
    });
    Ok(reply)
}
