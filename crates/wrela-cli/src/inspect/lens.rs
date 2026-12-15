//! Contrasts the previous commit's forecast with the new delivery.
//! Only the two copied octets leave the read-only observer. Rendering
//! has neither a simulation binding nor a way to affect the next tick.
use super::{observe, simulate_observed, GpuContext, Operation, OracleReply, OracleWorker};
use serde_json::json;
use wrela_host::fnv1a_64;

type Error = Box<dyn std::error::Error>;

/// Render n pairs of 8 signed WHT coefficients with the human decoder.
/// The input is little-endian i16. There is no hidden luma reference.
pub fn compare_spectra(
    worker: &mut OracleWorker,
    ctx: GpuContext,
    input: &[u8],
) -> Result<OracleReply, Error> {
    if input.is_empty() || input.len() % 32 != 0 || input.len() > 32 * 8192 {
        return Err("expected 1..8192 pairs of complete WHT blocks".into());
    }
    if !matches!(
        ctx.info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    ) {
        return Err("the packet comparison requires a physical GPU".into());
    }
    let height = input.len() / 32;
    let fingerprint = fnv1a_64(input);
    let mut get = |kind: &str| -> Result<OracleReply, Error> {
        let r = worker.request(Operation::PacketLens, input, kind)?;
        let m = &r.metadata;
        if !r.accepted
            || m["ok"] != true
            || m["stage"] != "lens"
            || m["width"] != 16
            || m["height"] != height
            || m["format"] != "rgba8"
            || m["coefficientsHash"] != fingerprint
            || r.artifact.is_empty()
            || m["artifactHash"] != fnv1a_64(&r.artifact)
        {
            return Err(format!("invalid {kind} lens response: {m}").into());
        }
        Ok(r)
    };
    let mut reference = get("reference")?;
    let shader = get("wgsl")?;
    let (wasm, report) = observe::run_wasm(get("wasm")?, false, Some(input), &[])?;
    let pipeline =
        wrela_gpu::Scanout::from_spectra(ctx.clone(), &shader.artifact, &shader.metadata, input)?;
    pipeline.render(None)?;
    let gpu = pipeline.read_rgb()?;
    let hash = fnv1a_64(&gpu);
    observe::compare("GPU vs lens reference", &gpu, &reference.artifact, 16, 3)?;
    observe::compare(
        "Wasmtime vs lens reference",
        &wasm,
        &reference.artifact,
        16,
        3,
    )?;
    if gpu.len() != height * 48
        || reference.metadata["frameHash"] != hash
        || report["payloadHash"] != hash
    {
        return Err("packet lens frame hash or row count mismatch".into());
    }
    reference.artifact = gpu;
    let m = &mut reference.metadata;
    m["readbackFormat"] = "rgb8".into();
    m["hardwareExecuted"] = true.into();
    m["bytesCompared"] = reference.artifact.len().into();
    m["verified"] = json!(["Lean spectrumPixel", "Wasmtime", ctx.info.name]);
    m["adapter"] =
        json!({"name":ctx.info.name,"backend":ctx.info.backend,"deviceType":ctx.info.device_type});
    m["wasmtime"] = report;
    m["shaderHash"] = shader.metadata["artifactHash"].clone();
    m["sharedBytes"] = shader.metadata["sharedBytes"].clone();
    Ok(reference)
}

pub(super) fn trace(
    worker: &mut OracleWorker,
    src: &[u8],
    ticks: u32,
    mode: &str,
    owner: usize,
    prediction: &str,
    learning: Option<(&str, &str)>,
) -> Result<OracleReply, Error> {
    if !(1..=8192).contains(&ticks) || !matches!(mode, "hardware" | "tiled") {
        return Err(
            "the packet lens expects 1..8192 ticks and hardware or tiled verification".into(),
        );
    }
    let isolation = worker.request(Operation::Inspect, src, "isolation")?;
    let m = &isolation.metadata;
    let packets = m["packetFields"]
        .as_array()
        .ok_or("missing packet schema")?;
    if !isolation.accepted
        || m["privateHistory"] != true
        || packets.len() != 1
        || m["owners"].as_u64().is_none_or(|n| owner as u64 >= n)
        || !m["privatePackets"]
            .as_array()
            .is_some_and(|ps| ps.iter().any(|name| name == prediction))
    {
        return Err("expected an isolated owner and a private leech24 prediction field".into());
    }
    let packet = packets[0].as_str().ok_or("missing packet name")?;
    let mut input = Vec::with_capacity(ticks as usize * 32);
    if let Some((filters, loss)) = learning {
        if filters == prediction
            || !m["privatePackets"]
                .as_array()
                .is_some_and(|ps| ps.iter().any(|name| name == filters))
            || !m["privateWords"]
                .as_array()
                .is_some_and(|ps| ps.iter().any(|name| name == loss))
        {
            return Err("expected distinct private filters and a private i32 score".into());
        }
    }
    let mut records = Vec::new();
    let mut prior = None;
    let mut device = None;
    let (run, world) = simulate_observed(
        worker,
        src,
        ticks,
        Some(mode),
        &mut device,
        None,
        None,
        |tick, w| {
            let next: [i16; 24] = w.read_field(packet, owner)?;
            let estimate: [i16; 24] = w.read_field(prediction, owner)?;
            if let Some((filters, loss)) = learning {
                let model: [i16; 24] = w.read_field(filters, owner)?;
                let error: i32 = w.read_field(loss, owner)?;
                for row in [next, model, estimate] {
                    records.extend(row.into_iter().flat_map(i16::to_le_bytes));
                }
                records.extend(error.to_le_bytes());
            }
            if tick > 0 {
                let before: [i16; 24] = prior.take().ok_or("missing prior prediction")?;
                for lane in before[..8].iter().chain(&next[..8]) {
                    input.extend_from_slice(&lane.to_le_bytes());
                }
            }
            prior = Some(estimate);
            Ok(())
        },
    )?;
    drop(world);
    if run["ok"] != true || run["checkedSteps"] != ticks || input.len() != ticks as usize * 32 {
        return Err(format!("unverified packet history: {run}").into());
    }
    let receipt = if let Some((filters, loss)) = learning {
        let r = worker.request(Operation::ReplayGain, &records, "")?;
        let mut receipt = r.metadata;
        if !r.accepted
            || receipt["ok"] != true
            || receipt["ticks"] != ticks
            || receipt["recordHash"] != fnv1a_64(&records)
        {
            return Err(format!("owner {owner} learning replay failed: {receipt}").into());
        }
        receipt["filters"] = filters.into();
        receipt["loss"] = loss.into();
        Some(receipt)
    } else {
        None
    };
    let mut image = compare_spectra(worker, device.ok_or("missing GPU context")?, &input)?;
    image.metadata["replay"] = receipt.into();
    image.metadata["owner"] = owner.into();
    image.metadata["left"] = json!({"field":prediction,"firstTick":0,"lastTick":ticks-1});
    image.metadata["right"] = json!({"field":packet,"firstTick":1,"lastTick":ticks});
    image.metadata["run"] = run;
    Ok(image)
}
