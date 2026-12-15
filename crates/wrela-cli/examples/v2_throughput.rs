//! Isolated warm throughput. Build, validation, first invocation and
//! readback are outside the timed intervals. GPU samples wait for completion.
use serde_json::{json, Value};
use std::{error::Error, path::Path, time::Instant};
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::{CartridgeManifest, WrelaHost, WrelaInstance};
use wrela_tune::{
    oracle::{Operation, OracleClient, OracleWorker},
    world::World,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn wasm(cpu: &mut WrelaInstance, ticks: u32) -> Result<()> {
    for _ in 0..ticks {
        cpu.step_v2(u64::MAX)?;
    }
    Ok(())
}

fn compare(name: &str, actual: &[u8], expected: &[u8]) -> Result<()> {
    if actual != expected {
        let i = actual
            .iter()
            .zip(expected)
            .position(|(a, b)| a != b)
            .unwrap_or(actual.len().min(expected.len()));
        return Err(format!(
            "{name} at byte {i} got {:?}, expected {:?}",
            actual.get(i),
            expected.get(i)
        )
        .into());
    }
    Ok(())
}

fn measure(worker: &mut OracleWorker, ctx: &GpuContext, path: &Path, ticks: u32) -> Result<Value> {
    let start = Instant::now();
    let linked = worker.link_file(path, &std::fs::read(path)?)?;
    if !linked.accepted {
        return Err(linked.metadata.to_string().into());
    }
    let src = &linked.artifact;
    let mut get = |stage| worker.request(Operation::Inspect, src, stage);
    let abi = get("abi")?.metadata;
    let manifest = || CartridgeManifest::parse(&abi);
    let host = WrelaHost::with_layout(manifest()?.layout().into())?;
    let artifacts = [
        get("wasm-scalar")?,
        get("wasm")?,
        get("wgsl")?,
        get("sram")?,
    ];
    let [s, v, g, t] = &artifacts;
    if artifacts
        .iter()
        .any(|a| !a.accepted || a.artifact.is_empty())
        || s.metadata["simdLoops"] != 0
        || v.metadata["simdLoops"].as_u64().unwrap_or(0) == 0
        || t.metadata["stepsPerDispatch"] != 2
        || s.artifact == v.artifact
    {
        return Err(format!("missing comparator for {}", path.display()).into());
    }
    let mut scalar = host.instantiate_cartridge(&s.artifact, &s.metadata, manifest()?)?;
    let mut vector = host.instantiate_cartridge(&v.artifact, &v.metadata, manifest()?)?;
    let gpu = WrelaGpuSession::new(
        ctx.clone(),
        std::str::from_utf8(&g.artifact)?,
        &g.metadata,
        manifest()?,
    )?;
    let tile = WrelaGpuSession::new(
        ctx.clone(),
        std::str::from_utf8(&t.artifact)?,
        &t.metadata,
        manifest()?,
    )?;
    let world = World::load(worker, src)?;
    let setup_ms = start.elapsed().as_secs_f64() * 1000.;
    for cpu in [&mut scalar, &mut vector] {
        cpu.state_mut().copy_from_slice(world.state());
    }
    for device in [&gpu, &tile] {
        device.write_state(world.state())?;
    }
    let mut samples = [vec![], vec![], vec![], vec![]];
    // Rotate order to distribute thermal and queue-order effects.
    for round in 0..=12 {
        for offset in 0..4 {
            let id = (round + offset) % 4;
            let now = Instant::now();
            match id {
                0 => wasm(&mut scalar, ticks)?,
                1 => wasm(&mut vector, ticks)?,
                2 => {
                    gpu.run(ticks);
                    gpu.wait();
                }
                _ => {
                    tile.run(ticks / 2);
                    tile.wait();
                }
            }
            let us = now.elapsed().as_secs_f64() * 1e6 / f64::from(ticks);
            if round > 0 {
                samples[id].push(us);
            }
        }
        let expected = u32::from_le_bytes(world.state()[..4].try_into()?)
            .wrapping_add(ticks * (round as u32 + 1));
        compare("tick", &scalar.state()[..4], &expected.to_le_bytes())?;
        compare("vector", vector.state(), scalar.state())?;
        compare("vector input", vector.input(), scalar.input())?;
        compare("vector output", vector.output(), scalar.output())?;
        for device in [&gpu, &tile] {
            compare("device", &device.read_state()?, scalar.state())?;
            compare("device input", &device.read_input()?, scalar.input())?;
            compare("device output", &device.read_output()?, scalar.output())?;
        }
    }
    let medians = samples.each_ref().map(|values| {
        let mut v = values.clone();
        v.sort_by(f64::total_cmp);
        (v[5] + v[6]) / 2.
    });
    Ok(json!({"world":path.file_stem().unwrap().to_str().unwrap(),
        "ticksPerSample":ticks,"setupMs":setup_ms,"usPerTick":medians,"samples":samples,
        "storageBytes":[scalar.memory_bytes(),vector.memory_bytes(),gpu.storage_bytes(),tile.storage_bytes()],
        "artifacts":artifacts.each_ref().map(|a| &a.metadata["artifactHash"]),
        "sharedBytes":t.metadata["passes"][0]["sharedBytes"],
        "speedupVsScalar":medians.map(|m| medians[0]/m)}))
}

fn main() -> Result<()> {
    let ctx = GpuContext::acquire()?;
    if !matches!(
        ctx.info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    ) {
        return Err("physical GPU required".into());
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let mut worker = OracleClient::discover(Some(&root.join("spec/.lake/build/bin/wrela-oracle")))?
        .spawn_worker()?;
    let mut rows = vec![];
    for (world, ticks) in [
        ("showcase/SimWorld", 16),
        ("showcase/EmbodiedWorld", 16),
        ("bench_v2/particles_soa", 64),
        ("bench_v2/hv4k_bundle", 16),
        ("bench_v2/controls/rev_ad_fit", 128),
        ("bench_v2/rev_ad_fit", 128),
        ("bench_v2/sdf_raymarch3d", 8),
        ("bench_v2/stencil3d_64", 4),
    ] {
        let path = root.join(format!("cartridges/{world}.Wrela"));
        rows.push(measure(&mut worker, &ctx, &path, ticks)?);
        eprintln!("{world} {:?}", rows.last().unwrap()["usPerTick"]);
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({"adapter":ctx.info.name,"backend":ctx.info.backend,
        "order":["Wasmtime scalar","Wasmtime SIMD","GPU","GPU pairs with midpoint"], "rows":rows}))?
    );
    Ok(())
}
