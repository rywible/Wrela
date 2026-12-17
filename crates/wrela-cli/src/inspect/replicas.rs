//! Ephemeral Wasmtime and device replicas. Publish only through the
//! reference commit after comparing every byte of every persistent segment.
use super::{
    CartridgeManifest, DirectBuild, GpuContext, OracleReply, WatchPrograms, World, WrelaGpuSession,
    WrelaHost,
};
use wrela_tune::world::tape::Event;

/// Compare complete bytes but report only the public ABI location. An input,
/// output or state column may all contain private data. Never log the values.
pub(super) fn compare_segment(
    manifest: &CartridgeManifest,
    target: &str,
    step: u32,
    segment: &str,
    actual: &[u8],
    reference: &[u8],
) -> Result<(), String> {
    if actual.len() != reference.len() {
        return Err(format!(
            "{target} {segment} size mismatch at step {step}: got {} bytes, expected {}",
            actual.len(), reference.len()
        ));
    }
    if actual == reference {
        return Ok(());
    }
    if let Some(i) = actual.iter().zip(reference).position(|(a, b)| a != b) {
        let storage = match segment {
            "midpoint" => "state",
            "midpoint input" => "input",
            "midpoint output" => "output",
            name => name,
        };
        let field = manifest.describe_byte(storage, i);
        return Err(format!(
            "{target} diverged at step {step}, {segment}[{i}] ({field})"
        ));
    }
    Err(format!("{target} {segment} mismatch at step {step}"))
}

pub(super) struct Replicas {
    cpu: wrela_host::WrelaInstance,
    gpu: WrelaGpuSession,
    tile: Option<WrelaGpuSession>,
    pub setup: serde_json::Value,
    pub adapter: serde_json::Value,
}

impl Replicas {
    pub fn load(
        build: &DirectBuild,
        world: &World<'_>,
        paired: Option<&OracleReply>,
        context: &mut Option<GpuContext>,
        mut programs: Option<&mut WatchPrograms>,
    ) -> Result<Self, Box<dyn std::error::Error>> {
        let setup = std::time::Instant::now();
        let manifest = || CartridgeManifest::parse(&build.abi.metadata);
        let (mut cpu, wasm_reused) = if let Some(cache) = programs.as_mut() {
            cache
                .wasm
                .instantiate(&build.wasm.artifact, &build.wasm.metadata, manifest()?)?
        } else {
            let host = WrelaHost::with_layout(world.manifest.layout().into())?;
            (
                host.instantiate_cartridge(
                    &build.wasm.artifact,
                    &build.wasm.metadata,
                    manifest()?,
                )?,
                false,
            )
        };
        let host_us = setup.elapsed().as_micros() as u64;
        if context.is_none() {
            *context = Some(GpuContext::acquire()?);
        }
        let ctx = context.as_ref().ok_or("missing GPU context")?;
        if !matches!(
            ctx.info.device_type.as_str(),
            "IntegratedGpu" | "DiscreteGpu"
        ) {
            return Err(format!("physical GPU required, got {:?}", ctx.info).into());
        }
        let pipelines = std::time::Instant::now();
        let mut cache = programs.map(|p| &mut p.gpu);
        let mut gpu = WrelaGpuSession::new_with_cache(
            ctx.clone(),
            std::str::from_utf8(&build.wgsl.artifact)?,
            &build.wgsl.metadata,
            manifest()?,
            cache.as_deref_mut(),
        )?;
        let tile = if let Some(r) = paired {
            let mut session = WrelaGpuSession::new_with_cache(
                ctx.clone(),
                std::str::from_utf8(&r.artifact)?,
                &r.metadata,
                manifest()?,
                cache,
            )?;
            session.write_frame(world.state(), world.input(), world.output())?;
            Some(session)
        } else {
            None
        };
        let pipeline_us = pipelines.elapsed().as_micros() as u64;
        cpu.state_mut().copy_from_slice(world.state());
        cpu.input_mut().copy_from_slice(world.input());
        cpu.output_mut().copy_from_slice(world.output());
        gpu.write_frame(world.state(), world.input(), world.output())?;
        let setup = serde_json::json!({
            "hostUs":host_us, "pipelinesUs":pipeline_us,
            "wasmReused":wasm_reused,
            "ordinaryReused":gpu.reused_program(),
            "ordinarySetup":gpu.preparation(),
            "tiledSetup":tile.as_ref().map(WrelaGpuSession::preparation),
            "tiledReused":tile.as_ref().map(WrelaGpuSession::reused_program)
        });
        let adapter = serde_json::json!({
            "name": ctx.info.name, "backend": ctx.info.backend, "deviceType": ctx.info.device_type
        });
        Ok(Self {
            cpu,
            gpu,
            tile,
            setup,
            adapter,
        })
    }

    pub fn storage(&self) -> serde_json::Value {
        serde_json::json!({
            "wasmtimeLinearBytes":self.cpu.memory_bytes(),
            "deviceBufferBytes":self.gpu.storage_bytes(),
            "pairedDeviceBufferBytes":self.tile.as_ref().map(WrelaGpuSession::storage_bytes)
        })
    }

    pub fn check(
        &mut self,
        messages: &[Event],
        world: &World<'_>,
        step: u32,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let Self { cpu, gpu, tile, .. } = self;
        if !messages.is_empty() {
            let batch = || {
                messages
                    .iter()
                    .map(|m| (m.channel.as_str(), m.bytes.as_slice()))
            };
            for (channel, bytes) in batch() {
                if !cpu.push_channel(channel, bytes)? {
                    return Err(format!("Wasmtime rejected {channel} before step {step}").into());
                }
            }
            if !gpu.push_channels(batch())? {
                return Err(format!("GPU rejected input before step {step}").into());
            }
            if let Some(session) = tile.as_mut() {
                if step % 2 == 0 || !session.push_channels(batch())? {
                    return Err(format!("SRAM rejected input before step {step}").into());
                }
            }
        }
        cpu.step_v2(u64::MAX)?;
        gpu.run(1);
        let compare = |target, segment, actual: &[u8], reference: &[u8]| {
            compare_segment(&world.manifest, target, step, segment, actual, reference)
        };
        compare("Wasmtime", "state", cpu.state(), world.state())?;
        compare("Wasmtime", "input", cpu.input(), world.input())?;
        compare("Wasmtime", "output", cpu.output(), world.output())?;
        let check_frame = |target, mid: bool, frame: wrela_gpu::GpuFrame| -> Result<(), String> {
            compare(
                target,
                if mid { "midpoint" } else { "state" },
                frame.state(),
                world.state(),
            )?;
            compare(
                target,
                if mid { "midpoint input" } else { "input" },
                frame.input(),
                world.input(),
            )?;
            compare(
                target,
                if mid { "midpoint output" } else { "output" },
                frame.output(),
                world.output(),
            )
        };
        check_frame("GPU", false, gpu.read_frame()?)?;
        if let Some(session) = tile.as_ref() {
            if step % 2 == 1 {
                session.run(1);
                check_frame("SRAM", true, session.read_midpoint_frame()?)?;
            } else {
                check_frame("SRAM", false, session.read_frame()?)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn changed_device_slot_reports_the_first_owner_and_preserves_last_commit() {
    use std::path::Path;
    use wrela_tune::oracle::OracleClient;
    use wrela_tune::world::{
        live::{Live, Plan},
        tape::Tape,
    };
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let mut worker = OracleClient::discover(Some(&path))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let src = include_bytes!("../../../../cartridges/examples/Packet.Wrela");
    let program = DirectBuild::compile(&mut worker, src).unwrap();
    let tape: Tape = serde_json::from_str(r#"{"version":1,"ticks":2,"events":[]}"#).unwrap();
    let plan = Plan {
        linked: src,
        dependencies: &[],
        tape: &tape,
        detectors: &[],
    };
    let mut live = Live::start(&mut worker, plan).unwrap();
    let mut comparison = Replicas::load(&program, live.world(), None, &mut None, None).unwrap();
    live.advance_one(|events, w| comparison.check(events, w, 1).map_err(|e| e.to_string()))
        .unwrap();
    let verified = live.world().state().to_vec();
    let mut faulty = verified.clone();
    let col = program.abi.metadata["columns"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "field.signal")
        .unwrap();
    let slot = col["off"].as_u64().unwrap() as usize + 4;
    faulty[slot] ^= 1;
    comparison.gpu.write_state(&faulty).unwrap();
    let err = live
        .advance_one(|events, w| comparison.check(events, w, 2).map_err(|e| e.to_string()))
        .unwrap_err();
    eprintln!("{err}");
    assert!(
        err.contains("GPU diverged at step 2")
            && err.contains("field.signal[1] i32 +0")
            && !err.contains("0x02")
            && !err.contains("0x03"),
        "{err}"
    );
    assert_eq!(live.tick(), 1);
    assert_eq!(live.world().state(), verified);
}

#[cfg(test)]
#[test]
fn unsigned_delay_uses_each_entering_tick_on_both_sides_of_the_sign_bit() {
    use std::path::Path;
    use wrela_tune::oracle::{Operation, OracleClient};
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../spec/.lake/build/bin/wrela-oracle");
    let mut worker = OracleClient::discover(Some(&path))
        .unwrap()
        .spawn_worker()
        .unwrap();
    let fixture = include_str!("../../tests/fixtures/regions/Interval.Wrela");
    let clocks = fixture.replace(
        "clock c = @1x;",
        "clock c = @1x; clock ready = delay(2147483649);",
    );
    let variant = clocks.replace("sample @c", "sample @ready");
    assert_ne!(variant, fixture);
    let error = worker
        .request(Operation::Inspect, variant.as_bytes(), "abi")
        .unwrap();
    assert!(!error.accepted);
    assert_eq!(error.metadata["code"], "E3006");
    let legal = clocks
        .replace("dynamics shift", "field opened[Sensor] : i32 = 0; dynamics shift")
        .replace("law closed", "dynamics mark @ready (locality: 0, rewind: none) { for i: Sensor { shear opened[i] += 1; } } law closed")
        .replace("probe seen", "probe opens { reduce(+, 0, for i: Sensor => opened[i]); } probe seen");
    let src = legal.as_bytes();
    let build = DirectBuild::compile(&mut worker, src).unwrap();
    let shader = worker.request(Operation::Inspect, src, "sram").unwrap();
    assert!(shader.accepted, "{}", shader.metadata);
    assert_eq!(shader.metadata["stepsPerDispatch"], 2);
    let mut context = None;
    let world = World::load(&mut worker, src).unwrap();
    let mut replicas = Replicas::load(&build, &world, Some(&shader), &mut context, None).unwrap();
    let backend = replicas.adapter["backend"].as_str().unwrap_or("");
    let device_type = replicas.adapter["deviceType"].as_str().unwrap_or("");
    let adapter_name = replicas.adapter["name"].as_str().unwrap_or("");
    let adapter_low = adapter_name.to_ascii_lowercase();
    assert!(
        matches!(backend, "Metal" | "Vulkan" | "Dx12")
            && matches!(device_type, "IntegratedGpu" | "DiscreteGpu")
            && !adapter_name.is_empty()
            && !adapter_low.contains("llvmpipe")
            && !adapter_low.contains("swiftshader")
            && !adapter_low.contains("lavapipe"),
        "expected physical hardware GPU adapter, got {}",
        replicas.adapter
    );
    let offset = |field: &str| {
        build.abi.metadata["columns"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == field)
            .unwrap()["off"]
            .as_u64()
            .unwrap() as usize
    };
    let target = offset("field.target");
    let hits = offset("field.hits");
    let alias = ((hits - offset("field.stock")) / 4) as u32;
    assert!(alias > 256);
    let mut initial = world.state().to_vec();
    initial[hits..hits + 4].copy_from_slice(&11i32.to_le_bytes());
    let input = world.input().to_vec();
    let output = world.output().to_vec();
    drop(world);
    let paired = replicas.tile.as_mut().unwrap();
    // The conserved unit visits 256 at odd boundaries and 254 at even ones.
    // A signed predicate would emit on the first negative-control prefix.
    for tick in [
        0,
        i32::MAX as u32,
        1u32 << 31,
        (1u32 << 31) + 1,
        u32::MAX - 2,
    ] {
        for idx in [254u32, 256, 257, alias, u32::MAX] {
            initial[..4].copy_from_slice(&tick.to_le_bytes());
            initial[target..target + 4].copy_from_slice(&idx.to_le_bytes());
            replicas.cpu.state_mut().copy_from_slice(&initial);
            replicas.gpu.write_frame(&initial, &input, &output).unwrap();
            paired.write_frame(&initial, &input, &output).unwrap();
            paired.run(1);
            let mut memory = [&initial[..], &input, &output].concat();
            let mut seen = 11;
            let mut fires = 0;
            for delta in 0..2 {
                let request = [&1u32.to_le_bytes()[..], &memory].concat();
                let reference = worker
                    .request_bytes(Operation::RunV2, src, &request)
                    .unwrap();
                let checked = worker
                    .request_bytes(Operation::CrossCheckV2, src, &request)
                    .unwrap();
                assert!(reference.accepted, "{}", reference.metadata);
                assert!(checked.accepted, "{}", checked.metadata);
                assert_eq!(checked.artifact, reference.artifact);
                if tick + delta >= 2147483649 {
                    fires += 1;
                }
                assert_eq!(
                    reference.metadata["probes"]["opens"], fires,
                    "tick {tick}, offset {delta}"
                );
                if idx == 256 - 2 * delta {
                    seen += 1;
                }
                assert_eq!(
                    reference.metadata["probes"]["seen"], seen,
                    "tick {tick}, target {idx}, offset {delta}"
                );
                memory = reference.artifact;
                let expected = &memory[..initial.len()];
                assert_eq!(&memory[initial.len()..], [&input[..], &output].concat());
                assert_eq!(&expected[..4], &(tick + delta + 1).to_le_bytes());
                replicas.cpu.step_v2(u64::MAX).unwrap();
                replicas.gpu.run(1);
                let sram = if delta == 0 {
                    paired.read_midpoint_frame()
                } else {
                    paired.read_frame()
                }
                .unwrap();
                assert_eq!(replicas.cpu.input(), input);
                assert_eq!(replicas.cpu.output(), output);
                let gpu = replicas.gpu.read_frame().unwrap();
                for (label, state) in [
                    ("Wasm", replicas.cpu.state()),
                    ("Metal", gpu.state()),
                    ("SRAM", sram.state()),
                ] {
                    assert_eq!(
                        state.iter().zip(expected).position(|(a, b)| a != b),
                        None,
                        "{label}, tick {tick}, target {idx}, offset {delta}"
                    );
                    assert_eq!(state.len(), expected.len());
                }
                assert_eq!(gpu.bytes(), memory);
                assert_eq!(sram.bytes(), memory);
            }
        }
    }
}
