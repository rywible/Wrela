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
            actual.len(),
            reference.len()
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
        self.check_sampled(messages, world, step, false).map(|_| ())
    }

    pub fn check_sampled(
        &mut self,
        messages: &[Event],
        world: &World<'_>,
        step: u32,
        sample: bool,
    ) -> Result<Option<shadow::Sample>, Box<dyn std::error::Error>> {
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
        let before = sample.then(|| cpu.linear_memory()[..cpu.layout().total_bytes()].to_vec());
        let fuel = cpu.step_v2(u64::MAX)?;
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
        Ok(before.map(|before| shadow::Sample::new(before, cpu, fuel)))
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

/// Test/inspection-only native replay. Its authority is an owned byte copy,
/// never a Live handle or the original CPU/GPU replica. Aggregate counters
/// stay in the explicitly requested diagnostic; no frames leave this module.
pub(super) mod shadow {
    use serde_json::{Value, json};
    use std::{
        sync::{
            Arc,
            atomic::{AtomicU8, Ordering},
            mpsc::{self, SyncSender, TrySendError},
        },
        thread::{self, JoinHandle},
        time::Instant,
    };
    use wrela_host::{MemoryLayout, WrelaInstance};
    use wrela_tune::world::{World, live::CommitReceipt};

    pub const MAX_LAYOUT_BYTES: usize = 1024 * 1024;
    pub const MAX_ARTIFACT_BYTES: usize = 2 * 1024 * 1024;
    const STEP_FUEL: u64 = 2_000_000;
    const SESSION_FUEL: u64 = 6_000_000;
    const MAX_ATTEMPTS: u32 = 12;
    const OPEN: u8 = 0;
    const BUSY: u8 = 1;
    const STOPPED: u8 = 2;

    pub struct Sample {
        before: Vec<u8>,
        after: Vec<u8>,
        incumbent_fuel: u64,
    }

    impl Sample {
        pub fn new(before: Vec<u8>, incumbent: &WrelaInstance, incumbent_fuel: u64) -> Self {
            let after = incumbent.linear_memory()[..before.len()].to_vec();
            Self {
                before,
                after,
                incumbent_fuel,
            }
        }

        pub fn captured_bytes(&self) -> usize {
            self.before.len() + self.after.len()
        }
    }

    /// Distinct from the interpreter's initialized-prefix evidence. Only the
    /// locally metered native comparison can fund and admit this optional Scout.
    #[derive(Default)]
    pub struct ColdPrice {
        pub refusal: Option<&'static str>,
        segment: Option<&'static str>,
        matched: u32,
        incumbent: u64,
        candidate: u64,
        reserved: u64,
    }

    impl ColdPrice {
        fn charge(&self) -> u64 {
            self.incumbent + self.candidate + self.reserved
        }

        pub fn report(&self) -> Value {
            json!({
                "backend":"Wasmtime", "pairedColdFramesMatched":self.matched,
                "coldScratchPoisonChecked":self.matched == 2,
                "incumbentGuestFuel":self.incumbent, "candidateGuestFuel":self.candidate,
                "reservedOnRejectedNativeStep":self.reserved, "totalGuestFuelCharge":self.charge(),
                "firstDivergentSegment":self.segment, "refusal":self.refusal,
                "decodedColdExecutionChecked":false
            })
        }
    }

    pub fn cold_preflight(
        incumbent: &mut WrelaInstance,
        candidate: &mut WrelaInstance,
        initial: &World<'_>,
    ) -> ColdPrice {
        let mut price = ColdPrice::default();
        let l = incumbent.layout();
        if l != candidate.layout()
            || l.total_bytes() > MAX_LAYOUT_BYTES
            || initial.observations()["elapsedSteps"] != 0
        {
            price.refusal = Some("coldFrameShapeRejected");
            return price;
        }
        // Lean checked equal initialization with zero table, evaluation and
        // scratch. Preserve its exact persistent bytes, never a live snapshot.
        let mut frame = vec![0; l.total_bytes()];
        frame[..l.input_offset()].copy_from_slice(initial.state());
        frame[l.input_offset()..l.table_offset()].copy_from_slice(initial.input());
        frame[l.output_offset()..l.eval_offset()].copy_from_slice(initial.output());
        for poison in [0, 0xa5] {
            frame[l.scratch_offset()..].fill(poison);
            let mut pair = [0; 2];
            for (arm, vm) in [&mut *incumbent, &mut *candidate].into_iter().enumerate() {
                if SESSION_FUEL - price.charge() < STEP_FUEL {
                    price.refusal = Some("coldFuelReservationUnavailable");
                    return price;
                }
                if vm.restore_state_region(&frame).is_err() {
                    price.refusal = Some("coldRestoreRejected");
                    return price;
                }
                let Ok(fuel) = vm.step_v2(STEP_FUEL) else {
                    price.reserved += STEP_FUEL;
                    price.refusal = Some("coldNativeStepRejected");
                    return price;
                };
                pair[arm] = fuel;
                if arm == 0 {
                    price.incumbent += fuel;
                } else {
                    price.candidate += fuel;
                }
            }
            let n = l.total_bytes();
            price.segment = first_divergent_segment(
                l,
                &incumbent.linear_memory()[..n],
                &candidate.linear_memory()[..n],
            );
            if price.segment.is_some() {
                price.refusal = Some("coldSuccessorDiverged");
                return price;
            }
            price.matched += 1;
            if pair[1] == 0 || pair[1] >= pair[0] {
                price.refusal = Some("coldFuelNotStrictlyLower");
                return price;
            }
        }
        if SESSION_FUEL - price.charge() < STEP_FUEL {
            price.refusal = Some("coldLeftNoLiveFuelReservation");
        }
        price
    }

    /// Exactly one captured/queued/running sample may exist at once. Losing
    /// the matching commit receipt, or dropping locally, frees its slot.
    pub struct Ticket {
        slot: Arc<AtomicU8>,
        boundary: u64,
    }

    impl Drop for Ticket {
        fn drop(&mut self) {
            let _ = self
                .slot
                .compare_exchange(BUSY, OPEN, Ordering::AcqRel, Ordering::Acquire);
        }
    }

    struct Job {
        ticket: Ticket,
        boundary: u64,
        sample: Sample,
    }

    #[derive(Default)]
    struct Ledger {
        attempted: u32,
        matched: u32,
        metered: u64,
        trap_reserve: u64,
        restored_bytes: u64,
        incumbent: u128,
        candidate: u64,
        first_boundary: Option<u64>,
        last_matched_boundary: Option<u64>,
        first_rejection: Option<Value>,
        stop: Option<&'static str>,
    }

    impl Ledger {
        fn probe(&mut self, vm: &mut WrelaInstance, job: &Job, setup_fuel: u64) {
            let Job {
                boundary, sample, ..
            } = job;
            if self.attempted >= MAX_ATTEMPTS {
                self.stop = Some("attemptLimit");
                return;
            }
            let remaining = SESSION_FUEL - setup_fuel - self.metered - self.trap_reserve;
            if remaining < STEP_FUEL {
                // Do not bias the pair by executing with a smaller cap late in the run.
                self.stop = Some("remainingFuelBelowProbeReservation");
                return;
            }
            self.attempted += 1;
            self.first_boundary.get_or_insert(*boundary);
            let l = vm.layout();
            let mut reject = |reason, segment| {
                self.first_rejection = Some(json!({
                    "boundary":boundary, "reason":reason, "segment":segment
                }));
                self.stop = Some("candidateRejected");
            };
            if sample.after.len() != l.total_bytes() || sample.before.len() != l.total_bytes() {
                reject("unexpectedFrameLength", None);
                return;
            }
            if vm.restore_state_region(&sample.before).is_err() {
                reject("restoreRejected", None);
                return;
            }
            self.restored_bytes += sample.before.len() as u64;
            let Ok(fuel) = vm.step_v2(STEP_FUEL) else {
                // step_v2 gives no reliable residual count on failure. Bill the full reservation.
                self.trap_reserve += STEP_FUEL;
                reject("nativeStepRejected", None);
                return;
            };
            self.metered += fuel;
            let got = &vm.linear_memory()[..l.total_bytes()];
            if let Some(seg) = first_divergent_segment(l, got, &sample.after) {
                reject("differentSuccessor", Some(seg));
                return;
            }
            self.matched += 1;
            self.last_matched_boundary = Some(*boundary);
            self.incumbent += u128::from(sample.incumbent_fuel);
            self.candidate += fuel;
            if self.attempted >= MAX_ATTEMPTS {
                self.stop = Some("attemptLimit");
            } else if SESSION_FUEL - setup_fuel - self.metered - self.trap_reserve < STEP_FUEL {
                self.stop = Some("remainingFuelBelowProbeReservation");
            }
        }
    }

    fn first_divergent_segment(
        l: MemoryLayout,
        got: &[u8],
        expected: &[u8],
    ) -> Option<&'static str> {
        let ranges = [
            ("state", l.state_offset(), l.input_offset()),
            ("input", l.input_offset(), l.table_offset()),
            ("table", l.table_offset(), l.output_offset()),
            ("output", l.output_offset(), l.eval_offset()),
            ("eval", l.eval_offset(), l.scratch_offset()),
            ("scratch", l.scratch_offset(), l.total_bytes()),
        ];
        ranges
            .into_iter()
            .find_map(|(name, a, b)| (got[a..b] != expected[a..b]).then_some(name))
    }

    pub struct Scanner {
        stride: u32,
        slot: Arc<AtomicU8>,
        tx: Option<SyncSender<Job>>,
        worker: Option<JoinHandle<(Ledger, u128)>>,
        offered: u64,
        skipped_busy: u64,
        skipped_closed: u64,
        submitted: u64,
        captured_bytes: u64,
        setup_us: u128,
        cold: Option<ColdPrice>,
    }

    impl Scanner {
        pub fn start(vm: WrelaInstance, stride: u32, setup_us: u128) -> std::io::Result<Self> {
            Self::start_after(vm, stride, setup_us, None)
        }

        pub fn start_after(
            mut vm: WrelaInstance,
            stride: u32,
            setup_us: u128,
            cold: Option<ColdPrice>,
        ) -> std::io::Result<Self> {
            if stride == 0 || vm.layout().total_bytes() > MAX_LAYOUT_BYTES {
                return Err(std::io::Error::other("invalid shadow bounds"));
            }
            if cold
                .as_ref()
                .is_some_and(|c| c.refusal.is_some() || c.matched != 2)
            {
                return Err(std::io::Error::other("unadmitted cold preflight"));
            }
            let setup_fuel = cold.as_ref().map_or(0, ColdPrice::charge);
            let slot = Arc::new(AtomicU8::new(OPEN));
            let (tx, rx) = mpsc::sync_channel::<Job>(1);
            let worker = thread::Builder::new()
                .name("wrela-shadow".into())
                .spawn(move || {
                    let mut ledger = Ledger::default();
                    let mut probe_us = 0;
                    while let Ok(job) = rx.recv() {
                        let start = Instant::now();
                        ledger.probe(&mut vm, &job, setup_fuel);
                        probe_us += start.elapsed().as_micros();
                        if ledger.stop.is_some() {
                            job.ticket.slot.store(STOPPED, Ordering::Release);
                            break;
                        }
                    }
                    (ledger, probe_us)
                })?;
            Ok(Self {
                stride,
                slot,
                tx: Some(tx),
                worker: Some(worker),
                offered: 0,
                skipped_busy: 0,
                skipped_closed: 0,
                submitted: 0,
                captured_bytes: 0,
                setup_us,
                cold,
            })
        }

        pub fn reserve(&mut self, boundary: u64) -> Option<Ticket> {
            if boundary == 0 || boundary % u64::from(self.stride) != 0 {
                return None;
            }
            self.offered += 1;
            match self
                .slot
                .compare_exchange(OPEN, BUSY, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => Some(Ticket {
                    slot: self.slot.clone(),
                    boundary,
                }),
                Err(BUSY) => {
                    self.skipped_busy += 1;
                    None
                }
                Err(_) => {
                    self.skipped_closed += 1;
                    None
                }
            }
        }

        pub fn record_capture(&mut self, sample: &Sample) {
            self.captured_bytes += sample.captured_bytes() as u64;
        }

        pub fn submit(&mut self, ticket: Ticket, receipt: CommitReceipt<'_>, sample: Sample) {
            let boundary = receipt.boundary();
            if boundary != ticket.boundary || !Arc::ptr_eq(&self.slot, &ticket.slot) {
                self.skipped_closed += 1;
                return;
            }
            let job = Job {
                ticket,
                boundary,
                sample,
            };
            if let Some(tx) = &self.tx {
                match tx.try_send(job) {
                    Ok(()) => self.submitted += 1,
                    Err(TrySendError::Full(_)) => self.skipped_busy += 1,
                    Err(TrySendError::Disconnected(_)) => {
                        self.slot.store(STOPPED, Ordering::Release);
                        self.skipped_closed += 1;
                    }
                }
            }
        }

        fn close(&mut self) -> Option<(Ledger, u128)> {
            self.tx.take();
            self.worker.take()?.join().ok()
        }

        pub fn finish(mut self) -> Value {
            let result = self.close();
            let mut out = json!({
                "scope":"sameSourceScalarNativeObservationOnly",
                "executionAuthority":false, "deployed":false,
                "stride":self.stride, "eligibleAttemptSlots":self.offered,
                "skippedBusy":self.skipped_busy, "skippedClosed":self.skipped_closed,
                "submittedCommittedSamples":self.submitted, "capturedBytes":self.captured_bytes,
                "shadowSetupUs":self.setup_us, "attemptLimit":MAX_ATTEMPTS,
                "guestFuelReservationPerAttempt":STEP_FUEL, "guestFuelSessionLimit":SESSION_FUEL,
                "status":if result.is_some() {"finished"} else {"workerFailed"}
            });
            if let Some(cold) = &self.cold {
                out["nativeColdPreflight"] = cold.report();
                if let Some((l, _)) = &result {
                    out["totalScoutGuestFuelCharge"] =
                        (cold.charge() + l.metered + l.trap_reserve).into();
                }
            }
            if let Some((l, probe_us)) = result {
                out["attempts"] = l.attempted.into();
                out["matched"] = l.matched.into();
                out["observedCandidateGuestFuel"] = l.metered.into();
                out["reservedChargeOnRejectedStep"] = l.trap_reserve.into();
                out["totalProbingGuestFuelCharge"] = (l.metered + l.trap_reserve).into();
                out["restoredBytes"] = l.restored_bytes.into();
                out["shadowProbeUs"] = json!(probe_us);
                out["matchedIncumbentGuestFuel"] = l.incumbent.to_string().into();
                out["matchedCandidateGuestFuel"] = l.candidate.into();
                out["firstAttemptedBoundary"] = l.first_boundary.into();
                out["lastMatchedBoundary"] = l.last_matched_boundary.into();
                out["firstRejectedProbe"] = l.first_rejection.into();
                out["terminalReason"] = l.stop.into();
            }
            out
        }
    }

    impl Drop for Scanner {
        fn drop(&mut self) {
            // A trap is fuel-bounded. Reap even on the main path's error,
            // and never detach a worker containing a private frame.
            let _ = self.close();
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::{path::Path, time::Duration};
        use wrela_host::{CartridgeManifest, WrelaHost};
        use wrela_tune::{
            oracle::{Operation, OracleClient, OracleWorker},
            world::{
                live::{Live, Plan},
                tape::Tape,
            },
        };

        fn assert_frame(live: &Live<'_>, vm: &WrelaInstance) {
            assert!(live.world().state() == vm.state(), "state");
            assert!(live.world().input() == vm.input(), "input");
            assert!(live.world().output() == vm.output(), "output");
        }

        fn pair(
            sc: &mut Scanner,
            live: &mut Live<'_>,
            vm: &mut WrelaInstance,
            tamper: bool,
        ) -> bool {
            let boundary = u64::from(live.tick()) + 1;
            let Some(ticket) = sc.reserve(boundary) else {
                return false;
            };
            // Busy means one slot, even if no worker has started the probe.
            assert!(sc.reserve(boundary).is_none());
            let mut sample = None;
            let receipt = live
                .advance_receipted(|events, w| {
                    for e in events {
                        assert!(vm.push_channel(&e.channel, &e.bytes)?);
                    }
                    let before = vm.linear_memory()[..vm.layout().total_bytes()].to_vec();
                    let fuel = vm.step_v2(u64::MAX)?;
                    assert!(
                        w.state() == vm.state()
                            && w.input() == vm.input()
                            && w.output() == vm.output()
                    );
                    let mut frame = Sample::new(before, vm, fuel);
                    if tamper {
                        // Independent mutant, outside the old first 48-byte spill.
                        frame.after[vm.layout().total_bytes() - 1] ^= 1;
                    }
                    sample = Some(frame);
                    Ok(())
                })
                .unwrap()
                .unwrap();
            let sample = sample.unwrap();
            sc.record_capture(&sample);
            sc.submit(ticket, receipt, sample);
            let until = Instant::now() + Duration::from_secs(10);
            while sc.slot.load(Ordering::Acquire) == BUSY {
                assert!(
                    Instant::now() < until,
                    "shadow did not reap its finite probe"
                );
                thread::sleep(Duration::from_millis(1));
            }
            true
        }

        fn linked(worker: &mut OracleWorker, path: &Path) -> Vec<u8> {
            let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
            let p = root.join(path);
            let src = worker.link_file(&p, &std::fs::read(&p).unwrap()).unwrap();
            assert!(src.accepted);
            src.artifact
        }

        fn frontier_shadow(stage: &str, selected: bool) {
            let client = OracleClient::discover(None).unwrap();
            let mut worker = client.spawn_worker().unwrap();
            let mut unobserved = client.spawn_worker().unwrap();
            let src = linked(
                &mut worker,
                Path::new("cartridges/showcase/FrontierWorld.Wrela"),
            );
            let abi = worker.request(Operation::Inspect, &src, "abi").unwrap();
            let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
            let old = worker.request(Operation::Inspect, &src, "wasm").unwrap();
            let alt = worker.request(Operation::Inspect, &src, stage).unwrap();
            let status = alt.metadata["status"].as_str().unwrap_or("missing");
            assert!(
                old.accepted && alt.accepted && old.artifact != alt.artifact,
                "optional Frontier artifact was not admitted: {status}"
            );
            if selected {
                assert_eq!(alt.metadata["shadowVariant"], "selectedReachV1");
                assert_eq!(
                    alt.metadata["requiredColdPreflight"],
                    "fuelBoundedWasmtimeSixSegmentsV1"
                );
                assert_eq!(alt.metadata["decodedColdExecutionChecked"], false);
                assert!(alt.artifact.len() < old.artifact.len());
            }
            let host = WrelaHost::with_layout(manifest.layout().into()).unwrap();
            let bind = |a: &wrela_tune::oracle::OracleReply| {
                host.instantiate_cartridge(
                    &a.artifact,
                    &a.metadata,
                    CartridgeManifest::parse(&abi.metadata).unwrap(),
                )
                .unwrap()
            };
            let mut original = bind(&old);
            let mut treatment = bind(&alt);
            let events: Vec<_> = [0x0027_2b01u32, 0x0f9b_1219, 0x1a3f_bb08]
                .into_iter()
                .enumerate()
                .map(|(at, v)| json!({"at":at+1,"channel":"env_drive","bytes":v.to_le_bytes()}))
                .collect();
            // Boundary one is the minimal cold, no-input regression.
            let tape: Tape =
                serde_json::from_value(json!({"version":1,"ticks":5,"events":events})).unwrap();
            let plan = Plan {
                linked: &src,
                dependencies: &[],
                tape: &tape,
                detectors: &[],
            };
            let mut live = Live::start(&mut worker, plan).unwrap();
            let cold = selected.then(|| {
                let mut frozen = bind(&old);
                let mut tie = bind(&old);
                let equal = cold_preflight(&mut frozen, &mut tie, live.world());
                assert_eq!(equal.refusal, Some("coldFuelNotStrictlyLower"));
                assert_eq!(equal.matched, 1);
                assert!(equal.charge() > 0);
                let cold = cold_preflight(&mut frozen, &mut treatment, live.world());
                assert_eq!(cold.refusal, None);
                cold
            });
            let mut scout = Scanner::start_after(treatment, 1, 0, cold).unwrap();
            let mut control = Scanner::start(bind(&alt), 1, 0).unwrap();
            original.state_mut().copy_from_slice(live.world().state());
            original.input_mut().copy_from_slice(live.world().input());
            original.output_mut().copy_from_slice(live.world().output());
            // Poison the private replica only; the checked world state is unchanged.
            original.scratch_mut().fill(0xa5);
            let mut without_probe = Live::start(&mut unobserved, plan).unwrap();
            assert!(scout.reserve(0).is_none());
            // A reserved, but rolled-back, boundary must not become a probe.
            let ticket = scout.reserve(1).unwrap();
            assert!(
                live.advance_receipted(|_, _| Err("withhold this transition".into()))
                    .is_err()
            );
            assert_eq!(live.tick(), 0);
            drop(ticket);
            for i in 0..3 {
                without_probe.advance_one(|_, _| Ok(())).unwrap();
                assert!(pair(&mut scout, &mut live, &mut original, false));
                assert_frame(&without_probe, &original);
                assert_eq!(live.tick(), i + 1);
            }
            // The same alternative also has to stop on a mismatch *after*
            // a valid sample, and the failed comparison still costs work.
            without_probe.advance_one(|_, _| Ok(())).unwrap();
            assert!(pair(&mut control, &mut live, &mut original, false));
            assert_frame(&without_probe, &original);
            without_probe.advance_one(|_, _| Ok(())).unwrap();
            assert!(pair(&mut control, &mut live, &mut original, true));
            assert_frame(&without_probe, &original);
            assert!(control.reserve(6).is_none(), "rejected mutant must stop");
            let s = scout.finish();
            let c = control.finish();
            assert_eq!(s["submittedCommittedSamples"], 3);
            assert_eq!(s["firstAttemptedBoundary"], 1);
            assert_eq!(s["lastMatchedBoundary"], 3);
            assert_eq!(s["deployed"], false);
            assert_eq!(s["attempts"], 3);
            assert_eq!(s["matched"], 3);
            assert!(s["firstRejectedProbe"].is_null());
            let price = s["totalProbingGuestFuelCharge"].as_u64().unwrap();
            assert!(price > 0 && price <= 3 * STEP_FUEL);
            assert_eq!(c["matched"], 1);
            assert_eq!(c["attempts"], 2);
            assert_eq!(c["lastMatchedBoundary"], 4);
            let cost = c["totalProbingGuestFuelCharge"].as_u64().unwrap();
            assert!(cost > 0 && cost <= 2 * STEP_FUEL);
            assert_eq!(
                c["firstRejectedProbe"],
                json!({
                    "boundary":5, "reason":"differentSuccessor", "segment":"scratch"
                })
            );
            if selected {
                let incumbent: u64 = s["matchedIncumbentGuestFuel"]
                    .as_str()
                    .unwrap()
                    .parse()
                    .unwrap();
                let candidate = s["matchedCandidateGuestFuel"].as_u64().unwrap();
                assert!(0 < candidate && candidate < incumbent);
                assert_eq!(s["nativeColdPreflight"]["pairedColdFramesMatched"], 2);
                let charge = s["totalScoutGuestFuelCharge"].as_u64().unwrap();
                assert!(charge > candidate && charge <= SESSION_FUEL);
                println!(
                    "Selected reach matched three fresh frames; Wasmtime fuel {incumbent} -> {candidate} (including preflight, scout charge {charge})"
                );
            } else {
                println!(
                    "Frontier scalar matched three fresh frames; independent scratch mutant rejected"
                );
            }
        }

        #[test]
        fn actual_frontier_weather_controls_feed_only_fresh_shadow_receipts() {
            frontier_shadow("wasm-scalar", false);
        }

        #[test]
        fn checked_selected_reach_shadow_measures_real_fresh_frontier_commits() {
            frontier_shadow("wasm-selected-reach-shadow", true);
        }

        #[test]
        fn mill_shadow_repeats_after_real_restore_and_stops_at_its_own_limit() {
            let client = OracleClient::discover(None).unwrap();
            let mut worker = client.spawn_worker().unwrap();
            let src = linked(
                &mut worker,
                Path::new("cartridges/showcase/MillFrontier.Wrela"),
            );
            let abi = worker.request(Operation::Inspect, &src, "abi").unwrap();
            let old = worker.request(Operation::Inspect, &src, "wasm").unwrap();
            let alt = worker
                .request(Operation::Inspect, &src, "wasm-scalar")
                .unwrap();
            let bind = |a: &wrela_tune::oracle::OracleReply| {
                let manifest = CartridgeManifest::parse(&abi.metadata).unwrap();
                WrelaHost::with_layout(manifest.layout().into())
                    .unwrap()
                    .instantiate_cartridge(&a.artifact, &a.metadata, manifest)
                    .unwrap()
            };
            let mut original = bind(&old);
            let attempts_limit = MAX_ATTEMPTS + 3;
            let mut events =
                vec![json!({"at":0,"channel":"env_config","bytes":5u32.to_le_bytes()})];
            for at in 0..attempts_limit {
                let action = if at % 2 == 0 { 2u32 } else { 7u32 };
                events.push(json!({"at":at,"channel":"actor_cmd","bytes":action.to_le_bytes()}));
            }
            let tape: Tape = serde_json::from_value(json!({
                "version":1, "ticks":attempts_limit, "events":events
            }))
            .unwrap();
            let plan = Plan {
                linked: &src,
                dependencies: &[],
                tape: &tape,
                detectors: &[],
            };
            let mut paused = Live::start(&mut worker, plan).unwrap();
            paused.advance_one(|_, _| Ok(())).unwrap();
            let mut archive = Vec::new();
            paused.save(&mut archive).unwrap();
            drop(paused);
            let (mut live, _) =
                Live::restore(&mut worker, plan, 1, &[], &mut archive.as_slice()).unwrap();
            original.state_mut().copy_from_slice(live.world().state());
            original.input_mut().copy_from_slice(live.world().input());
            original.output_mut().copy_from_slice(live.world().output());
            let mut scanner = Scanner::start(bind(&alt), 1, 0).unwrap();
            let mut matched_paid_action = false;
            while live.tick() < attempts_limit {
                if pair(&mut scanner, &mut live, &mut original, false) {
                    matched_paid_action |=
                        live.world().read_field::<i32>("last_spent_mj", 0).unwrap() > 0;
                } else {
                    live.advance_one(|_, _| Ok(())).unwrap();
                }
            }
            let s = scanner.finish();
            assert!(matched_paid_action);
            assert_eq!(s["firstAttemptedBoundary"], 2);
            assert_eq!(s["attempts"], MAX_ATTEMPTS);
            assert_eq!(s["matched"], MAX_ATTEMPTS);
            assert_eq!(s["lastMatchedBoundary"], MAX_ATTEMPTS + 1);
            assert_eq!(s["terminalReason"], "attemptLimit");
            assert!(s["firstRejectedProbe"].is_null());
            let fuel = s["totalProbingGuestFuelCharge"].as_u64().unwrap();
            assert!(fuel > 0 && fuel <= SESSION_FUEL);
            assert_eq!(live.tick(), attempts_limit);
            println!(
                "Mill scalar matched {MAX_ATTEMPTS} fresh boundaries after restore; incumbent {} candidate {fuel} guest fuel",
                s["matchedIncumbentGuestFuel"].as_str().unwrap()
            );
        }
    }
}
