//! Exact observation comparisons. Only the Lean worker lowers the
//! program. The host copies and compares every returned byte.
use super::{GpuContext, OracleReply, WrelaHost};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::time::Instant;
use wrela_host::{fnv1a_64, HostConfig, ReturnVal, WrelaModule};

type Error = Box<dyn std::error::Error>;

use std::sync::{Arc, mpsc};
use std::time::Duration;
use wrela_tune::oracle::{Operation, OracleClient, OracleWorker};
use wrela_web::dialogue_server::{AlcoveExtent, AlcoveFrame, AlcoveFramePoll};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct AlcovePose {
    pub tick: u64,
    pub header_tick: u32,
    pub position_mm: [i32; 3],
    pub look_dir_q14: [i32; 3],
}

struct AlcoveCapture {
    extent: AlcoveExtent,
    pose: AlcovePose,
    state: Arc<[u8]>,
}

impl AlcoveCapture {
    fn still_current(&self, pose: AlcovePose, state: &[u8]) -> bool {
        self.pose == pose && self.state.as_ref() == state
    }
}

struct NativeAlcoveProgram {
    artifact: Vec<u8>,
    program: WrelaModule,
    workers: usize,
}

/// One renderer per local session, with no waiting HTTP caller and no
/// queued backlog. Exact state/pose comparisons stay inside the backend.
pub(crate) struct AlcoveWorker {
    extent: AlcoveExtent,
    send: mpsc::SyncSender<AlcoveCapture>,
    receive: mpsc::Receiver<(AlcoveCapture, Option<AlcoveFrame>)>,
    active: bool,
    cache: Option<(AlcoveCapture, AlcoveFrame)>,
    retry_at: Instant,
}

impl AlcoveWorker {
    pub(crate) fn new(
        client: OracleClient,
        linked: Arc<[u8]>,
        extent: AlcoveExtent,
    ) -> std::io::Result<Self> {
        let mut compiler: Option<OracleWorker> = None;
        let mut compiled = None;
        Self::spawn(extent, move |capture| {
            // A fresh Lean process must read and elaborate the exact linked cartridge.
            // Recheck the exact pose/state even when the sealed row program is resident.
            let budget = if compiler.is_some() { 3 } else { 8 };
            let deadline = Instant::now() + Duration::from_secs(budget);
            if compiler.is_none() {
                compiler = client.spawn_worker().ok();
            }
            let result = request_alcove(compiler.as_mut()?, &client, &linked, capture, deadline, true)
                .and_then(|wasm| run_wasm_inner(wasm, false, None, &capture.state,
                    Some((deadline, capture.extent)), Some(&mut compiled)).ok())
                .filter(|_| Instant::now() < deadline)
                .map(|(rgb, _)| rgb);
            if result.is_none() {
                compiler = None;
            }
            result
        })
    }

    fn spawn(extent: AlcoveExtent,
        mut render: impl FnMut(&AlcoveCapture) -> Option<Vec<u8>> + Send + 'static)
        -> std::io::Result<Self>
    {
        let (send, pending) = mpsc::sync_channel::<AlcoveCapture>(1);
        let (complete, receive) = mpsc::sync_channel(1);
        std::thread::Builder::new().name("wrela-alcove-observer".to_owned()).spawn(move || {
            while let Ok(capture) = pending.recv() {
                let image = render(&capture).map(|rgb| AlcoveFrame {
                    extent: capture.extent,
                    tick: capture.pose.tick,
                    header_tick: capture.pose.header_tick,
                    position_mm: capture.pose.position_mm,
                    look_dir_q14: capture.pose.look_dir_q14,
                    rgb,
                });
                if complete.send((capture, image)).is_err() {
                    return;
                }
            }
        })?;
        Ok(Self { extent, send, receive, active: false, cache: None, retry_at: Instant::now() })
    }

    pub(crate) fn poll(&mut self, pose: AlcovePose, state: &[u8]) -> AlcoveFramePoll {
        match self.receive.try_recv() {
            Ok((capture, frame)) => {
                self.active = false;
                if let Some(frame) = frame {
                    self.cache = capture.still_current(pose, state).then_some((capture, frame));
                } else {
                    self.cache = None;
                    self.retry_at = Instant::now() + Duration::from_secs(1);
                }
            }
            Err(mpsc::TryRecvError::Disconnected) => return AlcoveFramePoll::Unavailable,
            Err(mpsc::TryRecvError::Empty) => {}
        }
        if let Some((capture, frame)) = &self.cache {
            if capture.still_current(pose, state) {
                return AlcoveFramePoll::Ready(frame.clone());
            }
        }
        self.cache = None;
        if self.active {
            return AlcoveFramePoll::Pending;
        }
        if state.len() != 65_536 || Instant::now() < self.retry_at {
            return AlcoveFramePoll::Unavailable;
        }
        if self.send.try_send(AlcoveCapture { extent: self.extent, pose, state: Arc::from(state) }).is_ok() {
            self.active = true;
            AlcoveFramePoll::Pending
        } else {
            AlcoveFramePoll::Unavailable
        }
    }
}


#[test]
fn alcove_worker_drops_stale_work_without_queueing_a_backlog() {
    for extent in [AlcoveExtent::Standard, AlcoveExtent::Still] {
        check_alcove_worker_stale(extent);
    }
}

#[cfg(test)]
fn check_alcove_worker_stale(extent: AlcoveExtent) {
    let (started, events) = mpsc::channel();
    let (release, permits) = mpsc::channel();
    let mut worker = AlcoveWorker::spawn(extent, move |capture| {
        started.send(capture.pose).unwrap();
        permits.recv().ok()?;
        Some(vec![10, 20, 30])
    }).unwrap();
    let pose = AlcovePose {
        tick: 9, header_tick: 9, position_mm: [0, 1600, 0], look_dir_q14: [0, 0, 16384],
    };
    let turned = AlcovePose { look_dir_q14: [0, 0, -16384], ..pose };
    let state = vec![0; 65_536];
    assert!(matches!(worker.poll(pose, &state), AlcoveFramePoll::Pending));
    let seen = events.recv_timeout(Duration::from_secs(1)).unwrap();
    assert!(seen == pose);
    for _ in 0..100 {
        assert!(matches!(worker.poll(turned, &state), AlcoveFramePoll::Pending));
        assert!(events.try_recv().is_err(), "accepted a second job while blocked");
    }
    release.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(1);
    loop {
        assert!(matches!(worker.poll(turned, &state), AlcoveFramePoll::Pending),
                "returned an older pose after turning");
        if let Ok(seen) = events.try_recv() {
            assert!(seen == turned);
            break;
        }
        assert!(Instant::now() < deadline, "latest pose was not scheduled");
        std::thread::sleep(Duration::from_millis(1));
    }
    release.send(()).unwrap();
    let deadline = Instant::now() + Duration::from_secs(1);
    loop {
        if let AlcoveFramePoll::Ready(frame) = worker.poll(turned, &state) {
            assert_eq!(frame.extent, extent);
            assert_eq!(frame.look_dir_q14, turned.look_dir_q14);
            assert_eq!(frame.header_tick, turned.header_tick);
            break;
        }
        assert!(Instant::now() < deadline, "new pose did not complete");
        std::thread::sleep(Duration::from_millis(1));
    }
    let mut changed = state;
    changed[4096] = 1;
    assert!(matches!(worker.poll(turned, &changed), AlcoveFramePoll::Pending),
            "reused an older committed state at the same pose/tick");
    assert!(events.recv_timeout(Duration::from_secs(1)).unwrap() == turned);
}

fn request_alcove(
    oracle: &mut OracleWorker,
    client: &OracleClient,
    linked: &[u8],
    capture: &AlcoveCapture,
    deadline: Instant,
    native_camera: bool,
) -> Option<OracleReply> {
    let pose = capture.pose;
    let [x,y,z] = pose.position_mm;
    let [dx,dy,dz] = pose.look_dir_q14;
    let mut input = Vec::with_capacity(linked.len() + capture.state.len());
    input.extend_from_slice(linked);
    input.extend_from_slice(&capture.state);
    let mode = match (capture.extent, native_camera) {
        (AlcoveExtent::Standard, true) => "wasm-alcove-uniform-v1",
        (AlcoveExtent::Standard, false) => "wasm-alcove-v1",
        (AlcoveExtent::Still, true) => "wasm-alcove-uniform-still-v2",
        (AlcoveExtent::Still, false) => "wasm-alcove-still-v2",
    };
    let opts = format!(
        "snapshot-v1
{}
northlight_walled
{}
{}
{mode}
{x}
{y}
{z}
{dx}
{dy}
{dz}",
        linked.len(), capture.extent.width(), capture.extent.height()
    );
    oracle.compare_current(client, Operation::Scanout, &input, &opts,
                           || Instant::now() < deadline).ok()?
}


#[test]
fn native_alcove_camera_reuses_one_module_and_matches_specialized_words() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/NorthlightLiving.Wrela");
    let client = OracleClient::discover(None).unwrap();
    let mut oracle = client.spawn_worker().unwrap();
    let link = oracle.link_file(&path, &std::fs::read(&path).unwrap()).unwrap();
    assert!(link.accepted, "Northlight link admission: {}", link.metadata);
    let state = Arc::<[u8]>::from(
        wrela_tune::world::World::load_checked(&mut oracle, &link.artifact).unwrap().state()
    );
    // Include oblique, negative and antipodal directions; no synthetic
    // pixels or manually constructed camera rotation supply the comparison.
    for extent in [AlcoveExtent::Standard, AlcoveExtent::Still] {
        let mut cache = None;
        for (i, (position_mm, look_dir_q14)) in [
            ([-12000, 2400, -6000], [16384, 0, 0]),
            ([-12000, 2400, -6000], [-16384, 0, 0]),
            ([-12001, 2300, -5999], [102, -27, -16383]),
            ([0, 8000, 0], [0, 14189, 8192]),
        ].into_iter().enumerate() {
            // The existing low reference supports multiple checked probe poses;
            // a sealed still must use the committed visitor position in this state.
            let position_mm = if extent == AlcoveExtent::Still { [0, 8000, 0] } else { position_mm };
            let capture = AlcoveCapture {
                extent,
                pose: AlcovePose { tick: 0, header_tick: 0, position_mm, look_dir_q14 },
                state: Arc::clone(&state),
            };
            if i == 0 && extent == AlcoveExtent::Still {
                let forged = AlcoveCapture {
                    extent,
                    pose: AlcovePose { position_mm: [100, 8000, 0], ..capture.pose },
                    state: Arc::clone(&state),
                };
                let limit = Instant::now() + Duration::from_secs(3);
                let denied = request_alcove(&mut oracle, &client, &link.artifact, &forged, limit, true)
                    .expect("checked refusal");
                assert!(!denied.accepted);
                assert!(denied.metadata.to_string().contains("committed visitor position"));
            }
            let deadline = Instant::now() + Duration::from_secs(if extent == AlcoveExtent::Still { 8 } else { 3 });
            let fixed = request_alcove(&mut oracle, &client, &link.artifact, &capture, deadline, false)
                .expect("checked fixed camera");
            let dynamic = request_alcove(&mut oracle, &client, &link.artifact, &capture, deadline, true)
                .expect("checked native camera");
            same_request(&fixed.metadata,&dynamic.metadata).unwrap();
            let (reference, fixed_report) =
                run_wasm_inner(fixed, false, None, &capture.state, Some((deadline, extent)), None).unwrap();
            let camera = native_camera_page(&dynamic.metadata, extent).unwrap();
            if i == 1 {
                // An otherwise valid receipt cannot authorize a changed commit
                // merely because a compiled kernel is already resident.
                let mut stale = capture.state.to_vec();
                stale[0] ^= 1;
                let receipt = OracleReply {
                    accepted: dynamic.accepted,
                    metadata: dynamic.metadata.clone(),
                    artifact: dynamic.artifact.clone(),
                    wgsl_source: String::new(),
                };
                assert!(run_wasm_inner(receipt, false, None, &stale, Some((deadline, extent)),
                    Some(&mut cache)).is_err());
            }
            let image = run_wasm_inner(dynamic, false, None, &capture.state, Some((deadline, extent)),
                Some(&mut cache)).unwrap();
            assert_eq!(reference, image.0, "fixed vs resident scanout at pose {i}");
            assert_eq!(image.1["jitReused"], i != 0, "resident kernel changed across the camera poses");
            eprintln!("native Alcove pose {i}: fixed JIT {}us, resident JIT {}us, resident execute {}us",
                fixed_report["compileUs"], image.1["compileUs"], image.1["executeUs"]);
            if i == 0 {
                let mut vm = cache.as_ref().unwrap().program.instantiate().unwrap();
                let slot = camera_offset(extent);
                let camera_page = slot..slot + 28;
                let row_bytes = 4 * extent.width();
                // The native entry has its own bounds in addition to trusted
                // camera transport. A rejection must not write a partial row.
                let mut invalid = [camera; 3];
                invalid[0][12..].fill(0);
                invalid[1][..4].copy_from_slice(&8193i32.to_le_bytes());
                invalid[2][12..].fill(0);
                invalid[2][12..16].copy_from_slice(&1448i32.to_le_bytes());
                invalid[2][16..20].copy_from_slice(&1448i32.to_le_bytes());
                for words in invalid {
                    vm.linear_memory_mut()[camera_page.clone()].copy_from_slice(&words);
                    vm.linear_memory_mut()[..row_bytes].fill(87);
                    let ret = vm.call_args("observe", &[ReturnVal::I32(0)], 150_000_000).unwrap();
                    assert_eq!(ret.return_val, Some(ReturnVal::I32(2)));
                    assert!(vm.linear_memory()[..row_bytes].iter().all(|&byte| byte == 87));
                }
            }
        }
    }
}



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
        "eyeVerticalLimit",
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
    run_wasm_inner(wasm, sensor, spectra, state, None, None)
}

fn camera_offset(extent: AlcoveExtent) -> usize {
    match extent {
        AlcoveExtent::Standard => 4096,
        AlcoveExtent::Still => 8192,
    }
}

fn native_camera_page(m: &Value, extent: AlcoveExtent) -> Result<[u8; 28], Error> {
    if m["nativeCameraOffset"].as_u64() != Some(camera_offset(extent) as u64) {
        return Err("wrong native camera location".into());
    }
    let words: [i32; 7] = serde_json::from_value(m["nativeCameraWords"].clone())?;
    let mut bytes = [0; 28];
    // These are the verified film ABI words from the Lean worker, not a
    // second position conversion, a pose override, or a browser control.
    for (dst, word) in bytes.chunks_exact_mut(4).zip(words) {
        dst.copy_from_slice(&word.to_le_bytes());
    }
    Ok(bytes)
}

fn run_wasm_inner(
    wasm: OracleReply,
    sensor: bool,
    spectra: Option<&[u8]>,
    state: &[u8],
    live: Option<(Instant, AlcoveExtent)>,
    native_program: Option<&mut Option<NativeAlcoveProgram>>,
) -> Result<(Vec<u8>, Value), Error> {
    let deadline = live.map(|(deadline, _)| deadline);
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
    if let Some((_, extent)) = live {
        if width != extent.width() || height != extent.height() ||
            m["filmHeight"] != width || state.len() != 65_536 || pages != 2 ||
            m["filmEntry"] != "northlight_walled_pixel" || m["filmPlanChecked"] != true ||
            m["authoredFilm"] != true {
            return Err("wrong live observation artifact".into());
        }
    }
    let camera = if native_program.is_some() {
        let (_, extent) = live.ok_or("camera requires a sealed live profile")?;
        let slot = camera_offset(extent);
        if sensor || spectra.is_some() || 4 * row > slot || slot + 28 > row_pages * 65536 {
            return Err("wrong live camera transport".into());
        }
        Some((slot, native_camera_page(m, extent)?))
    } else {
        if !m["nativeCameraOffset"].is_null() || !m["nativeCameraWords"].is_null() {
            return Err("native camera parameters require a local live admission".into());
        }
        None
    };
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
    let workers = if live.is_some() {
        // Reuse the existing disjoint row stripes for the sealed observer,
        // but keep its per-session Wasmtime pool and aggregate work bounded.
        rayon::current_num_threads().min(4).min(height)
    } else if width * height <= 65536 {
        1
    } else {
        rayon::current_num_threads().min(8).min(height)
    };
    let compile = || -> Result<WrelaModule, Error> {
        let config = HostConfig {
            max_instances: workers as u32,
            max_memory_bytes: pages * 65536,
            ..HostConfig::default()
        };
        let host = if live.is_some() {
            WrelaHost::new_low_latency(config)?
        } else {
            WrelaHost::new(config)?
        };
        Ok(host.compile(&wasm.artifact)?)
    };
    let (program, reused) = match native_program {
        Some(cache) => match cache {
            Some(c) if c.artifact == wasm.artifact && c.workers == workers => {
                (c.program.clone(), true)
            }
            _ => {
                let program = compile()?;
                *cache = Some(NativeAlcoveProgram {
                    artifact: wasm.artifact.clone(),
                    program: program.clone(),
                    workers,
                });
                (program, false)
            }
        },
        None => (compile()?, false),
    };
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
            if let Some((slot, words)) = camera {
                vm.linear_memory_mut()[slot..slot + words.len()].copy_from_slice(&words);
            }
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
                if deadline.is_some_and(|end| Instant::now() >= end) {
                    return Err("live observation deadline exceeded".into());
                }
                let budget = if deadline.is_some() { 150_000_000 } else { 64_000_000 * width as u64 };
                let result = vm
                    .call_args(
                        "observe",
                        &[ReturnVal::I32(y as u32)],
                        budget,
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
            if let Some((slot, words)) = camera {
                if vm.linear_memory()[slot..slot + words.len()] != words {
                    return Err("Wasm observation changed the verified camera".into());
                }
            }
            Ok(fuel)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let elapsed = execute.elapsed().as_micros() as u64;
    let mut report = json!({"moduleHash":m["artifactHash"],"rowBytes":row,"pagesPerInstance":pages,"rowPages":row_pages,"snapshotPages":state_pages,
        "wasmLocals":m["wasmLocals"],
        "instances":fuels.len(), "fuel":fuels.iter().sum::<u64>(),"compileUs":compiled,
        "executeUs":elapsed, "rows":height, "payloadHash":fnv1a_64(&bytes),
        "binaryRoundtrip":m["binaryRoundtrip"],"executionProof":m["wasmExecutionProof"]});
    if camera.is_some() {
        report["jitReused"] = reused.into();
    }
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

fn same_multipass_request(shader: &Value, wasm: &Value) -> Result<(), Error> {
    for key in [
        "shape",
        "multiPass",
        "denoisePasses",
        "denoiseStrides",
        "bvhBankCount",
        "usesExtBvh",
        "usesExtTex",
        "authoredFilm",
        "filmEntry",
        "filmPlanChecked",
        "filmStateBytes",
        "filmStateHash",
        "camera",
        "width",
        "height",
        "format",
        "deltaLsb",
        "scanoutCert",
        "viewUniform",
        "filmHeight",
        "eyeLimit",
        "rotorLimit",
    ] {
        if shader[key].is_null() || wasm[key] != shader[key] {
            return Err(format!("mismatched multi-pass reference field {key}").into());
        }
    }
    if shader["multiPass"] != true || shader["scanoutCert"] != true || shader["deltaLsb"] != 0 {
        return Err("expected an exact multi-pass scanout certificate".into());
    }
    Ok(())
}

/// Execute a compiled multi-pass Wasm32 film module (`observe_gbuf` ->
/// N× row-banded `observe_denoise` -> `observe_tonemap`) across parallel
/// Wasmtime instances with strict read-only world-state enforcement.
pub fn run_multipass_wasm(
    wasm: &OracleReply,
    state: &[u8],
    pose_override: Option<([i32; 3], [i32; 4])>,
) -> Result<(Vec<u8>, Value), Error> {
    run_multipass_wasm_ext(wasm, state, None, None, pose_override)
}

/// Execute a compiled multi-pass Wasm32 film module with optional read-only
/// external binary asset buffers (`.wbvh2` + `.wpbr1`), verifying zero mutation
/// across `seg_state`, `ext_bvh`, and `ext_tex`.
pub fn run_multipass_wasm_ext(
    wasm: &OracleReply,
    state: &[u8],
    ext_bvh: Option<&[u8]>,
    ext_tex: Option<&[u8]>,
    pose_override: Option<([i32; 3], [i32; 4])>,
) -> Result<(Vec<u8>, Value), Error> {
    let m = &wasm.metadata;
    if !wasm.accepted
        || m["multiPass"] != true
        || m["scanoutCert"] != true
        || m["deltaLsb"] != 0
        || m["artifactHash"] != fnv1a_64(&wasm.artifact)
    {
        return Err("invalid multi-pass Wasm module".into());
    }
    let width = dimension(m, "width")?;
    let height = dimension(m, "height")?;
    let pages = m["memoryPages"]
        .as_u64()
        .filter(|&p| p >= 3 && p <= 32768)
        .ok_or("invalid multi-pass memoryPages")? as usize;
    let out_off = m["outRowOffset"]
        .as_u64()
        .ok_or("missing outRowOffset")? as usize;
    let data_off = m["dataOffset"].as_u64().ok_or("missing dataOffset")? as usize;
    let max_band_rows = m["maxBandRows"]
        .as_u64()
        .filter(|&r| r >= 1 && r <= height as u64)
        .ok_or("invalid maxBandRows")? as usize;
    let state_bytes = m["filmStateBytes"].as_u64().unwrap_or(0) as usize;
    if state.len() != state_bytes
        || (!state.is_empty() && m["filmStateHash"] != fnv1a_64(state))
    {
        return Err("multi-pass Wasm state snapshot mismatch".into());
    }
    let strides: Vec<u32> = m["denoiseStrides"]
        .as_array()
        .ok_or("missing denoiseStrides")?
        .iter()
        .map(|v| {
            v.as_u64()
                .filter(|&s| (1..=64).contains(&s))
                .map(|s| s as u32)
                .ok_or("invalid denoise stride")
        })
        .collect::<Result<_, _>>()?;
    if strides.is_empty() || m["denoisePasses"].as_u64() != Some(strides.len() as u64) {
        return Err("mismatched denoisePasses and denoiseStrides".into());
    }
    let row_gbuf_bytes = width * 32;
    let row_rgba_bytes = width * 4;
    if out_off + row_gbuf_bytes > data_off
        || data_off + state.len().max(max_band_rows * row_gbuf_bytes) > pages * 65536
    {
        return Err("multi-pass Wasm memory layout overflow".into());
    }

    let ext_bvh_bytes = ext_bvh.unwrap_or(&[]);
    let ext_tex_bytes = ext_tex.unwrap_or(&[]);
    if ext_bvh_bytes.len() % 4 != 0 || ext_tex_bytes.len() % 4 != 0 {
        return Err("external multi-pass asset buffers must be 4-byte aligned".into());
    }
    let base_mem_bytes = pages * 65536;
    let bvh_off = base_mem_bytes;
    let tex_off = bvh_off + ext_bvh_bytes.len();
    let ext_total = ext_bvh_bytes.len() + ext_tex_bytes.len();
    let ext_pages = ext_total.div_ceil(65536);
    let max_mem_bytes = base_mem_bytes + ext_pages * 65536;

    let started = Instant::now();
    let workers = if width * height <= 32768 {
        1
    } else {
        rayon::current_num_threads().min(8).min(height)
    };
    // Strictly cap concurrency to `workers <= 8` on a dedicated Rayon pool so
    // multi-stripe passes (>8 stripes) never exceed `max_instances` on 12/16/64-core hosts.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(workers)
        .build()
        .map_err(|e| format!("failed to build bounded multi-pass Wasm pool: {e}"))?;
    let host = WrelaHost::new(HostConfig {
        max_instances: workers as u32,
        max_memory_bytes: max_mem_bytes,
        ..HostConfig::default()
    })?;
    let program = host.compile(&wasm.artifact)?;
    let compile_us = started.elapsed().as_micros() as u64;

    let exec_start = Instant::now();
    let fuel_budget = 512_000_000u64 * (width as u64);

    // Pass 0: observe_gbuf -> host gbuf_a (read-only state + ext buffers verified!)
    let mut gbuf_a = vec![0u8; height * row_gbuf_bytes];
    let gbuf_chunk_rows = height.div_ceil(workers);
    let gbuf_fuels = pool.install(|| {
        gbuf_a
            .par_chunks_mut(gbuf_chunk_rows * row_gbuf_bytes)
            .enumerate()
            .map(|(chunk_idx, dst_chunk)| -> Result<u64, String> {
                let mut vm = program.instantiate().map_err(|e| e.to_string())?;
                if vm.memory_bytes() != base_mem_bytes {
                    return Err("unexpected multi-pass Wasm memory size".into());
                }
                if ext_pages > 0 {
                    let grow_res = vm
                        .call_args(
                            "observe_grow_pages",
                            &[ReturnVal::I32(ext_pages as u32)],
                            1_000_000,
                        )
                        .map_err(|e| format!("observe_grow_pages: {e}"))?;
                    if grow_res.return_val == Some(ReturnVal::I32(u32::MAX)) {
                        return Err("observe_grow_pages failed to grow linear memory".into());
                    }
                    if !ext_bvh_bytes.is_empty() {
                        vm.linear_memory_mut()[bvh_off..bvh_off + ext_bvh_bytes.len()]
                            .copy_from_slice(ext_bvh_bytes);
                    }
                    if !ext_tex_bytes.is_empty() {
                        vm.linear_memory_mut()[tex_off..tex_off + ext_tex_bytes.len()]
                            .copy_from_slice(ext_tex_bytes);
                    }
                    let set_res = vm
                        .call_args(
                            "observe_set_ext",
                            &[
                                ReturnVal::I32(bvh_off as u32),
                                ReturnVal::I32((ext_bvh_bytes.len() / 4) as u32),
                                ReturnVal::I32(tex_off as u32),
                                ReturnVal::I32((ext_tex_bytes.len() / 4) as u32),
                            ],
                            1_000_000,
                        )
                        .map_err(|e| format!("observe_set_ext: {e}"))?;
                    if set_res.return_val != Some(ReturnVal::I32(0)) {
                        return Err("observe_set_ext failed".into());
                    }
                }
                if let Some(([ox, oy, oz], [rx, ry, rz, rw])) = pose_override {
                    let res = vm
                        .call_args(
                            "observe_set_camera",
                            &[
                                ReturnVal::I32(ox as u32),
                                ReturnVal::I32(oy as u32),
                                ReturnVal::I32(oz as u32),
                                ReturnVal::I32(rx as u32),
                                ReturnVal::I32(ry as u32),
                                ReturnVal::I32(rz as u32),
                                ReturnVal::I32(rw as u32),
                            ],
                            1_000_000,
                        )
                        .map_err(|e| format!("observe_set_camera: {e}"))?;
                    if res.return_val != Some(ReturnVal::I32(0)) {
                        return Err("observe_set_camera failed".into());
                    }
                }
                if !state.is_empty() {
                    vm.linear_memory_mut()[data_off..data_off + state.len()].copy_from_slice(state);
                }
                let mut fuel = 0u64;
                let base_y = chunk_idx * gbuf_chunk_rows;
                for (j, dst_row) in dst_chunk.chunks_exact_mut(row_gbuf_bytes).enumerate() {
                    let y = base_y + j;
                    let res = vm
                        .call_args("observe_gbuf", &[ReturnVal::I32(y as u32)], fuel_budget)
                        .map_err(|e| format!("observe_gbuf row {y}: {e}"))?;
                    if res.return_val != Some(ReturnVal::I32(0)) {
                        return Err(format!("observe_gbuf failed on row {y}"));
                    }
                    fuel += res.fuel_used;
                    dst_row
                        .copy_from_slice(&vm.linear_memory()[out_off..out_off + row_gbuf_bytes]);
                }
                if !state.is_empty()
                    && &vm.linear_memory()[data_off..data_off + state.len()] != state
                {
                    return Err("multi-pass Wasm observation mutated read-only world snapshot".into());
                }
                if !ext_bvh_bytes.is_empty()
                    && &vm.linear_memory()[bvh_off..bvh_off + ext_bvh_bytes.len()] != ext_bvh_bytes
                {
                    return Err("multi-pass Wasm observation mutated read-only ext_bvh".into());
                }
                if !ext_tex_bytes.is_empty()
                    && &vm.linear_memory()[tex_off..tex_off + ext_tex_bytes.len()] != ext_tex_bytes
                {
                    return Err("multi-pass Wasm observation mutated read-only ext_tex".into());
                }
                Ok(fuel)
            })
            .collect::<Result<Vec<_>, _>>()
    })?;

    let mut total_fuel: u64 = gbuf_fuels.iter().sum();

    // Passes 1..N: ping-pong row-banded observe_denoise
    let mut gbuf_b = vec![0u8; height * row_gbuf_bytes];
    for (pass_idx, &stride) in strides.iter().enumerate() {
        let (src_gbuf, dst_gbuf): (&[u8], &mut [u8]) = if pass_idx % 2 == 0 {
            (&gbuf_a, &mut gbuf_b)
        } else {
            (&gbuf_b, &mut gbuf_a)
        };
        let margin = ((stride as usize) * 4).min(32);
        let stripe_rows = if height <= max_band_rows {
            height.div_ceil(workers)
        } else {
            max_band_rows.saturating_sub(2 * margin).max(1)
        };
        let fuels = pool.install(|| {
            dst_gbuf
                .par_chunks_mut(stripe_rows * row_gbuf_bytes)
                .enumerate()
                .map(|(s_idx, dst_chunk)| -> Result<u64, String> {
                    let mut vm = program.instantiate().map_err(|e| e.to_string())?;
                    let y0 = s_idx * stripe_rows;
                    let out_rows = dst_chunk.len() / row_gbuf_bytes;
                    let y1 = y0 + out_rows;
                    let (band_y0, band_rows) = if height <= max_band_rows {
                        (0usize, height)
                    } else {
                        let b0 = y0.saturating_sub(margin);
                        let b1 = (y1 + margin).min(height);
                        (b0, b1 - b0)
                    };
                    if band_rows > max_band_rows {
                        return Err("denoise band exceeded maxBandRows".into());
                    }
                    let band_bytes = band_rows * row_gbuf_bytes;
                    let band_src = &src_gbuf
                        [band_y0 * row_gbuf_bytes..band_y0 * row_gbuf_bytes + band_bytes];
                    vm.linear_memory_mut()[data_off..data_off + band_bytes]
                        .copy_from_slice(band_src);
                    let mut fuel = 0u64;
                    for (j, dst_row) in dst_chunk.chunks_exact_mut(row_gbuf_bytes).enumerate() {
                        let y = y0 + j;
                        let res = vm
                            .call_args(
                                "observe_denoise",
                                &[
                                    ReturnVal::I32(pass_idx as u32),
                                    ReturnVal::I32(stride),
                                    ReturnVal::I32(y as u32),
                                    ReturnVal::I32(band_y0 as u32),
                                    ReturnVal::I32(band_rows as u32),
                                ],
                                fuel_budget,
                            )
                            .map_err(|e| format!("observe_denoise p{pass_idx} row {y}: {e}"))?;
                        if res.return_val != Some(ReturnVal::I32(0)) {
                            return Err(format!("observe_denoise failed p{pass_idx} row {y}"));
                        }
                        fuel += res.fuel_used;
                        dst_row.copy_from_slice(
                            &vm.linear_memory()[out_off..out_off + row_gbuf_bytes],
                        );
                    }
                    Ok(fuel)
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        total_fuel += fuels.iter().sum::<u64>();
    }

    let final_gbuf: &[u8] = if strides.len() % 2 == 0 {
        &gbuf_a
    } else {
        &gbuf_b
    };

    // Final Pass: row-banded observe_tonemap -> tightly packed RGB8
    let mut rgb = vec![0u8; width * height * 3];
    let tone_margin = 16usize;
    let tone_stripe_rows = if height <= max_band_rows {
        height.div_ceil(workers)
    } else {
        max_band_rows.saturating_sub(2 * tone_margin).max(1)
    };
    let tone_fuels = pool.install(|| {
        rgb.par_chunks_mut(tone_stripe_rows * width * 3)
            .enumerate()
            .map(|(s_idx, dst_chunk)| -> Result<u64, String> {
                let mut vm = program.instantiate().map_err(|e| e.to_string())?;
                let y0 = s_idx * tone_stripe_rows;
                let out_rows = dst_chunk.len() / (width * 3);
                let y1 = y0 + out_rows;
                let (band_y0, band_rows) = if height <= max_band_rows {
                    (0usize, height)
                } else {
                    let b0 = y0.saturating_sub(tone_margin);
                    let b1 = (y1 + tone_margin).min(height);
                    (b0, b1 - b0)
                };
                let band_bytes = band_rows * row_gbuf_bytes;
                let band_src = &final_gbuf
                    [band_y0 * row_gbuf_bytes..band_y0 * row_gbuf_bytes + band_bytes];
                vm.linear_memory_mut()[data_off..data_off + band_bytes].copy_from_slice(band_src);
                let mut fuel = 0u64;
                for (j, dst_row) in dst_chunk.chunks_exact_mut(width * 3).enumerate() {
                    let y = y0 + j;
                    let res = vm
                        .call_args(
                            "observe_tonemap",
                            &[
                                ReturnVal::I32(y as u32),
                                ReturnVal::I32(band_y0 as u32),
                                ReturnVal::I32(band_rows as u32),
                            ],
                            fuel_budget,
                        )
                        .map_err(|e| format!("observe_tonemap row {y}: {e}"))?;
                    if res.return_val != Some(ReturnVal::I32(0)) {
                        return Err(format!("observe_tonemap failed on row {y}"));
                    }
                    fuel += res.fuel_used;
                    let raw = &vm.linear_memory()[out_off..out_off + row_rgba_bytes];
                    for (x, (px, out_px)) in raw
                        .chunks_exact(4)
                        .zip(dst_row.chunks_exact_mut(3))
                        .enumerate()
                    {
                        if px[3] != 255 {
                            return Err(format!("missing alpha in tonemap at ({x}, {y})"));
                        }
                        out_px.copy_from_slice(&px[..3]);
                    }
                }
                Ok(fuel)
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    total_fuel += tone_fuels.iter().sum::<u64>();
    let execute_us = exec_start.elapsed().as_micros() as u64;
    let payload_hash = fnv1a_64(&rgb);
    let report = json!({
        "moduleHash": m["artifactHash"],
        "wasmFunctions": m["wasmFunctions"],
        "pagesPerInstance": pages + ext_pages,
        "extBvhBytes": ext_bvh_bytes.len(),
        "extBvhHash": if ext_bvh_bytes.is_empty() { 0 } else { fnv1a_64(ext_bvh_bytes) },
        "extTexBytes": ext_tex_bytes.len(),
        "extTexHash": if ext_tex_bytes.is_empty() { 0 } else { fnv1a_64(ext_tex_bytes) },
        "maxBandRows": max_band_rows,
        "workers": workers,
        "fuel": total_fuel,
        "compileUs": compile_us,
        "executeUs": execute_us,
        "rows": height,
        "payloadHash": payload_hash,
    });
    Ok((rgb, report))
}

/// Verify bit-exact (`deltaLsb == 0`) Apple M4 Metal / Vulkan `MultiPassScanout`
/// against modular multi-pass Wasmtime execution on the exact same read-only state.
pub fn verify_multipass(
    shader: OracleReply,
    wasm: Option<OracleReply>,
    state: &[u8],
    warm_readbacks: u16,
) -> Result<OracleReply, Error> {
    verify_multipass_ext(shader, wasm, state, None, None, warm_readbacks)
}

/// Verify bit-exact (`deltaLsb == 0`) `MultiPassScanout` against modular multi-pass
/// Wasmtime execution with optional external read-only `.wbvh2` + `.wpbr1` buffers.
pub fn verify_multipass_ext(
    shader: OracleReply,
    wasm: Option<OracleReply>,
    state: &[u8],
    ext_bvh: Option<&[u8]>,
    ext_tex: Option<&[u8]>,
    warm_readbacks: u16,
) -> Result<OracleReply, Error> {
    let width = dimension(&shader.metadata, "width")?;
    let height = dimension(&shader.metadata, "height")?;
    if shader.metadata["filmStateBytes"] != state.len()
        || (!state.is_empty() && shader.metadata["filmStateHash"] != fnv1a_64(state))
    {
        return Err("snapshot disagrees with multi-pass scanout request".into());
    }
    let wasm_res = if let Some(module) = wasm {
        same_multipass_request(&shader.metadata, &module.metadata)?;
        Some(run_multipass_wasm_ext(&module, state, ext_bvh, ext_tex, None)?)
    } else {
        None
    };

    let setup_start = Instant::now();
    let ctx = GpuContext::acquire()?;
    if !matches!(
        ctx.info.device_type.as_str(),
        "IntegratedGpu" | "DiscreteGpu"
    ) {
        return Err("multi-pass verification requires a physical GPU".into());
    }
    let mut pipeline = wrela_gpu::MultiPassScanout::new_with_ext(
        ctx.clone(),
        &shader.artifact,
        &shader.metadata,
        ext_bvh,
        ext_tex,
    )?;
    if !state.is_empty() {
        pipeline.set_snapshot(state)?;
    }
    let gpu_setup_us = setup_start.elapsed().as_micros() as u64;

    let frame_start = Instant::now();
    pipeline.render(None)?;
    let bytes = pipeline.read_rgb()?;
    let gpu_frame_us = frame_start.elapsed().as_micros() as u64;
    if bytes.len() != width * height * 3 {
        return Err("incomplete multi-pass GPU readback".into());
    }
    let fingerprint = fnv1a_64(&bytes);
    let mut report = shader.metadata;
    report["wasmExecuted"] = wasm_res.is_some().into();
    if let Some((wasm_rgb, receipt)) = wasm_res {
        compare("MultiPass Metal vs Wasmtime", &bytes, &wasm_rgb, width, 3)?;
        if receipt["payloadHash"] != fingerprint {
            return Err("mismatched multi-pass Wasmtime hash".into());
        }
        report["wasmtime"] = receipt;
    }

    if warm_readbacks != 0 {
        let mut samples = Vec::with_capacity(usize::from(warm_readbacks));
        let warm_start = Instant::now();
        for _ in 0..warm_readbacks {
            let one = Instant::now();
            pipeline.render(None)?;
            let frame = pipeline.read_rgb()?;
            let read_us = one.elapsed().as_micros() as u64;
            compare(
                "MultiPass resident GPU vs verified frame",
                &frame,
                &bytes,
                width,
                3,
            )?;
            samples.push((read_us, one.elapsed().as_micros() as u64));
        }
        let total = warm_start.elapsed().as_micros() as u64;
        let mut ordered: Vec<_> = samples.iter().map(|(us, _)| *us).collect();
        ordered.sort_unstable();
        report["warmReadbacks"] = json!({
            "count": samples.len(),
            "samples": samples,
            "totalUs": total,
            "p50Us": ordered[ordered.len().div_ceil(2) - 1],
            "p95Us": ordered[(ordered.len() * 95).div_ceil(100) - 1],
            "maxUs": ordered.last(),
        });
    }

    report["shaderHash"] = report["artifactHash"].take();
    report["artifactHash"] = fingerprint.into();
    report["frameHash"] = fingerprint.into();
    report["readbackFormat"] = "rgb8".into();
    report["bytesCompared"] = bytes.len().into();
    report["gpuSetupUs"] = gpu_setup_us.into();
    report["gpuThroughReadbackUs"] = gpu_frame_us.into();
    report["adapter"] = json!({
        "name": ctx.info.name,
        "backend": ctx.info.backend,
        "deviceType": ctx.info.device_type,
    });
    Ok(OracleReply {
        metadata: report,
        artifact: bytes,
        ..shader
    })
}

#[test]
fn sealed_alcove_visit_resumes_paid_world_from_a_verified_archive() {
    use std::collections::BTreeMap;
    use std::io::Cursor;
    use wrela_tune::world::{
        live::{Live, Plan},
        tape::Tape,
        World,
    };

    fn tape(pay: bool) -> Tape {
        fn motion(x: i32, y: i32, z: i32) -> Vec<(&'static str, i32)> {
            vec![
                ("visitor_motion_v1", 1),
                ("visitor_motion_x_mm_v1", x + 32769),
                ("visitor_motion_y_mm_v1", y + 32769),
                ("visitor_motion_z_mm_v1", z + 32769),
            ]
        }
        // Authored test tape only: paid actions and speech here are not learned.
        let mut turns = [
            vec![],
            motion(4000, 10000, 4000),
            motion(7000, 9300, 4500),
            vec![
                ("visitor_speech_v1", -1),
                ("visitor_speech_x_mm_v1", 7000),
                ("visitor_speech_y_mm_v1", 9300),
                ("visitor_speech_z_mm_v1", 4500),
                ("shared_payload", 113),
                ("agent_cmd1", 6),
            ],
            vec![],
            motion(5000, 6500, 5800),
            motion(4000, 2400, 6000),
            vec![],
        ];
        turns[1].extend([("agent_cmd1", 3), ("agent_cmd0", 3)]);
        turns[2].push(("agent_cmd0", 3));
        if pay {
            turns[4].push(("agent_cmd0", 13));
        }
        let events: Vec<_> = turns
            .into_iter()
            .enumerate()
            .flat_map(|(at, turn)| {
                turn.into_iter().chain([("valley_cfg", 3)]).map(move |(channel, word)| {
                json!({"at": at, "channel": channel, "bytes": word.to_le_bytes()})
            })
            })
            .collect();
        serde_json::from_value(json!({"version": 1, "ticks": 8, "events": events})).unwrap()
    }

    fn advance(live: &mut Live<'_>, expected: u64) {
        let receipt = live
            .advance_receipted(|_, world| {
                let laws = world.observations()["laws"]
                    .as_object()
                    .ok_or("law monitor missing")?;
                if laws.len() != 10 || !laws.values().all(|v| *v == true) {
                    return Err("not all ten physical laws passed".into());
                }
                Ok(())
            })
            .expect("checked visit tick")
            .expect("accepted step must issue a new receipt");
        assert_eq!(receipt.boundary(), expected);
        assert!(live.stop().is_none());
    }

    fn field(world: &World<'_>, key: &str, lane: usize) -> i32 {
        world.read_field(key, lane).unwrap()
    }

    fn capture(worker: &mut AlcoveWorker, live: &Live<'_>) -> AlcoveFrame {
        let world = live.world();
        let state = world.state();
        let position_mm =
            ["x", "y", "z"].map(|a| field(world, &format!("visitor_pose_{a}_mm_v1"), 0));
        assert_eq!(position_mm, [4000, 2400, 6000]);
        let pose = AlcovePose {
            tick: live.tick().into(),
            header_tick: u32::from_le_bytes(state[..4].try_into().unwrap()),
            position_mm,
            look_dir_q14: [0, -16384, 0],
        };
        let limit = Instant::now() + Duration::from_secs(10);
        loop {
            match worker.poll(pose, state) {
                AlcoveFramePoll::Ready(frame) => {
                    assert_eq!(
                        (frame.position_mm, frame.look_dir_q14, frame.tick),
                        (pose.position_mm, pose.look_dir_q14, pose.tick)
                    );
                    assert_eq!(frame.header_tick, pose.header_tick);
                    assert_eq!(frame.rgb.len(), 320 * 180 * 3);
                    return frame;
                }
                AlcoveFramePoll::Pending => {
                    assert!(Instant::now() < limit, "sealed observer did not complete");
                    std::thread::sleep(Duration::from_millis(1));
                }
                AlcoveFramePoll::Unavailable => panic!("verified archive could not be observed"),
            }
        }
    }

    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .unwrap();
    let entry = root.join("cartridges/showcase/NorthlightLiving.Wrela");
    let client = OracleClient::discover(None).unwrap();
    let mut oracle = client.spawn_worker().unwrap();
    let source = std::fs::read(&entry).unwrap();
    let mut loaded = BTreeMap::new();
    let (linked, _) = oracle
        .link_snapshot(&entry, &source, |name, bytes| {
            if let Some(bytes) = bytes {
                loaded.insert(name.to_string_lossy().into_owned(), bytes.to_vec());
            }
        })
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let dependencies = super::advance::archive_dependencies(&source, &loaded);
    // Change only the recorded spelling of a present dependency. The already
    // admitted linked program and typed tape are identical across this probe.
    loaded
        .values_mut()
        .next()
        .expect("transitive dependency")
        .extend_from_slice(b"\n// archive dependency identity control\n");
    let wrong_dependencies = super::advance::archive_dependencies(&source, &loaded);
    let (paid, unpaid) = (tape(true), tape(false));
    let plan = Plan {
        linked: &linked.artifact,
        dependencies: &dependencies,
        tape: &paid,
        detectors: &[],
    };
    let mut uninterrupted = Live::start(&mut oracle, plan).unwrap();
    for t in 1..=5 {
        advance(&mut uninterrupted, t);
        if t == 4 {
            assert_eq!(
                field(uninterrupted.world(), "visitor_heard_byte_v1", 0),
                114
            );
            assert!(field(uninterrupted.world(), "visitor_heard_uj_v1", 0) >= 40);
        }
    }
    assert_eq!(field(uninterrupted.world(), "weir_applied_actor_v1", 1), 1);
    assert_eq!(field(uninterrupted.world(), "pending_r_spent", 0), 5);
    let mut archive = Vec::new();
    uninterrupted.save(&mut archive).unwrap();
    let mut suffix = Vec::new();
    for t in 6..=8 {
        advance(&mut uninterrupted, t);
        let mut frame = Vec::new();
        uninterrupted.trace_frame(&mut frame).unwrap();
        suffix.push(frame);
    }
    drop(uninterrupted);
    drop(oracle);

    let control_plan = Plan {
        tape: &unpaid,
        ..plan
    };
    let mut oracle = client.spawn_worker().unwrap();
    assert!(
        matches!(Live::restore(&mut oracle, control_plan, 5, &[], &mut Cursor::new(&archive)),
                     Err(e) if e.contains("tape or detectors"))
    );
    let wrong_program = Plan {
        dependencies: &wrong_dependencies,
        ..plan
    };
    assert!(
        matches!(Live::restore(&mut oracle, wrong_program, 5, &[], &mut Cursor::new(&archive)),
                     Err(e) if e.contains("dependencies"))
    );
    assert!(
        matches!(Live::restore(&mut oracle, plan, 5, &[], &mut Cursor::new(&archive[..archive.len()-1])),
                     Err(e) if e.contains("page"))
    );
    let (mut restored, _) =
        Live::restore(&mut oracle, plan, 5, &[], &mut Cursor::new(&archive)).unwrap();
    assert_eq!(restored.tick(), 5);
    for (i, bytes) in suffix.iter().enumerate() {
        advance(&mut restored, 6 + i as u64);
        let mut expected = Cursor::new(bytes);
        restored.compare_frame(&mut expected).unwrap();
        assert_eq!(expected.position() as usize, bytes.len());
    }

    let mut oracle_control = client.spawn_worker().unwrap();
    let mut control = Live::start(&mut oracle_control, control_plan).unwrap();
    for t in 1..=8 {
        advance(&mut control, t);
    }
    assert_eq!(field(restored.world(), "weir_stone", 1), 1);
    assert_eq!(field(control.world(), "weir_stone", 1), 0);
    assert!(field(restored.world(), "cell_water", 28) < field(control.world(), "cell_water", 28));
    let mut observer =
        AlcoveWorker::new(client, linked.artifact.clone().into(), AlcoveExtent::Still).unwrap();
    let positive = capture(&mut observer, &restored);
    let negative = capture(&mut observer, &control);
    let i = (90 * 320 + 160) * 3;
    assert_ne!(
        &positive.rgb[i..i + 3],
        &negative.rgb[i..i + 3],
        "same accepted view did not show the paid world's later local surface"
    );
}

/// A hot plan is not a camera authorization. Put the visitor into the
/// footprint of an absent wall, close it, then remove it again. The
/// pose and all static request fields stay identical throughout.
#[test]
fn resident_scanout_rechecks_the_wall_and_binds_each_new_state() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../cartridges/showcase/NorthlightLiving.Wrela");
    let client = OracleClient::discover(None).unwrap();
    let mut owner = client.spawn_worker().unwrap();
    let linked = owner
        .link_file(&path, &std::fs::read(&path).unwrap())
        .unwrap();
    assert!(linked.accepted, "{}", linked.metadata);
    let mut world = wrela_tune::world::World::load_checked(&mut owner, &linked.artifact).unwrap();
    let mut observer = client.spawn_worker().unwrap();
    let mut hashes = std::collections::BTreeSet::new();
    let mut authorized = None;
    let eye = [-6000_i32, 8000, -2000];
    for (i, cfg) in [2_i32, 2, 2, 3, 2].into_iter().enumerate() {
        assert!(world
            .push_channel("valley_cfg", &cfg.to_le_bytes())
            .unwrap());
        if i == 1 {
            assert!(world
                .push_channel("visitor_motion_v1", &1_i32.to_le_bytes())
                .unwrap());
            for (axis, mm) in ["x", "y", "z"].into_iter().zip(eye) {
                let channel = format!("visitor_motion_{axis}_mm_v1");
                assert!(world
                    .push_channel(&channel, &(mm + 32769).to_le_bytes())
                    .unwrap());
            }
        }
        let laws = world.run(1).unwrap()["laws"].as_object().unwrap();
        assert_eq!(laws.len(), 10);
        assert!(laws.values().all(|v| *v == true));
        if i == 0 {
            continue;
        }
        let position_mm = ["x", "y", "z"].map(|axis| {
            world
                .read_field::<i32>(&format!("visitor_pose_{axis}_mm_v1"), 0)
                .unwrap()
        });
        assert_eq!(position_mm, eye);
        assert_eq!(
            world.read_field::<i32>("wall_present", 0).unwrap(),
            i32::from(i == 3)
        );
        let pose = AlcovePose {
            tick: (i + 1) as u64,
            header_tick: u32::from_le_bytes(world.state()[..4].try_into().unwrap()),
            position_mm,
            look_dir_q14: [0, 0, 16384],
        };
        let shot = AlcoveCapture {
            extent: AlcoveExtent::Still,
            pose,
            state: Arc::from(world.state()),
        };
        let request = |worker: &mut OracleWorker| {
            request_alcove(
                worker,
                &client,
                &linked.artifact,
                &shot,
                Instant::now() + Duration::from_secs(8),
                true,
            )
            .unwrap()
        };
        let hot = request(&mut observer);
        let fresh = request(&mut client.spawn_worker().unwrap());
        assert_eq!(hot.accepted, fresh.accepted);
        assert_eq!(hot.metadata, fresh.metadata);
        assert_eq!(hot.artifact, fresh.artifact);
        if i == 3 {
            assert!(!hot.accepted && hot.artifact.is_empty());
            assert_eq!(
                hot.metadata["stage"],
                "visitor eye is inside solid geometry"
            );
        } else {
            assert!(hot.accepted && !hot.artifact.is_empty());
            assert!(hashes.insert(hot.metadata["filmStateHash"].as_u64().unwrap()));
            assert_eq!(
                &hot.artifact,
                authorized.get_or_insert_with(|| hot.artifact.clone())
            );
        }
    }
    assert_eq!(hashes.len(), 3);
}
