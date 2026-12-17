//! Live, one-candidate dispatch. Paired dispatch belongs to diagnostics
//! because the second tick may follow a still-unchecked mandatory stop.
use super::{
    DirectBuild, OracleClient, OracleWorker, distinct_outputs,
    playback::Capture,
    replicas::{Replicas, shadow},
};
use serde_json::json;
use std::{collections::BTreeMap, fs::File, io::BufReader, path::Path, time::Instant};
use wrela_host::{CartridgeManifest, MemoryLayout, WrelaHost, fnv1a_64};
use wrela_tune::oracle::Operation;
use wrela_tune::world::{
    live::{Detector, Live, Plan},
    tape::Tape,
};

type Error = Box<dyn std::error::Error>;

#[derive(Default)]
pub(super) struct Options<'a> {
    pub archive: Option<&'a Path>,
    from: Option<&'a Path>,
    at: Option<u32>,
    until: Option<u32>,
    stops: Option<&'a Path>,
    controls: Option<&'a Path>,
    acknowledge: Option<u32>,
    shadow_stride: Option<u32>,
}

impl<'a> Options<'a> {
    pub fn parse(&mut self, flag: &str, value: &'a str) -> Result<(), Error> {
        match flag {
            "--archive" if self.archive.is_none() => self.archive = Some(Path::new(value)),
            "--from" if self.from.is_none() => self.from = Some(Path::new(value)),
            "--stops" if self.stops.is_none() => self.stops = Some(Path::new(value)),
            "--controls" if self.controls.is_none() => self.controls = Some(Path::new(value)),
            "--acknowledge" if self.acknowledge.is_none() => {
                self.acknowledge = Some(value.parse()?)
            }
            "--at" if self.at.is_none() => self.at = Some(value.parse()?),
            "--until" if self.until.is_none() => self.until = Some(value.parse()?),
            "--shadow-wasm-scalar" if self.shadow_stride.is_none() => {
                let stride = value.parse::<u32>()?;
                if !(1..=4096).contains(&stride) {
                    return Err("shadow stride must be 1..4096".into());
                }
                self.shadow_stride = Some(stride);
            }
            _ => return Err(format!("unexpected or duplicate option {flag}").into()),
        }
        Ok(())
    }

    pub fn validate(
        &self,
        outputs: &[&Path],
        verify: Option<&str>,
        tape: Option<&Path>,
    ) -> Result<(), Error> {
        if verify != Some("hardware") || tape.is_none() {
            return Err("advance requires --verify hardware and --tape".into());
        }
        if self.from.is_some() != self.at.is_some()
            || (self.from.is_none() && (self.acknowledge.is_some() || self.controls.is_some()))
        {
            return Err("restore and stop controls require --from and --at together".into());
        }
        for input in [self.from, self.stops, self.controls].into_iter().flatten() {
            distinct_outputs(input, outputs)?;
        }
        Ok(())
    }

    pub fn run(
        self,
        client: &OracleClient,
        worker: &mut OracleWorker,
        build: &DirectBuild,
        entry: &[u8],
        linked: &[u8],
        dependencies: &BTreeMap<String, Vec<u8>>,
        tape_path: &Path,
        trace: Option<&Path>,
    ) -> Result<bool, Error> {
        let tape: Tape = serde_json::from_reader(File::open(tape_path)?)?;
        let detectors: Vec<Detector> = match self.stops {
            Some(file) => serde_json::from_reader(File::open(file)?)?,
            None => Vec::new(),
        };
        let controls: Vec<u32> = match self.controls {
            Some(file) => serde_json::from_reader(File::open(file)?)?,
            None => Vec::new(),
        };
        let end = self.until.unwrap_or(tape.ticks);
        if end > tape.ticks || end < self.at.unwrap_or(0) {
            return Err("requested boundary outside tape or before checkpoint".into());
        }

        // Include exact source spelling and dependency identity, even when
        // editing a comment would produce identical linked instructions.
        let mut inputs = Vec::new();
        let mut add = |data: &[u8]| {
            inputs.extend_from_slice(&(data.len() as u64).to_le_bytes());
            inputs.extend_from_slice(data);
        };
        add(entry);
        for (path, bytes) in dependencies {
            add(path.as_bytes());
            add(bytes);
        }
        let plan = Plan {
            linked,
            dependencies: &inputs,
            tape: &tape,
            detectors: &detectors,
        };
        let start = Instant::now();
        let (mut live, restored) = match (self.from, self.at) {
            (Some(file), Some(at)) => {
                let (live, cost) = Live::restore(
                    worker,
                    plan,
                    at,
                    &controls,
                    &mut BufReader::new(File::open(file)?),
                )?;
                (live, Some(cost))
            }
            _ => (Live::start(worker, plan)?, None),
        };
        let opening_us = start.elapsed().as_micros();
        if let Some(id) = self.acknowledge {
            live.acknowledge(id)?;
        }
        if live.stop().is_some() && live.attempts() < end {
            return Err("sealed continuation".into());
        }
        let mut capture = trace.map(Capture::new).transpose()?;
        let before = live.tick();
        let record = |capture: &mut Option<Capture>, live: &Live<'_>| -> Result<(), Error> {
            if let Some(c) = capture {
                c.frame(live.world())?;
            }
            Ok(())
        };
        record(&mut capture, &live)?;
        let mut replicas = Replicas::load(build, live.world(), None, &mut None, None)?;
        let (mut shadow, shadow_opening) = match self.shadow_stride {
            None => (None, None),
            Some(_) if live.attempts() == end => (
                None, Some(json!({
                    "status":"noFreshForwardWork", "executionAuthority":false, "deployed":false
                })),
            ),
            Some(stride) => match scalar_shadow(client, build, linked, stride) {
                Ok(scanner) => (Some(scanner), None),
                Err(status) => (
                    None,
                    Some(json!({
                        "status":status, "executionAuthority":false, "deployed":false
                    })),
                ),
            },
        };
        let mut checked = 0;
        let mut messages = 0usize;
        let mut bytes = 0usize;
        let started = Instant::now();
        while live.attempts() < end && live.stop().is_none() {
            let step = live.tick() + 1;
            let ticket = shadow.as_mut().and_then(|s| s.reserve(u64::from(step)));
            let mut sample = None;
            let receipt = live.advance_receipted(|batch, world| {
                sample = replicas
                    .check_sampled(batch, world, step, ticket.is_some())
                    .map_err(|e| e.to_string())?;
                checked += 1;
                messages += batch.len();
                bytes += batch.iter().map(|e| e.bytes.len()).sum::<usize>();
                Ok(())
            })?;
            if let (Some(s), Some(sample)) = (shadow.as_mut(), sample.as_ref()) {
                s.record_capture(sample);
            }
            if let Some(receipt) = receipt {
                if receipt.boundary() != u64::from(step) {
                    return Err("noncontiguous accepted transition".into());
                }
                if let (Some(s), Some(ticket), Some(sample)) = (shadow.as_mut(), ticket, sample) {
                    s.submit(ticket, receipt, sample);
                }
                record(&mut capture, &live)?;
            }
        }
        let forward_us = started.elapsed().as_micros();
        let mut saved = None;
        let save_start = Instant::now();
        if let Some(file) = self.archive {
            let mut sink = Capture::new(file)?;
            saved = Some(live.save(&mut sink.sink)?);
            sink.publish(file)?;
        }
        let save_us = save_start.elapsed().as_micros();
        if let (Some(c), Some(path)) = (capture, trace) {
            c.publish(path)?;
        }
        let w = live.world();
        let ok = !live.stop().is_some_and(|s| s.rejected);
        let hash = |data| format!("{:016x}", fnv1a_64(data));
        let sources: Vec<_> = dependencies
            .iter()
            .map(|(path, bytes)| json!({"path":path,"bytes":bytes.len(),"fnv":hash(bytes)}))
            .collect();
        let mut result = json!({
            "ok":ok, "status": if live.stop().is_some() {"STOPPED"} else {"PAUSED (Δτ = 0)"},
            "firstStop":live.stop(), "startTick":before, "tick":live.tick(), "attempts":live.attempts(),
            "acknowledged":self.acknowledge, "controls":controls,
            "checkedCandidates":checked, "requested":end, "adapter":replicas.adapter,
            "verifiedPerCandidate":["TypedDecl","ParIR","AuditWasm","Wasmtime",replicas.adapter["name"]],
            "timingUs":{"open":opening_us,"replicas":replicas.setup,"advance":forward_us,"save":save_us},
            "restore":restored, "archive":saved,
            "trace":{"boundaries":1+u64::from(live.tick()-before),"written":trace.is_some(),
                "bytesPerBoundary":w.state().len()+w.input().len()+w.output().len()},
            "io":{"candidateMessages":messages,"candidatePayloadBytes":bytes,
                "inputBytes":w.input().len(),"outputBytes":w.output().len(),"stateBytes":w.state().len()},
            "storage":replicas.storage(), "observations":w.observations()
        });
        result["program"] = json!({
            "entryFnv":hash(entry),"linkedFnv":hash(linked),"linked":std::str::from_utf8(linked)?,
            "dependencies":sources,"abi":build.abi.metadata,
            "wasm":build.wasm.metadata,"wgsl":build.wgsl.metadata
        });
        if let Some(report) = shadow.map(shadow::Scanner::finish).or(shadow_opening) {
            result["shadow"] = report;
        }
        println!("{}", serde_json::to_string(&result)?);
        Ok(ok)
    }
}

fn scalar_shadow(
    client: &OracleClient,
    build: &DirectBuild,
    linked: &[u8],
    stride: u32,
) -> Result<shadow::Scanner, &'static str> {
    let start = Instant::now();
    // Restrict optional compiler preparation before requesting an alternative.
    // The scalar emitter is the existing checked Lean route, not a host rewrite.
    if build.wasm.metadata["route"] != "wordRegions" {
        return Err("unsupportedRoute");
    }
    let manifest = CartridgeManifest::parse(&build.abi.metadata).map_err(|_| "manifestRejected")?;
    let l: MemoryLayout = manifest.layout().into();
    let regions = build.wasm.metadata["regions"]
        .as_array()
        .ok_or("regionMetadataMissing")?;
    let words = regions
        .iter()
        .try_fold(0u64, |sum, r| sum.checked_add(r["ops"].as_u64()?));
    if l.total_bytes() > shadow::MAX_LAYOUT_BYTES
        || regions.len() > 64
        || words.is_none_or(|n| n > 20_000)
        || linked.len() > shadow::MAX_ARTIFACT_BYTES
        || build.wasm.artifact.len() > shadow::MAX_ARTIFACT_BYTES
    {
        return Err("speculationBound");
    }
    // A failed optional oracle exchange must not poison the authoritative continuation's worker.
    let a = client
        .spawn_worker()
        .and_then(|mut probe| probe.request(Operation::Inspect, linked, "wasm-scalar"))
        .map_err(|_| "shadowOracleUnavailable")?;
    if !a.accepted
        || a.metadata["audit"] != true
        || a.metadata["baseline"] != "scalar"
        || a.artifact.is_empty()
        || a.artifact.len() > shadow::MAX_ARTIFACT_BYTES
    {
        return Err("candidateArtifactRejected");
    }
    if a.artifact == build.wasm.artifact {
        return Err("identicalArtifacts");
    }
    let host = WrelaHost::with_layout(l).map_err(|_| "shadowHostUnavailable")?;
    let instance = host
        .instantiate_cartridge(&a.artifact, &a.metadata, manifest)
        .map_err(|_| "candidateManifestOrModuleRejected")?;
    shadow::Scanner::start(instance, stride, start.elapsed().as_micros())
        .map_err(|_| "shadowWorkerUnavailable")
}

/// Compare one uninterrupted run to a reopened continuation. Persist the
/// entire suffix trace on disk, keeping only a bounded number of frames in
/// memory. Device programs may be reused. Mutable replicas never are.
pub(super) fn compare_split(
    worker: &mut OracleWorker,
    plan: Plan<'_>,
    at: u32,
    device: &mut Option<super::GpuContext>,
    programs: &mut super::WatchPrograms,
    current: &mut impl FnMut(u32) -> Result<(), String>,
) -> Result<serde_json::Value, Error> {
    use std::io::Read;
    let start = Instant::now();
    if at > plan.tape.ticks {
        return Err("pause past end of tape".into());
    }
    let build = DirectBuild::compile(worker, plan.linked)?;
    let build_us = start.elapsed().as_micros();
    current(0)?;
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let tmp = std::env::temp_dir().join(format!("wrela-advance-{nonce}"));
    let mut pause = Capture::new(&tmp.with_extension("pause"))?;
    let mut trace = Capture::new(&tmp.with_extension("expected"))?;
    let mut live = Live::start(worker, plan)?;
    let mut replicas = Replicas::load(&build, live.world(), None, device, Some(programs))?;
    let setup = replicas.setup.clone();
    let ready_us = start.elapsed().as_micros();
    let tick = |live: &mut Live<'_>, replicas: &mut Replicas| -> Result<(), String> {
        let step = live.tick() + 1;
        live.advance_one(|batch, w| replicas.check(batch, w, step).map_err(|e| e.to_string()))
    };
    while live.stop().is_none() && live.attempts() < at {
        current(live.attempts())?;
        tick(&mut live, &mut replicas)?;
    }
    let cut = live.attempts();
    let start_save = Instant::now();
    let saved = live.save(&mut pause.sink)?;
    let mut loaded = pause.reopen()?;
    let save_us = start_save.elapsed().as_micros();
    live.trace_frame(&mut trace.sink)?;
    while live.stop().is_none() && live.attempts() < plan.tape.ticks {
        current(live.attempts())?;
        tick(&mut live, &mut replicas)?;
        live.trace_frame(&mut trace.sink)?;
    }
    let mut expected = trace.reopen()?;
    let attempts = live.attempts();
    let trace_bytes = trace.sink.get_ref().metadata()?.len();
    drop(replicas);
    drop(live);
    let baseline_us = start.elapsed().as_micros();
    current(attempts)?;
    let cold = Instant::now();
    let (mut live, restored) =
        Live::restore_checked(worker, plan, cut, &[], &mut loaded, &mut *current)?;
    live.compare_frame(&mut expected)?;
    let restore_us = cold.elapsed().as_micros();
    let mut replicas = Replicas::load(&build, live.world(), None, device, Some(programs))?;
    let restart_us = cold.elapsed().as_micros();
    while live.stop().is_none() && live.attempts() < plan.tape.ticks {
        current(live.attempts())?;
        tick(&mut live, &mut replicas)?;
        live.compare_frame(&mut expected)?;
    }
    if live.attempts() != attempts || expected.read(&mut [0])? != 0 {
        return Err("different continuation trace length".into());
    }
    current(attempts)?;
    let w = live.world();
    Ok(json!({
        "ok":!live.stop().is_some_and(|s| s.rejected),
        "status": if live.stop().is_some() {"STOPPED"} else {"PAUSED (Δτ = 0)"},
        "firstStop":live.stop(), "attempts":attempts, "committed":live.tick(),
        "cut":cut, "suffixBoundariesCompared":1+u64::from(attempts-cut),
        "checkedCandidates":u64::from(attempts)+u64::from(attempts-cut),
        "adapter":replicas.adapter, "setup":setup, "restartSetup":replicas.setup,
        "timingUs":{"build":build_us, "ready":ready_us, "save":save_us,
            "advanceAndTrace":baseline_us-ready_us-save_us,
            "restoreAndCheck":restore_us, "restart":restart_us-restore_us,
            "suffix":cold.elapsed().as_micros()-restart_us},
        "traceBytes":trace_bytes, "storage":replicas.storage(), "pause":saved, "restore":restored,
        "observations":w.observations(), "stateHash":fnv1a_64(w.state()),
        "inputHash":fnv1a_64(w.input()), "outputHash":fnv1a_64(w.output()),
        "tapeHash":fnv1a_64(&serde_json::to_vec(plan.tape)?)
    }))
}
