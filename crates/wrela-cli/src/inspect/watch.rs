//! One synchronous queue per entry point. Discard superseded results at
//! the comparison boundary and always restart a changed world from tick zero.
use super::{
    proof_report, simulate_observed, DirectBuild, Operation, OracleClient, OracleWorker, World,
};
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime},
};

type Error = Box<dyn std::error::Error>;

/// A staging request for an already-open browser. All artifacts come
/// from the same linked bytes. Presentation is acknowledged separately.
pub(super) struct Viewport<'a> {
    pub shape: Option<&'a str>,
    pub width: u32,
    pub height: u32,
    pub assets: Vec<&'a Path>,
}

impl Viewport<'_> {
    fn build(
        &self,
        worker: &mut OracleWorker,
        src: &[u8],
        mut current: impl FnMut() -> Result<(), String>,
    ) -> Result<serde_json::Value, Error> {
        let start = Instant::now();
        let view = if let Some(shape) = self.shape {
            let options = format!(
                "{}\n{}\n{}\nwgsl-view\n0\n0\n0\n0\n0\n0\n1",
                shape, self.width, self.height
            );
            let view = worker.request(Operation::Scanout, src, &options)?;
            if !view.accepted
                || view.metadata["viewUniform"] != true
                || view.metadata["scanoutCert"] != true
                || view.metadata["deltaLsb"] != 0
                || view.metadata["artifactHash"].as_u64()
                    != Some(wrela_host::fnv1a_64(&view.artifact))
            {
                return Err(format!("viewport rejected {}", view.metadata).into());
            }
            let shader = std::str::from_utf8(&view.artifact)?;
            wrela_gpu::validate_wgsl_zero_float(shader)?;
            Some((shader.to_owned(), view.metadata))
        } else {
            None
        };
        let scanout_us = if view.is_some() {
            start.elapsed().as_micros() as u64
        } else {
            0
        };
        current()?;
        let build = DirectBuild::compile(worker, src)?;
        wrela_gpu::validate_wgsl_zero_float(std::str::from_utf8(&build.wgsl.artifact)?)?;
        let code_us = start.elapsed().as_micros() as u64 - scanout_us;
        current()?;
        let mut manifest = json!({"manifest":build.abi.metadata,"wasm":build.wasm.metadata,
            "wgsl":build.wgsl.metadata});
        let mut readout = None;
        if view.is_none() {
            let obs = worker.request(Operation::Inspect, src, "readout")?;
            if obs.accepted {
                wrela_host::CartridgeManifest::parse(&build.abi.metadata)?
                    .verify(&obs.artifact, &obs.metadata)?;
                if obs.metadata["audit"] != true || obs.artifact.is_empty() {
                    return Err("invalid monitor artifact".into());
                }
                manifest["readout"] = obs.metadata;
                readout = Some(obs.artifact);
            } else {
                manifest["readoutFailure"] = obs.metadata;
            }
            current()?;
        }
        let initial = World::load(worker, src)?;
        let mut result = json!({
            "ok":true, "scanoutUs":scanout_us, "cartridgeUs":code_us,
            "manifest":manifest.to_string(), "wasm":build.wasm.artifact, "initial":initial.state(),
            "pending":["browser","presentation","independent parity"]
        });
        if let Some(bytes) = readout {
            result["readout"] = bytes.into();
        }
        if let Some((shader, metadata)) = view {
            result["shader"] = shader.into();
            result["view"] = metadata;
        }
        Ok(result)
    }
}

#[derive(Clone, PartialEq)]
struct Binary {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
    #[cfg(unix)]
    identity: (u64, u64, i64, i64),
}

impl Binary {
    fn stamp(&self) -> serde_json::Value {
        // Keep subsecond precision as integers on the local compiler pipe.
        json!({
            "size":self.size,
            "mtime":self.modified.duration_since(SystemTime::UNIX_EPOCH)
                .ok().and_then(|t| u64::try_from(t.as_nanos()).ok()),
            "identity":self.unix_stamp(),
        })
    }

    fn unix_stamp(&self) -> Option<(u64, u64, i64, i64)> {
        #[cfg(unix)]
        return Some(self.identity);
        #[cfg(not(unix))]
        None
    }
}

fn binary(path: &Path) -> Result<Binary, Error> {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;
    let m = path.metadata()?;
    Ok(Binary {
        path: path.canonicalize()?,
        size: m.len(),
        modified: m.modified()?,
        #[cfg(unix)]
        identity: (m.dev(), m.ino(), m.ctime(), m.ctime_nsec()),
    })
}

// A display hash never authorizes reuse. In particular, creating a local
// std/ override changes a previously absent dependency.
#[derive(Clone, Default, PartialEq)]
struct Inputs {
    files: Vec<(PathBuf, Option<PathBuf>, Option<Vec<u8>>)>,
    // Even an edit immediately undone by the editor invalidates a
    // pending presentation of the old bytes.
    stamps: Vec<Option<Binary>>,
    diagnostic: Option<serde_json::Value>,
}

pub(super) struct Continuation<'a> {
    pub tape: &'a Path,
    pub at: u32,
    pub stops: Option<&'a Path>,
}

type Link = (Vec<u8>, wrela_tune::oracle::LinkSnapshot);

/// Each side includes its full dependency closure. An absent local
/// override is an input too. Do not memoize a failed or interrupted link.
#[derive(Default)]
struct LinkedSide(Option<(Inputs, Link)>);

impl LinkedSide {
    fn take_link(
        &mut self,
        worker: &mut OracleWorker,
        path: &Path,
        inputs: &mut Inputs,
    ) -> Result<Link, Error> {
        if let Some((prior, linked)) = &self.0 {
            if prior.files.first().is_some_and(|f| f.0 == path) && prior.current() {
                inputs.extend(prior.clone());
                return Ok(linked.clone());
            }
        }
        let mut attempt = Inputs::default();
        let result = attempt.link(worker, path);
        self.0 = result
            .as_ref()
            .ok()
            .map(|link| (attempt.clone(), link.clone()));
        inputs.extend(attempt);
        result
    }
}

impl Inputs {
    fn extend(&mut self, other: Self) {
        self.files.extend(other.files);
        self.stamps.extend(other.stamps);
        if other.diagnostic.is_some() {
            self.diagnostic = other.diagnostic;
        }
    }

    fn load_bytes(&mut self, path: &Path) -> Result<Vec<u8>, Error> {
        let raw = fs::read(path);
        self.record(path, raw.as_deref().ok());
        Ok(raw?)
    }

    fn record(&mut self, path: &Path, contents: Option<&[u8]>) {
        self.stamps.push(binary(path).ok());
        self.files.push((
            path.to_owned(),
            path.canonicalize().ok(),
            contents.map(Vec::from),
        ));
    }

    fn current(&self) -> bool {
        self.files
            .iter()
            .zip(&self.stamps)
            .all(|((path, resolved, expected), stamp)| {
                binary(path).ok() == *stamp
                    && path.canonicalize().ok() == *resolved
                    && match expected {
                        Some(bytes) => fs::read(path).is_ok_and(|b| b == *bytes),
                        None => !path.is_file(),
                    }
            })
    }

    fn link(&mut self, worker: &mut OracleWorker, path: &Path) -> Result<Link, Error> {
        let src = fs::read(path)?;
        self.record(path, Some(&src));
        let (linked, snapshot) = worker.link_snapshot(path, &src, |p, b| self.record(p, b))?;
        if !linked.accepted {
            self.diagnostic = Some(linked.metadata.clone());
            return Err(linked.metadata.to_string().into());
        }
        if linked.artifact.is_empty() {
            return Err("expected a world entry point".into());
        }
        Ok((linked.artifact, snapshot))
    }
}

pub(super) struct Options<'a> {
    pub required: super::ProofRequirements<'a>,
    pub viewport: Option<Viewport<'a>>,
    pub continuation: Option<Continuation<'a>>,
    pub comparison: Option<super::sight::Comparison<'a>>,
}

pub(super) fn run(
    path: &Path,
    client: OracleClient,
    ticks: u32,
    verify: &str,
    events: bool,
    options: Options<'_>,
) -> Result<bool, Error> {
    let Options {
        required,
        viewport,
        continuation,
        comparison,
    } = options;
    if ticks == 0
        || !matches!(
            verify,
            "par"
                | "wasm"
                | "hardware"
                | "tiled"
                | "proof"
                | "view"
                | "cartridge"
                | "ad"
                | "advance"
                | "sight"
        )
        || matches!(verify, "view" | "cartridge") != viewport.is_some()
        || (verify == "sight") != comparison.is_some()
        || (verify == "advance") != continuation.is_some()
        || (verify == "tiled" && ticks % 2 != 0)
    {
        return Err(
            "watch requires a verification mode and positive ticks (even for tiled)".into(),
        );
    }
    let exe = std::env::current_exe()?;
    let cli = binary(&exe)?;
    let mut revision = binary(client.bin_path())?;
    let mut worker = client.spawn_worker()?;
    let mut device = None;
    let mut programs = super::WatchPrograms::default();
    let mut sides = [LinkedSide::default(), LinkedSide::default()];
    let mut last: Option<Inputs> = None;
    let mut last_error = None;
    let mut generation = 0u64;
    loop {
        if last.is_some() {
            thread::sleep(Duration::from_millis(10));
        }
        if binary(&exe)? != cli {
            return Err("CLI changed, restart watch".into());
        }
        let next = binary(client.bin_path())?;
        if revision != next {
            worker = client.spawn_worker()?;
            revision = next;
            sides = [LinkedSide::default(), LinkedSide::default()];
            programs = super::WatchPrograms::default();
            last = None;
            last_error = None;
        }
        if last_error.is_none() && last.as_ref().is_some_and(Inputs::current) {
            continue;
        }
        let start = Instant::now();
        let mut inputs = Inputs::default();
        let mut link = if comparison.is_some() {
            sides[0].take_link(&mut worker, path, &mut inputs)
        } else {
            inputs.link(&mut worker, path)
        };
        if let Some(view) = &viewport {
            for asset in &view.assets {
                let bytes = fs::read(asset);
                inputs.record(asset, bytes.as_deref().ok());
                if link.is_ok() {
                    if let Err(e) = bytes {
                        link = Err(format!("{}: {e}", asset.display()).into());
                    }
                }
            }
        }
        let mut paired = None;
        if let Some(other) = &comparison {
            link = link.and_then(|left| {
                let (right, _) = sides[1].take_link(&mut worker, other.against, &mut inputs)?;
                paired = Some(right);
                Ok(left)
            });
        }
        let mut playback = None;
        if let Some(paths) = &continuation {
            let raw = inputs.load_bytes(paths.tape);
            let stops = paths.stops.map(|p| inputs.load_bytes(p)).transpose();
            link = link.and_then(|pair| {
                let tape = serde_json::from_slice::<wrela_tune::world::tape::Tape>(&raw?)?;
                let detectors = match stops? {
                    Some(bytes) => serde_json::from_slice(&bytes)?,
                    None => Vec::new(),
                };
                playback = Some((tape, detectors, paths.at));
                Ok(pair)
            });
        }
        let link_us = start.elapsed().as_micros() as u64;
        // On an unresolved import retry linking, including when the unchanged
        // entry point acquires a previously missing dependency.
        if let Err(err) = &link {
            let key = err.to_string();
            if last_error.as_ref() == Some(&key) && last.as_ref() == Some(&inputs) {
                continue;
            }
            last_error = Some(key);
        } else {
            last_error = None;
        }
        generation += 1;
        let entry = inputs
            .files
            .first()
            .and_then(|(_, _, bytes)| bytes.as_ref())
            .map(|b| format!("{:016x}", wrela_host::fnv1a_64(b)));
        let mut event = json!({"generation":generation, "worker":worker.process_id(), "verify":verify,
            "ticks":if let Some(pair) = &comparison {pair.history.map(|(_,n)|n)}
                else if continuation.is_some() {playback.as_ref().map(|(t,_,_)|t.ticks)}
                else {(verify != "proof" && viewport.is_none()).then_some(ticks)}, "entryHash":entry, "linkUs":link_us,
            "dependencies":inputs.files.iter().map(|(p,_,_)|p).collect::<Vec<_>>()});
        if let Some(diagnostic) = &inputs.diagnostic {
            event["diagnostic"] = diagnostic.clone();
        }
        let current = || {
            inputs.current()
                && binary(client.bin_path()).is_ok_and(|b| b == revision)
                && binary(&exe).is_ok_and(|b| b == cli)
        };
        let mut obsolete = false;
        let mut compared = 0;
        let mut check = |step| {
            compared = step;
            if !current() {
                obsolete = true;
                return Err("superseded".to_owned());
            }
            Ok(())
        };
        let mut sources = None;
        let mut result = link.and_then(|(src, snapshot)| {
            sources = Some(snapshot);
            check(0)?;
            event["linkedHash"] = format!("{:016x}", wrela_host::fnv1a_64(&src)).into();
            if let Some(right) = &paired {
                event["againstHash"] = format!("{:016x}", wrela_host::fnv1a_64(right)).into();
            }
            if events {
                println!(
                    "{}",
                    json!({"generation":generation,"worker":worker.process_id(),
                    "pending":verify,"linkedHash":event["linkedHash"],"againstHash":event.get("againstHash"),"entryHash":entry})
                );
            }
            if let Some(pair) = &comparison {
                let right = paired.as_deref().ok_or("missing linked comparison source")?;
                return pair.report(&mut worker,src,right,Some((&client,&mut || check(0).is_ok())));
            }
            if let Some((tape, detectors, at)) = &playback {
                let dependencies = serde_json::to_vec(&inputs.files)?;
                let plan = wrela_tune::world::live::Plan {
                    linked: &src,
                    dependencies: &dependencies,
                    tape,
                    detectors,
                };
                return super::advance::compare_split(
                    &mut worker,
                    plan,
                    *at,
                    &mut device,
                    &mut programs,
                    &mut check,
                );
            }
            if verify == "ad" {
                let reply = super::adjoint::verify(
                    &mut worker,
                    &src,
                    ticks,
                    None,
                    &mut device,
                    &mut programs,
                    &mut check,
                )?;
                return Ok(reply.metadata);
            }
            if verify == "proof" {
                return proof_report(&mut worker, &src, &required);
            }
            if let Some(view) = &viewport {
                return view.build(&mut worker, &src, || check(0));
            }
            let (result, _) = simulate_observed(
                &mut worker,
                &src,
                ticks,
                Some(verify),
                &mut device,
                Some(&mut programs),
                None,
                |step, _| {
                    if step == 0 {
                        event["readyUs"] = (start.elapsed().as_micros() as u64).into();
                    }
                    check(step)
                },
            )?;
            Ok(result)
        });
        if !obsolete && current() {
            if let (Some(snapshot), Err(err)) = (&sources, &mut result) {
                if let Some(d) = super::locate_error(&mut worker, snapshot, err)? {
                    event["diagnostic"] = d;
                }
            }
        }
        if obsolete || !current() {
            println!(
                "{}",
                json!({"generation":generation,"superseded":true,
                "completedSteps":compared,"entryHash":entry})
            );
            last = None;
            last_error = None;
            continue;
        }
        match result {
            Ok(data) => {
                event["ok"] = data["ok"].clone();
                event["result"] = data;
                if viewport.is_some() {
                    // Private compiler-to-server pipe. Pin the exact link
                    // inputs, including missing overrides, through packing.
                    event["sources"] = json!(inputs.files);
                    event["binaries"] = json!([cli.stamp(), revision.stamp()]);
                }
            }
            Err(e) => {
                event["ok"] = false.into();
                event["error"] = e.to_string().into();
            }
        }
        event["elapsedUs"] = (start.elapsed().as_micros() as u64).into();
        println!("{event}");
        last = Some(inputs);
    }
}
