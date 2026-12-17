mod adjoint;
mod advance;
mod bench_v2;
pub use bench_v2::bench_v2;
mod lens;
pub use lens::compare_spectra;
mod observe;
pub(crate) use observe::{AlcovePose, AlcoveWorker};
pub use observe::{
    run_multipass_wasm, run_multipass_wasm_ext, verify_multipass, verify_multipass_ext,
};
mod playback;
mod replicas;
mod sight;
mod watch;
use std::{io::IsTerminal, path::Path, process::ExitCode};
use wrela_gpu::{GpuContext, PipelineCache, WrelaGpuSession};
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::oracle::{Operation, OracleClient, OracleReply, OracleWorker};
use wrela_tune::world::World;

fn distinct_outputs(source: &Path, outputs: &[&Path]) -> Result<(), Box<dyn std::error::Error>> {
    distinct_linked_outputs(source, &[], outputs)
}

// Keep the linker's exact paths, including negative lookups: creating a
// local std override as an artifact would change the very next build.
fn distinct_linked_outputs(
    source: &Path,
    imports: &[(std::path::PathBuf, bool)],
    outputs: &[&Path],
) -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(unix)]
    use std::os::unix::fs::MetadataExt;

    let mut used = std::collections::HashSet::new();
    #[cfg(unix)]
    let mut identities = std::collections::HashSet::new();
    let inputs = std::iter::once((source, true))
        .chain(imports.iter().map(|(path, loaded)| (path.as_path(), *loaded)));
    for (input, loaded) in inputs {
        if loaded {
            used.insert(input.canonicalize()?);
            #[cfg(unix)]
            {
                let m = input.metadata()?;
                identities.insert((m.dev(), m.ino()));
            }
        } else if let Some(parent) = input.parent().filter(|p| p.is_dir()) {
            let name = input.file_name().ok_or("missing import name")?;
            used.insert(parent.canonicalize()?.join(name));
        }
    }
    for output in outputs {
        let path = if output.try_exists()? {
            if !output.is_file() {
                return Err(format!("expected an output file at {}", output.display()).into());
            }
            // Canonicalization resolves symlinks, not hard links.
            #[cfg(unix)]
            {
                let m = output.metadata()?;
                if !identities.insert((m.dev(), m.ino())) {
                    return Err("source and artifact paths must be distinct".into());
                }
            }
            output.canonicalize()?
        } else {
            if output.is_symlink() {
                return Err(format!("dangling output symlink at {}", output.display()).into());
            }
            let parent = output
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            parent
                .canonicalize()?
                .join(output.file_name().ok_or("missing output file name")?)
        };
        if !used.insert(path) {
            return Err("source and artifact paths must be distinct".into());
        }
    }
    Ok(())
}

fn diagnose(path: &str, src: &[u8], info: &serde_json::Value) {
    let start = (info["byteStart"].as_u64().unwrap_or(0) as usize).min(src.len());
    let end = (info["byteEnd"].as_u64().unwrap_or(0) as usize).clamp(start, src.len());
    let before = &src[..start];
    let line = before.iter().filter(|&&x| x == b'\n').count() + 1;
    let first = before
        .iter()
        .rposition(|&x| x == b'\n')
        .map_or(0, |i| i + 1);
    let last = src[start..]
        .iter()
        .position(|&x| x == b'\n')
        .map_or(src.len(), |i| start + i);
    let indent: String = String::from_utf8_lossy(&src[first..start])
        .chars()
        .map(|c| if c == '\t' { c } else { ' ' })
        .collect();
    let width = String::from_utf8_lossy(&src[start..end.min(last)])
        .chars()
        .count()
        .max(1);
    let (red, reset) = if std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none()
    {
        ("\x1b[1;31m", "\x1b[0m")
    } else {
        ("", "")
    };
    let code = info["code"].as_str().unwrap_or("oracle");
    let message = info["message"]
        .as_str()
        .or(info["reason"].as_str())
        .or(info["stage"].as_str())
        .unwrap_or("check failed");
    eprintln!(
        "{path}:{line}:{} {red}error[{code}]{reset} {message}",
        indent.chars().count() + 1
    );
    eprintln!(
        "  | {}\n  | {indent}{red}{}{reset}",
        String::from_utf8_lossy(&src[first..last]),
        "^".repeat(width)
    );
    if let Some(node) = info["node"].as_str() {
        let field = |key: &str| info[key].as_str().unwrap_or_default();
        eprintln!(
            "  = {} / {} / {node} {} ({}, {})",
            field("dynamics"),
            field("kernel"),
            field("operation"),
            field("type"),
            field("mode")
        );
    }
    if let Some(hint) = info["hint"].as_str() {
        eprintln!("  = hint: {hint}");
    }
}

pub fn command(args: &[String]) -> ExitCode {
    match run(args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("wrela: {e}");
            ExitCode::from(2)
        }
    }
}

fn run(args: &[String]) -> Result<bool, Box<dyn std::error::Error>> {
    let check = args[0] == "check";
    let watch = args[0] == "watch";
    let advancing = args[0] == "advance";
    let mut advance = advance::Options::default();
    let mut sight = sight::Options::default();
    let mut translation = [0i32; 3];
    let (mut pause_at, mut stops) = (None, None);
    let execute = advancing || watch || args[0] == "run";
    let path = args.get(1).ok_or("expected a source path")?;
    let mut ticks = if watch { 2u32 } else { 1 };
    let mut verify = None;
    let mut stage = "elab";
    let mut horizon = None;
    let mut owner = None;
    let mut prediction = None;
    let mut filters = None;
    let mut loss = None;
    let mut shape = None;
    let mut snapshot = None;
    let mut warm_readbacks = None;
    let mut width = None;
    let mut camera = None;
    let mut eye = false;
    let mut format = None;
    let mut height = None;
    let mut oracle = None;
    let mut out = None;
    let mut tape = None;
    let mut trace = None;
    let mut events = false;
    let mut assets = Vec::new();
    let mut required = ProofRequirements::default();
    let mut flags = args[2..].iter();
    while let Some(flag) = flags.next() {
        if watch && matches!(flag.as_str(), "--require-settlement" | "--require-payment") {
            required.payment |= flag == "--require-payment";
            required.settlement = true;
            continue;
        }
        if watch && flag == "--events" {
            events = true;
            continue;
        }
        let value = flags.next().ok_or("missing option value")?;
        if advancing
            && !matches!(
                flag.as_str(),
                "--tape" | "--verify" | "--trace-out" | "--oracle"
            )
        {
            advance.parse(flag, value)?;
            continue;
        }
        match flag.as_str() {
            "--warm-readbacks" if args[0] == "inspect" && warm_readbacks.is_none() => {
                warm_readbacks = Some(value.parse::<std::num::NonZeroU16>()?.get())
            }
            "--snapshot" if args[0] == "inspect" && snapshot.is_none() => {
                snapshot = Some(Path::new(value))
            }
            "--against" if (watch || args[0] == "inspect") && sight.against.is_none() => {
                sight.against = Some(Path::new(value))
            }
            "--witness" if (watch || args[0] == "inspect") && sight.witness.is_none() => {
                sight.witness = Some(sight::triple(value)?)
            }
            "--gaze" if (watch || args[0] == "inspect") && sight.gaze.is_none() => {
                sight.gaze = Some(sight::triple(value)?)
            }
            "--owner" if (args[0] == "inspect" || watch) && owner.is_none() => {
                owner = Some(value.parse::<usize>()?)
            }
            "--filters" if args[0] == "inspect" => filters = Some(value.as_str()),
            "--loss" if args[0] == "inspect" => loss = Some(value.as_str()),
            "--prediction" if args[0] == "inspect" => prediction = Some(value.as_str()),
            "--shape" => shape = Some(value),
            "--asset" if watch => assets.push(Path::new(value)),
            "--format" if args[0] == "inspect" => format = Some(value.as_str()),
            "--camera" if camera.is_none() => {
                translation = sight::triple(value)?;
                let [x, y, z] = translation;
                camera = Some(format!("\n{x}\n{y}\n{z}"));
            }
            "--eye" if camera.is_none() => {
                let pose: Vec<i32> = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
                let [x, y, z, a, b, c, d] = pose.as_slice() else {
                    return Err("--eye expects X,Y,Z,QX,QY,QZ,QW".into());
                };
                camera = Some(format!("\n{x}\n{y}\n{z}\n{a}\n{b}\n{c}\n{d}"));
                eye = true;
            }
            "--width" => width = Some(value.parse::<u32>()?),
            "--height" => height = Some(value.parse::<u32>()?),
            "--stage" if args[0] == "inspect" => stage = value,
            "--verify" if execute || args[0] == "inspect" => verify = Some(value.as_str()),
            "--require-integer" if watch => required.inventories.push(value.as_str()),
            "--ticks" if execute => ticks = value.parse()?,
            "--tape" if (advancing || watch || args[0] == "run") && tape.is_none() => {
                tape = Some(Path::new(value))
            }
            "--at" if watch && pause_at.is_none() => pause_at = Some(value.parse()?),
            "--stops" if watch && stops.is_none() => stops = Some(Path::new(value)),
            "--trace-out" if advancing || matches!(args[0].as_str(), "run" | "inspect") => {
                trace = Some(Path::new(value))
            }
            "--ticks" if args[0] == "inspect" && horizon.is_none() => {
                horizon = Some(value.parse::<u32>()?)
            }
            "--oracle" => oracle = Some(Path::new(value)),
            "--out" if !check && !watch => out = Some(value),
            _ => return Err(format!("unexpected option {flag}").into()),
        }
    }
    if !matches!(
        stage,
        "elab"
            | "abi"
            | "par"
            | "observe"
            | "sight"
            | "ssa"
            | "wasm"
            | "ad"
            | "wasm-scalar"
            | "readout"
            | "wgsl"
            | "sram"
            | "laws"
            | "isolation"
            | "lens"
            | "schedule-shadow"
            | "wasm-size-shadow"
    ) {
        return Err(format!("unknown inspection stage {stage}").into());
    }
    if matches!(stage, "schedule-shadow" | "wasm-size-shadow") {
        // Inspection-only: do not accept artifact output, state injection, timing, or execution flags.
        let options = &args[2..];
        let metadata_only = match options {
            [flag, _] => flag == "--stage",
            [a, _, b, _] => {
                (a == "--stage" && b == "--oracle") || (a == "--oracle" && b == "--stage")
            }
            _ => false,
        };
        if !metadata_only {
            return Err(format!("{stage} accepts only --stage and optional --oracle").into());
        }
    }
    if horizon.is_some() && !matches!(stage, "ad" | "lens" | "sight") {
        return Err("inspection horizon requires --stage ad, lens or sight".into());
    }
    let sight_mode = stage == "sight" || (watch && verify == Some("sight"));
    if stage != "lens"
        && ((owner.is_some() && !sight_mode)
            || prediction.is_some()
            || filters.is_some()
            || loss.is_some())
    {
        return Err("the packet lens options require --stage lens".into());
    }
    if filters.is_some() != loss.is_some() {
        return Err("supply --filters and --loss together for learning replay".into());
    }
    let viewport = if watch && matches!(verify, Some("view" | "cartridge")) {
        if !events || camera.is_some() || args[2..].iter().any(|x| x == "--ticks") {
            return Err("browser watch needs --events and uses the browser pose and clock".into());
        }
        Some(watch::Viewport {
            shape: if verify == Some("view") {
                Some(shape.take().ok_or("missing --shape for view")?)
            } else {
                if shape.is_some() || width.is_some() || height.is_some() {
                    return Err("cartridge staging has no certified viewport".into());
                }
                None
            },
            width: width.take().unwrap_or(1920),
            height: height.take().unwrap_or(1080),
            assets,
        })
    } else {
        if !assets.is_empty() {
            return Err("--asset is for view or cartridge watches".into());
        }
        None
    };
    let comparison = if sight_mode {
        if (!watch && verify.is_some()) || format.is_some() || eye || out.is_some() {
            return Err("sight checks a fixed camera without a readback file".into());
        }
        let horizon = if watch {
            args[2..].iter().any(|a| a == "--ticks").then_some(ticks)
        } else {
            horizon
        };
        let history = match (owner, horizon) {
            (Some(i), Some(n)) if n > 0 => Some((i, n)),
            (None, None) => None,
            _ => return Err("sight replay requires --owner I and --ticks N with N > 0".into()),
        };
        Some(sight.comparison(
            history,
            shape.take().ok_or("sight needs --shape NAME")?,
            translation,
            (width.take().unwrap_or(16), height.take().unwrap_or(16)),
        )?)
    } else {
        if sight.supplied() {
            return Err("--against, --witness and --gaze require inspect --stage sight or watch --verify sight".into());
        }
        None
    };
    if comparison.is_none()
        && (shape.is_some()
            || camera.is_some()
            || width.is_some()
            || height.is_some()
            || format.is_some()
            || (!execute && verify.is_some() && !matches!(stage, "lens" | "ad")))
        && (stage != "observe" || shape.is_none())
    {
        return Err("scanout requires inspect --stage observe --shape NAME".into());
    }
    if trace.is_some() && tape.is_none() && !(stage == "ad" && verify == Some("hardware")) {
        return Err("--trace-out requires --tape or --stage ad --verify hardware".into());
    }
    let outputs = [out.map(Path::new), trace, advance.archive]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();
    distinct_outputs(Path::new(path), &outputs)?;
    if warm_readbacks.is_some()
        && (stage != "observe" || shape.is_none() || verify.is_none() || tape.is_some())
    {
        return Err(
            "--warm-readbacks requires inspect --stage observe --shape NAME --verify MODE".into(),
        );
    }
    if let Some(file) = snapshot {
        if stage != "observe" || shape.is_none() || tape.is_some() {
            return Err("--snapshot requires inspect --stage observe --shape NAME".into());
        }
        distinct_outputs(file, &outputs)?;
    }
    if let Some(tape) = tape {
        distinct_outputs(tape, &outputs)?;
    }
    if advancing {
        advance.validate(&outputs, verify, tape)?;
    }
    if watch {
        if required.payment && verify != Some("proof") {
            return Err("--require-payment needs watch --verify proof".into());
        }
        if required.settlement && verify != Some("proof") {
            return Err("--require-settlement needs watch --verify proof".into());
        }
        if !required.inventories.is_empty() && verify != Some("proof") {
            return Err("--require-integer needs watch --verify proof".into());
        }
        if verify == Some("proof") && args[2..].iter().any(|f| f == "--ticks") {
            return Err("a static proof has no tick limit".into());
        }
        let continuation = if verify == Some("advance") {
            if args[2..].iter().any(|a| a == "--ticks") {
                return Err("advance uses the tape length".into());
            }
            Some(watch::Continuation {
                tape: tape.ok_or("advance watch requires --tape")?,
                at: pause_at.ok_or("advance watch requires --at for the pause boundary")?,
                stops,
            })
        } else {
            if tape.is_some() || stops.is_some() || pause_at.is_some() {
                return Err("watching tapes requires --verify advance".into());
            }
            None
        };
        return watch::run(
            Path::new(path),
            OracleClient::discover(oracle)?,
            ticks,
            verify.unwrap_or("par"),
            events,
            watch::Options {
                required,
                viewport,
                continuation,
                comparison,
            },
        );
    }
    let src = std::fs::read(path)?;
    let client = OracleClient::discover(oracle)?;
    let mut worker = client.spawn_worker()?;
    let mut dependencies = std::collections::BTreeMap::new();
    let (linked, sources) = worker.link_snapshot(Path::new(path), &src, |name, bytes| {
        if let Some(bytes) = bytes {
            dependencies.insert(name.to_string_lossy().into_owned(), bytes.to_vec());
        }
    })?;
    if !linked.accepted {
        if let Some(name) = linked.metadata["sourcePath"].as_str() {
            let bytes = dependencies
                .get(name)
                .ok_or("unresolved diagnostic source")?;
            diagnose(name, bytes, &linked.metadata);
        } else {
            diagnose(path, &src, &linked.metadata);
        }
        return Ok(false);
    }
    for input in dependencies.keys() {
        distinct_outputs(Path::new(input), &outputs)?;
    }
    let entry_bytes = src;
    if linked.metadata.get("modules").is_some() {
        if !check {
            return Err("expected a world entry point".into());
        }
        println!(
            "Parsed modules {}. Type checking is deferred until instantiation in a world.",
            linked.metadata["modules"]
        );
        return Ok(true);
    }
    let src = linked.artifact;
    if let Some(pair) = comparison {
        return pair.inspect(&mut worker, src);
    }
    if advancing {
        let build = match DirectBuild::compile(&mut worker, &src) {
            Ok(b) => b,
            Err(mut e) => {
                locate_error(&mut worker, &sources, &mut e)?;
                return Err(e);
            }
        };
        return advance.run(
            &client,
            &mut worker,
            &build,
            &entry_bytes,
            &src,
            &dependencies,
            tape.ok_or("missing tape")?,
            trace,
        );
    }
    if args[0] == "run" {
        let attempt = if let Some(tape) = tape {
            let requested = args[2..].iter().any(|f| f == "--ticks").then_some(ticks);
            playback::replay(&mut worker, &src, tape, trace, requested, verify)
        } else {
            simulate(&mut worker, &src, ticks, verify, &mut None)
        };
        let (result, world) = match attempt {
            Ok(report) => report,
            Err(mut e) => {
                locate_error(&mut worker, &sources, &mut e)?;
                return Err(e);
            }
        };
        println!("{}", serde_json::to_string_pretty(&result)?);
        if let Some(file) = out.filter(|_| result["ok"] == true) {
            std::fs::write(file, world.state())?;
        }
        return Ok(result["ok"] == true);
    }
    let op = if check {
        Operation::Check
    } else {
        Operation::Inspect
    };
    let mut reply = if stage == "lens" {
        match lens::trace(
            &mut worker,
            &src,
            horizon.unwrap_or(2),
            verify.unwrap_or("hardware"),
            owner.ok_or("missing --owner")?,
            prediction.ok_or("missing --prediction")?,
            filters.zip(loss),
        ) {
            Ok(image) => image,
            Err(mut e) => {
                locate_error(&mut worker, &sources, &mut e)?;
                return Err(e);
            }
        }
    } else if let Some(shape) = shape {
        let sensor = match format {
            None | Some("rgb") => false,
            Some("wht") if !eye => true,
            Some("wht") => return Err("the sensor uses --camera, not a display viewport".into()),
            _ => return Err("expected observation format rgb or wht".into()),
        };
        if !matches!(
            verify,
            None | Some("hardware" | "all" | "wasm-metal" | "streamed")
        ) {
            return Err(
                "observation readback requires --verify hardware, all, wasm-metal or streamed"
                    .into(),
            );
        }
        if sensor && verify == Some("streamed") {
            return Err("streamed verification expects RGB".into());
        }
        let (w, h) = if sensor { (16, 16) } else { (3840, 2160) };
        let (w, h) = (width.unwrap_or(w), height.unwrap_or(h));
        let mut state = snapshot.map(std::fs::read).transpose()?.unwrap_or_default();
        let mut src = std::borrow::Cow::Borrowed(src.as_slice());
        let prefix = if snapshot.is_some() {
            if state.is_empty() {
                return Err("empty observation snapshot".into());
            }
            let header = format!("snapshot-v1\n{}\n", src.len());
            src.to_mut().extend_from_slice(&state);
            header
        } else {
            String::new()
        };
        let options = |mode: &str| {
            format!(
                "{prefix}{shape}\n{w}\n{h}\n{mode}{}{}",
                if sensor {
                    "-wht"
                } else if eye {
                    "-view"
                } else {
                    ""
                },
                camera.as_deref().unwrap_or("")
            )
        };
        let r = worker.request(Operation::Scanout, &src, &options("wgsl"))?;
        if r.accepted {
            wrela_gpu::validate_wgsl_zero_float(std::str::from_utf8(&r.artifact)?)?;
        }
        if r.accepted && verify.is_some() {
            let mut request = |mode: &str| -> Result<OracleReply, Box<dyn std::error::Error>> {
                let reply = worker.request(Operation::Scanout, &src, &options(mode))?;
                if !reply.accepted {
                    return Err(
                        format!("exact readback {mode} rejected: {}", reply.metadata).into(),
                    );
                }
                Ok(reply)
            };
            let reference = matches!(verify, Some("hardware" | "all"))
                .then(|| request("reference"))
                .transpose()?;
            let wasm = (verify != Some("hardware"))
                .then(|| request("wasm"))
                .transpose()?;
            if snapshot.is_none() && r.metadata["filmStateBytes"] != 0 {
                state = World::load(&mut worker, &src)?.state().to_vec();
            }
            let mut image = observe::verify(
                r,
                reference,
                wasm,
                sensor,
                &state,
                warm_readbacks.unwrap_or(0),
            )?;
            if !sensor && matches!(verify, Some("all" | "streamed")) {
                let mode = if eye { "rows-view" } else { "rows" };
                observe::rows(
                    &client,
                    &mut worker,
                    &src,
                    |first, count| {
                        format!(
                            "{prefix}{shape}\n{w}\n{h}\n{mode}\n{first}\n{count}{}",
                            camera.as_deref().unwrap_or("")
                        )
                    },
                    &mut image,
                )?;
            }
            image
        } else {
            r
        }
    } else if stage == "ad" && verify.is_some() {
        if verify != Some("hardware") {
            return Err("adjoint execution requires --verify hardware".into());
        }
        match adjoint::verify(
            &mut worker,
            &src,
            horizon.unwrap_or(1),
            trace,
            &mut None,
            &mut WatchPrograms::default(),
            |_| Ok(()),
        ) {
            Ok(result) => result,
            Err(mut e) => {
                locate_error(&mut worker, &sources, &mut e)?;
                return Err(e);
            }
        }
    } else if stage == "ad" {
        worker.request(op, &src, &format!("ad:{}", horizon.unwrap_or(1)))?
    } else {
        worker.request(op, &src, stage)?
    };
    if let Some(blocked) = reply.metadata.get_mut("blocked").filter(|d| d.is_object()) {
        sources.locate(&mut worker, blocked)?;
        if matches!(stage, "wgsl" | "wasm" | "wasm-scalar" | "sram") {
            if let Some(name) = blocked["sourcePath"].as_str() {
                let bytes = if name == path {
                    &entry_bytes
                } else {
                    dependencies
                        .get(name)
                        .ok_or("unresolved backend diagnostic source")?
                };
                diagnose(name, bytes, blocked);
            } else {
                diagnose("<generated>", &src, blocked);
            }
        }
    }
    if !reply.accepted && !reply.metadata["blocked"].is_object() {
        diagnose(
            if src == entry_bytes {
                path
            } else {
                "<generated>"
            },
            &src,
            &reply.metadata,
        );
        return Ok(false);
    }
    if reply.metadata["blocked"]["variant"].is_string() {
        for key in ["byteStart", "byteEnd", "sourceKind", "sourcePath"] {
            reply.metadata[key] = reply.metadata["blocked"][key].clone();
        }
    }
    if check {
        println!(
            "Checked {}",
            reply.metadata["world"].as_str().unwrap_or(path)
        );
    } else {
        println!("{}", serde_json::to_string_pretty(&reply.metadata)?);
        if matches!(stage, "wgsl" | "wasm" | "wasm-scalar" | "sram")
            && reply.metadata["blocked"].is_object()
        {
            return Ok(false);
        }
        if let Some(file) = out {
            if reply.artifact.is_empty() {
                return Err("no binary artifact for this stage or program".into());
            }
            std::fs::write(file, reply.artifact)?;
        }
    }
    Ok(true)
}

fn simulate<'a>(
    worker: &'a mut OracleWorker,
    src: &'a [u8],
    ticks: u32,
    verify: Option<&str>,
    context: &mut Option<GpuContext>,
) -> Result<(serde_json::Value, World<'a>), Box<dyn std::error::Error>> {
    simulate_observed(worker, src, ticks, verify, context, None, None, |_, _| {
        Ok(())
    })
}

/// Run the real paired verifier. The read-only observer sees the entering
/// snapshot at zero, then each boundary only after all six paths agree.
/// An independent physical expectation may reject a unanimous wrong answer.
pub fn verify_tiled(
    worker: &mut OracleWorker,
    src: &[u8],
    ticks: u32,
    context: &mut Option<GpuContext>,
    observe: impl FnMut(u32, &World<'_>) -> Result<(), String>,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let (report, _) = simulate_observed(
        worker,
        src,
        ticks,
        Some("tiled"),
        context,
        None,
        None,
        observe,
    )?;
    Ok(report)
}

#[derive(Default)]
pub struct WatchPrograms {
    gpu: PipelineCache,
    wasm: wrela_host::ModuleCache,
}

impl WatchPrograms {
    /// Repeat a complete paired comparison, reusing only identical
    /// immutable device programs. No tick, buffer or verdict is reused.
    pub fn compare(
        &mut self,
        worker: &mut OracleWorker,
        src: &[u8],
        ticks: u32,
        context: &mut Option<GpuContext>,
        observe: impl FnMut(u32, &World<'_>) -> Result<(), String>,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        let (report, _) = simulate_observed(
            worker,
            src,
            ticks,
            Some("tiled"),
            context,
            Some(self),
            None,
            observe,
        )?;
        Ok(report)
    }
}

fn simulate_observed<'a>(
    worker: &'a mut OracleWorker,
    src: &'a [u8],
    ticks: u32,
    verify: Option<&str>,
    context: &mut Option<GpuContext>,
    interactive: Option<&mut WatchPrograms>,
    tape: Option<&playback::Tape>,
    mut observe: impl FnMut(u32, &World<'_>) -> Result<(), String>,
) -> Result<(serde_json::Value, World<'a>), Box<dyn std::error::Error>> {
    if ticks == 0 && verify.is_some() {
        return Err("verification needs at least one transition".into());
    }
    let compile_start = std::time::Instant::now();
    let tiled = if verify == Some("tiled") {
        if ticks % 2 != 0 {
            return Err("two-step SRAM verification needs an even number of transitions".into());
        }
        let r = worker.request(Operation::Inspect, src, "sram")?;
        if !r.accepted || r.artifact.is_empty() || r.metadata["stepsPerDispatch"] != 2 {
            if r.metadata["blocked"].is_object() {
                return Err(LoweringError(r.metadata["blocked"].clone()).into());
            }
            return Err(format!("no two-step SRAM lowering: {}", r.metadata).into());
        }
        Some(r)
    } else {
        None
    };
    let tiled_us = compile_start.elapsed().as_micros() as u64;
    let hardware = if tiled.is_some() || verify == Some("hardware") {
        Some(DirectBuild::compile(worker, src)?)
    } else {
        None
    };
    let build_us = compile_start.elapsed().as_micros() as u64;
    let mut world = if hardware.is_some() {
        World::load_checked(worker, src)?
    } else {
        World::load(worker, src)?
    };
    let load_us = compile_start.elapsed().as_micros() as u64;
    let mut result = match (verify, hardware) {
        (None, _) => world.run(ticks)?.clone(),
        (Some(mode @ ("par" | "wasm")), _) if interactive.is_some() || tape.is_some() => {
            // Split only for the interactive queue and tick-indexed tapes.
            // Independent qualification keeps its complete interval.
            observe(0, &world)?;
            let mut endpoint = serde_json::Value::Null;
            let mut scheduled = 0u64;
            let mut rewound = true;
            for step in 1..=ticks {
                playback::deliver(tape, step - 1, &mut world)?;
                let next = if mode == "par" {
                    world.check_par(1)?
                } else {
                    world.cross_check(1)?
                };
                let n = next["scheduledParSteps"]
                    .as_u64()
                    .filter(|&n| n <= 1)
                    .ok_or("missing ParIR step count")?;
                if next["checkedSteps"] != 1 || next["elapsedSteps"] != step {
                    return Err(format!("incomplete worker comparison at step {step}").into());
                }
                scheduled += n;
                rewound &= next["rewindChecked"] == true;
                if step == ticks {
                    endpoint = next.clone();
                }
                observe(step, &world)?;
            }
            endpoint["checkedSteps"] = ticks.into();
            endpoint["scheduledParSteps"] = scheduled.into();
            endpoint["rewindChecked"] = rewound.into();
            endpoint["stepsPerComparison"] = 1.into();
            endpoint
        }
        (Some("par"), _) => world.check_par(ticks)?.clone(),
        (Some("wasm"), _) => world.cross_check(ticks)?.clone(),
        (_, Some(build)) => build.verify_hardware(
            &mut world,
            ticks,
            tiled,
            context,
            interactive,
            tape,
            observe,
        )?,
        _ => return Err("expected --verify par, wasm, hardware or tiled".into()),
    };
    if let Some(setup) = result.get_mut("setup") {
        setup["tiledBuildUs"] = tiled_us.into();
        setup["ordinaryBuildUs"] = (build_us - tiled_us).into();
        setup["worldLoadUs"] = (load_us - build_us).into();
    }
    // A CLI invocation is one interval even when hardware validation
    // advances its private World one commit per request.
    result["lawMonitor"] = result
        .as_object_mut()
        .and_then(|o| o.remove("lawHistory"))
        .ok_or("missing run law history")?;
    let passed = !result["lawViolation"]
        .as_bool()
        .ok_or("missing interval law evidence")?;
    let endpoint_ok = !result["endpointViolation"]
        .as_bool()
        .ok_or("missing endpoint law evidence")?;
    result["ok"] = (passed && endpoint_ok).into();
    Ok((result, world))
}

#[derive(Debug)]
struct LoweringError(serde_json::Value);

impl std::fmt::Display for LoweringError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "lowering failed for {}. {}",
            self.0["variant"].as_str().unwrap_or("direct Wasm/WGSL"),
            self.0
        )
    }
}

impl std::error::Error for LoweringError {}

fn locate_error(
    worker: &mut OracleWorker,
    snapshot: &wrela_tune::oracle::LinkSnapshot,
    error: &mut Box<dyn std::error::Error>,
) -> Result<Option<serde_json::Value>, Box<dyn std::error::Error>> {
    let Some(issue) = error.downcast_mut::<LoweringError>() else {
        return Ok(None);
    };
    snapshot.locate(worker, &mut issue.0)?;
    Ok(Some(issue.0.clone()))
}

struct DirectBuild {
    abi: OracleReply,
    wasm: OracleReply,
    wgsl: OracleReply,
}

impl DirectBuild {
    fn compile(worker: &mut OracleWorker, src: &[u8]) -> Result<Self, Box<dyn std::error::Error>> {
        let mut inspect = |stage| worker.request(Operation::Inspect, src, stage);
        let abi = inspect("abi")?;
        let wasm = inspect("wasm")?;
        let wgsl = inspect("wgsl")?;
        if !abi.accepted
            || !wasm.accepted
            || !wgsl.accepted
            || wasm.artifact.is_empty()
            || wgsl.artifact.is_empty()
        {
            if wasm.metadata["blocked"].is_object() {
                return Err(LoweringError(wasm.metadata["blocked"].clone()).into());
            }
            return Err(format!("incomplete direct build. {}", wasm.metadata).into());
        }
        let manifest = CartridgeManifest::parse(&abi.metadata)?;
        manifest.verify(&wasm.artifact, &wasm.metadata)?;
        manifest.verify(&wgsl.artifact, &wgsl.metadata)?;
        // Validation happens at each sink. GPU sessions audit on first
        // use per exact program, device, metadata and manifest. Building
        // files has no session, so it audits unconditionally before I/O.
        Ok(Self { abi, wasm, wgsl })
    }

    fn verify_hardware(
        self,
        world: &mut World<'_>,
        ticks: u32,
        paired: Option<OracleReply>,
        context: &mut Option<GpuContext>,
        programs: Option<&mut WatchPrograms>,
        tape: Option<&playback::Tape>,
        mut observe: impl FnMut(u32, &World<'_>) -> Result<(), String>,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        let mut replicas =
            replicas::Replicas::load(&self, world, paired.as_ref(), context, programs)?;
        // Compare each committed prefix. An XOR fault can disappear after two steps.
        let mut result = world.observations().clone();
        observe(0, world)?;
        let mut scheduled = 0u64;
        for step in 1..=ticks {
            let messages = playback::deliver(tape, step - 1, world)?;
            let next = world.cross_check(1)?;
            if next["checkedSteps"] != 1
                || next["scheduledParSteps"] != 1
                || next["referenceKernels"] != serde_json::json!([])
            {
                return Err(format!("incomplete scheduled comparison at step {step}").into());
            }
            scheduled += next["scheduledParSteps"]
                .as_u64()
                .ok_or("missing ParIR evidence")?;
            if step == ticks {
                result = next.clone();
            }
            replicas.check(messages, world, step)?;
            observe(step, world)?;
        }
        result["scheduledParSteps"] = scheduled.into();
        result["checkedSteps"] = ticks.into();
        result["route"] = self.wasm.metadata["route"].clone();
        result["hardwareExecuted"] = true.into();
        result["storage"] = replicas.storage();
        result["setup"] = replicas.setup;
        result["adapter"] = replicas.adapter;
        result["artifacts"] = serde_json::json!({
            "wasm": self.wasm.metadata["artifactHash"], "wgsl": self.wgsl.metadata["artifactHash"]
        });
        result["verified"] = serde_json::json!([
            "TypedDecl",
            "ParIR",
            "AuditWasm",
            "Wasmtime",
            result["adapter"]["name"]
        ]);
        if let Some(r) = paired {
            result["verified"]
                .as_array_mut()
                .ok_or("missing paths")?
                .push("WGSL SRAM pairs".into());
            result["sram"] = serde_json::json!({
                "stepsPerDispatch":2,"pairs":ticks/2,"boundariesCompared":ticks,
                "sharedBytes":r.metadata["passes"][r.metadata["pairedCut"]["sharedPass"]
                    .as_u64().unwrap_or(0) as usize]["sharedBytes"],
                "pairedCut":r.metadata["pairedCut"],
                "passes":r.metadata["passes"],
                "enteringBinding":r.metadata["enteringBinding"],
                "tileOperands":r.metadata["tileOperands"],
                "artifactHash":r.metadata["artifactHash"],
                "workgroups":r.metadata["passes"][0]["workgroups"]
            });
        }
        Ok(result)
    }
}

pub fn build_v2(
    path: &Path,
    oracle: Option<&Path>,
    wasm_path: &Path,
    wgsl_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut worker = OracleClient::discover(oracle)?.spawn_worker()?;
    let mut imports = Vec::new();
    let (linked, link_inputs) = worker.link_snapshot(path, &std::fs::read(path)?, |name, bytes| {
        imports.push((name.to_owned(), bytes.is_some()));
    })?;
    if !linked.accepted || linked.artifact.is_empty() {
        return Err(format!("cannot link world: {}", linked.metadata).into());
    }
    let json_path = wasm_path.with_extension("manifest.json");
    let state_path = wasm_path.with_extension("state");
    let paths = [
        wasm_path,
        wgsl_path,
        json_path.as_path(),
        state_path.as_path(),
    ];
    distinct_linked_outputs(path, &imports, &paths)?;
    let src = &linked.artifact;
    let DirectBuild { abi, wasm, wgsl } = match DirectBuild::compile(&mut worker, src) {
        Ok(artifacts) => artifacts,
        Err(mut e) => {
            locate_error(&mut worker, &link_inputs, &mut e)?;
            return Err(e);
        }
    };
    wrela_gpu::validate_wgsl_zero_float(std::str::from_utf8(&wgsl.artifact)?)?;
    let world = World::load(&mut worker, src)?;
    let info =
        serde_json::json!({"manifest":abi.metadata,"wasm":wasm.metadata,"wgsl":wgsl.metadata});
    std::fs::write(wasm_path, wasm.artifact)?;
    std::fs::write(wgsl_path, wgsl.artifact)?;
    std::fs::write(state_path, world.state())?;
    std::fs::write(json_path, serde_json::to_vec_pretty(&info)?)?;
    println!("{info}");
    Ok(())
}

#[derive(Default)]
pub struct ProofRequirements<'a> {
    pub inventories: Vec<&'a str>,
    pub settlement: bool,
    pub payment: bool,
}

/// V2 uses the linked world and the same checked declarations as inspect and run.
fn proof_report(
    worker: &mut OracleWorker,
    src: &[u8],
    required: &ProofRequirements<'_>,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let mut r = worker.request(Operation::Inspect, src, "laws")?;
    if !r.accepted {
        return Err(r.metadata.to_string().into());
    }
    let abi = worker.request(Operation::Inspect, src, "abi")?;
    let expected = abi.metadata["laws"].as_array().ok_or("missing ABI laws")?;
    let laws = r.metadata["laws"]
        .as_array()
        .ok_or_else(|| r.metadata.to_string())?;
    let mut names = std::collections::HashSet::new();
    if !abi.accepted
        || r.metadata["ok"] != true
        || !r.metadata["world"].is_string()
        || r.metadata["world"] != abi.metadata["world"]
        || laws.len() != expected.len()
        || !laws.iter().zip(expected).all(|(law, declared)| {
            law["proved"].is_boolean()
                && law["integerConservation"].is_boolean()
                && (law["integerConservation"] != true || law["proved"] == true)
                && law["name"] == declared["name"]
                && law["name"]
                    .as_str()
                    .is_some_and(|s| !s.is_empty() && names.insert(s))
        })
    {
        return Err("incomplete or ambiguous proof coverage".into());
    }
    let missing = required
        .inventories
        .iter()
        .copied()
        .filter(|name| {
            !laws
                .iter()
                .any(|l| l["name"] == *name && l["integerConservation"] == true)
        })
        .collect::<Vec<_>>();
    let guard = &r.metadata["settlement"];
    let settled = guard["proved"] == true
        && guard["owners"].as_u64().is_some_and(|n| n > 0)
        && guard["theorem"] == "WrelaVerify.Floor.settled_action"
        && guard["bound"] == "WrelaVerify.Floor.admissible"
        && guard["reason"].is_null();
    let paid = settled
        && guard["paid"] == true
        && guard["payment"] == "WrelaVerify.Floor.Billing.paid_action"
        && guard["statement"] == "WrelaVerify.Floor.Billing.statement"
        && guard["ownerLedger"] == "WrelaVerify.Floor.Billing.owner_closed"
        && guard["paymentReason"].is_null();
    let passed = !laws.is_empty()
        && laws.iter().all(|l| l["proved"] == true)
        && missing.is_empty()
        && (!required.settlement || settled)
        && (!required.payment || paid);
    r.metadata["missingPaymentProof"] = (required.payment && !paid).into();
    r.metadata["missingSettlementProof"] = (required.settlement && !settled).into();
    r.metadata["missingIntegerProofs"] = serde_json::json!(missing);
    r.metadata["ok"] = passed.into();
    Ok(r.metadata)
}

pub fn prove_v2(
    path: &Path,
    oracle: Option<&Path>,
    required: &ProofRequirements<'_>,
) -> Result<bool, Box<dyn std::error::Error>> {
    let mut worker = OracleClient::discover(oracle)?.spawn_worker()?;
    let linked = worker.link_file(path, &std::fs::read(path)?)?;
    if !linked.accepted || linked.artifact.is_empty() {
        return Err(format!("cannot link world: {}", linked.metadata).into());
    }
    let report = proof_report(&mut worker, &linked.artifact, required)?;
    let laws = report["laws"].as_array().ok_or("missing law array")?;
    let proved = laws.iter().filter(|l| l["proved"] == true).count();
    println!(
        "world={} proved={}/{} route=v2",
        report["world"].as_str().ok_or("missing world name")?,
        proved,
        laws.len()
    );
    for l in laws {
        println!(
            "  law {:<24} {}",
            l["name"].as_str().unwrap_or("?"),
            l["status"].as_str().unwrap_or("?")
        );
    }
    if report["missingSettlementProof"] == true {
        eprintln!("--require-settlement needs a proof of command range, price and approval for every owner ({})",
            report["settlement"]["reason"].as_str().unwrap_or("missing certificate"));
    } else if required.settlement {
        println!(
            "  settlement PROVED exact guarded action for {} owners, every source tick",
            report["settlement"]["owners"]
        );
    }
    if report["missingPaymentProof"] == true {
        eprintln!(
            "--require-payment needs a proof of the exact debit and credits for every owner ({})",
            report["settlement"]["paymentReason"]
                .as_str()
                .unwrap_or("missing certificate")
        );
    } else if required.payment {
        println!("  payment PROVED exact recovery, debit, heat and acoustic balances with zero drift per owner at every source tick");
    }
    if let Some(missing) = report["missingIntegerProofs"].as_array() {
        for name in missing {
            eprintln!("--require-integer {name} needs a nonnegative integer conservation proof");
        }
    }
    Ok(report["ok"] == true)
}
