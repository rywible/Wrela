mod watch;
use std::{io::IsTerminal, path::Path, process::ExitCode};
use wrela_gpu::{GpuContext, WrelaGpuSession};
use wrela_host::{CartridgeManifest, WrelaHost};
use wrela_tune::oracle::{Operation, OracleClient, OracleReply, OracleWorker};
use wrela_tune::world::World;

fn distinct_outputs(source: &Path, outputs: &[&Path]) -> Result<(), Box<dyn std::error::Error>> {
    let mut used = std::collections::HashSet::from([source.canonicalize()?]);
    for output in outputs {
        let path = if output.try_exists()? {
            if !output.is_file() {
                return Err(format!("expected an output file at {}", output.display()).into());
            }
            output.canonicalize()?
        } else {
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
    let execute = watch || args[0] == "run";
    let path = args.get(1).ok_or("expected a source path")?;
    let mut ticks = if watch { 2u32 } else { 1 };
    let mut verify = None;
    let mut stage = "elab";
    let mut horizon = None;
    let mut shape = None;
    let mut width = None;
    let mut camera = None;
    let mut height = None;
    let mut oracle = None;
    let mut out = None;
    let mut events = false;
    let mut flags = args[2..].iter();
    while let Some(flag) = flags.next() {
        if watch && flag == "--events" {
            events = true;
            continue;
        }
        let value = flags.next().ok_or("missing option value")?;
        match flag.as_str() {
            "--shape" => shape = Some(value),
            "--camera" => {
                let xyz: Vec<i32> = value.split(',').map(str::parse).collect::<Result<_, _>>()?;
                let [x, y, z] = xyz.as_slice() else {
                    return Err("--camera expects X,Y,Z in raw Q8.8 units".into());
                };
                camera = Some(format!("\n{x}\n{y}\n{z}"));
            }
            "--width" => width = Some(value.parse::<u32>()?),
            "--height" => height = Some(value.parse::<u32>()?),
            "--stage" if args[0] == "inspect" => stage = value,
            "--verify" if execute => verify = Some(value.as_str()),
            "--ticks" if execute => ticks = value.parse()?,
            "--ticks" if args[0] == "inspect" => horizon = Some(value.parse::<u32>()?),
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
            | "ssa"
            | "wasm"
            | "ad"
            | "wasm-scalar"
            | "wgsl"
            | "sram"
            | "laws"
    ) {
        return Err(format!("unknown inspection stage {stage}").into());
    }
    if horizon.is_some() && stage != "ad" {
        return Err("inspection horizon requires --stage ad".into());
    }
    if (shape.is_some() || camera.is_some() || width.is_some() || height.is_some())
        && (stage != "observe" || shape.is_none())
    {
        return Err("scanout requires inspect --stage observe --shape NAME".into());
    }
    if let Some(file) = out {
        distinct_outputs(Path::new(path), &[Path::new(file)])?;
    }
    if watch {
        return watch::run(
            Path::new(path),
            OracleClient::discover(oracle)?,
            ticks,
            verify.unwrap_or("par"),
            events,
        );
    }
    let src = std::fs::read(path)?;
    let mut worker = OracleClient::discover(oracle)?.spawn_worker()?;
    let linked = worker.link_file(Path::new(path), &src)?;
    if !linked.accepted {
        diagnose(path, &src, &linked.metadata);
        return Ok(false);
    }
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
    if args[0] == "run" {
        let (result, world) = simulate(&mut worker, &src, ticks, verify, &mut None)?;
        println!("{}", serde_json::to_string_pretty(&result)?);
        if let Some(file) = out {
            std::fs::write(file, world.state())?;
        }
        return Ok(result["ok"] == true);
    }
    let op = if check {
        Operation::Check
    } else {
        Operation::Inspect
    };
    let reply = if let Some(shape) = shape {
        let opts = format!(
            "{shape}\n{}\n{}\nwgsl{}",
            width.unwrap_or(3840),
            height.unwrap_or(2160),
            camera.as_deref().unwrap_or("")
        );
        let r = worker.request(Operation::Scanout, &src, &opts)?;
        if r.accepted {
            wrela_gpu::validate_wgsl_zero_float(std::str::from_utf8(&r.artifact)?)?;
        }
        r
    } else if stage == "ad" {
        worker.request(op, &src, &format!("ad:{}", horizon.unwrap_or(1)))?
    } else {
        worker.request(op, &src, stage)?
    };
    if !reply.accepted {
        diagnose(path, &src, &reply.metadata);
        return Ok(false);
    }
    if check {
        println!(
            "Checked {}",
            reply.metadata["world"].as_str().unwrap_or(path)
        );
    } else {
        println!("{}", serde_json::to_string_pretty(&reply.metadata)?);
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
    if ticks == 0 && verify.is_some() {
        return Err("verification needs at least one transition".into());
    }
    let tiled = if verify == Some("tiled") {
        if ticks % 2 != 0 {
            return Err("two-step SRAM verification needs an even number of transitions".into());
        }
        let r = worker.request(Operation::Inspect, src, "sram")?;
        if !r.accepted || r.artifact.is_empty() || r.metadata["stepsPerDispatch"] != 2 {
            return Err(format!("no two-step SRAM lowering: {}", r.metadata).into());
        }
        Some(r)
    } else {
        None
    };
    let hardware = if tiled.is_some() || verify == Some("hardware") {
        Some(DirectBuild::compile(worker, src)?)
    } else {
        None
    };
    let mut world = World::load(worker, src)?;
    let mut result = match (verify, hardware) {
        (None, _) => world.run(ticks)?.clone(),
        (Some("par"), _) => world.check_par(ticks)?.clone(),
        (Some("wasm"), _) => world.cross_check(ticks)?.clone(),
        (_, Some(build)) => build.verify_hardware(&mut world, ticks, tiled, context)?,
        _ => return Err("expected --verify par, wasm, hardware or tiled".into()),
    };
    // A CLI invocation is one interval even when hardware validation
    // advances its private World one commit per request.
    result["lawMonitor"] = result
        .as_object_mut()
        .and_then(|o| o.remove("lawHistory"))
        .ok_or("missing run law history")?;
    let passed = !result["lawViolation"]
        .as_bool()
        .ok_or("missing interval law evidence")?;
    result["ok"] = passed.into();
    Ok((result, world))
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
        if wasm.artifact.is_empty() || wgsl.artifact.is_empty() {
            return Err(format!(
                "no direct Wasm/WGSL lowering for this world. {}",
                wasm.metadata.get("blocked").unwrap_or(&wasm.metadata)
            )
            .into());
        }
        let manifest = CartridgeManifest::parse(&abi.metadata)?;
        manifest.verify(&wasm.artifact, &wasm.metadata)?;
        manifest.verify(&wgsl.artifact, &wgsl.metadata)?;
        wrela_gpu::validate_wgsl_zero_float(std::str::from_utf8(&wgsl.artifact)?)?;
        Ok(Self { abi, wasm, wgsl })
    }

    fn verify_hardware(
        self,
        world: &mut World<'_>,
        ticks: u32,
        paired: Option<OracleReply>,
        context: &mut Option<GpuContext>,
    ) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
        let host = WrelaHost::with_layout(world.manifest.layout().into())?;
        let manifest = || CartridgeManifest::parse(&self.abi.metadata);
        let mut cpu =
            host.instantiate_cartridge(&self.wasm.artifact, &self.wasm.metadata, manifest()?)?;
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
        let gpu = WrelaGpuSession::new(
            ctx.clone(),
            std::str::from_utf8(&self.wgsl.artifact)?,
            &self.wgsl.metadata,
            manifest()?,
        )?;
        let tile = if let Some(r) = &paired {
            let session = WrelaGpuSession::new(
                ctx.clone(),
                std::str::from_utf8(&r.artifact)?,
                &r.metadata,
                manifest()?,
            )?;
            session.write_state(world.state())?;
            Some(session)
        } else {
            None
        };
        cpu.state_mut().copy_from_slice(world.state());
        gpu.write_state(world.state())?;
        // Compare each committed prefix. An XOR fault can disappear after two steps.
        let mut result = world.cross_check(0)?.clone();
        let mut scheduled = 0u64;
        for step in 1..=ticks {
            let next = world.cross_check(1)?;
            scheduled += next["scheduledParSteps"]
                .as_u64()
                .ok_or("missing ParIR evidence")?;
            if step == ticks {
                result = next.clone();
            }
            cpu.step_v2(u64::MAX)?;
            gpu.run(1);
            let compare = |target,
                           segment,
                           actual: &[u8],
                           reference: &[u8]|
             -> Result<(), String> {
                if actual.len() != reference.len() {
                    return Err(format!("{target} {segment} size mismatch at step {step}"));
                }
                if let Some(i) = actual.iter().zip(reference).position(|(a, b)| a != b) {
                    return Err(format!("{target} diverged at step {step}, {segment}[{i}] was {:#04x}, expected {:#04x}",actual[i],reference[i]));
                }
                Ok(())
            };
            compare("Wasmtime", "state", cpu.state(), world.state())?;
            compare("Wasmtime", "input", cpu.input(), world.input())?;
            compare("Wasmtime", "output", cpu.output(), world.output())?;
            compare("GPU", "state", &gpu.read_state()?, world.state())?;
            compare("GPU", "input", &gpu.read_input()?, world.input())?;
            compare("GPU", "output", &gpu.read_output()?, world.output())?;
            if let Some(session) = &tile {
                if step % 2 == 1 {
                    session.run(1);
                    compare("SRAM", "midpoint", &session.read_midpoint()?, world.state())?;
                    let (input, output) = session.read_midpoint_io()?;
                    compare("SRAM", "midpoint input", &input, world.input())?;
                    compare("SRAM", "midpoint output", &output, world.output())?;
                } else {
                    compare("SRAM", "state", &session.read_state()?, world.state())?;
                    compare("SRAM", "input", &session.read_input()?, world.input())?;
                    compare("SRAM", "output", &session.read_output()?, world.output())?;
                }
            }
        }
        result["scheduledParSteps"] = scheduled.into();
        result["checkedSteps"] = ticks.into();
        result["route"] = self.wasm.metadata["route"].clone();
        result["hardwareExecuted"] = true.into();
        result["adapter"] = serde_json::json!({
            "name": ctx.info.name, "backend": ctx.info.backend, "deviceType": ctx.info.device_type
        });
        result["artifacts"] = serde_json::json!({
            "wasm": self.wasm.metadata["artifactHash"], "wgsl": self.wgsl.metadata["artifactHash"]
        });
        result["verified"] =
            serde_json::json!(["TypedDecl", "ParIR", "AuditWasm", "Wasmtime", ctx.info.name]);
        if let Some(r) = paired {
            result["verified"]
                .as_array_mut()
                .ok_or("missing paths")?
                .push("WGSL SRAM pairs".into());
            result["sram"] = serde_json::json!({
                "stepsPerDispatch":2,"pairs":ticks/2,"boundariesCompared":ticks,
                "sharedBytes":r.metadata["passes"][0]["sharedBytes"],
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
    let linked = worker.link_file(path, &std::fs::read(path)?)?;
    if !linked.accepted || linked.artifact.is_empty() {
        return Err(format!("cannot link world: {}", linked.metadata).into());
    }
    let src = &linked.artifact;
    let DirectBuild { abi, wasm, wgsl } = DirectBuild::compile(&mut worker, src)?;
    let world = World::load(&mut worker, src)?;
    let json_path = wasm_path.with_extension("manifest.json");
    let state_path = wasm_path.with_extension("state");
    let paths = [
        wasm_path,
        wgsl_path,
        json_path.as_path(),
        state_path.as_path(),
    ];
    distinct_outputs(path, &paths)?;
    let info =
        serde_json::json!({"manifest":abi.metadata,"wasm":wasm.metadata,"wgsl":wgsl.metadata});
    std::fs::write(wasm_path, wasm.artifact)?;
    std::fs::write(wgsl_path, wgsl.artifact)?;
    std::fs::write(state_path, world.state())?;
    std::fs::write(json_path, serde_json::to_vec_pretty(&info)?)?;
    println!("{info}");
    Ok(())
}

/// V2 uses the linked world and the same checked declarations as inspect and run.
pub fn prove_v2(path: &Path, oracle: Option<&Path>) -> Result<bool, Box<dyn std::error::Error>> {
    let mut worker = OracleClient::discover(oracle)?.spawn_worker()?;
    let linked = worker.link_file(path, &std::fs::read(path)?)?;
    if !linked.accepted || linked.artifact.is_empty() {
        return Err(format!("cannot link world: {}", linked.metadata).into());
    }
    let r = worker.request(Operation::Inspect, &linked.artifact, "laws")?;
    if !r.accepted {
        return Err(r.metadata.to_string().into());
    }
    let laws = r.metadata["laws"]
        .as_array()
        .ok_or_else(|| r.metadata.to_string())?;
    let proved = laws.iter().filter(|l| l["proved"] == true).count();
    println!(
        "world={} proved={}/{} route=v2",
        r.metadata["world"].as_str().unwrap_or("?"),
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
    Ok(!laws.is_empty() && proved == laws.len())
}
