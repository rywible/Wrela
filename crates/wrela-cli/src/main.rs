//! `wrela` — User CLI for the `.Wrela` certified compiler and application DST
//! toolchain.
//!
//! Subcommands:
//! - `wrela build` : Compile `.Wrela` source to certified `.wasm` via Lean (`Dev` or `Prod` with `--strict-prod`)
//! - `wrela dst`   : Run Lean's compiler DST orchestrator (`wrela-dst`), `CovMask` gates, and 25-mutant sabotage suite
//! - `wrela tune`  : Run `crates/wrela-tune` (`egg` + `wrela-host`) and emit certified `.wasm` + Lean schedule code
//! - `wrela test`  : Discover `test_*` exports, spray seeds across all physical CPU cores, verify `@eval` non-interference, and support `--replay <seed> --dump-tick <T>`
//! - `wrela bench` : Report deterministic fuel, throughput, and `state` clone latency

mod spatial_cmd;
mod train_cmd;
use wrela_cli::dialogue_cmd;
use wrela_cli::inspect;

use std::path::PathBuf;
use std::process::{Command, ExitCode};
use wrela_cli::{
    compile_auto, compile_both_auto, compile_wgsl_auto, discover_wrela_dst, discover_wrela_exec,
    run_bench_with_layout, run_gpu_bench, run_scaling_bench_with_layout,
    run_test_replay_with_layout, run_test_spray_with_layout, BuildOptions, TestSprayOptions,
};
use wrela_gpu::WrelaGpuHost;
use wrela_host::{MemoryLayout as HostMemoryLayout, WrelaHost};
use wrela_tune::gpu_miner::{
    run_gpu_miner, run_recursive_wrelac_bootstrap, save_checkpoint_atomic, MinerConfig,
};
use wrela_tune::invariant_solver::{
    auto_solve_farkas_problem, auto_solve_sos_problem, lower_adjoint_via_oracle,
    prove_world_laws_via_oracle, verify_law_cert_via_oracle, LawProblemJson,
};
use wrela_tune::{tune_source, CpuTarget, OracleClient, TraceFileJson, TuneConfig, WorkerCompiler};

fn usage() {
    eprintln!(
        "usage: wrela <command> [options]\n\
         \n\
         commands:\n\
         \x20 advance <file.Wrela> --verify hardware --tape INPUT.json [--until N] [--shadow-wasm-scalar STRIDE | --shadow-selected-reach STRIDE] [--stops DETECTORS.json] [--archive PAUSE] [--from PAUSE --at N [--controls IDS.json] [--acknowledge ID]] [--trace-out COMMITS]\n\
         \x20 run <file.Wrela> [--ticks N] [--verify par|wasm|hardware|tiled] [--tape INPUT.json [--trace-out COMMITS]] [--out STATE] [--oracle BIN]\n\
         \x20 watch <file.Wrela> [--events] [--ticks N] [--verify par|wasm|hardware|tiled|ad|proof|sight] [--against OTHER.Wrela --witness X,Y,Z --shape NAME [--owner I --ticks N]] [--require-integer LAW] [--require-settlement] [--require-payment] [--oracle BIN]\n\
         \x20 watch <file.Wrela> [--events] --verify advance --tape INPUT.json --at N [--stops DETECTORS.json]\n\
         \x20 watch <file.Wrela> --events --verify cartridge [--asset PATH]... [--oracle BIN]\n\
         \x20 watch <file.Wrela> --events --verify view --shape NAME --width W --height H [--asset PATH]... [--oracle BIN]\n\
         \x20 check <file.Wrela> [--oracle BIN]\n\
         \x20 inspect <file.Wrela> --stage sight --against OTHER.Wrela --shape NAME --witness X,Y,Z [--camera TX,TY,TZ] [--gaze YAW,PITCH,SPACING] [--width W --height H] [--owner I --ticks N]\n\
         \x20 inspect <file.Wrela> --stage elab|abi|par|observe|lens|ssa|wasm|wasm-scalar|wgsl|sram|laws|isolation|ad|schedule-shadow|wasm-size-shadow [--ticks N] [--verify hardware [--trace-out FILE]] [--owner N --prediction FIELD [--filters FIELD --loss FIELD] --verify hardware|tiled] [--shape NAME --width W --height H [--camera X,Y,Z | --eye X,Y,Z,QX,QY,QZ,QW] --format rgb|wht [--snapshot STATE] --verify hardware|all|wasm-metal|streamed [--warm-readbacks N]] [--out FILE] [--oracle BIN]\n\
         \x20 build <file.Wrela> [--out W] [--wgsl-out G] [--strict-prod] [--trace T | --trace-file TF | --target wasm|wgsl|both|v2|CPU [--kernel K]] [--entry E] [--hot-kernel K1,K2] [--internal-core-ir] [--oracle BIN]\n\
         \x20 dst   [--seeds N] [--workers W] [--seed-start S] [--sabotage-budget B] [--no-sabotage] [--no-shrink-test] [--dst-bin P] [--exec-bin P]\n\
         \x20 tune  <file.Wrela> [--trace-file TF] [--out W] [--target apple-m4|rpi5|generic-x86_64] [--fn F] [--hot-kernel K1,K2] [--top-k N] [--repeats N] [--strict-prod] [--emit-lean-schedule F.lean] [--internal-core-ir] [--oracle BIN]\n\
         \x20 test  <file.Wrela> [--seeds N] [--seed-start S] [--ticks T] [--threads W] [--fn F] [--strict-prod] [--trace T | --target T --kernel K] [--replay SEED [--dump-tick T] [--rewind-to R]] [--internal-core-ir] [--oracle BIN]\n\
         \x20 bench <file.Wrela> [--fn F] [--iters N] [--warmup W] [--clone-iters C] [--scaling] [--gpu] [--strict-prod] [--trace T | --target T --kernel K] [--internal-core-ir] [--oracle BIN]\n\
         \x20 mine  [--target wasm|wgsl|both] [--budget-secs N] [--out catalog.json] [--resume catalog.json] [--rounds N] [--batch N] [--bootstrap-wrelac] [--bootstrap-progs N] [--require-gpu] [--oracle BIN]\n\
         \x20 prove <file.Wrela> [--require-all] [--require-integer LAW] [--require-settlement] [--require-payment] [--v2 | --cert-law L --cert-file P] [--oracle BIN]\n\
         \x20 grad  <file.Wrela> --ticks T [--loss <probe>] [--gpu] [--oracle BIN]\n\
         \x20 dialogue [--bind 127.0.0.1:8787] [--seed N] [--check] [--gpu]\n\
         \x20 spatial --check <file.Wrela> [--ticks N] [--islands K] [--workers W] [--oracle BIN]\n\
         \x20 train --scripted-development [life-raise options]\n\
         \x20 life-raise --scripted-development --out-dir <dir> [--gpu|--cpu] [--library <dir>] [--days N] [--byte-scale default|medium|large] [--batch B] [--seq T] [--theta-chunk Q12] [--lr Q12] [--seed S] [--resident-name NAME] [--oracle BIN] [scripted development only]"
    );
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self, String> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), nanos));
        std::fs::create_dir_all(&path)
            .map_err(|e| format!("create temp dir {}: {e}", path.display()))?;
        Ok(Self { path })
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn next_val<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    *i += 1;
    args.get(*i)
        .map(|s| s.as_str())
        .ok_or_else(|| format!("missing value for {flag}"))
}

fn cmd_build(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    let mut source: Option<PathBuf> = None;
    let mut out_wasm: Option<PathBuf> = None;
    let mut out_wgsl: Option<PathBuf> = None;
    let mut oracle_bin: Option<PathBuf> = None;
    let mut entry_fn: Option<String> = None;
    let mut opts = BuildOptions::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--source" => match next_val(args, &mut i, "--source") {
                Ok(v) => source = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--out" | "-o" => match next_val(args, &mut i, "--out") {
                Ok(v) => out_wasm = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--wgsl-out" => match next_val(args, &mut i, "--wgsl-out") {
                Ok(v) => out_wgsl = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--oracle" => match next_val(args, &mut i, "--oracle") {
                Ok(v) => oracle_bin = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--trace" => match next_val(args, &mut i, "--trace") {
                Ok(v) => opts.trace = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--trace-file" => match next_val(args, &mut i, "--trace-file") {
                Ok(v) => opts.trace_file = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--target" => match next_val(args, &mut i, "--target") {
                Ok(v) => opts.target = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--kernel" => match next_val(args, &mut i, "--kernel") {
                Ok(v) => opts.kernel = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--entry" => match next_val(args, &mut i, "--entry") {
                Ok(v) => entry_fn = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--hot-kernel" => match next_val(args, &mut i, "--hot-kernel") {
                Ok(v) => {
                    opts.hot_kernels = v
                        .split(',')
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .collect();
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--strict-prod" => opts.strict_prod = true,
            "--internal-core-ir" => opts.internal_core_ir = true,
            other if !other.starts_with('-') && source.is_none() => {
                source = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("error: unknown argument {other:?}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(src) = source else {
        eprintln!("error: source `.Wrela` path is required");
        return ExitCode::from(2);
    };
    if opts.target.as_deref() == Some("v2") {
        if opts.trace.is_some()
            || opts.trace_file.is_some()
            || entry_fn.is_some()
            || opts.kernel.is_some()
            || !opts.hot_kernels.is_empty()
            || opts.internal_core_ir
        {
            eprintln!("V2 builds use the world's schedule and step entry point");
            return ExitCode::from(2);
        }
        let wasm = out_wasm.unwrap_or_else(|| src.with_extension("wasm"));
        let wgsl = out_wgsl.unwrap_or_else(|| wasm.with_extension("wgsl"));
        return match inspect::build_v2(&src, oracle_bin.as_deref(), &wasm, &wgsl) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("wrela: {e}");
                ExitCode::FAILURE
            }
        };
    }
    if opts.target.as_deref() == Some("both") {
        let built = match compile_both_auto(oracle_bin.as_deref(), &src, entry_fn.as_deref(), &opts)
        {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let wasm_path = out_wasm.unwrap_or_else(|| src.with_extension("wasm"));
        let wgsl_path = out_wgsl.unwrap_or_else(|| wasm_path.with_extension("wgsl"));
        if let Err(e) = std::fs::write(&wasm_path, &built.wasm_bytes) {
            eprintln!("error writing {}: {e}", wasm_path.display());
            return ExitCode::from(1);
        }
        if let Err(e) = std::fs::write(&wgsl_path, &built.wgsl_source) {
            eprintln!("error writing {}: {e}", wgsl_path.display());
            return ExitCode::from(1);
        }
        let summary = serde_json::json!({
            "ok": true,
            "world": built.world_name,
            "mode": built.mode,
            "target": "both",
            "entry_fn": built.entry_fn,
            "wasm_bytes": built.wasm_bytes_len,
            "wgsl_bytes": built.wgsl_bytes_len,
            "zero_float_certified": built.audit_report.zero_float_certified,
            "layout": built.layout,
            "tags": built.tags,
            "tunes": built.tunes,
            "out": wasm_path.display().to_string(),
            "wgsl_out": wgsl_path.display().to_string(),
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        return ExitCode::SUCCESS;
    }
    if opts.target.as_deref() == Some("wgsl") {
        let built = match compile_wgsl_auto(oracle_bin.as_deref(), &src, entry_fn.as_deref(), &opts)
        {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let out_path = out_wgsl
            .or(out_wasm)
            .unwrap_or_else(|| src.with_extension("wgsl"));
        if let Err(e) = std::fs::write(&out_path, &built.wgsl_source) {
            eprintln!("error writing {}: {e}", out_path.display());
            return ExitCode::from(1);
        }
        let summary = serde_json::json!({
            "ok": true,
            "mode": built.mode,
            "wgsl_bytes": built.wgsl_bytes_len,
            "zero_float_certified": built.audit_report.zero_float_certified,
            "storage_buffers": built.audit_report.storage_buffers,
            "workgroup_shared_bytes": built.audit_report.workgroup_shared_bytes,
            "out": out_path.display().to_string(),
        });
        println!("{}", serde_json::to_string_pretty(&summary).unwrap());
        return ExitCode::SUCCESS;
    }
    let built = match compile_auto(oracle_bin.as_deref(), &src, &opts) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let out_path = out_wasm.unwrap_or_else(|| src.with_extension("wasm"));
    if let Err(e) = std::fs::write(&out_path, &built.wasm_bytes) {
        eprintln!("error writing {}: {e}", out_path.display());
        return ExitCode::from(1);
    }
    let summary = serde_json::json!({
        "ok": true,
        "mode": built.mode,
        "wasm_bytes": built.wasm_bytes_len,
        "out": out_path.display().to_string(),
    });
    println!("{}", serde_json::to_string_pretty(&summary).unwrap());
    ExitCode::SUCCESS
}

fn cmd_dst(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    let mut dst_bin: Option<PathBuf> = None;
    let mut exec_bin: Option<PathBuf> = None;
    let mut passthrough: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dst-bin" => match next_val(args, &mut i, "--dst-bin") {
                Ok(v) => dst_bin = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--exec-bin" | "--exec" => match next_val(args, &mut i, "--exec-bin") {
                Ok(v) => exec_bin = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            other => passthrough.push(other.to_string()),
        }
        i += 1;
    }

    let dst_path = match discover_wrela_dst(dst_bin.as_deref()) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let exec_path = match discover_wrela_exec(exec_bin.as_deref()) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    let status = Command::new(&dst_path)
        .arg("--exec")
        .arg(&exec_path)
        .args(&passthrough)
        .status();
    match status {
        Ok(st) if st.success() => ExitCode::SUCCESS,
        Ok(st) => ExitCode::from(st.code().unwrap_or(1) as u8),
        Err(e) => {
            eprintln!("error running {}: {e}", dst_path.display());
            ExitCode::from(1)
        }
    }
}

fn cmd_tune(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    let mut source: Option<PathBuf> = None;
    let mut trace_file_path: Option<PathBuf> = None;
    let mut out_wasm: Option<PathBuf> = None;
    let mut emit_lean: Option<PathBuf> = None;
    let mut oracle_bin: Option<PathBuf> = None;
    let mut cfg = TuneConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--source" => match next_val(args, &mut i, "--source") {
                Ok(v) => source = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--trace-file" => match next_val(args, &mut i, "--trace-file") {
                Ok(v) => trace_file_path = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--out" | "-o" => match next_val(args, &mut i, "--out") {
                Ok(v) => out_wasm = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--emit-lean-schedule" => match next_val(args, &mut i, "--emit-lean-schedule") {
                Ok(v) => emit_lean = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--oracle" => match next_val(args, &mut i, "--oracle") {
                Ok(v) => oracle_bin = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--target" => match next_val(args, &mut i, "--target") {
                Ok(v) => match CpuTarget::parse(v) {
                    Some(t) => cfg.target = t,
                    None => {
                        eprintln!("error: unknown --target {v:?}");
                        return ExitCode::from(2);
                    }
                },
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--fn" => match next_val(args, &mut i, "--fn") {
                Ok(v) => cfg.entry_fn = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--hot-kernel" => match next_val(args, &mut i, "--hot-kernel") {
                Ok(v) => {
                    cfg.hot_kernels = v
                        .split(',')
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .collect();
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--top-k" => match next_val(args, &mut i, "--top-k").and_then(|v| {
                v.parse::<usize>()
                    .map_err(|_| "invalid integer".to_string())
            }) {
                Ok(k) if (1..=100).contains(&k) => cfg.top_k = k,
                Ok(k) => {
                    eprintln!("error: --top-k must be in 1..=100 (got {k})");
                    return ExitCode::from(2);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--repeats" => match next_val(args, &mut i, "--repeats").and_then(|v| {
                v.parse::<usize>()
                    .map_err(|_| "invalid integer".to_string())
            }) {
                Ok(r) if r >= 1 => cfg.bench_repeats = r,
                _ => {
                    eprintln!("error: --repeats must be >= 1");
                    return ExitCode::from(2);
                }
            },
            "--strict-prod" => cfg.strict_prod = true,
            "--internal-core-ir" => cfg.internal_core_ir = true,
            other if !other.starts_with('-') && source.is_none() => {
                source = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("error: unknown argument {other:?}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(src) = source else {
        eprintln!("error: source `.Wrela` path is required");
        return ExitCode::from(2);
    };
    let oracle = match OracleClient::discover(oracle_bin.as_deref()) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let trace_file = match trace_file_path {
        Some(ref p) => match TraceFileJson::load(p) {
            Ok(tf) => tf,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        },
        None => TraceFileJson::default_dense_sparse(cfg.entry_fn.clone()),
    };
    let report = match tune_source(&oracle, &src, &trace_file, &cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    if let Some(ref p) = out_wasm {
        if let Err(e) = std::fs::write(p, &report.winner_wasm) {
            eprintln!("error writing {}: {e}", p.display());
            return ExitCode::from(1);
        }
    }
    if let Some(ref p) = emit_lean {
        if let Err(e) = std::fs::write(p, &report.lean_schedule_module) {
            eprintln!("error writing {}: {e}", p.display());
            return ExitCode::from(1);
        }
    }
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    ExitCode::SUCCESS
}

fn cmd_test(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    let mut source: Option<PathBuf> = None;
    let mut oracle_bin: Option<PathBuf> = None;
    let mut build_opts = BuildOptions::default();
    let mut spray_opts = TestSprayOptions::default();
    let mut replay_seed: Option<u64> = None;
    let mut dump_tick: Option<u32> = None;
    let mut rewind_to: Option<u32> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--source" => match next_val(args, &mut i, "--source") {
                Ok(v) => source = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--oracle" => match next_val(args, &mut i, "--oracle") {
                Ok(v) => oracle_bin = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--seeds" => match next_val(args, &mut i, "--seeds")
                .and_then(|v| v.parse::<u64>().map_err(|_| "invalid u64".to_string()))
            {
                Ok(n) if n >= 1 => spray_opts.seeds = n,
                _ => {
                    eprintln!("error: --seeds must be >= 1");
                    return ExitCode::from(2);
                }
            },
            "--seed-start" => match next_val(args, &mut i, "--seed-start")
                .and_then(|v| v.parse::<u64>().map_err(|_| "invalid u64".to_string()))
            {
                Ok(n) => spray_opts.seed_start = n,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--ticks" => match next_val(args, &mut i, "--ticks")
                .and_then(|v| v.parse::<u32>().map_err(|_| "invalid u32".to_string()))
            {
                Ok(t) if t >= 1 => spray_opts.ticks = t,
                _ => {
                    eprintln!("error: --ticks must be >= 1");
                    return ExitCode::from(2);
                }
            },
            "--threads" => match next_val(args, &mut i, "--threads")
                .and_then(|v| v.parse::<usize>().map_err(|_| "invalid usize".to_string()))
            {
                Ok(w) if w >= 1 => spray_opts.threads = w,
                _ => {
                    eprintln!("error: --threads must be >= 1");
                    return ExitCode::from(2);
                }
            },
            "--fn" => match next_val(args, &mut i, "--fn") {
                Ok(v) => spray_opts.filter_fn = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--replay" => match next_val(args, &mut i, "--replay")
                .and_then(|v| v.parse::<u64>().map_err(|_| "invalid seed u64".to_string()))
            {
                Ok(s) => replay_seed = Some(s),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--dump-tick" => match next_val(args, &mut i, "--dump-tick")
                .and_then(|v| v.parse::<u32>().map_err(|_| "invalid u32".to_string()))
            {
                Ok(t) => dump_tick = Some(t),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--rewind-to" => match next_val(args, &mut i, "--rewind-to")
                .and_then(|v| v.parse::<u32>().map_err(|_| "invalid u32".to_string()))
            {
                Ok(r) => rewind_to = Some(r),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--trace" => match next_val(args, &mut i, "--trace") {
                Ok(v) => build_opts.trace = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--target" => match next_val(args, &mut i, "--target") {
                Ok(v) => build_opts.target = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--kernel" => match next_val(args, &mut i, "--kernel") {
                Ok(v) => build_opts.kernel = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--strict-prod" => build_opts.strict_prod = true,
            "--internal-core-ir" => build_opts.internal_core_ir = true,
            other if !other.starts_with('-') && source.is_none() => {
                source = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("error: unknown argument {other:?}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(src) = source else {
        eprintln!("error: source `.Wrela` path is required");
        return ExitCode::from(2);
    };
    if replay_seed.is_none() && (dump_tick.is_some() || rewind_to.is_some()) {
        eprintln!("error: --dump-tick and --rewind-to require --replay <seed>");
        return ExitCode::from(2);
    }
    let built = match compile_auto(oracle_bin.as_deref(), &src, &build_opts) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    if let Some(seed) = replay_seed {
        let dt = dump_tick.unwrap_or(0);
        let rt = rewind_to.unwrap_or(0);
        if rt > dt {
            eprintln!("error: --rewind-to ({rt}) must be <= --dump-tick ({dt})");
            return ExitCode::from(2);
        }
        match run_test_replay_with_layout(
            &built.wasm_bytes,
            &built.mode,
            built.host_layout(),
            seed,
            dt,
            rt,
            spray_opts.fuel_limit,
            spray_opts.filter_fn.as_deref(),
        ) {
            Ok(rep) => {
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                return if rep.ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                };
            }
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
    }

    match run_test_spray_with_layout(
        &built.wasm_bytes,
        &built.mode,
        built.host_layout(),
        &spray_opts,
    ) {
        Ok(rep) => {
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            if rep.ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(1)
            }
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_bench(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    let mut source: Option<PathBuf> = None;
    let mut oracle_bin: Option<PathBuf> = None;
    let mut build_opts = BuildOptions::default();
    let mut fn_name: Option<String> = None;
    let mut iters: u32 = 1_000;
    let mut warmup: u32 = 64;
    let mut warmup_explicit = false;
    let mut clone_iters: u32 = 10_000;
    let mut ticks: u32 = 100;
    let mut repeats: u32 = 5;
    let mut v2_mode = false;
    let mut scaling_mode = false;
    let mut gpu_mode = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--source" => match next_val(args, &mut i, "--source") {
                Ok(v) => source = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--oracle" => match next_val(args, &mut i, "--oracle") {
                Ok(v) => oracle_bin = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--fn" => match next_val(args, &mut i, "--fn") {
                Ok(v) => fn_name = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--iters" => match next_val(args, &mut i, "--iters")
                .and_then(|v| v.parse::<u32>().map_err(|_| "invalid u32".to_string()))
            {
                Ok(n) if n >= 1 => iters = n,
                _ => {
                    eprintln!("error: --iters must be >= 1");
                    return ExitCode::from(2);
                }
            },
            "--warmup" => match next_val(args, &mut i, "--warmup")
                .and_then(|v| v.parse::<u32>().map_err(|_| "invalid u32".to_string()))
            {
                Ok(n) => {
                    warmup = n;
                    warmup_explicit = true;
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--ticks" => match next_val(args, &mut i, "--ticks")
                .and_then(|v| v.parse::<u32>().map_err(|_| "invalid u32".to_string()))
            {
                Ok(n) if n >= 1 => ticks = n,
                _ => {
                    eprintln!("error: --ticks must be >= 1");
                    return ExitCode::from(2);
                }
            },
            "--repeats" => match next_val(args, &mut i, "--repeats")
                .and_then(|v| v.parse::<u32>().map_err(|_| "invalid u32".to_string()))
            {
                Ok(n) if n >= 1 => repeats = n,
                _ => {
                    eprintln!("error: --repeats must be >= 1");
                    return ExitCode::from(2);
                }
            },
            "--clone-iters" => match next_val(args, &mut i, "--clone-iters")
                .and_then(|v| v.parse::<u32>().map_err(|_| "invalid u32".to_string()))
            {
                Ok(n) if n >= 1 => clone_iters = n,
                _ => {
                    eprintln!("error: --clone-iters must be >= 1");
                    return ExitCode::from(2);
                }
            },
            "--trace" => match next_val(args, &mut i, "--trace") {
                Ok(v) => build_opts.trace = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--target" => match next_val(args, &mut i, "--target") {
                Ok(v) => build_opts.target = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--kernel" => match next_val(args, &mut i, "--kernel") {
                Ok(v) => build_opts.kernel = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--scaling" => scaling_mode = true,
            "--gpu" => gpu_mode = true,
            "--v2" => v2_mode = true,
            "--strict-prod" => build_opts.strict_prod = true,
            "--internal-core-ir" => build_opts.internal_core_ir = true,
            other if !other.starts_with('-') && source.is_none() => {
                source = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("error: unknown argument {other:?}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(src) = source else {
        eprintln!("error: source `.Wrela` path is required");
        return ExitCode::from(2);
    };
    if v2_mode {
        let v2_warmup = if warmup_explicit { warmup } else { 10 };
        return match inspect::bench_v2(&src, oracle_bin.as_deref(), ticks, v2_warmup, repeats) {
            Ok(rep) => {
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                if rep["ok"] == true {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        };
    }
    if gpu_mode {
        let oracle = match OracleClient::discover(oracle_bin.as_deref()) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        return match run_gpu_bench(&oracle, &src, fn_name.as_deref(), &build_opts) {
            Ok(rep) => {
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                if rep.ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        };
    }
    let built = match compile_auto(oracle_bin.as_deref(), &src, &build_opts) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    if scaling_mode {
        return match run_scaling_bench_with_layout(
            &built.wasm_bytes,
            &built.mode,
            built.host_layout(),
            fn_name.as_deref(),
            iters,
            clone_iters,
            50_000_000,
        ) {
            Ok(rep) => {
                println!("{}", serde_json::to_string_pretty(&rep).unwrap());
                if rep.ok {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::from(1)
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::from(1)
            }
        };
    }
    match run_bench_with_layout(
        &built.wasm_bytes,
        &built.mode,
        built.host_layout(),
        fn_name.as_deref(),
        iters,
        warmup,
        clone_iters,
        50_000_000,
    ) {
        Ok(rep) => {
            println!("{}", serde_json::to_string_pretty(&rep).unwrap());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_mine(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    let mut cfg = MinerConfig::default();
    let mut out_path: Option<PathBuf> = None;
    let mut resume_path: Option<PathBuf> = None;
    let mut oracle_bin: Option<PathBuf> = None;
    let mut do_bootstrap = false;
    let mut bootstrap_progs: usize = 1000;
    let mut wrelac_path = PathBuf::from("cartridges/std/wrelac.Wrela");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--target" => match next_val(args, &mut i, "--target") {
                Ok(v) => {
                    if !matches!(v, "wasm" | "wgsl" | "both") {
                        eprintln!("error: --target must be wasm, wgsl, or both (got {v:?})");
                        return ExitCode::from(2);
                    }
                    cfg.target = v.to_string();
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--budget-secs" => match next_val(args, &mut i, "--budget-secs").and_then(|s| {
                s.parse::<u64>()
                    .map_err(|e| format!("bad --budget-secs: {e}"))
            }) {
                Ok(v) if v > 0 => cfg.budget_secs = v,
                Ok(_) => {
                    eprintln!("error: --budget-secs must be a positive integer (> 0)");
                    return ExitCode::from(2);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--rounds" => match next_val(args, &mut i, "--rounds")
                .and_then(|s| s.parse::<u32>().map_err(|e| format!("bad --rounds: {e}")))
            {
                Ok(v) if v > 0 => cfg.max_rounds = v,
                Ok(_) => {
                    eprintln!("error: --rounds must be a positive integer (> 0)");
                    return ExitCode::from(2);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--batch" => match next_val(args, &mut i, "--batch")
                .and_then(|s| s.parse::<u32>().map_err(|e| format!("bad --batch: {e}")))
            {
                Ok(v) if v >= 64 => cfg.candidates_per_round = v,
                Ok(_) => {
                    eprintln!("error: --batch must be an integer >= 64");
                    return ExitCode::from(2);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--out" | "-o" => match next_val(args, &mut i, "--out") {
                Ok(v) => out_path = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--resume" => match next_val(args, &mut i, "--resume") {
                Ok(v) => resume_path = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--bootstrap-wrelac" => do_bootstrap = true,
            "--bootstrap-progs" => match next_val(args, &mut i, "--bootstrap-progs").and_then(|s| {
                s.parse::<usize>()
                    .map_err(|e| format!("bad --bootstrap-progs: {e}"))
            }) {
                Ok(v) if v > 0 => {
                    do_bootstrap = true;
                    bootstrap_progs = v;
                }
                Ok(_) => {
                    eprintln!("error: --bootstrap-progs must be a positive integer (> 0)");
                    return ExitCode::from(2);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--wrelac-source" => match next_val(args, &mut i, "--wrelac-source") {
                Ok(v) => wrelac_path = PathBuf::from(v),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--require-gpu" => cfg.reject_software_adapter = true,
            "--oracle" => match next_val(args, &mut i, "--oracle") {
                Ok(v) => oracle_bin = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            other => {
                eprintln!("error: unknown argument for `wrela mine`: {other:?}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    cfg.checkpoint_path = out_path.clone();
    let oracle = match OracleClient::discover(oracle_bin.as_deref()) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    let mut ckpt = match run_gpu_miner(&oracle, &cfg, resume_path.as_deref()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    if do_bootstrap {
        match run_recursive_wrelac_bootstrap(&oracle, &wrelac_path, bootstrap_progs, &cfg.target) {
            Ok(boot) => {
                ckpt.bootstrap = Some(boot);
                if let Some(cp) = &out_path {
                    if let Err(e) = save_checkpoint_atomic(cp, &ckpt) {
                        eprintln!("error: {e}");
                        return ExitCode::from(1);
                    }
                }
            }
            Err(e) => {
                eprintln!("error: recursive wrelac bootstrap failed: {e}");
                return ExitCode::from(1);
            }
        }
    }

    match serde_json::to_string_pretty(&ckpt) {
        Ok(json) => {
            println!("{json}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("error: serialize miner report: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_prove(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    let mut source: Option<PathBuf> = None;
    let mut oracle_bin: Option<PathBuf> = None;
    let mut v2 = false;
    let mut require_all = false;
    let mut required = inspect::ProofRequirements::default();
    let mut cert_law: Option<String> = None;
    let mut cert_file: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--v2" => v2 = true,
            "--require-all" => require_all = true,
            "--require-payment" | "--require-settlement" => {
                v2 = true;
                require_all = true;
                required.settlement = true;
                required.payment |= args[i] == "--require-payment";
            }
            "--require-integer" => match next_val(args, &mut i, "--require-integer") {
                Ok(name) => {
                    required.inventories.push(name);
                    v2 = true;
                    require_all = true;
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--source" => match next_val(args, &mut i, "--source") {
                Ok(v) => source = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--oracle" => match next_val(args, &mut i, "--oracle") {
                Ok(v) => oracle_bin = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--cert-law" => match next_val(args, &mut i, "--cert-law") {
                Ok(v) => cert_law = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--cert-file" => match next_val(args, &mut i, "--cert-file") {
                Ok(v) => cert_file = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            other if !other.starts_with('-') && source.is_none() => {
                source = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("error: unknown argument for `wrela prove`: {other:?}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(src) = source else {
        eprintln!("error: source `.Wrela` path is required");
        return ExitCode::from(2);
    };
    if require_all && (cert_file.is_some() || cert_law.is_some()) {
        eprintln!("--require-all needs a complete world proof report");
        return ExitCode::from(2);
    }
    let verdict = |complete: bool| {
        if require_all && !complete {
            eprintln!("--require-all needs at least one law and a checked proof for every law");
            ExitCode::FAILURE
        } else {
            ExitCode::SUCCESS
        }
    };
    if v2 {
        if cert_file.is_some() || cert_law.is_some() {
            eprintln!(
                "--v2 derives sum obligations from the world and cannot accept legacy certificates"
            );
            return ExitCode::from(2);
        }
        return match inspect::prove_v2(&src, oracle_bin.as_deref(), &required) {
            Ok(complete) => verdict(complete),
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        };
    }
    let worker = if oracle_bin.is_none() {
        WorkerCompiler::global().ok()
    } else {
        None
    };
    let oracle_opt = if worker.is_none() {
        match OracleClient::discover(oracle_bin.as_deref()) {
            Ok(o) => Some(o),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };
    let src_bytes = if worker.is_some() {
        match std::fs::read(&src) {
            Ok(b) => Some(b),
            Err(e) => {
                eprintln!("error: read {}: {e}", src.display());
                return ExitCode::from(1);
            }
        }
    } else {
        None
    };

    match (cert_law, cert_file) {
        (Some(_), None) | (None, Some(_)) => {
            eprintln!("error: --cert-law and --cert-file must be provided together");
            return ExitCode::from(2);
        }
        (Some(law), Some(cf)) => {
            let cert_json = match std::fs::read_to_string(&cf) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("error: read cert file {}: {e}", cf.display());
                    return ExitCode::from(1);
                }
            };
            let chk_res = if let (Some(c), Some(bs)) = (worker, src_bytes.as_deref()) {
                c.check_law_cert_bytes(bs, &law, &cert_json)
            } else {
                verify_law_cert_via_oracle(
                    oracle_opt.as_ref().unwrap().bin_path(),
                    &src,
                    &law,
                    &cert_json,
                )
            };
            match chk_res {
                Ok(rep) => {
                    println!(
                        "world={} law={} family={} accepted={} items={}->{}",
                        rep.world,
                        rep.law,
                        rep.family,
                        rep.accepted,
                        rep.orig_items,
                        rep.elided_items
                    );
                    return if rep.ok && rep.accepted {
                        ExitCode::SUCCESS
                    } else {
                        ExitCode::from(2)
                    };
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            }
        }
        (None, None) => {}
    }

    let prove_res = if let (Some(c), Some(bs)) = (worker, src_bytes.as_deref()) {
        c.prove_laws_bytes(bs)
    } else {
        prove_world_laws_via_oracle(oracle_opt.as_ref().unwrap().bin_path(), &src)
    };

    match prove_res {
        Ok(mut rep) => {
            if !rep.ok {
                eprintln!("error: prove-laws failed");
                return ExitCode::from(1);
            }
            // Synthesize Farkas / SOS certificates in untrusted Rust for any extracted pure-numeric
            // law problems and submit them back to Lean's kernel checker (`check-law-cert`).
            for prob in &rep.law_problems {
                let (law_name, fam_label, cert_json_opt) = match prob {
                    LawProblemJson::Farkas {
                        law,
                        dim,
                        step_mat,
                        step_bias,
                        init_state,
                        law_coeffs,
                        law_bias,
                    } => {
                        let c = auto_solve_farkas_problem(
                            *dim, step_mat, step_bias, init_state, law_coeffs, *law_bias,
                        )
                        .and_then(|cert| serde_json::to_string(&cert).ok());
                        (law.as_str(), "farkas", c)
                    }
                    LawProblemJson::Sos {
                        law,
                        dim,
                        t,
                        z0,
                        q,
                        bound_l,
                    } => {
                        let c = auto_solve_sos_problem(*dim, t, z0, q, *bound_l)
                            .and_then(|cert| serde_json::to_string(&cert).ok());
                        (law.as_str(), "sos", c)
                    }
                };
                if let Some(cert_json) = cert_json_opt {
                    let chk_res = if let (Some(c), Some(bs)) = (worker, src_bytes.as_deref()) {
                        c.check_law_cert_bytes(bs, law_name, &cert_json)
                    } else {
                        verify_law_cert_via_oracle(
                            oracle_opt.as_ref().unwrap().bin_path(),
                            &src,
                            law_name,
                            &cert_json,
                        )
                    };
                    if let Ok(chk) = chk_res {
                        if chk.ok && chk.accepted {
                            if let Some(entry) = rep.laws.iter_mut().find(|l| l.law == law_name) {
                                entry.proved = true;
                                entry.status = "PROVED ∀ t ∈ ℕ".to_string();
                                entry.family = Some(fam_label.to_string());
                            }
                        }
                    }
                }
            }
            rep.proved_laws = rep.laws.iter().filter(|l| l.proved).count();
            println!(
                "world={} proved={}/{}",
                rep.world, rep.proved_laws, rep.total_laws
            );
            for l in &rep.laws {
                if let (Some(fam), Some(fld), Some(es)) = (&l.family, &l.field_name, l.expected_sum)
                {
                    println!("  law {:<24} {} ({fam}: {fld} == {es})", l.law, l.status);
                } else if let Some(fam) = &l.family {
                    println!("  law {:<24} {} ({fam})", l.law, l.status);
                } else {
                    println!("  law {:<24} {}", l.law, l.status);
                }
            }
            verdict(
                rep.total_laws > 0
                    && rep.proved_laws == rep.total_laws
                    && rep.laws.len() == rep.total_laws,
            )
        }
        Err(e) => {
            // The original parser has no module graph. Only retry syntax
            // rejection, never a failed proof or a broken transport.
            if e.contains("decl-parse") || e.contains("decl-lex") {
                match inspect::prove_v2(
                    &src,
                    oracle_bin.as_deref(),
                    &inspect::ProofRequirements::default(),
                ) {
                    Ok(complete) => return verdict(complete),
                    Err(link) => eprintln!("V2 proof report failed: {link}"),
                }
            }

            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

fn cmd_grad(args: &[String]) -> ExitCode {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    let mut source: Option<PathBuf> = None;
    let mut oracle_bin: Option<PathBuf> = None;
    let mut ticks: u32 = 10;
    let mut loss_probe: Option<String> = None;
    let mut run_gpu = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--source" => match next_val(args, &mut i, "--source") {
                Ok(v) => source = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--oracle" => match next_val(args, &mut i, "--oracle") {
                Ok(v) => oracle_bin = Some(PathBuf::from(v)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--ticks" => match next_val(args, &mut i, "--ticks").and_then(|v| {
                v.parse::<u32>()
                    .map_err(|_| format!("invalid --ticks value {v:?}"))
            }) {
                Ok(v) if v <= i32::MAX as u32 => ticks = v,
                Ok(v) => {
                    eprintln!(
                        "error: --ticks ({v}) exceeds signed i32::MAX ({}); must be < 2^31",
                        i32::MAX
                    );
                    return ExitCode::from(2);
                }
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--loss" => match next_val(args, &mut i, "--loss") {
                Ok(v) => loss_probe = Some(v.to_string()),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(2);
                }
            },
            "--gpu" => run_gpu = true,
            other if !other.starts_with('-') && source.is_none() => {
                source = Some(PathBuf::from(other));
            }
            other => {
                eprintln!("error: unknown argument for `wrela grad`: {other:?}");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(src) = source else {
        eprintln!("error: source `.Wrela` path is required");
        return ExitCode::from(2);
    };
    let (rep, wasm_bytes, wgsl_src_opt) = if oracle_bin.is_none() {
        if let Ok(compiler) = WorkerCompiler::global() {
            let src_bytes = match std::fs::read(&src) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("error: read {}: {e}", src.display());
                    return ExitCode::from(1);
                }
            };
            match compiler.lower_adjoint_bytes(&src_bytes, loss_probe.as_deref()) {
                Ok(out) => (out.report, out.wasm_bytes, Some(out.wgsl_source)),
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            let oracle = match OracleClient::discover(None) {
                Ok(o) => o,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            let tmp_guard = match TempDirGuard::new("wrela_grad") {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            let wasm_path = tmp_guard.path.join("adjoint.wasm");
            let wgsl_path = tmp_guard.path.join("adjoint.wgsl");
            let rep = match lower_adjoint_via_oracle(
                oracle.bin_path(),
                &src,
                loss_probe.as_deref(),
                Some(&wasm_path),
                Some(&wgsl_path),
            ) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::from(1);
                }
            };
            let wasm_bytes = if rep.ok && rep.accepted {
                match std::fs::read(&wasm_path) {
                    Ok(b) => b,
                    Err(e) => {
                        eprintln!("error: read adjoint wasm: {e}");
                        return ExitCode::from(1);
                    }
                }
            } else {
                Vec::new()
            };
            let wgsl_src = if rep.ok && rep.accepted && run_gpu {
                match std::fs::read_to_string(&wgsl_path) {
                    Ok(s) => Some(s),
                    Err(e) => {
                        eprintln!("error: read adjoint wgsl: {e}");
                        return ExitCode::from(1);
                    }
                }
            } else {
                None
            };
            (rep, wasm_bytes, wgsl_src)
        }
    } else {
        let oracle = match OracleClient::discover(oracle_bin.as_deref()) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let tmp_guard = match TempDirGuard::new("wrela_grad") {
            Ok(g) => g,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let wasm_path = tmp_guard.path.join("adjoint.wasm");
        let wgsl_path = tmp_guard.path.join("adjoint.wgsl");
        let rep = match lower_adjoint_via_oracle(
            oracle.bin_path(),
            &src,
            loss_probe.as_deref(),
            Some(&wasm_path),
            Some(&wgsl_path),
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::from(1);
            }
        };
        let wasm_bytes = if rep.ok && rep.accepted {
            match std::fs::read(&wasm_path) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("error: read adjoint wasm: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            Vec::new()
        };
        let wgsl_src = if rep.ok && rep.accepted && run_gpu {
            match std::fs::read_to_string(&wgsl_path) {
                Ok(s) => Some(s),
                Err(e) => {
                    eprintln!("error: read adjoint wgsl: {e}");
                    return ExitCode::from(1);
                }
            }
        } else {
            None
        };
        (rep, wasm_bytes, wgsl_src)
    };
    if !rep.ok || !rep.accepted {
        eprintln!(
            "error: world or requested loss probe ({}) is not in the certified reversible AD fragment",
            loss_probe.as_deref().unwrap_or("default")
        );
        return ExitCode::from(2);
    }
    let layout = HostMemoryLayout {
        state_bytes: rep.state_bytes,
        input_bytes: rep.input_bytes,
        table_bytes: rep.table_bytes,
        output_bytes: rep.output_bytes,
        eval_bytes: rep.eval_bytes,
        scratch_bytes: rep.scratch_bytes,
        max_ast_nodes: 16_384,
    };

    let engine = match WrelaHost::with_layout(layout) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: init WrelaHost: {e}");
            return ExitCode::from(1);
        }
    };
    let module = match engine.compile(&wasm_bytes) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: compile adjoint wasm: {e}");
            return ExitCode::from(1);
        }
    };
    let mut inst = match module.instantiate_with_layout(layout) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("error: instantiate adjoint wasm: {e}");
            return ExitCode::from(1);
        }
    };
    if let Err(e) = inst.call_zero_args("init_adjoint", 1_000_000) {
        eprintln!("error: init_adjoint: {e}");
        return ExitCode::from(1);
    }
    let hash_before = inst.state_hash();
    let init_state_bytes = inst.state().to_vec();

    // Pack input: [0..4)=T, [4..8)=custom_y=0, [8..)=init_params
    let mut input_buf = vec![0u8; layout.input_bytes];
    input_buf[0..4].copy_from_slice(&ticks.to_le_bytes());
    input_buf[4..8].copy_from_slice(&0u32.to_le_bytes());
    for (j, &pv) in rep.init_params.iter().enumerate() {
        let off = 8 + 4 * j;
        input_buf[off..off + 4].copy_from_slice(&(pv as i32).to_le_bytes());
    }
    inst.input_mut()[..layout.input_bytes].copy_from_slice(&input_buf);
    let fuel_budget = 2_000_000u64.saturating_add(
        (ticks as u64)
            .saturating_mul((rep.ops_count as u64).saturating_add(16))
            .saturating_mul(200),
    );
    if let Err(e) = inst.call_zero_args("step_adjoint", fuel_budget) {
        eprintln!("error: step_adjoint: {e}");
        return ExitCode::from(1);
    }
    let hash_after = inst.state_hash();
    let out_bytes = inst.output().to_vec();
    let loss = i32::from_le_bytes(out_bytes[0..4].try_into().unwrap());
    let theta_bar: Vec<i32> = (0..rep.n_param)
        .map(|j| {
            let off = 4 + 4 * j;
            i32::from_le_bytes(out_bytes[off..off + 4].try_into().unwrap())
        })
        .collect();
    let x_bar0: Vec<i32> = (0..rep.n_state)
        .map(|j| {
            let off = 4 + 4 * rep.n_param + 4 * j;
            i32::from_le_bytes(out_bytes[off..off + 4].try_into().unwrap())
        })
        .collect();

    if hash_before != hash_after {
        eprintln!(
            "error: reversible rewind stateHash mismatch: before={hash_before:#018x} after={hash_after:#018x}"
        );
        return ExitCode::from(1);
    }

    let mut gpu_parity = "skipped".to_string();
    if run_gpu {
        let Some(wgsl_src) = wgsl_src_opt else {
            eprintln!("error: missing adjoint WGSL source for --gpu execution");
            return ExitCode::from(1);
        };
        let mut gpu = match WrelaGpuHost::new(&wgsl_src, layout, &[]) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("error: init WrelaGpuHost: {e}");
                return ExitCode::from(1);
            }
        };
        gpu.write_state(&init_state_bytes);
        if let Err(e) = gpu.step_ticks(&input_buf, 1) {
            eprintln!("error: gpu step_ticks: {e}");
            return ExitCode::from(1);
        }
        let gpu_hash = match gpu.compute_state_hash_gpu() {
            Ok(h) => h,
            Err(e) => {
                eprintln!("error: gpu compute_state_hash_gpu: {e}");
                return ExitCode::from(1);
            }
        };
        let gpu_out = match gpu.read_output_bytes() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("error: gpu read_output_bytes: {e}");
                return ExitCode::from(1);
            }
        };
        if gpu_hash != hash_before || gpu_out != out_bytes {
            eprintln!(
                "error: Metal GPU vs Wasmtime adjoint mismatch (gpu_hash={gpu_hash:#018x} vs wasm={hash_before:#018x})"
            );
            return ExitCode::from(1);
        }
        gpu_parity = format!("bit-exact ({})", gpu.device_info().name);
    }

    println!(
        "world={} ticks={} loss_probe={} loss={} scratchBytes={} (O(1)) stateHashBefore={:#018x} stateHashAfter={:#018x} rewindExact=true gpu={}",
        rep.world,
        ticks,
        loss_probe.as_deref().unwrap_or("default"),
        loss,
        rep.scratch_bytes,
        hash_before,
        hash_after,
        gpu_parity,
    );
    println!("  theta_bar={theta_bar:?}");
    println!("  x_bar0={x_bar0:?}");
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(sub) = args.first() else {
        usage();
        return ExitCode::from(2);
    };
    match sub.as_str() {
        "-h" | "--help" => {
            usage();
            ExitCode::SUCCESS
        }
        "check" | "inspect" | "run" | "watch" | "advance" => inspect::command(&args),
        "build" => cmd_build(&args[1..]),
        "dst" => cmd_dst(&args[1..]),
        "tune" => cmd_tune(&args[1..]),
        "test" => cmd_test(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "mine" => cmd_mine(&args[1..]),
        "prove" => cmd_prove(&args[1..]),
        "grad" => cmd_grad(&args[1..]),
        "dialogue" => dialogue_cmd::run_dialogue_cli(&args[1..]),
        "spatial" => spatial_cmd::run_spatial_cli(&args[1..]),
        "train" => train_cmd::run_train_cli(&args[1..]),
        "life-raise" => train_cmd::run_life_raise_cli(&args[1..]),
        other => {
            eprintln!("error: unknown subcommand {other:?}");
            usage();
            ExitCode::from(2)
        }
    }
}
