//! `wrela` — User CLI for the `.Wrela` certified compiler and application DST
//! toolchain.
//!
//! Subcommands:
//! - `wrela build` : Compile `.Wrela` source to certified `.wasm` via Lean (`Dev` or `Prod` with `--strict-prod`)
//! - `wrela dst`   : Run Lean's compiler DST orchestrator (`wrela-dst`), `CovMask` gates, and 25-mutant sabotage suite
//! - `wrela tune`  : Run `crates/wrela-tune` (`egg` + `wrela-host`) and emit certified `.wasm` + Lean schedule code
//! - `wrela test`  : Discover `test_*` exports, spray seeds across all physical CPU cores, verify `@eval` non-interference, and support `--replay <seed> --dump-tick <T>`
//! - `wrela bench` : Report deterministic fuel, throughput, and `state` clone latency

use std::path::PathBuf;
use std::process::{Command, ExitCode};
use wrela_cli::{
    compile_both_via_oracle, compile_via_oracle, compile_wgsl_via_oracle, discover_wrela_dst,
    discover_wrela_exec, run_bench_with_layout, run_gpu_bench, run_scaling_bench_with_layout,
    run_test_replay_with_layout, run_test_spray_with_layout, BuildOptions, TestSprayOptions,
};
use wrela_tune::gpu_miner::{
    run_gpu_miner, run_recursive_wrelac_bootstrap, save_checkpoint_atomic, MinerConfig,
};
use wrela_tune::{tune_source, CpuTarget, OracleClient, TraceFileJson, TuneConfig};

fn usage() {
    eprintln!(
        "usage: wrela <command> [options]\n\
         \n\
         commands:\n\
         \x20 build <file.Wrela> [--out W] [--wgsl-out G] [--strict-prod] [--trace T | --trace-file TF | --target wasm|wgsl|both|CPU [--kernel K]] [--entry E] [--hot-kernel K1,K2] [--internal-core-ir] [--oracle BIN]\n\
         \x20 dst   [--seeds N] [--workers W] [--seed-start S] [--sabotage-budget B] [--no-sabotage] [--no-shrink-test] [--dst-bin P] [--exec-bin P]\n\
         \x20 tune  <file.Wrela> [--trace-file TF] [--out W] [--target apple-m4|rpi5|generic-x86_64] [--fn F] [--hot-kernel K1,K2] [--top-k N] [--repeats N] [--strict-prod] [--emit-lean-schedule F.lean] [--internal-core-ir] [--oracle BIN]\n\
         \x20 test  <file.Wrela> [--seeds N] [--seed-start S] [--ticks T] [--threads W] [--fn F] [--strict-prod] [--trace T | --target T --kernel K] [--replay SEED [--dump-tick T] [--rewind-to R]] [--internal-core-ir] [--oracle BIN]\n\
         \x20 bench <file.Wrela> [--fn F] [--iters N] [--warmup W] [--clone-iters C] [--scaling] [--gpu] [--strict-prod] [--trace T | --target T --kernel K] [--internal-core-ir] [--oracle BIN]\n\
         \x20 mine  [--target wasm|wgsl|both] [--budget-secs N] [--out catalog.json] [--resume catalog.json] [--rounds N] [--batch N] [--bootstrap-wrelac] [--bootstrap-progs N] [--require-gpu] [--oracle BIN]"
    );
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
    let oracle = match OracleClient::discover(oracle_bin.as_deref()) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    if opts.target.as_deref() == Some("both") {
        let built = match compile_both_via_oracle(&oracle, &src, entry_fn.as_deref(), &opts) {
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
        let built = match compile_wgsl_via_oracle(&oracle, &src, entry_fn.as_deref(), &opts) {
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
    let built = match compile_via_oracle(&oracle, &src, &opts) {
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
            "--top-k" => match next_val(args, &mut i, "--top-k")
                .and_then(|v| v.parse::<usize>().map_err(|_| "invalid integer".to_string()))
            {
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
            "--repeats" => match next_val(args, &mut i, "--repeats")
                .and_then(|v| v.parse::<usize>().map_err(|_| "invalid integer".to_string()))
            {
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
    let oracle = match OracleClient::discover(oracle_bin.as_deref()) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    let built = match compile_via_oracle(&oracle, &src, &build_opts) {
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
    let mut clone_iters: u32 = 10_000;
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
                Ok(n) => warmup = n,
                Err(e) => {
                    eprintln!("error: {e}");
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
    let oracle = match OracleClient::discover(oracle_bin.as_deref()) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };
    if gpu_mode {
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
    let built = match compile_via_oracle(&oracle, &src, &build_opts) {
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
            "--budget-secs" => match next_val(args, &mut i, "--budget-secs")
                .and_then(|s| s.parse::<u64>().map_err(|e| format!("bad --budget-secs: {e}")))
            {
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
            "--bootstrap-progs" => match next_val(args, &mut i, "--bootstrap-progs")
                .and_then(|s| s.parse::<usize>().map_err(|e| format!("bad --bootstrap-progs: {e}")))
            {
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
        "build" => cmd_build(&args[1..]),
        "dst" => cmd_dst(&args[1..]),
        "tune" => cmd_tune(&args[1..]),
        "test" => cmd_test(&args[1..]),
        "bench" => cmd_bench(&args[1..]),
        "mine" => cmd_mine(&args[1..]),
        other => {
            eprintln!("error: unknown subcommand {other:?}");
            usage();
            ExitCode::from(2)
        }
    }
}
