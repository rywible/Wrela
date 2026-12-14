//! Standalone CLI entry point for `wrela-tune`.

use std::path::PathBuf;
use std::process::ExitCode;
use wrela_tune::{tune_source, CpuTarget, OracleClient, TraceFileJson, TuneConfig};

fn usage() {
    eprintln!(
        "usage: wrela-tune --source <file.Wrela> [--trace-file <trace.json>] [--out <winner.wasm>]\n\
         \x20                 [--target <apple-m4|rpi5|generic-x86_64>] [--fn <name>]\n\
         \x20                 [--hot-kernel <k1,k2>] [--top-k <1..100>] [--repeats <N>]\n\
         \x20                 [--strict-prod] [--emit-lean-schedule <file.lean>] [--internal-core-ir] [--oracle <bin>]"
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        usage();
        return ExitCode::SUCCESS;
    }
    if args.is_empty() {
        usage();
        return ExitCode::from(2);
    }

    let mut source: Option<PathBuf> = None;
    let mut trace_file_path: Option<PathBuf> = None;
    let mut out_wasm: Option<PathBuf> = None;
    let mut emit_lean: Option<PathBuf> = None;
    let mut oracle_path: Option<PathBuf> = None;
    let mut cfg = TuneConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--source" => {
                i += 1;
                source = args.get(i).map(PathBuf::from);
            }
            "--trace-file" => {
                i += 1;
                trace_file_path = args.get(i).map(PathBuf::from);
            }
            "--out" => {
                i += 1;
                out_wasm = args.get(i).map(PathBuf::from);
            }
            "--emit-lean-schedule" => {
                i += 1;
                emit_lean = args.get(i).map(PathBuf::from);
            }
            "--oracle" => {
                i += 1;
                oracle_path = args.get(i).map(PathBuf::from);
            }
            "--target" => {
                i += 1;
                let Some(t) = args.get(i).and_then(|s| CpuTarget::parse(s)) else {
                    eprintln!("error: unknown --target (expected apple-m4 | rpi5 | generic-x86_64)");
                    return ExitCode::from(2);
                };
                cfg.target = t;
            }
            "--fn" => {
                i += 1;
                cfg.entry_fn = args.get(i).cloned();
            }
            "--hot-kernel" => {
                i += 1;
                if let Some(s) = args.get(i) {
                    cfg.hot_kernels = s
                        .split(',')
                        .filter(|x| !x.is_empty())
                        .map(|x| x.to_string())
                        .collect();
                }
            }
            "--top-k" => {
                i += 1;
                let Some(k) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("error: invalid --top-k integer");
                    return ExitCode::from(2);
                };
                if !(1..=100).contains(&k) {
                    eprintln!("error: --top-k must be in 1..=100 (got {k})");
                    return ExitCode::from(2);
                }
                cfg.top_k = k;
            }
            "--repeats" => {
                i += 1;
                let Some(r) = args.get(i).and_then(|s| s.parse::<usize>().ok()) else {
                    eprintln!("error: invalid --repeats integer");
                    return ExitCode::from(2);
                };
                if r == 0 {
                    eprintln!("error: --repeats must be >= 1");
                    return ExitCode::from(2);
                }
                cfg.bench_repeats = r;
            }
            "--strict-prod" => {
                cfg.strict_prod = true;
            }
            "--internal-core-ir" => {
                cfg.internal_core_ir = true;
            }
            other => {
                eprintln!("error: unknown argument {other:?}");
                usage();
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let Some(source_path) = source else {
        eprintln!("error: --source is required");
        usage();
        return ExitCode::from(2);
    };

    let oracle = match OracleClient::discover(oracle_path.as_deref()) {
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

    let report = match tune_source(&oracle, &source_path, &trace_file, &cfg) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(1);
        }
    };

    if let Some(out_p) = out_wasm {
        if let Err(e) = std::fs::write(&out_p, &report.winner_wasm) {
            eprintln!("error writing {}: {e}", out_p.display());
            return ExitCode::from(1);
        }
    }

    if let Some(lean_p) = emit_lean {
        if let Err(e) = std::fs::write(&lean_p, &report.lean_schedule_module) {
            eprintln!("error writing {}: {e}", lean_p.display());
            return ExitCode::from(1);
        }
    }

    match serde_json::to_string_pretty(&report) {
        Ok(js) => println!("{js}"),
        Err(e) => {
            eprintln!("error serializing report: {e}");
            return ExitCode::from(1);
        }
    }
    ExitCode::SUCCESS
}
