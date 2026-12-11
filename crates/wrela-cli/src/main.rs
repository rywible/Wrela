use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use wrela_runtime::dst_bridge::{oracle_rebuild, run_dst, seed_ratchet, DstMode, DstReport, DstRunConfig};
use wrela_runtime::{verify_file_o0_vs_o2, VerifyConfig};
use wrelac::egraph::Profile;
use wrelac::ir_opt::OptFlags;
use wrelac::{compile_file_with_flags, CompileOptions, OptLevel};

fn usage() -> ! {
    eprintln!(
        "Usage:\n  wrelac <input.Wrela> -o <output.wasm> [--profile cpu|nomul|tiny] [--O0|--O2] [--checked] [--dump-layout] [--emit-layout-json <path>] [--audit] [--no-coi] [--no-fuse-buf] [--no-fuse-ticks] [--no-lut4] [--no-narrow-i16] [--no-tropical-egg]\n  wrelac verify <input.Wrela> [--profile cpu|nomul|tiny] [--seeds <N>] [--checked] [--no-coi] [--no-fuse-buf] [--no-fuse-ticks] [--no-lut4] [--no-narrow-i16] [--no-tropical-egg]\n  wrelac dst [--mode ci|soak|selftest-shrink] [--seed <hex|u64>] [--seeds <N>] [--threads <T>] [--stage0-slice <K>]\n  wrelac oracle-rebuild\n  wrelac seed-ratchet [--seeds N] [--threads T] [--dry-run] [--seed-out <dir>]"
    );
    process::exit(2);
}

fn find_repo_root() -> PathBuf {
    let mut cur = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    loop {
        if cur.join("std/wrela_spec/main.Wrela").exists() {
            return cur;
        }
        if !cur.pop() {
            return std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        }
    }
}

fn parse_u64_seed(s: &str) -> Option<u64> {
    if let Some(h) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(h, 16).ok()
    } else {
        s.parse::<u64>().ok()
    }
}

/// Second summary line with the Phase-0 wall-time breakdown, only under
/// `DST_TIMING=1` (any set value except "0"). Purely observational.
fn maybe_print_timing(rep: &DstReport) {
    let enabled = std::env::var_os("DST_TIMING").is_some_and(|v| v != "0");
    if !enabled {
        return;
    }
    let t = &rep.timing;
    println!(
        "[DST TIMING] prepare={:.1}ms (cache_hit={} oracle={:.1} s1={:.1} s2={:.1} dst={:.1} corpus={:.1}) workers={:.1}ms stage0slice={:.1}ms module_new: {} calls {} B {:.1}ms audit: {} calls {:.1}ms",
        t.prepare_ms,
        t.prepare_cache_hit,
        t.oracle_rederive_ms,
        t.s1_compile_ms,
        t.s2_selfcompile_ms,
        t.dst_compile_ms,
        t.corpus_ms,
        t.workers_ms,
        t.stage0_slice_ms,
        t.module_new_calls,
        t.module_new_bytes,
        t.module_new_ms,
        t.audit_calls,
        t.audit_ms
    );
}

fn run_dst_cli(args: &[String]) {
    let mut mode = DstMode::Ci;
    let mut explicit_mode = false;
    let mut base_seed: u64 = 0x5EED_0000_0000_0001;
    let mut seed_count: usize = 1000;
    let mut threads: usize = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    let mut stage0_diff_slice: usize = 64;
    let mut explicit_seeds = false;
    let mut explicit_stage0 = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = match args.get(i).map(String::as_str) {
                    Some("ci") => DstMode::Ci,
                    Some("soak") => DstMode::Soak,
                    Some("selftest-shrink") => DstMode::SelftestShrink,
                    _ => usage(),
                };
                explicit_mode = true;
            }
            "--seed" => {
                i += 1;
                base_seed = args
                    .get(i)
                    .and_then(|s| parse_u64_seed(s))
                    .unwrap_or_else(|| usage());
                if !explicit_mode {
                    mode = DstMode::Replay;
                }
            }
            "--seeds" => {
                i += 1;
                seed_count = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
                explicit_seeds = true;
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
            }
            "--stage0-slice" => {
                i += 1;
                stage0_diff_slice = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
                explicit_stage0 = true;
            }
            _ => usage(),
        }
        i += 1;
    }
    match mode {
        DstMode::Replay => {
            if !explicit_seeds {
                seed_count = 1;
            }
            if !explicit_stage0 {
                stage0_diff_slice = 0;
            }
        }
        DstMode::Soak => {
            if !explicit_seeds {
                seed_count = 100_000;
            }
            if !explicit_stage0 {
                stage0_diff_slice = 0;
            }
        }
        DstMode::SelftestShrink => {
            seed_count = 1;
            threads = 1;
            stage0_diff_slice = 0;
        }
        DstMode::Ci => {}
    }

    let cfg = DstRunConfig {
        repo_root: find_repo_root(),
        mode,
        base_seed,
        seed_count,
        threads,
        stage0_diff_slice,
    };
    let rep = run_dst(&cfg).unwrap_or_else(|e| {
        eprintln!("[DST ERROR] {e}");
        process::exit(1);
    });
    if mode == DstMode::SelftestShrink {
        if rep.passed {
            eprintln!("[DST SELFTEST-SHRINK FAIL] injected discrepancy was NOT detected!");
            process::exit(1);
        }
        let src = rep.shrunk_source.as_deref().unwrap_or("");
        let lines = src.lines().filter(|l| !l.trim().is_empty()).count();
        if src.is_empty() || lines >= 12 {
            eprintln!(
                "[DST SELFTEST-SHRINK FAIL] expected < 12 lines, got {lines} lines ({} -> {} B in {} steps)\n{src}",
                rep.orig_src_len, rep.shrunk_src_len, rep.shrink_steps
            );
            process::exit(1);
        }
        println!(
            "[DST SELFTEST-SHRINK PASS] {} B -> {} B ({lines} lines) in {} steps | {} cmds | {:.1} ms",
            rep.orig_src_len, rep.shrunk_src_len, rep.shrink_steps, rep.commands_run, rep.elapsed_ms
        );
        maybe_print_timing(&rep);
        return;
    }
    if !rep.passed {
        maybe_print_timing(&rep);
        if let Some(sum) = &rep.failure_summary {
            eprintln!("[DST FAIL] {sum}");
        }
        if let Some(src) = &rep.shrunk_source {
            eprintln!("--- SHRUNK REPRODUCER ({} B) ---\n{src}\n--- END ---", rep.shrunk_src_len);
        }
        process::exit(1);
    }
    let ratio = if rep.dev_fuel_total > 0 {
        (rep.prod_fuel_total as f64) / (rep.dev_fuel_total as f64)
    } else {
        1.0
    };
    println!(
        "[DST PASS] mode={:?} | {} seeds | {} corpus/fixedpt | {} Stage0 5-way | {} hypervisor cmds | fuel Prod/Dev={:.3}x ({}/{}) | {:.1} ms",
        mode,
        rep.seeds_run,
        rep.corpus_passed,
        rep.stage0_diff_checked,
        rep.commands_run,
        ratio,
        rep.prod_fuel_total,
        rep.dev_fuel_total,
        rep.elapsed_ms
    );
    maybe_print_timing(&rep);
}

fn run_oracle_rebuild_cli() {
    let root = find_repo_root();
    let (sh, wh, bytes) = oracle_rebuild(&root).unwrap_or_else(|e| {
        eprintln!("[ORACLE-REBUILD FAIL] {e}");
        process::exit(1);
    });
    println!(
        "[ORACLE-REBUILD PASS] std/wrela_spec/spec_oracle.wasm ({bytes} B, Stage 0 -O0, 0 FP/0 DIV/0 imports)\n  src  sha256: {sh}\n  wasm sha256: {wh}\n  locked in std/wrela_spec/SPEC.sha256"
    );
}

fn run_seed_ratchet_cli(args: &[String]) {
    let mut seeds: usize = 100_000;
    let mut threads: usize = std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4);
    let mut dry_run = false;
    let mut seed_out: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seed-out" => {
                i += 1;
                seed_out = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "--seeds" => {
                i += 1;
                seeds = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
            }
            "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
            }
            "--dry-run" => dry_run = true,
            _ => usage(),
        }
        i += 1;
    }
    let root = find_repo_root();
    let rep = seed_ratchet(&root, seeds, threads, dry_run).unwrap_or_else(|e| {
        eprintln!("[SEED-RATCHET FAIL] {e}");
        process::exit(1);
    });
    if let Some(dir) = &seed_out {
        // Artifact export for staging/testing a ratcheted spec tree elsewhere.
        fs::create_dir_all(dir).unwrap_or_else(|e| {
            eprintln!("[SEED-RATCHET FAIL] create {}: {e}", dir.display());
            process::exit(1);
        });
        fs::write(dir.join("s2_dev_seed.wasm"), &rep.candidate_seed).unwrap_or_else(|e| {
            eprintln!("[SEED-RATCHET FAIL] write seed-out: {e}");
            process::exit(1);
        });
        fs::write(dir.join("spec_oracle.wasm"), &rep.oracle_s2).unwrap_or_else(|e| {
            eprintln!("[SEED-RATCHET FAIL] write seed-out oracle: {e}");
            process::exit(1);
        });
        println!("[SEED-RATCHET] wrote candidate artifacts to {}", dir.display());
    }
    println!(
        "[SEED-RATCHET PASS{}] DDC fixed point s3==s2 | oracle_s0 sha256 {} oracle_s2 sha256 {} | candidate s2_dev_seed {} B sha256 {} | soak {} seeds passed{}",
        if dry_run { " DRY-RUN" } else { "" },
        rep.oracle_s0_hash,
        rep.oracle_s2_hash,
        rep.candidate_seed_len,
        rep.candidate_seed_hash,
        rep.seeds_run,
        if dry_run { " (no files written)" } else { " | wrote std/wrela_spec/s2_dev_seed.wasm + SPEC.sha256 (3-line lock)" }
    );
}

fn run_verify(args: &[String]) {
    let mut input: Option<PathBuf> = None;
    let mut cfg = VerifyConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" => {
                i += 1;
                cfg.profile = match args.get(i).map(String::as_str) {
                    Some("cpu") => Profile::Cpu,
                    Some("nomul") => Profile::NoMul,
                    Some("tiny") => Profile::Tiny,
                    _ => usage(),
                };
            }
            "--seeds" => {
                i += 1;
                cfg.seeds = args
                    .get(i)
                    .and_then(|s| s.parse().ok())
                    .unwrap_or_else(|| usage());
            }
            "--checked" => cfg.bounds_checked = true,
            "--no-coi" => cfg.opt_flags.enable_coi = false,
            "--no-fuse-buf" => cfg.opt_flags.enable_fuse_buf = false,
            "--no-fuse-ticks" => cfg.opt_flags.enable_fuse_ticks = false,
            "--no-lut4" => cfg.opt_flags.enable_lut4 = false,
            "--no-narrow-i16" => cfg.opt_flags.enable_narrow_i16 = false,
            "--no-tropical-egg" => cfg.opt_flags.enable_tropical_egg = false,
            s if s.starts_with('-') => usage(),
            p => input = Some(PathBuf::from(p)),
        }
        i += 1;
    }

    let in_path = input.unwrap_or_else(|| usage());
    let t0 = Instant::now();
    let rep = verify_file_o0_vs_o2(&in_path, &cfg).unwrap_or_else(|e| {
        eprintln!("[VERIFY FAIL] {e}");
        process::exit(1);
    });
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[VERIFY PASS] {} | -O0={} B ({} ops) vs -O2={} B ({} ops) | {} funcs | {} calls | {} traps matched | {} state hashes matched | {:.2} ms",
        rep.label,
        rep.o0_bytes,
        rep.o0_insns,
        rep.o2_bytes,
        rep.o2_insns,
        rep.funcs_tested,
        rep.calls_verified,
        rep.traps_matched,
        rep.state_hashes_matched,
        elapsed_ms
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
    }
    if args[1] == "verify" {
        run_verify(&args[2..]);
        return;
    }
    if args[1] == "dst" {
        run_dst_cli(&args[2..]);
        return;
    }
    if args[1] == "oracle-rebuild" {
        run_oracle_rebuild_cli();
        return;
    }
    if args[1] == "seed-ratchet" {
        run_seed_ratchet_cli(&args[2..]);
        return;
    }

    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut layout_json_path: Option<PathBuf> = None;
    let mut dump_layout = false;
    let mut show_audit = false;
    let mut profile = Profile::Cpu;
    let mut opt_level = OptLevel::O2;
    let mut bounds_checked = false;
    let mut opt_flags = OptFlags::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "--emit-layout-json" => {
                i += 1;
                layout_json_path = Some(PathBuf::from(args.get(i).unwrap_or_else(|| usage())));
            }
            "--profile" => {
                i += 1;
                profile = match args.get(i).map(String::as_str) {
                    Some("cpu") => Profile::Cpu,
                    Some("nomul") => Profile::NoMul,
                    Some("tiny") => Profile::Tiny,
                    _ => usage(),
                };
            }
            "--O0" | "-O0" => opt_level = OptLevel::O0,
            "--O2" | "-O2" => opt_level = OptLevel::O2,
            "--checked" => bounds_checked = true,
            "--dump-layout" => dump_layout = true,
            "--audit" => show_audit = true,
            "--no-coi" => opt_flags.enable_coi = false,
            "--no-fuse-buf" => opt_flags.enable_fuse_buf = false,
            "--no-fuse-ticks" => opt_flags.enable_fuse_ticks = false,
            "--no-lut4" => opt_flags.enable_lut4 = false,
            "--no-narrow-i16" => opt_flags.enable_narrow_i16 = false,
            "--no-tropical-egg" => opt_flags.enable_tropical_egg = false,
            s if s.starts_with('-') => usage(),
            p => input = Some(PathBuf::from(p)),
        }
        i += 1;
    }

    let in_path = input.unwrap_or_else(|| usage());
    let out_path = output.unwrap_or_else(|| PathBuf::from("out.wasm"));
    let t0 = Instant::now();

    let opts = CompileOptions {
        profile,
        opt_level,
        bounds_checked,
        run_audit: true,
    };

    let out = compile_file_with_flags(&in_path, &opts, opt_flags).unwrap_or_else(|e| {
        eprintln!("[wrelac ERROR] {e}");
        process::exit(1);
    });

    if dump_layout && !out.buffers.is_empty() {
        println!(
            "=== STATIC MEMORY ARENA LAYOUT ({} bytes total, {} pages) ===",
            out.layout.total_mem_bytes, out.layout.memory_pages
        );
        println!(
            "  segments: state=[0x{:X}+{}] input=[0x{:X}+{}] table=[0x{:X}+{}] output=[0x{:X}+{}] eval=[0x{:X}+{}] scratch=[0x{:X}+{}]",
            out.layout.state.base,
            out.layout.state.len,
            out.layout.input.base,
            out.layout.input.len,
            out.layout.table.base,
            out.layout.table.len,
            out.layout.output.base,
            out.layout.output.len,
            out.layout.eval.base,
            out.layout.eval.len,
            out.layout.scratch.base,
            out.layout.scratch.len
        );
        for b in &out.buffers {
            println!(
                "  [{:7}] {:18} base=0x{:06X} ({:7}) | dims={:?} | strides={:?} | size={} B",
                b.segment.as_str(),
                b.name,
                b.base,
                b.base,
                b.dims,
                b.strides,
                b.total_bytes
            );
        }
    }

    if let Some(lpath) = layout_json_path {
        if let Some(parent) = lpath.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).ok();
            }
        }
        fs::write(&lpath, out.layout.to_json()).unwrap_or_else(|e| {
            eprintln!("[wrelac IO ERROR] {}: {e}", lpath.display());
            process::exit(1);
        });
    }

    if !out.pure_kernels.is_empty() {
        println!(
            "{:<22} | {:<20} | {:<20} | {:<9} | {}",
            "Kernel", "Base (op/mul/cost)", "Opt (op/mul/cost)", "Cost Drop", "WASM ops"
        );
        println!(
            "---------------------------------------------------------------------------------------"
        );
        for k in &out.pure_kernels {
            let drop = if k.base_cost > 0 {
                100.0 * (k.base_cost as f64 - k.opt_cost as f64) / (k.base_cost as f64)
            } else {
                0.0
            };
            println!(
                "{:<22} | {:2} op / {:2} mul / {:3}c | {:2} op / {:2} mul / {:3}c | {:+6.1}%   | {:4} ops",
                k.name, k.base_ops, k.base_muls, k.base_cost, k.opt_ops, k.opt_muls, k.opt_cost, -drop, k.wasm_ops
            );
        }
    }

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).ok();
        }
    }
    fs::write(&out_path, &out.wasm_bytes).unwrap_or_else(|e| {
        eprintln!("[wrelac IO ERROR] {}: {e}", out_path.display());
        process::exit(1);
    });

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "[wrelac] {} -> {} | {:?}{} | {} bytes | {} funcs | {} ops | {} bufs | opt(inl={}, fold={}, simd={}, licm={}, m2r={}, fwd={}, dse={}, dce={}) | egraph={} (-{} muls) | {:.2} ms",
        in_path.display(),
        out_path.display(),
        opt_level,
        if bounds_checked { "+checked" } else { "" },
        out.wasm_bytes.len(),
        out.n_funcs,
        out.total_insns,
        out.buffers.len(),
        out.opt_stats.inlined_calls,
        out.opt_stats.const_folds,
        out.opt_stats.simd_peepholes,
        out.opt_stats.licm_hoists,
        out.opt_stats.mem2reg_loops,
        out.opt_stats.load_forwards,
        out.opt_stats.dead_stores,
        out.opt_stats.dead_lets + out.opt_stats.dead_branches,
        out.egraph_hits,
        out.egraph_muls_saved,
        elapsed_ms
    );

    if show_audit {
        if let Some(rep) = &out.audit {
            println!(
                "[AUDIT PASS] {} bytes | {} funcs | {} insns | {} distinct opcodes | 0 FP | 0 DIV/REM | 0 relaxed-SIMD | 0 imports | exports={:?}",
                rep.binary_bytes,
                rep.n_funcs,
                rep.total_insns,
                rep.distinct_opcodes,
                rep.exports
            );
        }
    }
}
