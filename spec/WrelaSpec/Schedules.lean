/-
  WrelaSpec.Schedules — Phase 5 explicit Lean-code CPU target schedules.

  Winning optimization schedules discovered by `crates/wrela-tune` are passed
  explicitly in Lean build code per CPU target (NO YAML or external config
  files). Every compiled schedule flows through `compileProdFromTrace`,
  inheriting the full universal Wasm forward-simulation soundness theorem
  (`compileWithSchedule_sound`).
-/
import WrelaSpec.CompileProd

namespace WrelaSpec

/-- Supported physical CPU targets for tuned `.Wrela` schedules. -/
inductive CpuTarget where
  | appleM4
  | rpi5
  | genericX86_64
  deriving DecidableEq, Repr, Inhabited

def CpuTarget.name : CpuTarget → String
  | .appleM4 => "apple-m4"
  | .rpi5 => "rpi5"
  | .genericX86_64 => "generic-x86_64"

def CpuTarget.ofString : String → Option CpuTarget
  | "apple-m4" | "appleM4" => some .appleM4
  | "rpi5" | "raspberry-pi-5" => some .rpi5
  | "generic-x86_64" | "x86_64" | "generic" => some .genericX86_64
  | _ => none

/-- A single explicit, deterministic, Lean-checked optimization schedule entry
    for a `(CpuTarget, kernelName)` pair. -/
structure KernelSchedule where
  target : CpuTarget
  kernelName : String
  traceStr : String
  notes : String := ""
  deriving DecidableEq, Repr

/-- Table of explicit per-target kernel schedules defined in Lean build code. -/
abbrev TargetScheduleTable := List KernelSchedule

/-- Look up the winning schedule for `(target, kernelName)`. -/
def lookupKernelSchedule (schedules : TargetScheduleTable) (target : CpuTarget)
    (kernelName : String) : Option KernelSchedule :=
  schedules.find? (fun s => s.target == target && s.kernelName == kernelName)

/-- Default built-in Lean schedule table for reference targets (Apple M4,
    Raspberry Pi 5, generic x86_64). Populated explicitly in Lean build code
    from `wrela-tune --emit-lean-schedule` with zero external YAML/config files.
    Notice `target_pair` carries target-specialized schedules: Apple M4 hoists
    the independent `output` store ahead of `acc` via `seq_assoc_l` +
    `commute_indep_assign_store`, whereas Raspberry Pi 5 / generic x86_64 keep
    the compact assign-before-store order. -/
def defaultTargetSchedules : TargetScheduleTable :=
  [ { target := .appleM4,
      kernelName := "target_pair",
      traceStr := "t2:0:seqR/seqR/seqR/seqR:seq_assoc_l;t2:0:seqR/seqR/seqR/seqR/seqL:commute_indep_assign_store;t1:0:seqR/seqR/seqR/seqL:0:binL:morton_mask_idemp;t1:0:seqR/seqR/seqR/seqL:0:binR:morton_mask_disjoint_and;t1:0:seqR/seqR/seqR/seqR/seqL/seqR:0:binL/castA/laneL/laneR:xor_self;t1:0:seqR/seqR/seqR/seqR/seqL/seqR:0:binL/castA/laneL:sat_add16_zero_r",
      notes := "wrela-tune certified for Apple M4: store-first Tier 2 + Morton/SIMD Tier 1 (fuel 2304 -> 1856)" },
    { target := .rpi5,
      kernelName := "target_pair",
      traceStr := "t1:0:seqR/seqR/seqR/seqL:0:binL:morton_mask_idemp;t1:0:seqR/seqR/seqR/seqL:0:binR:morton_mask_disjoint_and;t1:0:seqR/seqR/seqR/seqR/seqL:0:binL/castA/laneL/laneR:xor_self;t1:0:seqR/seqR/seqR/seqR/seqL:0:binL/castA/laneL:sat_add16_zero_r",
      notes := "wrela-tune certified for Raspberry Pi 5: assign-first compact schedule + Morton/SIMD Tier 1 (fuel 2304 -> 1856)" },
    { target := .genericX86_64,
      kernelName := "target_pair",
      traceStr := "t1:0:seqR/seqR/seqR/seqL:0:binL:morton_mask_idemp;t1:0:seqR/seqR/seqR/seqL:0:binR:morton_mask_disjoint_and;t1:0:seqR/seqR/seqR/seqR/seqL:0:binL/castA/laneL/laneR:xor_self;t1:0:seqR/seqR/seqR/seqR/seqL:0:binL/castA/laneL:sat_add16_zero_r",
      notes := "wrela-tune certified for generic x86_64: low-XMM-pressure assign-first schedule (fuel 2304 -> 1856)" },
    { target := .appleM4,
      kernelName := "opt_test",
      traceStr := "t2:0:-:gamma_const_true;t1:0:-:0:-:xor_self",
      notes := "Phase 4/5 smoke kernel schedule for Apple M4" },
    { target := .rpi5,
      kernelName := "opt_test",
      traceStr := "t2:0:-:gamma_const_true;t1:0:-:0:-:xor_self",
      notes := "Phase 4/5 smoke kernel schedule for Raspberry Pi 5" },
    { target := .genericX86_64,
      kernelName := "opt_test",
      traceStr := "t2:0:-:gamma_const_true;t1:0:-:0:-:xor_self",
      notes := "Phase 4/5 smoke kernel schedule for generic x86_64" },
    { target := .appleM4, kernelName := "e8_snap_step", traceStr := "t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneL:const_fold_binop;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqL:0:laneL/laneR:and_comm;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqL:0:laneR:and_comm;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqL:0:-:xor_cancel_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR/laneL:xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:swizzle_zero_data;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR/laneR:xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:dot_i16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:popcnt8_xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:2:seqR/seqR/seqR/seqL:0:binR/binL:and_comm", notes := "wrela-tune certified: fuel 829552 -> 644688 (1.29x), wall 1.02x" },
    { target := .rpi5, kernelName := "e8_snap_step", traceStr := "t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneL:const_fold_binop;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqL:0:laneL/laneR:and_comm;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqL:0:laneR:and_comm;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqL:0:-:xor_cancel_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR/laneL:xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:swizzle_zero_data;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR/laneR:xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:dot_i16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:popcnt8_xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:commute_indep_store_assign;t1:2:seqR/seqR/seqR/seqL:0:binR/binL:and_comm;t2:3:-:seq_assoc_l", notes := "wrela-tune certified: fuel 829552 -> 644688 (1.29x), wall 1.06x" },
    { target := .genericX86_64, kernelName := "e8_snap_step", traceStr := "t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t2:0:seqR:seq_noop_l;t2:0:-:seq_noop_l;t2:0:-:seq_noop_l;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneL:const_fold_binop;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqL:0:laneL/laneR:and_comm;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqL:0:laneR:and_comm;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqL:0:-:xor_cancel_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR/laneL:xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:swizzle_zero_data;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR/laneR:xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:dot_i16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:popcnt8_xor_self;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:commute_indep_store_assign;t1:2:seqR/seqR/seqR/seqL:0:binR/binL:and_comm;t2:3:-:seq_assoc_l", notes := "wrela-tune certified: fuel 829552 -> 644688 (1.29x), wall 1.06x" },
    { target := .appleM4, kernelName := "sparse_dot_step", traceStr := "t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqL:0:-:xor_cancel_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqL:0:laneR:xor_self;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR/laneR:xor_self;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:dot_i16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:popcnt8_xor_self;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:0:-:xor_self;t2:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:gamma_const_false;t2:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l", notes := "wrela-tune certified: fuel 465600 -> 339232 (1.37x), wall 1.08x" },
    { target := .rpi5, kernelName := "sparse_dot_step", traceStr := "t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqL:0:-:xor_cancel_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqL:0:laneR:xor_self;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR/laneR:xor_self;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:dot_i16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:popcnt8_xor_self;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:0:-:xor_self;t2:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:gamma_const_false;t2:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:commute_indep_store_assign;t2:2:-:seq_assoc_l", notes := "wrela-tune certified: fuel 465600 -> 339232 (1.37x), wall 1.06x" },
    { target := .genericX86_64, kernelName := "sparse_dot_step", traceStr := "t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqL:0:-:xor_cancel_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqL:0:laneR:xor_self;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR/laneR:xor_self;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:dot_i16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:laneR:popcnt8_xor_self;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:-:sat_add16_zero_r;t1:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:0:-:xor_self;t2:0:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqR/seqR/seqR/seqL/gammaT/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:gamma_const_false;t2:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:commute_indep_store_assign;t2:2:-:seq_assoc_l", notes := "wrela-tune certified: fuel 465600 -> 339232 (1.37x), wall 1.05x" },
    { target := .appleM4, kernelName := "sdf_march_step", traceStr := "t2:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqL:gamma_const_true;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqL/seqR/seqR/seqR/seqR/seqL:0:-:morton_mask_idemp;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqL/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:binR:morton_mask_disjoint_and;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:commute_indep_assign_store;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l", notes := "wrela-tune certified: fuel 573152 -> 554720 (1.03x), wall 1.04x" },
    { target := .rpi5, kernelName := "sdf_march_step", traceStr := "t2:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqL:gamma_const_true;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqL/seqR/seqR/seqR/seqR/seqL:0:-:morton_mask_idemp;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqL/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:binR:morton_mask_disjoint_and;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:commute_indep_store_assign;t2:3:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:4:-:seq_assoc_l", notes := "wrela-tune certified: fuel 573152 -> 554720 (1.03x), wall 1.05x" },
    { target := .genericX86_64, kernelName := "sdf_march_step", traceStr := "t2:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqL:gamma_const_true;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqL/seqR/seqR/seqR/seqR/seqL:0:-:morton_mask_idemp;t1:1:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL/thetaB/seqL/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:0:binR:morton_mask_disjoint_and;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:2:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqL:commute_indep_store_assign;t2:3:seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR/seqR:seq_assoc_l;t2:4:-:seq_assoc_l", notes := "wrela-tune certified: fuel 573152 -> 554720 (1.03x), wall 1.04x" } ]

/-- Compile a post-comptime `CoreProg` using an explicit Lean `TargetScheduleTable`
    for `(target, kernelName)`. If a schedule exists and parses, runs
    `compileProdFromTrace` enforcing `kernelName` as a hot kernel when
    `strictProd = true`. If no schedule is found: fails when `strictProd = true`,
    or falls back to `compileDev` when `strictProd = false`. -/
def compileWithSchedule (orig : CoreProg) (schedules : TargetScheduleTable)
    (target : CpuTarget) (kernelName : String) (strictProd : Bool) : Option ProdOutput :=
  match lookupKernelSchedule schedules target kernelName with
  | some sched =>
      match parseRewriteTrace sched.traceStr with
      | some trace => compileProdFromTrace orig trace strictProd [kernelName]
      | none =>
          if strictProd then none
          else compileProdFromTrace orig [] false []
  | none =>
      if strictProd then none
      else compileProdFromTrace orig [] false []

/-- Universal soundness theorem for `compileWithSchedule`: every `.wasm` binary
    emitted via an explicit Lean per-target schedule refines `orig`, satisfies
    `RuntimeProgOk` and `passesBinaryAudit`, and satisfies full bit-exact Wasm
    forward simulation (`evalWasmCallMem` + `stateHash`). -/
theorem compileWithSchedule_sound (orig : CoreProg) (schedules : TargetScheduleTable)
    (target : CpuTarget) (kernelName : String) (strictProd : Bool) (out : ProdOutput)
    (h : compileWithSchedule orig schedules target kernelName strictProd = some out) :
    ProgRefines orig out.core ∧
    RuntimeProgOk out.core ∧
    passesBinaryAudit out.wasm = true ∧
    ∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
      mem.WF →
      evalStep orig fnName mem fuel = some (m2, cov, v) →
      ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
        lookupFn out.core fnName = some f ∧
        wellFormedAudit mod = true ∧
        decodeAuditWasm out.wasm = some mod ∧
        evalWasmCallMem mod (sanitizeExportName fnName)
          (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
          (wasmMemOf mem) wfuel =
          some ([wasmValOfTy f.retTy v], wasmMemOf m2) ∧
        m2.WF ∧
        stateHashBytes (ofBytesList ((wasmMemOf m2).take 1024)) = stateHash m2 := by
  unfold compileWithSchedule at h
  cases hlu : lookupKernelSchedule schedules target kernelName with
  | some sched =>
      simp only [hlu] at h
      cases htr : parseRewriteTrace sched.traceStr with
      | some trace =>
          simp only [htr] at h
          exact compileProdFromTrace_sound orig trace strictProd out [kernelName] h
      | none =>
          simp only [htr] at h
          cases strictProd with
          | true => simp at h
          | false =>
              simp only [Bool.false_eq_true, ↓reduceIte] at h
              exact compileProdFromTrace_sound orig [] false out [] h
  | none =>
      simp only [hlu] at h
      cases strictProd with
      | true => simp at h
      | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at h
          exact compileProdFromTrace_sound orig [] false out [] h

/-- Strict-mode non-fallback guarantee for `compileWithSchedule`: whenever
    `strictProd = true`, every accepted output MUST be `.optimized` (never
    falling back to `compileDev`). -/
theorem compileWithSchedule_strict_no_fallback (orig : CoreProg)
    (schedules : TargetScheduleTable) (target : CpuTarget) (kernelName : String)
    (out : ProdOutput)
    (h : compileWithSchedule orig schedules target kernelName true = some out) :
    out.mode = .optimized := by
  unfold compileWithSchedule at h
  cases hlu : lookupKernelSchedule schedules target kernelName with
  | none => simp [hlu] at h
  | some sched =>
      simp only [hlu] at h
      cases htr : parseRewriteTrace sched.traceStr with
      | none => simp [htr] at h
      | some trace =>
          simp only [htr] at h
          unfold compileProdFromTrace at h
          by_cases ho : runtimeProgOkBool orig = true
          · simp only [ho, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h
            by_cases hopt : (!trace.isEmpty && allHotKernelsOptimized orig trace [kernelName]) = true
            · simp only [hopt, ↓reduceIte] at h
              cases hrep : replayRewrites (lowerProg orig) trace with
              | none => simp [hrep] at h
              | some r' =>
                  simp only [hrep] at h
                  by_cases hc : runtimeProgOkBool (liftProg r') = true
                  · simp only [hc, ↓reduceIte, Option.some.injEq] at h
                    subst h
                    rfl
                  · have hcf : runtimeProgOkBool (liftProg r') = false := Bool.eq_false_iff.mpr hc
                    simp [hcf] at h
            · have hoptf : (!trace.isEmpty && allHotKernelsOptimized orig trace [kernelName]) = false :=
                Bool.eq_false_iff.mpr hopt
              simp [hoptf] at h
          · have hof : runtimeProgOkBool orig = false := Bool.eq_false_iff.mpr ho
            simp [hof] at h

end WrelaSpec
