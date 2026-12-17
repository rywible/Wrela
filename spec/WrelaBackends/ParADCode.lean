/-
  ParADCode — Wrela-Authored Pure-Integer Batched GPU Sequence Trainer Compiler.

  Compiles checked `.Wrela` `MindTrainer` training steps (verified under
  `WrelaVerify.adTransformParIR` with `ADMode.agentInternal`) into BOTH:
  1. One zero-float multi-entry WGSL shader (`bptt_fwd_bwd_main`,
     `grad_reduce_main`, `muon_ortho_update_main`, `e8_requant_main`)
     using 6 storage buffers (<= 8 WebGPU cap) and 772 B workgroup SRAM (<= 16 KiB).
  2. One zero-float modular multi-function WebAssembly binary
     (`parad_bptt_fwd_bwd`, `parad_grad_reduce`, `parad_muon_ortho_update`,
      `parad_e8_requant`, `parad_grow_pages`).

  Guaranteed 0-LSB bit-exact parity across Apple M4 Metal, AMD/NVIDIA Vulkan,
  and Wasmtime, with strict zero `@world` field access.
-/
import WrelaIR
import WrelaBackends.WasmMulti
import WrelaBackends.ParADTape
import WrelaBackends.WgslCodec
import WrelaLang.DeltaReadContract
import Std.Data.HashMap

namespace WrelaBackends.ParADCode
open WrelaIR WrelaLang WrelaCore WrelaBackends.WasmMulti

namespace DenseWork

/-- Limits of the opt-in dense forward work probe, not a charge or a model
    dimension limit for ordinary ParAD. Keep a successful return positive. -/
def axisMax : Nat := 1024

def count (rows outputs width : Nat) : Nat := rows * outputs * width

/-- Bounds the probe's signed receipt word, including all three products. -/
theorem count_fits_i32 (rows outputs width : Nat)
    (hr : rows ≤ axisMax) (ho : outputs ≤ axisMax) (hw : width ≤ axisMax) :
    count rows outputs width < 2^31 := by
  have hb := Nat.mul_le_mul (Nat.mul_le_mul hr ho) hw
  exact Nat.lt_of_le_of_lt hb (by decide)

/-- The visit count after complete four-tap blocks and a scalar tail. This
    is a statement about logical visits, not hardware instructions. -/
theorem unroll_visit_count (rows outputs width : Nat) :
    count rows outputs (4 * (width / 4) + width % 4) = count rows outputs width := by
  have decomp := Nat.mod_add_div width 4
  rw [Nat.add_comm, decomp]

end DenseWork

namespace ClockFeedback
/-- The previous completed coarse slot used by the existing forward broadcast. -/
def route (slots stride t : Nat) : Option Nat :=
  if t / stride = 0 then none else some (min (t / stride - 1) (slots - 1))

/-- The inverse interval bounds before clipping to a finite destination row. -/
def begins (stride col : Nat) : Nat := (col + 1) * stride

/-- Same reset scan as forward: after the source slot and including this tick. -/
def accepts (resets : Nat → Bool) (stride col t : Nat) : Bool :=
  ((List.range (t + 1 - begins stride col)).all
    (fun i => !(resets (begins stride col + i))))

theorem route_interval {slots stride t col : Nat} (hs : 0 < stride) (hc : col < slots) :
    route slots stride t = some col ↔
      begins stride col ≤ t ∧ (col + 1 = slots ∨ t < begins stride (col + 1)) := by
  have low : begins stride col ≤ t ↔ col + 1 ≤ t / stride := by
    unfold begins
    exact (Nat.le_div_iff_mul_le hs).symm
  have hi : t < begins stride (col + 1) ↔ t / stride < col + 1 + 1 := by
    unfold begins
    exact (Nat.div_lt_iff_lt_mul hs).symm
  rw [low, hi]
  unfold route
  generalize t / stride = q
  by_cases h : q = 0
  · simp [h]
  · simp only [ite_eq_right h, Option.some.injEq]
    by_cases hcap : q - 1 ≤ slots - 1
    · rw [Nat.min_eq_left hcap]
      omega
    · rw [Nat.min_eq_right (by omega)]
      omega

/-- A row's contribution is either the routed scalar or zero. -/
def value (r : Nat → Option Nat) (inside : Nat → Nat → Bool) (x : Nat → Int) (t : Nat) : Int :=
  match r t with
  | none => 0
  | some k => if inside k t then x k else 0

def dependency (r : Nat → Option Nat) (inside : Nat → Nat → Bool) (k t : Nat) : Bool :=
  r t == some k && inside k t

def inner (ts : List Nat) (x dx : Nat → Int) : Int :=
  (ts.map (fun t => x t * dx t)).sum

def transpose (ts : List Nat) (r : Nat → Option Nat) (inside : Nat → Nat → Bool)
    (dx : Nat → Int) (k : Nat) : Int :=
  (ts.map (fun t => if dependency r inside k t then dx t else 0)).sum

/-- The scatter and gather use the same causal edge. This is a basis form of
    the finite dot-product transpose theorem, before fixed-point rounding. -/
theorem transpose_basis (ts : List Nat) (r : Nat → Option Nat) (inside : Nat → Nat → Bool)
    (dx : Nat → Int) (k : Nat) :
    inner ts (value r inside (fun j => if j = k then 1 else 0)) dx =
    transpose ts r inside dx k := by
  have point (t : Nat) :
      value r inside (fun j => if j = k then 1 else 0) t * dx t =
      if dependency r inside k t then dx t else 0 := by
    unfold value dependency
    cases h : r t with
    | none => simp
    | some j =>
        by_cases hj : j = k
        · subst j
          cases hit : inside k t <;> simp [hit]
        · simp [hj]
  unfold inner transpose
  simp only [point]

end ClockFeedback

/-! ## 1. Step Discovery & Pure-Integer Blanket-Clean Validation -/

private def isWordTy (t : DeclTy) : Bool := t == .i32 || t == .u32
private def isHalfTy (t : DeclTy) : Bool :=
  t == .fix16 || t == .q15 || t == .q12 || t == .bam16
private def isScalarTy (t : DeclTy) : Bool :=
  isWordTy t || isHalfTy t || t == .i16 || t == .bool
private def isFiber8Ty (t : DeclTy) : Bool :=
  t == .fiber8 .i32 || t == .fiber8 .u32
private def isValueTy (t : DeclTy) : Bool := isScalarTy t || isFiber8Ty t
private def wgslValTy (t : DeclTy) : String := if isFiber8Ty t then "WrelaF8" else "u32"
private def wgslZeroVal (t : DeclTy) : String :=
  if isFiber8Ty t then "WrelaF8(0u,0u,0u,0u,0u,0u,0u,0u)" else "0u"

private def hasSubstr (s sub : String) : Bool := (s.splitOn sub).length > 1
private def isPlainIdent (s : String) : Bool :=
  !s.isEmpty && s.all fun c =>
    ('a' ≤ c && c ≤ 'z') || ('A' ≤ c && c ≤ 'Z') || ('0' ≤ c && c ≤ '9') || c == '_'
private def u32Lit (n : Nat) : String := s!"{n % 4294967296}u"
private def i32LitU (z : Int) : String := s!"{(z % 4294967296).toNat}u"
private def halfLitU (n : Nat) : String :=
  let v := n % 65536
  let s : Nat := if v ≥ 32768 then v + 4294901760 else v
  s!"{s}u"
private def halfLitI (n : Nat) : Int :=
  let v := n % 65536
  if v ≥ 32768 then (v : Int) - 65536 else (v : Int)
private def isConstWgsl (s : String) : Bool :=
  s.all fun c => ('0' ≤ c && c ≤ '9') || c == 'u' || c == '(' || c == ')' ||
    c == '+' || c == '-' || c == '*' || c == '&' || c == '|' || c == '^' || c == '<' || c == '>'

structure TrainerSteps where
  bpttForward : TypedStepDecl
  bpttActiveMask : TypedStepDecl
  huberLossVal : TypedStepDecl
  huberLossGrad : TypedStepDecl
  bpttAdjoint : TypedStepDecl
  muonMomentum : TypedStepDecl
  muonNsCombine : TypedStepDecl
  muonWeightUpdate : TypedStepDecl
  exp2Nonpos : TypedStepDecl
  negLog2 : TypedStepDecl
  ceLogitGrad : TypedStepDecl
  byteChunkTrigger : TypedStepDecl

structure ExtendedSteps where
  bennaFusi : TypedStepDecl
  lyapunovMom : TypedStepDecl
  addByteBias : TypedStepDecl
  denseAccumClamp : TypedStepDecl
  rmsNormScale : TypedStepDecl
  rmsNormBwdElem : TypedStepDecl
  swigluFwdBwd : TypedStepDecl
  conv8TapDecay : TypedStepDecl
  sparseMoeGate : TypedStepDecl
  boltzmannWeight : TypedStepDecl

structure M18Steps where
  mupHiddenMom : TypedStepDecl
  lyapunovBias : TypedStepDecl
  ceSalientGrad : TypedStepDecl
  s4FastFwd : TypedStepDecl
  s4FastBwd : TypedStepDecl
  adjointTarget : TypedStepDecl
  vecAddClamp : TypedStepDecl

def findTrainerStep (prog : TypedDeclProg) (base : String) : Option TypedStepDecl :=
  (prog.steps.find? fun st => st.name == "ByteLatentMind__" ++ base) <|>
  (prog.steps.find? fun st => st.name == "MindTrainer__" ++ base) <|>
  (prog.steps.find? fun st => st.name == base) <|>
  (prog.steps.find? fun st => st.name.endsWith ("__" ++ base))

private def optionalStep (prog : TypedDeclProg) (base : String)
    (nParams : Nat) (retTy : DeclTy) : Option TypedStepDecl :=
  match findTrainerStep prog base with
  | some st =>
      if !st.snapshot && st.params.length == nParams &&
          st.params.all (fun (_, t) => t == .i32) && st.retTy == retTy then
        some st
      else none
  | none => none

-- Neither backend may fall back to a hand-authored row update when the
-- checked live DeltaNet law is absent or incompatible.
structure DeltaForwardSteps where
  dotShift : Nat
  writeShift : Nat
  clear : TypedStepDecl
  read : TypedStepDecl
  error : TypedStepDecl
  write : TypedStepDecl

structure DeltaForwardIds where
  dotShift : Nat
  writeShift : Nat
  clear : Nat
  read : Nat
  error : Nat
  write : Nat

def resolveExtendedSteps (p : ParProg) : Option ExtendedSteps := do
  return {
    bennaFusi := ← optionalStep p.prog "benna_fusi_cascade4_step" 11 (.fiber8 .i32)
    lyapunovMom := ← optionalStep p.prog "lyapunov_momentum_step" 8 (.fiber8 .i32)
    addByteBias := ← optionalStep p.prog "add_byte_bias_256" 2 .i32
    denseAccumClamp := ← optionalStep p.prog "dense_q12_accum_clamp" 3 .i32
    rmsNormScale := ← optionalStep p.prog "rms_norm_scale_q12" 2 .i32
    rmsNormBwdElem := ← optionalStep p.prog "rms_norm_bwd_elem" 5 .i32
    swigluFwdBwd := ← optionalStep p.prog "swiglu_fwd_bwd_step" 3 (.fiber8 .i32)
    conv8TapDecay := ← optionalStep p.prog "conv8_tap_decay_q12" 1 .i32
    sparseMoeGate := ← optionalStep p.prog "sparse_moe_expert_gate" 3 .i32
    boltzmannWeight := ← optionalStep p.prog "boltzmann_cdf_weight_q15" 3 .i32
  }

def resolveM18Steps (p : ParProg) : Option M18Steps := do
  return {
    mupHiddenMom := ← optionalStep p.prog "mup_hidden_momentum_step" 9 (.fiber8 .i32)
    lyapunovBias := ← optionalStep p.prog "lyapunov_bias_step" 7 .i32
    ceSalientGrad := ← optionalStep p.prog "ce_salient_grad_q14" 3 .i32
    s4FastFwd := ← optionalStep p.prog "s4_fast_fwd_step" 4 .i32
    s4FastBwd := ← optionalStep p.prog "s4_fast_bwd_step" 4 (.fiber8 .i32)
    adjointTarget := ← optionalStep p.prog "adjoint_target_step" 4 .i32
    vecAddClamp := ← optionalStep p.prog "vec_add_clamp_step" 3 .i32
  }

private def requireStep (prog : TypedDeclProg) (sp : Span) (base : String)
    (nParams : Nat) (retTy : DeclTy) : Except Diag TypedStepDecl := do
  let some st := findTrainerStep prog base
    | throw { code := "E9140", span := sp,
              message := s!"ParAD trainer requires checked step '{base}' (import std/mind_trainer.Wrela)" }
  unless !st.snapshot && st.params.length == nParams &&
      st.params.all (fun (_, t) => t == .i32) && st.retTy == retTy do
    throw { code := "E9141", span := st.span,
            message := s!"ParAD trainer step '{st.name}' has incompatible pure-integer signature" }
  return st

private def resolveDeltaForwardSteps (p : ParProg) : Except Diag DeltaForwardSteps := do
  let step (base : String) (arity : Nat) := requireStep p.prog p.prog.span base arity .i32
  let shift (base : String) : Except Diag Nat := do
    let st ← step base 0
    match st.body with
    | .lit _ _ _ _ n =>
        if n < 32 then return n
        else throw { code := "E9141", span := st.span, message := s!"ParAD scale '{base}' must be below 32" }
    | _ =>
        throw { code := "E9141", span := st.span, message := s!"ParAD scale '{base}' must be a nonnegative literal" }
  return ⟨← shift "deltanet_episode_dot_shift", ← shift "deltanet_episode_write_shift",
          ← step "deltanet_episode_clear" 1, ← step "deltanet_episode_read" 1,
          ← step "deltanet_episode_error" 2, ← step "deltanet_episode_write" 2⟩

def resolveTrainerSteps (p : ParProg) : Except Diag TrainerSteps := do
  let sp := p.prog.span
  return {
    bpttForward := ← requireStep p.prog sp "bptt_step_forward" 4 .i32
    bpttActiveMask := ← requireStep p.prog sp "bptt_active_mask" 4 .i32
    huberLossVal := ← requireStep p.prog sp "huber_loss_val" 3 .i32
    huberLossGrad := ← requireStep p.prog sp "huber_loss_grad" 3 .i32
    bpttAdjoint := ← requireStep p.prog sp "bptt_step_adjoint" 6 (.fiber8 .i32)
    muonMomentum := ← requireStep p.prog sp "muon_momentum_step" 3 .i32
    muonNsCombine := ← requireStep p.prog sp "muon_ns_combine_q15" 2 .i32
    muonWeightUpdate := ← requireStep p.prog sp "muon_weight_update" 5 .i32
    exp2Nonpos := ← requireStep p.prog sp "exp2_nonpos_q15" 1 .i32
    negLog2 := ← requireStep p.prog sp "neg_log2_q12" 1 .i32
    ceLogitGrad := ← requireStep p.prog sp "ce_logit_grad_q11" 2 .i32
    byteChunkTrigger := ← requireStep p.prog sp "byte_chunk_trigger" 6 .i32
  }

/-! ## 2. Zero-Float Multi-Entry WGSL Emitter -/

private structure WgslState where
  stepIds : Std.HashMap String Nat := {}
  visiting : List String := []
  funcsRev : List String := []
  tmpCount : Nat := 0

private abbrev WgslM := StateT WgslState (Except Diag)

private def wErr {α} (sp : Span) (msg : String) : WgslM α :=
  throw { code := "E9142", span := sp, message := msg }

private def wFresh : WgslM String := do
  let s ← get
  set { s with tmpCount := s.tmpCount + 1 }
  return s!"t{s.tmpCount}"

private def isCheapWgslSel (s : String) : Bool :=
  s.length ≤ 40 && !(hasSubstr s "w_step_") && !(hasSubstr s "w_div_") &&
  !(hasSubstr s "w_mod_") && !(hasSubstr s "w_isqrt") && !(hasSubstr s "WrelaF8")

private structure WgslEnv where
  p : ParProg
  locals : List (String × String) := []

mutual
private def emitWgslExpr (env : WgslEnv) : Nat → TypedExpr → WgslM (String × String)
  | 0, e => wErr e.span "ParAD WGSL expression recursion limit exceeded"
  | f + 1, e => do
    match e with
    | .boolLit _ _ _ b => return ("", if b then "1u" else "0u")
    | .lit sp ty _ _ n =>
        if isHalfTy ty || ty == .i16 then return ("", halfLitU n)
        unless isWordTy ty do wErr sp "Expected 32-bit literal in ParAD step"
        return ("", u32Lit n)
    | .var sp _ _ _ name =>
        let some v := env.locals.lookup name | wErr sp s!"Unknown variable {name}"
        return ("", v)
    | .indexGet sp _ _ _ name _ _ =>
        wErr sp s!"ParAD training step cannot directly read field '{name}' (BlanketScope isolation)"
    | .unop _ ty _ _ .neg arg =>
        match arg with
        | .lit _ _ _ _ n =>
            if isHalfTy ty || ty == .i16 then return ("", halfLitU ((65536 - (n % 65536)) % 65536))
            else return ("", i32LitU (-(Int.ofNat n)))
        | _ =>
            let (c, a) ← emitWgslExpr env f arg
            let expr := s!"w_neg({a})"
            return (c, if isHalfTy ty || ty == .i16 then s!"w_sign16({expr})" else expr)
    | .unop _ _ _ _ .bitNot arg =>
        let (c, a) ← emitWgslExpr env f arg
        return (c, s!"({a}^4294967295u)")
    | .unop _ _ _ _ .not arg =>
        let (c, a) ← emitWgslExpr env f arg
        return (c, s!"select(0u,1u,{a}==0u)")
    | .unop sp _ _ _ .hold _ => wErr sp "ParAD step cannot read hold slots"
    | .unop sp _ _ _ .prev _ => wErr sp "ParAD step cannot read prev slots"
    | .binop sp _ _ _ op left right =>
        let (cl, a) ← emitWgslExpr env f left
        let (cr, b) ← emitWgslExpr env f right
        let bothConst := isConstWgsl a && isConstWgsl b
        if isHalfTy left.ty then
          let expr ← match op with
            | .add => pure (if bothConst then s!"w_sat16(w_add({a},{b}))" else s!"w_sat16({a}+{b})")
            | .sub => pure (if bothConst then s!"w_sat16(w_sub({a},{b}))" else s!"w_sat16({a}-{b})")
            | .mul | .mulSat =>
                unless left.ty == .q15 do wErr sp "Expected Q15 product"
                let prod := if bothConst then s!"w_mul({a},{b})" else s!"({a}*{b})"
                pure s!"w_sat16(bitcast<u32>(bitcast<i32>({prod})>>15u))"
            | .lt => pure s!"select(0u,1u,bitcast<i32>({a})<bitcast<i32>({b}))"
            | .le => pure s!"select(0u,1u,bitcast<i32>({a})<=bitcast<i32>({b}))"
            | .gt => pure s!"select(0u,1u,bitcast<i32>({a})>bitcast<i32>({b}))"
            | .ge => pure s!"select(0u,1u,bitcast<i32>({a})>=bitcast<i32>({b}))"
            | .eq => pure s!"select(0u,1u,{a}=={b})"
            | .ne => pure s!"select(0u,1u,{a}!={b})"
            | .bitAnd => pure s!"({a}&{b})"
            | .bitXor => pure s!"({a}^{b})"
            | .shr => pure s!"w_shr_h({a},{b})"
            | _ => wErr sp "Unsupported fixed-point operator"
          return (cl ++ cr, expr)
        let signed := left.ty == .i32
        let expr ← match op with
          | .add => pure (if bothConst then s!"w_add({a},{b})" else s!"({a}+{b})")
          | .sub => pure (if bothConst then s!"w_sub({a},{b})" else s!"({a}-{b})")
          | .mul => pure (if bothConst then s!"w_mul({a},{b})" else s!"({a}*{b})")
          | .div => pure (if signed then s!"w_div_s({a},{b})" else s!"w_div_u({a},{b})")
          | .mod => pure (if signed then s!"w_mod_s({a},{b})" else s!"w_mod_u({a},{b})")
          | .bitAnd | .and => pure s!"({a}&{b})"
          | .bitOr | .or => pure s!"({a}|{b})"
          | .bitXor => pure s!"({a}^{b})"
          | .eq => pure s!"select(0u,1u,{a}=={b})"
          | .ne => pure s!"select(0u,1u,{a}!={b})"
          | .lt => pure (if signed then s!"select(0u,1u,bitcast<i32>({a})<bitcast<i32>({b}))" else s!"select(0u,1u,{a}<{b})")
          | .le => pure (if signed then s!"select(0u,1u,bitcast<i32>({a})<=bitcast<i32>({b}))" else s!"select(0u,1u,{a}<={b})")
          | .gt => pure (if signed then s!"select(0u,1u,bitcast<i32>({a})>bitcast<i32>({b}))" else s!"select(0u,1u,{a}>{b})")
          | .ge => pure (if signed then s!"select(0u,1u,bitcast<i32>({a})>=bitcast<i32>({b}))" else s!"select(0u,1u,{a}>={b})")
          | .shl => pure (if right.ty == .i32 then s!"w_shl_s({a},{b})" else s!"({a}<<({b}&31u))")
          | .shr => pure (if signed then s!"w_shr_s({a},{b})" else s!"w_shr_u({a},{b})")
          | _ => wErr sp "Unsupported word operator in ParAD step"
        return (cl ++ cr, expr)
    | .letE sp _ _ _ name val body =>
        unless isValueTy val.ty do wErr sp "Unsupported let value type in ParAD step"
        let (cv, ev) ← emitWgslExpr env f val
        let v ← wFresh
        let (cb, eb) ← emitWgslExpr { env with locals := (name, v) :: env.locals } f body
        return (cv ++ s!"let {v}:{wgslValTy val.ty}={ev};\n" ++ cb, eb)
    | .ifE sp ty _ _ c a b =>
        unless isValueTy ty do wErr sp "Unsupported if result type in ParAD step"
        let (cc, ec) ← emitWgslExpr env f c
        let (ca, ea) ← emitWgslExpr env f a
        let (cb, eb) ← emitWgslExpr env f b
        if !isFiber8Ty ty && ca.isEmpty && cb.isEmpty && isCheapWgslSel ea && isCheapWgslSel eb then
          return (cc, s!"select({eb},{ea},{ec}!=0u)")
        else
          let v ← wFresh
          return (cc ++ s!"var {v}:{wgslValTy ty}={wgslZeroVal ty};\nif({ec}!=0u)\{\n{ca}{v}={ea};\n}else\{\n{cb}{v}={eb};\n}\n", v)
    | .matchE sp ty _ _ scrut arms =>
        unless isValueTy ty do wErr sp "Unsupported match result type in ParAD step"
        let (cs, es) ← emitWgslExpr env f scrut
        let ks ← wFresh
        let res ← wFresh
        let mut chain := ""
        let mut hasDefault := false
        for (pat, rhs) in arms do
          if hasDefault then continue
          let (cr, er) ← emitWgslExpr env f rhs
          match pat with
          | .wild =>
              let branch := s!"{cr}{res}={er};\n"
              chain := if chain.isEmpty then branch else chain ++ s!"else\{\n{branch}}\n"
              hasDefault := true
          | .lit n =>
              let limit := if scrut.ty == .i32 then 2^31 else if isHalfTy scrut.ty then 2^15 else 2^32
              if n < limit then
                let kw := if chain.isEmpty then "if" else "else if"
                chain := chain ++ s!"{kw}({ks}=={u32Lit n})\{\n{cr}{res}={er};\n}\n"
          | .boolLit b =>
              let kw := if chain.isEmpty then "if" else "else if"
              let cond := if b then s!"{ks}!=0u" else s!"{ks}==0u"
              chain := chain ++ s!"{kw}({cond})\{\n{cr}{res}={er};\n}\n"
          | _ => wErr sp "Only integer/bool/wildcard match arms supported"
        return (cs ++ s!"let {ks}:u32={es};\nvar {res}:{wgslValTy ty}={wgslZeroVal ty};\n" ++ chain, res)
    | .repeatE sp ty _ _ n name init body =>
        unless isValueTy ty do wErr sp "Unsupported repeat accumulator type"
        let (ci, ei) ← emitWgslExpr env f init
        if n == 0 then return (ci, ei)
        unless n ≤ 4096 do wErr sp "Repeat exceeds budget"
        let acc ← wFresh
        let lp ← wFresh
        let (cb, eb) ← emitWgslExpr { env with locals := (name, acc) :: env.locals } f body
        return (ci ++ s!"var {acc}:{wgslValTy ty}={ei};\nfor(var {lp}:u32=0u;{lp}<{n}u;{lp}={lp}+1u)\{\n{cb}{acc}={eb};\n}\n", acc)
    | .call _ .q15 _ _ "q15_raw" [x] =>
        let (c, a) ← emitWgslExpr env f x
        return (c, s!"w_sat16({a})")
    | .call _ .i16 _ _ "lo16" [x] | .call _ _ _ _ "to_fix16" [x] =>
        let (c, a) ← emitWgslExpr env f x
        return (c, s!"w_sign16({a})")
    | .call _ _ _ _ "to_i32" [x] | .call _ _ _ _ "to_u32" [x] => emitWgslExpr env f x
    | .call _ .i32 _ _ "abs" [x] =>
        let (c, a) ← emitWgslExpr env f x
        return (c, s!"w_abs({a})")
    | .call _ _ _ _ "isqrt" [x] =>
        let (c, a) ← emitWgslExpr env f x
        return (c, s!"w_int_root({a})")
    | .call sp ty _ _ "clamp" [x, lo, hi] =>
        unless isWordTy ty || isHalfTy ty do wErr sp "Expected numeric clamp"
        let (cx, ex) ← emitWgslExpr env f x
        let (cl, el) ← emitWgslExpr env f lo
        let (ch, eh) ← emitWgslExpr env f hi
        if ty == .u32 then return (cx ++ cl ++ ch, s!"max({el},min({ex},{eh}))")
        else return (cx ++ cl ++ ch, s!"bitcast<u32>(max(bitcast<i32>({el}),min(bitcast<i32>({ex}),bitcast<i32>({eh}))))")
    | .call sp (.fiber8 .i32) _ _ "pack8_i32" args =>
        unless args.length == 8 do wErr sp "pack8_i32 expects 8 args"
        let mut pre := ""; let mut elems := []
        for arg in args do
          let (ca, ea) ← emitWgslExpr env f arg
          if ca.isEmpty then elems := ea :: elems
          else
            let tmp ← wFresh
            pre := pre ++ ca ++ s!"let {tmp}:u32={ea};\n"
            elems := tmp :: elems
        return (pre, "WrelaF8(" ++ String.intercalate "," elems.reverse ++ ")")
    | .call sp .i32 _ _ "lane8_i32" [arg, .lit _ .i32 _ _ j] =>
        unless j < 8 && arg.ty == .fiber8 .i32 do wErr sp "lane8_i32 expects lane 0..7"
        let (ca, ea) ← emitWgslExpr env f arg
        if isPlainIdent ea then return (ca, s!"{ea}.e{j}")
        let tmp ← wFresh
        return (ca ++ s!"let {tmp}:WrelaF8={ea};\n", s!"{tmp}.e{j}")
    | .call sp ty _ _ name args =>
        if name == "min" || name == "max" then
          let [x, y] := args | wErr sp "Expected two arguments"
          let (cx, ex) ← emitWgslExpr env f x
          let (cy, ey) ← emitWgslExpr env f y
          let fn := if name == "min" then "min" else "max"
          if ty == .u32 then return (cx ++ cy, s!"{fn}({ex},{ey})")
          else return (cx ++ cy, s!"bitcast<u32>({fn}(bitcast<i32>({ex}),bitcast<i32>({ey})))")
        let some step := env.p.prog.steps.find? (·.name == name) | wErr sp s!"Unsupported call {name}"
        unless !step.snapshot && args.length == step.params.length && isValueTy step.retTy &&
            step.params.all (fun (_, pty) => isValueTy pty) do
          wErr sp s!"Unsupported step signature {name}"
        let mut pre := ""; let mut argExprs := []
        for (arg, (_, pty)) in args.zip step.params do
          let (ca, ea) ← emitWgslExpr env f arg
          if ca.isEmpty then argExprs := ea :: argExprs
          else
            let tmp ← wFresh
            pre := pre ++ ca ++ s!"let {tmp}:{wgslValTy pty}={ea};\n"
            argExprs := tmp :: argExprs
        let fnId ← ensureWgslStep env.p step f
        return (pre, s!"w_step_{fnId}(" ++ String.intercalate "," argExprs.reverse ++ ")")
    | e => wErr e.span "Unsupported expression in ParAD training step"

private def ensureWgslStep (p : ParProg) (step : TypedStepDecl) : Nat → WgslM Nat
  | 0 => wErr step.span "ParAD step recursion limit exceeded"
  | f + 1 => do
      if let some id := (← get).stepIds.get? step.name then return id
      if (← get).visiting.contains step.name then wErr step.span s!"Recursive step {step.name}"
      modify fun s => { s with visiting := step.name :: s.visiting }
      let savedTmp := (← get).tmpCount
      modify fun s => { s with tmpCount := 0 }
      let locals := step.params.zipIdx.map fun ((nm, _), i) => (nm, s!"p{i}")
      let (bodyCode, retExpr) ← emitWgslExpr { p, locals } f step.body
      let id := (← get).stepIds.size
      let paramDecls := step.params.zipIdx.map fun ((_, pty), i) => s!"p{i}:{wgslValTy pty}"
      let fnText :=
        s!"fn w_step_{id}(" ++ String.intercalate "," paramDecls ++ s!")->{wgslValTy step.retTy}\{\n" ++
        bodyCode ++ s!"return {retExpr};\n}\n"
      modify fun s => { s with
        stepIds := s.stepIds.insert step.name id
        visiting := s.visiting.filter (· != step.name)
        funcsRev := fnText :: s.funcsRev
        tmpCount := savedTmp }
      return id
end

private def wgslHeaderAndHelpers : String := r#"// Certified Zero-Float Wrela-Authored ParAD Batched GPU Sequence Trainer
// Emitted directly by WrelaBackends.ParADCode from checked .Wrela steps.
// Zero floats, zero atomics, 6 storage buffers (<= 8), 772 B workgroup SRAM (<= 16 KiB).

struct WrelaF8 { e0:u32, e1:u32, e2:u32, e3:u32, e4:u32, e5:u32, e6:u32, e7:u32 }
struct I64 { lo:u32, hi:i32 }
struct E8Cand {
  q0:i32, q1:i32, q2:i32, q3:i32, q4:i32, q5:i32, q6:i32, q7:i32,
  err:I64
}
struct E8Packed { w0:u32, w1:u32, sc:u32 }

struct TrainerCfg {
  out_dim: u32,
  in_dim: u32,
  batch_size: u32,
  seq_len: u32,
  a_q15: i32,
  b_q15: i32,
  huber_delta: i32,
  lr_q12: i32,
  beta_q12: i32,
  wd_shift: i32,
  max_abs_w: i32,
  loss_mode: u32,
}

@group(0) @binding(0) var<uniform> cfg: TrainerCfg;
@group(0) @binding(1) var<storage, read> seq_inputs: array<i32>;
@group(0) @binding(2) var<storage, read> seq_targets: array<i32>;
@group(0) @binding(3) var<storage, read_write> weights_opt: array<i32>;
@group(0) @binding(4) var<storage, read_write> bptt_scratch: array<i32>;
@group(0) @binding(5) var<storage, read_write> e8_codes: array<u32>;
@group(0) @binding(6) var<storage, read_write> e8_scales: array<u32>;

var<workgroup> tile_x: array<i32, 64>;
var<workgroup> tile_g: array<i32, 64>;
var<workgroup> tile_next: array<i32, 64>;
var<workgroup> tile_norm: u32;

fn w_neg(x:u32)->u32{return 0u-x;}
fn w_add(a:u32,b:u32)->u32{return a+b;}
fn w_sub(a:u32,b:u32)->u32{return a-b;}
fn w_mul(a:u32,b:u32)->u32{return a*b;}
fn w_sign16(x:u32)->u32{return bitcast<u32>((bitcast<i32>(x)<<16u)>>16u);}
fn w_sat16(x:u32)->u32{return bitcast<u32>(clamp(bitcast<i32>(x),-32768i,32767i));}
fn w_abs(x:u32)->u32{return select(x,0u-x,bitcast<i32>(x)<0i);}
fn w_div_s(a:u32,b:u32)->u32{
  if(b==0u){return 0u;}
  let l=bitcast<i32>(a)<0i;let n=select(a,a^4294967295u,l);
  let r=bitcast<i32>(b)<0i;let d=select(b,0u-b,r);
  let u=n/d;let s=select(u,u^4294967295u,l);
  return select(s,0u-s,r);
}
fn w_mod_s(a:u32,b:u32)->u32{if(b==0u){return 0u;}return a-b*w_div_s(a,b);}
fn w_div_u(a:u32,b:u32)->u32{if(b==0u){return 0u;}return a/b;}
fn w_mod_u(a:u32,b:u32)->u32{if(b==0u){return 0u;}return a-b*(a/b);}
fn w_shl_s(a:u32,b:u32)->u32{let m=select(b,0u-b,bitcast<i32>(b)<0i)&31u;return a<<m;}
fn w_shr_s(a:u32,b:u32)->u32{let m=select(b,0u-b,bitcast<i32>(b)<0i)&31u;return bitcast<u32>(bitcast<i32>(a)>>m);}
fn w_shr_u(a:u32,b:u32)->u32{let m=select(b,0u-b,bitcast<i32>(b)<0i)&31u;return a>>m;}
fn w_shr_h(a:u32,b:u32)->u32{let m=select(b,0u-b,bitcast<i32>(b)<0i)&15u;return bitcast<u32>(bitcast<i32>(a)>>m);}
fn w_int_root(x:u32)->u32{
  if(bitcast<i32>(x)<=0i){return 0u;}
  var r:u32=0u;
  for(var k:u32=0u;k<16u;k=k+1u){
    let bit=1u<<(15u-k);
    let cand=r|bit;
    if(cand*cand<=x){r=cand;}
  }
  return r;
}
fn w_div_trunc(a:i32,b:i32)->i32{
  if(b==0i){return 0i;}
  let i32_min=bitcast<i32>(2147483648u);
  if(a==i32_min && b==-1i){return i32_min;}
  return a/b;
}

fn i64_zero()->I64{return I64(0u,0i);}
fn i64_from_i32(v:i32)->I64{return I64(bitcast<u32>(v),v>>31u);}
fn i64_add(a:I64,b:I64)->I64{
  let lo=a.lo+b.lo;
  let carry=select(0i,1i,lo<a.lo);
  return I64(lo,a.hi+b.hi+carry);
}
fn i64_neg(a:I64)->I64{
  let nlo=(~a.lo)+1u;
  let carry=select(0i,1i,nlo==0u);
  return I64(nlo,(~a.hi)+carry);
}
fn i64_sub(a:I64,b:I64)->I64{return i64_add(a,i64_neg(b));}
fn i64_lt(a:I64,b:I64)->bool{
  if(a.hi!=b.hi){return a.hi<b.hi;}
  return a.lo<b.lo;
}
fn i64_le(a:I64,b:I64)->bool{
  if(a.hi!=b.hi){return a.hi<b.hi;}
  return a.lo<=b.lo;
}
fn u64_le(a:I64,b:I64)->bool{
  let ah=bitcast<u32>(a.hi);
  let bh=bitcast<u32>(b.hi);
  if(ah!=bh){return ah<bh;}
  return a.lo<=b.lo;
}
fn u64_mul_u32(a:u32,b:u32)->I64{
  let a0=a&65535u;let a1=a>>16u;
  let b0=b&65535u;let b1=b>>16u;
  let p00=a0*b0;let p01=a0*b1;let p10=a1*b0;let p11=a1*b1;
  let mid=(p00>>16u)+(p01&65535u)+(p10&65535u);
  let lo=(p00&65535u)|((mid&65535u)<<16u);
  let hi_u=p11+(p01>>16u)+(p10>>16u)+(mid>>16u);
  return I64(lo,bitcast<i32>(hi_u));
}
fn i64_mul_i32(a:i32,b:i32)->I64{
  let na=a<0i;let nb=b<0i;
  let ua=select(bitcast<u32>(a),(~bitcast<u32>(a))+1u,na);
  let ub=select(bitcast<u32>(b),(~bitcast<u32>(b))+1u,nb);
  let prod=u64_mul_u32(ua,ub);
  if(na!=nb){return i64_neg(prod);}
  return prod;
}
fn i64_shr_clamp(a:I64,s:u32,lo_lim:i32,hi_lim:i32)->i32{
  var slo:u32=a.lo;
  var shi:i32=a.hi;
  if(s>0u){
    slo=(a.lo>>s)|(bitcast<u32>(a.hi)<<(32u-s));
    shi=a.hi>>s;
  }
  let sgn=bitcast<i32>(slo)>>31u;
  if(shi==sgn){return clamp(bitcast<i32>(slo),lo_lim,hi_lim);}
  return select(hi_lim,lo_lim,shi<0i);
}
fn i64_div_u32_trunc(a:I64,d:u32,lim:i32)->i32{
  if(d==0u){return 0i;}
  let neg=a.hi<0i;
  var ua:I64=a;
  if(neg){ua=i64_neg(a);}
  var q:u32=0u;
  for(var k:u32=0u;k<31u;k=k+1u){
    let bit=1u<<(30u-k);
    let cand=q|bit;
    if(u64_le(u64_mul_u32(cand,d),ua)){q=cand;}
  }
  let sq=select(bitcast<i32>(q),0i-bitcast<i32>(q),neg);
  return clamp(sq,0i-lim,lim);
}
fn int_root64_bounded(sq_sum:I64)->u32{
  var r:u32=0u;
  for(var k:u32=0u;k<23u;k=k+1u){
    let bit=1u<<(22u-k);
    let cand=r|bit;
    if(u64_le(u64_mul_u32(cand,cand),sq_sum)){r=cand;}
  }
  return r;
}
fn norm_q15_entry(m:i32,norm:u32)->i32{
  if(norm==0u){return 0i;}
  let neg=m<0i;
  let um=select(bitcast<u32>(m),(~bitcast<u32>(m))+1u,neg);
  let num=u64_mul_u32(um,32768u);
  var q:u32=0u;
  for(var k:u32=0u;k<16u;k=k+1u){
    let bit=1u<<(15u-k);
    let cand=q|bit;
    if(u64_le(u64_mul_u32(cand,norm),num)){q=cand;}
  }
  let sq=select(bitcast<i32>(q),0i-bitcast<i32>(q),neg);
  return clamp(sq,-32768i,32767i);
}
fn u64_prob_q15(e_val:u32,sum_exp:u32)->u32{
  if(sum_exp==0u){return 1u;}
  let num=u64_mul_u32(e_val,32768u);
  var q:u32=0u;
  for(var k:u32=0u;k<16u;k=k+1u){
    let bit=1u<<(15u-k);
    let cand=q|bit;
    if(u64_le(u64_mul_u32(cand,sum_exp),num)){q=cand;}
  }
  return max(1u,min(q,32768u));
}
fn nearest_shifted_d8(t0:i32,t1:i32,t2:i32,t3:i32,t4:i32,t5:i32,t6:i32,t7:i32,odd:i32)->E8Cand{
  var tv:array<i32,8>=array<i32,8>(t0,t1,t2,t3,t4,t5,t6,t7);
  var qv:array<i32,8>;
  let lo=select(-120i,-119i,odd!=0i);
  let hi=select(120i,119i,odd!=0i);
  var sum:i32=0i;
  for(var i:u32=0u;i<8u;i=i+1u){
    let shifted=tv[i]-select(0i,256i,odd!=0i);
    let rh=select(w_div_trunc(shifted-256i,512i),w_div_trunc(shifted+256i,512i),shifted>=0i);
    let v=clamp(rh*2i+odd,lo,hi);
    qv[i]=v;
    sum=sum+v;
  }
  if((sum&3i)!=0i){
    var best_idx:u32=0u;
    var best_val:i32=qv[0];
    var best_delta:I64=I64(4294967295u,2147483647i);
    for(var i:u32=0u;i<8u;i=i+1u){
      let cdiff=qv[i]*256i-tv[i];
      let cerr=i64_mul_i32(cdiff,cdiff);
      for(var si:u32=0u;si<2u;si=si+1u){
        let step=select(-2i,2i,si==1u);
        let cand=qv[i]+step;
        if(cand>=lo && cand<=hi){
          let ndiff=cand*256i-tv[i];
          let nerr=i64_mul_i32(ndiff,ndiff);
          let delta=i64_sub(nerr,cerr);
          if(i64_lt(delta,best_delta)){
            best_delta=delta;
            best_idx=i;
            best_val=cand;
          }
        }
      }
    }
    qv[best_idx]=best_val;
  }
  var tot:I64=i64_zero();
  for(var i:u32=0u;i<8u;i=i+1u){
    let diff=qv[i]*256i-tv[i];
    tot=i64_add(tot,i64_mul_i32(diff,diff));
  }
  return E8Cand(qv[0],qv[1],qv[2],qv[3],qv[4],qv[5],qv[6],qv[7],tot);
}
fn quantize_e8_block_at(base_idx:u32)->E8Packed{
  var wv:array<i32,8>;
  var max_abs:i32=0i;
  for(var i:u32=0u;i<8u;i=i+1u){
    let w=clamp(weights_opt[base_idx+i],-32768i,32767i);
    wv[i]=w;
    let a=select(w,0i-w,w<0i);
    if(a>max_abs){max_abs=a;}
  }
  if(max_abs==0i){return E8Packed(0u,0u,0u);}
  let sc=clamp(w_div_trunc(max_abs*2i+117i,118i),1i,65535i);
  var tv:array<i32,8>;
  for(var i:u32=0u;i<8u;i=i+1u){
    tv[i]=w_div_trunc(wv[i]*512i,sc);
  }
  let ce=nearest_shifted_d8(tv[0],tv[1],tv[2],tv[3],tv[4],tv[5],tv[6],tv[7],0i);
  let co=nearest_shifted_d8(tv[0],tv[1],tv[2],tv[3],tv[4],tv[5],tv[6],tv[7],1i);
  var chosen:E8Cand=co;
  if(i64_le(ce.err,co.err)){chosen=ce;}
  let w0=(bitcast<u32>(chosen.q0)&255u)|((bitcast<u32>(chosen.q1)&255u)<<8u)|
         ((bitcast<u32>(chosen.q2)&255u)<<16u)|((bitcast<u32>(chosen.q3)&255u)<<24u);
  let w1=(bitcast<u32>(chosen.q4)&255u)|((bitcast<u32>(chosen.q5)&255u)<<8u)|
         ((bitcast<u32>(chosen.q6)&255u)<<16u)|((bitcast<u32>(chosen.q7)&255u)<<24u);
  return E8Packed(w0,w1,bitcast<u32>(sc)&65535u);
}
"#

private def wgslEntries (idFwd idMask idLoss idLossGrad idAdj idMom idNs idUpd idExp2 idNegLog2 idCeGrad : Nat) : String :=
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn bptt_fwd_bwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let total = cfg.batch_size * cfg.out_dim;\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let b = idx / cfg.out_dim;\n" ++
  s!"  let r = idx - b * cfg.out_dim;\n" ++
  s!"  let t_len = cfg.seq_len;\n" ++
  s!"  let d_out = cfg.out_dim;\n" ++
  s!"  let d_in = cfg.in_dim;\n" ++
  s!"  let bt_out = cfg.batch_size * t_len * d_out;\n" ++
  s!"  let dh_base = bt_out;\n" ++
  s!"  let loss_base = bt_out * 2u;\n" ++
  s!"  var h_prev: i32 = 0i;\n" ++
  s!"  var tape_lo: u32 = 0u;\n" ++
  s!"  var tape_hi: u32 = 0u;\n" ++
  s!"  var loss_acc: I64 = i64_zero();\n" ++
  s!"  let row_base = r * d_in;\n" ++
  s!"  for (var t: u32 = 0u; t < t_len; t = t + 1u) \{\n" ++
  s!"    let x_base = (b * t_len + t) * d_in;\n" ++
  s!"    var dot: I64 = i64_zero();\n" ++
  s!"    for (var c: u32 = 0u; c < d_in; c = c + 1u) \{\n" ++
  s!"      dot = i64_add(dot, i64_mul_i32(weights_opt[row_base + c], seq_inputs[x_base + c]));\n" ++
  s!"    }\n" ++
  s!"    let drv_q12 = i64_shr_clamp(dot, 10u, -32768i, 32767i);\n" ++
  s!"    let h_new = bitcast<i32>(w_step_{idFwd}(bitcast<u32>(h_prev), bitcast<u32>(drv_q12), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.b_q15)));\n" ++
  s!"    let act = w_step_{idMask}(bitcast<u32>(h_prev), bitcast<u32>(drv_q12), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.b_q15));\n" ++
  s!"    if (act != 0u) \{\n" ++
  s!"      if (t < 32u) \{ tape_lo = tape_lo | (1u << t); }\n" ++
  s!"      else if (t < 64u) \{ tape_hi = tape_hi | (1u << (t - 32u)); }\n" ++
  s!"    }\n" ++
  s!"    let h_idx = (b * t_len + t) * d_out + r;\n" ++
  s!"    bptt_scratch[h_idx] = h_new;\n" ++
  s!"    let tgt = seq_targets[h_idx];\n" ++
  s!"    let lv = bitcast<i32>(w_step_{idLoss}(bitcast<u32>(h_new), bitcast<u32>(tgt), bitcast<u32>(cfg.huber_delta)));\n" ++
  s!"    loss_acc = i64_add(loss_acc, i64_from_i32(lv));\n" ++
  s!"    h_prev = h_new;\n" ++
  s!"  }\n" ++
  s!"  bptt_scratch[loss_base + idx] = i64_shr_clamp(loss_acc, 0u, 0i, 2147483647i);\n" ++
  s!"  var dh_next: i32 = 0i;\n" ++
  s!"  for (var rev: u32 = 0u; rev < t_len; rev = rev + 1u) \{\n" ++
  s!"    let t = (t_len - 1u) - rev;\n" ++
  s!"    let h_idx = (b * t_len + t) * d_out + r;\n" ++
  s!"    let h_cur = bptt_scratch[h_idx];\n" ++
  s!"    var hp: i32 = 0i;\n" ++
  s!"    if (t > 0u) \{ hp = bptt_scratch[(b * t_len + (t - 1u)) * d_out + r]; }\n" ++
  s!"    let tgt = seq_targets[h_idx];\n" ++
  s!"    let d_loss = bitcast<i32>(w_step_{idLossGrad}(bitcast<u32>(h_cur), bitcast<u32>(tgt), bitcast<u32>(cfg.huber_delta)));\n" ++
  s!"    let dh_tot = clamp(dh_next + d_loss, -32768i, 32767i);\n" ++
  s!"    var act_bit: u32 = 0u;\n" ++
  s!"    if (t < 32u) \{ act_bit = (tape_lo >> t) & 1u; }\n" ++
  s!"    else if (t < 64u) \{ act_bit = (tape_hi >> (t - 32u)) & 1u; }\n" ++
  s!"    let adj = w_step_{idAdj}(bitcast<u32>(dh_tot), bitcast<u32>(hp), bitcast<u32>(h_cur), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.b_q15), act_bit);\n" ++
  s!"    bptt_scratch[dh_base + h_idx] = bitcast<i32>(adj.e1);\n" ++
  s!"    dh_next = bitcast<i32>(adj.e0);\n" ++
  s!"  }\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(8, 8, 1)\n" ++
  s!"fn grad_reduce_main(@builtin(global_invocation_id) gid: vec3<u32>) \{\n" ++
  s!"  let c = gid.x;\n" ++
  s!"  let r = gid.y;\n" ++
  s!"  if (r >= cfg.out_dim || c >= cfg.in_dim) \{ return; }\n" ++
  s!"  let d_out = cfg.out_dim;\n" ++
  s!"  let d_in = cfg.in_dim;\n" ++
  s!"  let bt = cfg.batch_size * cfg.seq_len;\n" ++
  s!"  let dh_base = bt * d_out;\n" ++
  s!"  let grad_base = 2u * d_out * d_in;\n" ++
  s!"  var acc: I64 = i64_zero();\n" ++
  s!"  for (var s: u32 = 0u; s < bt; s = s + 1u) \{\n" ++
  s!"    let d_drv = bptt_scratch[dh_base + s * d_out + r];\n" ++
  s!"    let x_val = seq_inputs[s * d_in + c];\n" ++
  s!"    acc = i64_add(acc, i64_mul_i32(d_drv, x_val));\n" ++
  s!"  }\n" ++
  s!"  weights_opt[grad_base + r * d_in + c] = i64_shr_clamp(acc, 12u, -524288i, 524287i);\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(8, 8, 1)\n" ++
  s!"fn muon_ortho_update_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let d_out = cfg.out_dim;\n" ++
  s!"  let d_in = cfg.in_dim;\n" ++
  s!"  let n_w = d_out * d_in;\n" ++
  s!"  let r = wgid.y * 8u + lid.y;\n" ++
  s!"  let c = wgid.x * 8u + lid.x;\n" ++
  s!"  let tid = lid.y * 8u + lid.x;\n" ++
  s!"  let in_bounds = (r < d_out) && (c < d_in);\n" ++
  s!"  var m_new: i32 = 0i;\n" ++
  s!"  if (in_bounds) \{\n" ++
  s!"    let w_idx = r * d_in + c;\n" ++
  s!"    let m_old = weights_opt[n_w + w_idx];\n" ++
  s!"    let g_val = weights_opt[2u * n_w + w_idx];\n" ++
  s!"    m_new = bitcast<i32>(w_step_{idMom}(bitcast<u32>(m_old), bitcast<u32>(g_val), bitcast<u32>(cfg.beta_q12)));\n" ++
  s!"    weights_opt[n_w + w_idx] = m_new;\n" ++
  s!"  }\n" ++
  s!"  tile_x[tid] = m_new;\n" ++
  s!"  workgroupBarrier();\n" ++
  s!"  if (tid == 0u) \{\n" ++
  s!"    var sq: I64 = i64_zero();\n" ++
  s!"    for (var i: u32 = 0u; i < 64u; i = i + 1u) \{\n" ++
  s!"      let v = tile_x[i];\n" ++
  s!"      sq = i64_add(sq, i64_mul_i32(v, v));\n" ++
  s!"    }\n" ++
  s!"    tile_norm = int_root64_bounded(sq);\n" ++
  s!"  }\n" ++
  s!"  workgroupBarrier();\n" ++
  s!"  tile_x[tid] = norm_q15_entry(tile_x[tid], tile_norm);\n" ++
  s!"  workgroupBarrier();\n" ++
  s!"  for (var it: u32 = 0u; it < 3u; it = it + 1u) \{\n" ++
  s!"    var g_acc: I64 = i64_zero();\n" ++
  s!"    for (var k: u32 = 0u; k < 8u; k = k + 1u) \{\n" ++
  s!"      g_acc = i64_add(g_acc, i64_mul_i32(tile_x[k * 8u + lid.y], tile_x[k * 8u + lid.x]));\n" ++
  s!"    }\n" ++
  s!"    tile_g[tid] = i64_shr_clamp(g_acc, 15u, -65536i, 65536i);\n" ++
  s!"    workgroupBarrier();\n" ++
  s!"    var xg_acc: I64 = i64_zero();\n" ++
  s!"    for (var k: u32 = 0u; k < 8u; k = k + 1u) \{\n" ++
  s!"      xg_acc = i64_add(xg_acc, i64_mul_i32(tile_x[lid.y * 8u + k], tile_g[k * 8u + lid.x]));\n" ++
  s!"    }\n" ++
  s!"    let xg_q15 = i64_shr_clamp(xg_acc, 15u, -65536i, 65536i);\n" ++
  s!"    tile_next[tid] = bitcast<i32>(w_step_{idNs}(bitcast<u32>(tile_x[tid]), bitcast<u32>(xg_q15)));\n" ++
  s!"    workgroupBarrier();\n" ++
  s!"    tile_x[tid] = tile_next[tid];\n" ++
  s!"    workgroupBarrier();\n" ++
  s!"  }\n" ++
  s!"  if (in_bounds) \{\n" ++
  s!"    let w_idx = r * d_in + c;\n" ++
  s!"    let w_old = weights_opt[w_idx];\n" ++
  s!"    let w_new = bitcast<i32>(w_step_{idUpd}(bitcast<u32>(w_old), bitcast<u32>(tile_x[tid]), bitcast<u32>(cfg.lr_q12), bitcast<u32>(cfg.wd_shift), bitcast<u32>(cfg.max_abs_w)));\n" ++
  s!"    weights_opt[w_idx] = w_new;\n" ++
  s!"  }\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn e8_requant_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let total_pairs = (cfg.out_dim * cfg.in_dim) / 16u;\n" ++
  s!"  let pair_idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (pair_idx >= total_pairs) \{ return; }\n" ++
  s!"  let blk0 = pair_idx * 2u;\n" ++
  s!"  let blk1 = blk0 + 1u;\n" ++
  s!"  let p0 = quantize_e8_block_at(blk0 * 8u);\n" ++
  s!"  let p1 = quantize_e8_block_at(blk1 * 8u);\n" ++
  s!"  e8_codes[blk0 * 2u] = p0.w0;\n" ++
  s!"  e8_codes[blk0 * 2u + 1u] = p0.w1;\n" ++
  s!"  e8_codes[blk1 * 2u] = p1.w0;\n" ++
  s!"  e8_codes[blk1 * 2u + 1u] = p1.w1;\n" ++
  s!"  e8_scales[pair_idx] = p0.sc | (p1.sc << 16u);\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn bptt_ce_fwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let total = cfg.batch_size * cfg.out_dim;\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let b = idx / cfg.out_dim;\n" ++
  s!"  let r = idx - b * cfg.out_dim;\n" ++
  s!"  let t_len = cfg.seq_len;\n" ++
  s!"  let d_out = cfg.out_dim;\n" ++
  s!"  let d_in = cfg.in_dim;\n" ++
  s!"  let bt = cfg.batch_size * t_len;\n" ++
  s!"  let bt_out = bt * d_out;\n" ++
  s!"  let tape_base = bt_out * 2u + bt * 2u;\n" ++
  s!"  var h_prev: i32 = 0i;\n" ++
  s!"  var tape_lo: u32 = 0u;\n" ++
  s!"  var tape_hi: u32 = 0u;\n" ++
  s!"  let row_base = r * d_in;\n" ++
  s!"  for (var t: u32 = 0u; t < t_len; t = t + 1u) \{\n" ++
  s!"    let x_base = (b * t_len + t) * d_in;\n" ++
  s!"    var dot: I64 = i64_zero();\n" ++
  s!"    for (var c: u32 = 0u; c < d_in; c = c + 1u) \{\n" ++
  s!"      dot = i64_add(dot, i64_mul_i32(weights_opt[row_base + c], seq_inputs[x_base + c]));\n" ++
  s!"    }\n" ++
  s!"    let drv_q12 = i64_shr_clamp(dot, 10u, -32768i, 32767i);\n" ++
  s!"    let h_new = bitcast<i32>(w_step_{idFwd}(bitcast<u32>(h_prev), bitcast<u32>(drv_q12), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.b_q15)));\n" ++
  s!"    let act = w_step_{idMask}(bitcast<u32>(h_prev), bitcast<u32>(drv_q12), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.b_q15));\n" ++
  s!"    if (act != 0u) \{\n" ++
  s!"      if (t < 32u) \{ tape_lo = tape_lo | (1u << t); }\n" ++
  s!"      else if (t < 64u) \{ tape_hi = tape_hi | (1u << (t - 32u)); }\n" ++
  s!"    }\n" ++
  s!"    let h_idx = (b * t_len + t) * d_out + r;\n" ++
  s!"    bptt_scratch[h_idx] = h_new;\n" ++
  s!"    h_prev = h_new;\n" ++
  s!"  }\n" ++
  s!"  bptt_scratch[tape_base + idx * 2u] = bitcast<i32>(tape_lo);\n" ++
  s!"  bptt_scratch[tape_base + idx * 2u + 1u] = bitcast<i32>(tape_hi);\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn softmax_ce_256_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let bt = cfg.batch_size * cfg.seq_len;\n" ++
  s!"  let bt_idx = wgid.y * num_wg.x + wgid.x;\n" ++
  s!"  let lane = lid.x;\n" ++
  s!"  let d_out = cfg.out_dim;\n" ++
  s!"  let bt_out = bt * d_out;\n" ++
  s!"  let dh_base = bt_out;\n" ++
  s!"  let loss_base = bt_out * 2u;\n" ++
  s!"  let valid_wg = bt_idx < bt;\n" ++
  s!"  var local_max: i32 = -2147483647i;\n" ++
  s!"  var local_z: array<i32, 4> = array<i32, 4>(0i, 0i, 0i, 0i);\n" ++
  s!"  if (valid_wg) \{\n" ++
  s!"    for (var k: u32 = 0u; k < 4u; k = k + 1u) \{\n" ++
  s!"      let r = lane + k * 64u;\n" ++
  s!"      if (r < d_out) \{\n" ++
  s!"        let z = bptt_scratch[bt_idx * d_out + r];\n" ++
  s!"        local_z[k] = z;\n" ++
  s!"        if (z > local_max) \{ local_max = z; }\n" ++
  s!"      }\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"  tile_x[lane] = local_max;\n" ++
  s!"  workgroupBarrier();\n" ++
  s!"  for (var s: u32 = 32u; s > 0u; s = s >> 1u) \{\n" ++
  s!"    if (lane < s) \{\n" ++
  s!"      let o = tile_x[lane + s];\n" ++
  s!"      if (o > tile_x[lane]) \{ tile_x[lane] = o; }\n" ++
  s!"    }\n" ++
  s!"    workgroupBarrier();\n" ++
  s!"  }\n" ++
  s!"  let max_z = tile_x[0];\n" ++
  s!"  var local_e: array<u32, 4> = array<u32, 4>(0u, 0u, 0u, 0u);\n" ++
  s!"  var sum_lane: u32 = 0u;\n" ++
  s!"  if (valid_wg) \{\n" ++
  s!"    for (var k: u32 = 0u; k < 4u; k = k + 1u) \{\n" ++
  s!"      let r = lane + k * 64u;\n" ++
  s!"      if (r < d_out) \{\n" ++
  s!"        let dz = clamp(local_z[k] - max_z, -65536i, 0i);\n" ++
  s!"        let dz_log2 = (dz * 5909i) >> 12u;\n" ++
  s!"        let ev = w_step_{idExp2}(bitcast<u32>(dz_log2));\n" ++
  s!"        local_e[k] = ev;\n" ++
  s!"        sum_lane = sum_lane + ev;\n" ++
  s!"      }\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"  tile_g[lane] = bitcast<i32>(sum_lane);\n" ++
  s!"  workgroupBarrier();\n" ++
  s!"  for (var s: u32 = 32u; s > 0u; s = s >> 1u) \{\n" ++
  s!"    if (lane < s) \{\n" ++
  s!"      tile_g[lane] = bitcast<i32>(bitcast<u32>(tile_g[lane]) + bitcast<u32>(tile_g[lane + s]));\n" ++
  s!"    }\n" ++
  s!"    workgroupBarrier();\n" ++
  s!"  }\n" ++
  s!"  let sum_exp = max(1u, bitcast<u32>(tile_g[0]));\n" ++
  s!"  if (valid_wg) \{\n" ++
  s!"    let tgt_raw = seq_targets[bt_idx];\n" ++
  s!"    let tgt = u32(clamp(tgt_raw, 0i, i32(d_out) - 1i));\n" ++
  s!"    for (var k: u32 = 0u; k < 4u; k = k + 1u) \{\n" ++
  s!"      let r = lane + k * 64u;\n" ++
  s!"      if (r < d_out) \{\n" ++
  s!"        let p_q15 = u64_prob_q15(local_e[k], sum_exp);\n" ++
  s!"        let is_tgt = select(0u, 1u, r == tgt);\n" ++
  s!"        let d_logit = bitcast<i32>(w_step_{idCeGrad}(p_q15, is_tgt));\n" ++
  s!"        bptt_scratch[dh_base + bt_idx * d_out + r] = d_logit;\n" ++
  s!"        if (r == tgt) \{\n" ++
  s!"          let ce_q12 = bitcast<i32>(w_step_{idNegLog2}(p_q15));\n" ++
  s!"          bptt_scratch[loss_base + bt_idx] = ce_q12;\n" ++
  s!"          bptt_scratch[loss_base + bt + bt_idx] = select(0i, 1i, ce_q12 >= cfg.huber_delta);\n" ++
  s!"        }\n" ++
  s!"      }\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn bptt_ce_bwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let total = cfg.batch_size * cfg.out_dim;\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let b = idx / cfg.out_dim;\n" ++
  s!"  let r = idx - b * cfg.out_dim;\n" ++
  s!"  let t_len = cfg.seq_len;\n" ++
  s!"  let d_out = cfg.out_dim;\n" ++
  s!"  let bt = cfg.batch_size * t_len;\n" ++
  s!"  let bt_out = bt * d_out;\n" ++
  s!"  let dh_base = bt_out;\n" ++
  s!"  let tape_base = bt_out * 2u + bt * 2u;\n" ++
  s!"  let tape_lo = bitcast<u32>(bptt_scratch[tape_base + idx * 2u]);\n" ++
  s!"  let tape_hi = bitcast<u32>(bptt_scratch[tape_base + idx * 2u + 1u]);\n" ++
  s!"  var dh_next: i32 = 0i;\n" ++
  s!"  for (var rev: u32 = 0u; rev < t_len; rev = rev + 1u) \{\n" ++
  s!"    let t = (t_len - 1u) - rev;\n" ++
  s!"    let h_idx = (b * t_len + t) * d_out + r;\n" ++
  s!"    let h_cur = bptt_scratch[h_idx];\n" ++
  s!"    var hp: i32 = 0i;\n" ++
  s!"    if (t > 0u) \{ hp = bptt_scratch[(b * t_len + (t - 1u)) * d_out + r]; }\n" ++
  s!"    let d_loss = bptt_scratch[dh_base + h_idx];\n" ++
  s!"    let dh_tot = clamp(dh_next + d_loss, -32768i, 32767i);\n" ++
  s!"    var act_bit: u32 = 0u;\n" ++
  s!"    if (t < 32u) \{ act_bit = (tape_lo >> t) & 1u; }\n" ++
  s!"    else if (t < 64u) \{ act_bit = (tape_hi >> (t - 32u)) & 1u; }\n" ++
  s!"    let adj = w_step_{idAdj}(bitcast<u32>(dh_tot), bitcast<u32>(hp), bitcast<u32>(h_cur), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.b_q15), act_bit);\n" ++
  s!"    bptt_scratch[dh_base + h_idx] = bitcast<i32>(adj.e1);\n" ++
  s!"    dh_next = bitcast<i32>(adj.e0);\n" ++
  s!"  }\n" ++
  s!"}\n"

private def wgslExtendedEntries (idBf idLyap idBias idDense idRmsScale idRmsBwd idSwiglu idMoeGate idBoltz : Nat) : String :=
  s!"\n@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn benna_fusi_reconcile_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let n = cfg.out_dim;\n" ++
  s!"  if (idx >= n) \{ return; }\n" ++
  s!"  let u0 = bptt_scratch[idx];\n" ++
  s!"  let u1 = bptt_scratch[n + idx];\n" ++
  s!"  let u2 = bptt_scratch[2u * n + idx];\n" ++
  s!"  let u3 = bptt_scratch[3u * n + idx];\n" ++
  s!"  let rp = bitcast<u32>(bptt_scratch[4u * n + idx]);\n" ++
  s!"  let r0 = bitcast<i32>(rp << 24u) >> 24u;\n" ++
  s!"  let r1 = bitcast<i32>(rp << 16u) >> 24u;\n" ++
  s!"  let r2 = bitcast<i32>(rp << 8u) >> 24u;\n" ++
  s!"  let delta_raw = weights_opt[idx] - u0;\n" ++
  s!"  let res = w_step_{idBf}(bitcast<u32>(u0), bitcast<u32>(u1), bitcast<u32>(u2), bitcast<u32>(u3), bitcast<u32>(r0), bitcast<u32>(r1), bitcast<u32>(r2), bitcast<u32>(delta_raw), bitcast<u32>(cfg.huber_delta), bitcast<u32>(cfg.max_abs_w), cfg.loss_mode);\n" ++
  s!"  bptt_scratch[idx] = bitcast<i32>(res.e0);\n" ++
  s!"  bptt_scratch[n + idx] = bitcast<i32>(res.e1);\n" ++
  s!"  bptt_scratch[2u * n + idx] = bitcast<i32>(res.e2);\n" ++
  s!"  bptt_scratch[3u * n + idx] = bitcast<i32>(res.e3);\n" ++
  s!"  let nrp = (res.e4 & 255u) | ((res.e5 & 255u) << 8u) | ((res.e6 & 255u) << 16u);\n" ++
  s!"  bptt_scratch[4u * n + idx] = bitcast<i32>(nrp);\n" ++
  s!"  weights_opt[idx] = bitcast<i32>(res.e0);\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn benna_fusi_momentum_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let n = cfg.out_dim;\n" ++
  s!"  if (idx >= n) \{ return; }\n" ++
  s!"  let u0 = bptt_scratch[idx];\n" ++
  s!"  let u1 = bptt_scratch[n + idx];\n" ++
  s!"  let u2 = bptt_scratch[2u * n + idx];\n" ++
  s!"  let u3 = bptt_scratch[3u * n + idx];\n" ++
  s!"  let rp = bitcast<u32>(bptt_scratch[4u * n + idx]);\n" ++
  s!"  let r0 = bitcast<i32>(rp << 24u) >> 24u;\n" ++
  s!"  let r1 = bitcast<i32>(rp << 16u) >> 24u;\n" ++
  s!"  let r2 = bitcast<i32>(rp << 8u) >> 24u;\n" ++
  s!"  let m_prev = weights_opt[n + idx];\n" ++
  s!"  let g_val = weights_opt[2u * n + idx];\n" ++
  s!"  let lm = w_step_{idLyap}(bitcast<u32>(u0), bitcast<u32>(m_prev), bitcast<u32>(g_val), bitcast<u32>(cfg.lr_q12), cfg.in_dim, bitcast<u32>(cfg.wd_shift), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.max_abs_w));\n" ++
  s!"  weights_opt[n + idx] = bitcast<i32>(lm.e0);\n" ++
  s!"  let res = w_step_{idBf}(bitcast<u32>(u0), bitcast<u32>(u1), bitcast<u32>(u2), bitcast<u32>(u3), bitcast<u32>(r0), bitcast<u32>(r1), bitcast<u32>(r2), lm.e1, bitcast<u32>(cfg.huber_delta), bitcast<u32>(cfg.max_abs_w), 1u);\n" ++
  s!"  bptt_scratch[idx] = bitcast<i32>(res.e0);\n" ++
  s!"  bptt_scratch[n + idx] = bitcast<i32>(res.e1);\n" ++
  s!"  bptt_scratch[2u * n + idx] = bitcast<i32>(res.e2);\n" ++
  s!"  bptt_scratch[3u * n + idx] = bitcast<i32>(res.e3);\n" ++
  s!"  let nrp = (res.e4 & 255u) | ((res.e5 & 255u) << 8u) | ((res.e6 & 255u) << 16u);\n" ++
  s!"  bptt_scratch[4u * n + idx] = bitcast<i32>(nrp);\n" ++
  s!"  weights_opt[idx] = bitcast<i32>(res.e0);\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn add_byte_bias_256_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (idx >= cfg.out_dim) \{ return; }\n" ++
  s!"  let b = seq_inputs[idx & 255u];\n" ++
  s!"  bptt_scratch[idx] = bitcast<i32>(w_step_{idBias}(bitcast<u32>(bptt_scratch[idx]), bitcast<u32>(b)));\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(8, 8, 1)\n" ++
  s!"fn dense_q12_fwd_main(@builtin(global_invocation_id) gid: vec3<u32>) \{\n" ++
  s!"  let r = gid.x;\n" ++
  s!"  let t = gid.y;\n" ++
  s!"  if (r >= cfg.out_dim || t >= cfg.batch_size) \{ return; }\n" ++
  s!"  let k_dim = cfg.in_dim;\n" ++
  s!"  let w_base = r * k_dim;\n" ++
  s!"  let x_base = t * k_dim;\n" ++
  s!"  var acc: I64 = i64_zero();\n" ++
  s!"  for (var k: u32 = 0u; k < k_dim; k = k + 1u) \{\n" ++
  s!"    acc = i64_add(acc, i64_mul_i32(seq_inputs[w_base + k], seq_targets[x_base + k]));\n" ++
  s!"  }\n" ++
  s!"  let lim = max(1i, cfg.max_abs_w);\n" ++
  s!"  let pre_lim = max(65536i, lim);\n" ++
  s!"  let sh = min(cfg.seq_len, 30u);\n" ++
  s!"  var shifted = i64_shr_clamp(acc, sh, 0i - pre_lim, pre_lim);\n" ++
  s!"  if (cfg.beta_q12 > 0i) \{\n" ++
  s!"    shifted = i64_shr_clamp(i64_mul_i32(shifted, cfg.beta_q12), 12u, 0i - pre_lim, pre_lim);\n" ++
  s!"  }\n" ++
  s!"  var b_val: i32 = 0i;\n" ++
  s!"  if (cfg.loss_mode != 0u) \{ b_val = weights_opt[r]; }\n" ++
  s!"  bptt_scratch[t * cfg.out_dim + r] = bitcast<i32>(w_step_{idDense}(bitcast<u32>(shifted), bitcast<u32>(b_val), bitcast<u32>(lim)));\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(8, 8, 1)\n" ++
  s!"fn dense_q12_bwd_in_main(@builtin(global_invocation_id) gid: vec3<u32>) \{\n" ++
  s!"  let c = gid.x;\n" ++
  s!"  let t = gid.y;\n" ++
  s!"  if (c >= cfg.in_dim || t >= cfg.batch_size) \{ return; }\n" ++
  s!"  let m_dim = cfg.out_dim;\n" ++
  s!"  let k_dim = cfg.in_dim;\n" ++
  s!"  let dy_base = t * m_dim;\n" ++
  s!"  var acc: I64 = i64_zero();\n" ++
  s!"  for (var r: u32 = 0u; r < m_dim; r = r + 1u) \{\n" ++
  s!"    acc = i64_add(acc, i64_mul_i32(seq_inputs[r * k_dim + c], seq_targets[dy_base + r]));\n" ++
  s!"  }\n" ++
  s!"  let lim = max(1i, cfg.max_abs_w);\n" ++
  s!"  let pre_lim = max(65536i, lim);\n" ++
  s!"  let sh = min(cfg.seq_len, 30u);\n" ++
  s!"  var shifted = i64_shr_clamp(acc, sh, 0i - pre_lim, pre_lim);\n" ++
  s!"  if (cfg.beta_q12 > 0i) \{\n" ++
  s!"    shifted = i64_shr_clamp(i64_mul_i32(shifted, cfg.beta_q12), 12u, 0i - pre_lim, pre_lim);\n" ++
  s!"  }\n" ++
  s!"  bptt_scratch[t * k_dim + c] = bitcast<i32>(w_step_{idDense}(bitcast<u32>(shifted), 0u, bitcast<u32>(lim)));\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(8, 8, 1)\n" ++
  s!"fn dense_q12_outer_grad_main(@builtin(global_invocation_id) gid: vec3<u32>) \{\n" ++
  s!"  let c = gid.x;\n" ++
  s!"  let r = gid.y;\n" ++
  s!"  if (r >= cfg.out_dim || c >= cfg.in_dim) \{ return; }\n" ++
  s!"  let m_dim = cfg.out_dim;\n" ++
  s!"  let k_dim = cfg.in_dim;\n" ++
  s!"  let bt = cfg.batch_size;\n" ++
  s!"  var acc: I64 = i64_zero();\n" ++
  s!"  for (var t: u32 = 0u; t < bt; t = t + 1u) \{\n" ++
  s!"    acc = i64_add(acc, i64_mul_i32(seq_inputs[t * m_dim + r], seq_targets[t * k_dim + c]));\n" ++
  s!"  }\n" ++
  s!"  let lim = max(1i, cfg.max_abs_w);\n" ++
  s!"  let pre_lim = max(65536i, lim);\n" ++
  s!"  let sh = min(cfg.seq_len, 30u);\n" ++
  s!"  let shifted = i64_shr_clamp(acc, sh, 0i - pre_lim, pre_lim);\n" ++
  s!"  bptt_scratch[r * k_dim + c] = bitcast<i32>(w_step_{idDense}(bitcast<u32>(shifted), 0u, bitcast<u32>(lim)));\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn rms_norm_fwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let t = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (t >= cfg.batch_size) \{ return; }\n" ++
  s!"  let dim = max(1u, cfg.out_dim);\n" ++
  s!"  let base = t * dim;\n" ++
  s!"  var sq: I64 = i64_zero();\n" ++
  s!"  for (var i: u32 = 0u; i < dim; i = i + 1u) \{\n" ++
  s!"    let v = seq_inputs[base + i];\n" ++
  s!"    sq = i64_add(sq, i64_mul_i32(v, v));\n" ++
  s!"  }\n" ++
  s!"  let mean_sq = i64_div_u32_trunc(sq, dim, 2147483647i);\n" ++
  s!"  let inv_rms = bitcast<i32>(w_step_{idRmsScale}(bitcast<u32>(mean_sq), bitcast<u32>(cfg.huber_delta)));\n" ++
  s!"  weights_opt[t] = inv_rms;\n" ++
  s!"  for (var i: u32 = 0u; i < dim; i = i + 1u) \{\n" ++
  s!"    let prod = i64_mul_i32(seq_inputs[base + i], inv_rms);\n" ++
  s!"    bptt_scratch[base + i] = i64_shr_clamp(prod, 12u, -16384i, 16384i);\n" ++
  s!"  }\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn rms_norm_bwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let t = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (t >= cfg.batch_size) \{ return; }\n" ++
  s!"  let dim = max(1u, cfg.out_dim);\n" ++
  s!"  let base = t * dim;\n" ++
  s!"  let tr = max(1i, cfg.huber_delta);\n" ++
  s!"  var dot: I64 = i64_zero();\n" ++
  s!"  for (var i: u32 = 0u; i < dim; i = i + 1u) \{\n" ++
  s!"    dot = i64_add(dot, i64_mul_i32(seq_inputs[base + i], seq_targets[base + i]));\n" ++
  s!"  }\n" ++
  s!"  let tr_sq_shr12 = max(1u, (u32(tr) * u32(tr)) >> 12u);\n" ++
  s!"  let denom = max(1u, dim * tr_sq_shr12);\n" ++
  s!"  let dot_q12 = i64_div_u32_trunc(dot, denom, 65536i);\n" ++
  s!"  let inv_rms = weights_opt[t];\n" ++
  s!"  for (var i: u32 = 0u; i < dim; i = i + 1u) \{\n" ++
  s!"    bptt_scratch[base + i] = bitcast<i32>(w_step_{idRmsBwd}(bitcast<u32>(seq_inputs[base + i]), bitcast<u32>(seq_targets[base + i]), bitcast<u32>(inv_rms), bitcast<u32>(dot_q12), bitcast<u32>(tr)));\n" ++
  s!"  }\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn swiglu_fwd_bwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let total = cfg.out_dim;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let g_val = seq_inputs[idx];\n" ++
  s!"  let u_val = seq_targets[idx];\n" ++
  s!"  var dy: i32 = 0i;\n" ++
  s!"  if (cfg.loss_mode != 0u) \{ dy = weights_opt[idx]; }\n" ++
  s!"  let res = w_step_{idSwiglu}(bitcast<u32>(g_val), bitcast<u32>(u_val), bitcast<u32>(dy));\n" ++
  s!"  if (cfg.loss_mode == 0u) \{\n" ++
  s!"    bptt_scratch[idx] = bitcast<i32>(res.e0);\n" ++
  s!"  } else \{\n" ++
  s!"    bptt_scratch[idx] = bitcast<i32>(res.e1);\n" ++
  s!"    bptt_scratch[total + idx] = bitcast<i32>(res.e2);\n" ++
  s!"  }\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn sparse_moe_route_gate_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (idx >= cfg.out_dim) \{ return; }\n" ++
  s!"  bptt_scratch[idx] = bitcast<i32>(w_step_{idMoeGate}(bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.b_q15), bitcast<u32>(seq_inputs[idx])));\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn boltzmann_cdf_weights_main(@builtin(global_invocation_id) gid: vec3<u32>) \{\n" ++
  s!"  if (gid.x != 0u) \{ return; }\n" ++
  s!"  let k = clamp(cfg.out_dim, 1u, 16u);\n" ++
  s!"  var max_z: i32 = seq_inputs[0u];\n" ++
  s!"  for (var j: u32 = 1u; j < k; j = j + 1u) \{\n" ++
  s!"    max_z = max(max_z, seq_inputs[j]);\n" ++
  s!"  }\n" ++
  s!"  var sum_w: i32 = 0i;\n" ++
  s!"  for (var j: u32 = 0u; j < k; j = j + 1u) \{\n" ++
  s!"    let w = bitcast<i32>(w_step_{idBoltz}(bitcast<u32>(seq_inputs[j]), bitcast<u32>(max_z), bitcast<u32>(cfg.lr_q12)));\n" ++
  s!"    bptt_scratch[j] = w;\n" ++
  s!"    sum_w = sum_w + w;\n" ++
  s!"  }\n" ++
  s!"  bptt_scratch[k] = sum_w;\n" ++
  s!"}\n"

-- 32 output rows × 16 packed signed pairs, then 32 pre-clamp read dots.
private def deltaReadTapeWords : Nat := 544

private def wgslDeltaEpisodeFwd (delta : DeltaForwardIds) (tape : Bool := false) : String :=
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn {if tape then "deltanet_episode_read_tape_main" else "deltanet_episode_fwd_main"}(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let total = cfg.batch_size * 32u;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let b = idx / 32u;\n" ++
  s!"  let r = idx - b * 32u;\n" ++
  s!"  let t_len = cfg.seq_len;\n" ++
  s!"  let bt = cfg.batch_size * t_len;\n" ++
  (if tape then
    "  if (cfg.batch_size == 0u || cfg.batch_size > 4u || t_len == 0u || t_len > 154u) { return; }\n" ++
    "  if (bt * 96u > arrayLength(&seq_inputs) || bt > arrayLength(&seq_targets) ||\n" ++
    s!"      bt * {deltaReadTapeWords}u > arrayLength(&weights_opt) || bt * 32u > arrayLength(&bptt_scratch)) \{ return; }\n" ++
    s!"  if (u32(cfg.a_q15) != bt * 96u || u32(cfg.b_q15) != bt || u32(cfg.huber_delta) != bt * {deltaReadTapeWords}u ||\n" ++
    "      u32(cfg.lr_q12) != bt * 32u) { return; }\n"
    else "") ++
  s!"  var s_row: array<i32, 32>;\n" ++
  s!"  for (var c: u32 = 0u; c < 32u; c = c + 1u) \{ s_row[c] = 0i; }\n" ++
  s!"  for (var t: u32 = 0u; t < t_len; t = t + 1u) \{\n" ++
  s!"    let pos = b * t_len + t;\n" ++
  s!"    if (w_step_{delta.clear}(bitcast<u32>(seq_targets[pos])) != 0u) \{\n" ++
  s!"      for (var c: u32 = 0u; c < 32u; c = c + 1u) \{ s_row[c] = 0i; }\n" ++
  s!"    }\n" ++
  s!"    let q_base = pos * 32u;\n" ++
  s!"    let k_base = (bt + pos) * 32u;\n" ++
  s!"    let v_base = (2u * bt + pos) * 32u;\n" ++
  s!"    var r_acc: I64 = i64_zero();\n" ++
  s!"    for (var c: u32 = 0u; c < 32u; c = c + 1u) \{\n" ++
  s!"      r_acc = i64_add(r_acc, i64_mul_i32(s_row[c], seq_inputs[q_base + c]));\n" ++
  s!"    }\n" ++
  (if tape then
    s!"    let dot: i32 = i64_shr_clamp(r_acc, {delta.dotShift}u, -2147483647i-1i, 2147483647i);\n" ++
    s!"    let tape_base = pos * {deltaReadTapeWords}u;\n" ++
    "    weights_opt[tape_base + 512u + r] = dot;\n" ++
    s!"    for (var c: u32 = 0u; c < 16u; c = c + 1u) \{\n" ++
    "      let low = bitcast<u32>(s_row[2u * c]) & 65535u;\n" ++
    "      let high = bitcast<u32>(s_row[2u * c + 1u]) << 16u;\n" ++
    "      weights_opt[tape_base + r * 16u + c] = bitcast<i32>(low | high);\n" ++
    "    }\n"
    else "") ++
  (if tape then s!"    bptt_scratch[pos * 32u + r] = bitcast<i32>(w_step_{delta.read}(bitcast<u32>(dot)));\n"
    else s!"    bptt_scratch[pos * 32u + r] = bitcast<i32>(w_step_{delta.read}(bitcast<u32>(i64_shr_clamp(r_acc, {delta.dotShift}u, -2147483647i-1i, 2147483647i))));\n") ++
  s!"    var vh_acc: I64 = i64_zero();\n" ++
  s!"    for (var c: u32 = 0u; c < 32u; c = c + 1u) \{\n" ++
  s!"      vh_acc = i64_add(vh_acc, i64_mul_i32(s_row[c], seq_inputs[k_base + c]));\n" ++
  s!"    }\n" ++
  s!"    let err = bitcast<i32>(w_step_{delta.error}(bitcast<u32>(seq_inputs[v_base + r]), bitcast<u32>(i64_shr_clamp(vh_acc, {delta.dotShift}u, -2147483647i-1i, 2147483647i))));\n" ++
  s!"    for (var c: u32 = 0u; c < 32u; c = c + 1u) \{\n" ++
  s!"      let product = i64_mul_i32(err, seq_inputs[k_base + c]);\n" ++
  s!"      s_row[c] = bitcast<i32>(w_step_{delta.write}(bitcast<u32>(s_row[c]), bitcast<u32>(i64_shr_clamp(product, {delta.writeShift}u, -2147483647i-1i, 2147483647i))));\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"}\n\n"


/-- Same-row transpose. The tape contains the actual packed after-reset,
    pre-write state and raw integer read dots from that exact forward.
    This does not reverse the key/value write or carry across episodes. -/
private def wgslDeltaReadPull (delta : DeltaForwardIds) (gate : Nat) : String :=
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn deltanet_episode_read_pull_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n) \{\n" ++
  "  let b = cfg.batch_size; let t = cfg.seq_len;\n" ++
  "  if (b == 0u || b > 4u || t == 0u || t > 154u) { return; }\n" ++
  "  let bt = b * t;\n" ++
  "  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (idx >= bt * 32u || bt * {deltaReadTapeWords}u > arrayLength(&weights_opt) ||\n" ++
  "      bt * 32u > arrayLength(&seq_inputs) || bt * 32u > arrayLength(&bptt_scratch)) { return; }\n" ++
  s!"  if (u32(cfg.a_q15) != bt * 32u || cfg.b_q15 != 0i || u32(cfg.huber_delta) != bt * {deltaReadTapeWords}u ||\n" ++
  "      u32(cfg.lr_q12) != bt * 32u) { return; }\n" ++
  "  let pos = idx / 32u; let k = idx & 31u;\n" ++
  s!"  let tape = pos * {deltaReadTapeWords}u;\n" ++
  "  var accum: I64 = i64_zero();\n" ++
  "  for (var r = 0u; r < 32u; r = r + 1u) {\n" ++
  "    let pair = bitcast<u32>(weights_opt[tape + r * 16u + (k >> 1u)]);\n" ++
  "    let state = bitcast<i32>(pair << (16u - ((k & 1u) << 4u))) >> 16u;\n" ++
  s!"    let dy = bitcast<i32>(w_step_{gate}(bitcast<u32>(weights_opt[tape + 512u + r]), bitcast<u32>(seq_inputs[pos * 32u + r])));\n" ++
  "    accum = i64_add(accum, i64_mul_i32(state, dy));\n" ++
  "  }\n" ++
  s!"  bptt_scratch[idx] = i64_shr_clamp(accum, {delta.dotShift}u, -2147483647i-1i, 2147483647i);\n" ++
  "}\n\n"

private def wgslDeltaClipCredit (id : Nat) : String :=
  s!"@compute @workgroup_size(64, 1, 1)\nfn deltanet_clip_credit_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n) \{\n" ++
  "  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  "  let n = cfg.out_dim;\n" ++
  "  if (idx >= n || n > arrayLength(&seq_inputs) || n > arrayLength(&seq_targets) ||\n" ++
  "      n > arrayLength(&bptt_scratch)) { return; }\n" ++
  s!"  bptt_scratch[idx] = bitcast<i32>(w_step_{id}(bitcast<u32>(seq_inputs[idx]), bitcast<u32>(seq_targets[idx]), bitcast<u32>(cfg.max_abs_w)));\n" ++
  "}\n\n"

private def wgslM18Entries (idExp2 idNegLog2 idBf idMupMom idLyapBias idCeSal idS4Fwd idS4Bwd idAdjTgt idVecAdd : Nat) (delta : DeltaForwardIds) : String :=
  s!"\n@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn mup_benna_fusi_momentum_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let n = cfg.out_dim;\n" ++
  s!"  if (idx >= n) \{ return; }\n" ++
  s!"  let u0 = bptt_scratch[idx];\n" ++
  s!"  let u1 = bptt_scratch[n + idx];\n" ++
  s!"  let u2 = bptt_scratch[2u * n + idx];\n" ++
  s!"  let u3 = bptt_scratch[3u * n + idx];\n" ++
  s!"  let rp = bitcast<u32>(bptt_scratch[4u * n + idx]);\n" ++
  s!"  let r0 = bitcast<i32>(rp << 24u) >> 24u;\n" ++
  s!"  let r1 = bitcast<i32>(rp << 16u) >> 24u;\n" ++
  s!"  let r2 = bitcast<i32>(rp << 8u) >> 24u;\n" ++
  s!"  let m_prev = weights_opt[n + idx];\n" ++
  s!"  let g_val = weights_opt[2u * n + idx];\n" ++
  s!"  let lm = w_step_{idMupMom}(bitcast<u32>(u0), bitcast<u32>(m_prev), bitcast<u32>(g_val), bitcast<u32>(cfg.lr_q12), cfg.in_dim, cfg.batch_size, bitcast<u32>(cfg.wd_shift), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.max_abs_w));\n" ++
  s!"  weights_opt[n + idx] = bitcast<i32>(lm.e0);\n" ++
  s!"  let res = w_step_{idBf}(bitcast<u32>(u0), bitcast<u32>(u1), bitcast<u32>(u2), bitcast<u32>(u3), bitcast<u32>(r0), bitcast<u32>(r1), bitcast<u32>(r2), lm.e1, bitcast<u32>(cfg.huber_delta), bitcast<u32>(cfg.max_abs_w), cfg.loss_mode);\n" ++
  s!"  bptt_scratch[idx] = bitcast<i32>(res.e0);\n" ++
  s!"  bptt_scratch[n + idx] = bitcast<i32>(res.e1);\n" ++
  s!"  bptt_scratch[2u * n + idx] = bitcast<i32>(res.e2);\n" ++
  s!"  bptt_scratch[3u * n + idx] = bitcast<i32>(res.e3);\n" ++
  s!"  let nrp = (res.e4 & 255u) | ((res.e5 & 255u) << 8u) | ((res.e6 & 255u) << 16u);\n" ++
  s!"  bptt_scratch[4u * n + idx] = bitcast<i32>(nrp);\n" ++
  s!"  weights_opt[idx] = bitcast<i32>(res.e0);\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn softmax_ce_salient_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let bt = cfg.batch_size;\n" ++
  s!"  let bt_idx = wgid.y * num_wg.x + wgid.x;\n" ++
  s!"  let lane = lid.x;\n" ++
  s!"  let d_out = cfg.out_dim;\n" ++
  s!"  let valid_wg = bt_idx < bt;\n" ++
  s!"  var local_max: i32 = -2147483647i;\n" ++
  s!"  var local_z: array<i32, 4> = array<i32, 4>(0i, 0i, 0i, 0i);\n" ++
  s!"  if (valid_wg) \{\n" ++
  s!"    for (var k: u32 = 0u; k < 4u; k = k + 1u) \{\n" ++
  s!"      let r = lane + k * 64u;\n" ++
  s!"      if (r < d_out) \{\n" ++
  s!"        let z = seq_inputs[bt_idx * d_out + r];\n" ++
  s!"        local_z[k] = z;\n" ++
  s!"        if (z > local_max) \{ local_max = z; }\n" ++
  s!"      }\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"  tile_x[lane] = local_max;\n" ++
  s!"  workgroupBarrier();\n" ++
  s!"  for (var s: u32 = 32u; s > 0u; s = s >> 1u) \{\n" ++
  s!"    if (lane < s) \{\n" ++
  s!"      let o = tile_x[lane + s];\n" ++
  s!"      if (o > tile_x[lane]) \{ tile_x[lane] = o; }\n" ++
  s!"    }\n" ++
  s!"    workgroupBarrier();\n" ++
  s!"  }\n" ++
  s!"  let max_z = tile_x[0];\n" ++
  s!"  var local_e: array<u32, 4> = array<u32, 4>(0u, 0u, 0u, 0u);\n" ++
  s!"  var sum_lane: u32 = 0u;\n" ++
  s!"  if (valid_wg) \{\n" ++
  s!"    for (var k: u32 = 0u; k < 4u; k = k + 1u) \{\n" ++
  s!"      let r = lane + k * 64u;\n" ++
  s!"      if (r < d_out) \{\n" ++
  s!"        let dz = clamp(local_z[k] - max_z, -65536i, 0i);\n" ++
  s!"        let dz_log2 = (dz * 5909i) >> 12u;\n" ++
  s!"        let ev = w_step_{idExp2}(bitcast<u32>(dz_log2));\n" ++
  s!"        local_e[k] = ev;\n" ++
  s!"        sum_lane = sum_lane + ev;\n" ++
  s!"      }\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"  tile_g[lane] = bitcast<i32>(sum_lane);\n" ++
  s!"  workgroupBarrier();\n" ++
  s!"  for (var s: u32 = 32u; s > 0u; s = s >> 1u) \{\n" ++
  s!"    if (lane < s) \{\n" ++
  s!"      tile_g[lane] = bitcast<i32>(bitcast<u32>(tile_g[lane]) + bitcast<u32>(tile_g[lane + s]));\n" ++
  s!"    }\n" ++
  s!"    workgroupBarrier();\n" ++
  s!"  }\n" ++
  s!"  let sum_exp = max(1u, bitcast<u32>(tile_g[0]));\n" ++
  s!"  if (valid_wg) \{\n" ++
  s!"    let tok_meta = bitcast<u32>(seq_targets[bt_idx]);\n" ++
  s!"    let tgt = min(tok_meta & 255u, d_out - 1u);\n" ++
  s!"    let sal = (tok_meta >> 8u) & 1u;\n" ++
  s!"    for (var k: u32 = 0u; k < 4u; k = k + 1u) \{\n" ++
  s!"      let r = lane + k * 64u;\n" ++
  s!"      if (r < d_out) \{\n" ++
  s!"        let p_q15 = u64_prob_q15(local_e[k], sum_exp);\n" ++
  s!"        let is_tgt = select(0u, 1u, r == tgt);\n" ++
  s!"        let d_logit = bitcast<i32>(w_step_{idCeSal}(p_q15, is_tgt, sal));\n" ++
  s!"        bptt_scratch[bt_idx * d_out + r] = d_logit;\n" ++
  s!"        if (r == tgt) \{\n" ++
  s!"          weights_opt[bt_idx] = bitcast<i32>(w_step_{idNegLog2}(p_q15));\n" ++
  s!"        }\n" ++
  s!"      }\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn bias_lyapunov_update_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let r = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let dim = cfg.out_dim;\n" ++
  s!"  if (r >= dim) \{ return; }\n" ++
  s!"  let bt = cfg.batch_size;\n" ++
  s!"  let sh = min(cfg.seq_len, 15u);\n" ++
  s!"  var acc: I64 = i64_zero();\n" ++
  s!"  for (var t: u32 = 0u; t < bt; t = t + 1u) \{\n" ++
  s!"    let v = seq_inputs[t * dim + r] >> sh;\n" ++
  s!"    acc = i64_add(acc, i64_from_i32(v));\n" ++
  s!"  }\n" ++
  s!"  let g_sum = i64_shr_clamp(acc, 0u, -131071i, 131071i);\n" ++
  s!"  let b_old = weights_opt[r];\n" ++
  s!"  let b_new = bitcast<i32>(w_step_{idLyapBias}(bitcast<u32>(b_old), bitcast<u32>(g_sum), bt, bitcast<u32>(cfg.lr_q12), bitcast<u32>(cfg.wd_shift), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.max_abs_w)));\n" ++
  s!"  weights_opt[r] = b_new;\n" ++
  s!"  bptt_scratch[r] = b_new;\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn conv8_gather_fwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let b_sz = cfg.batch_size;\n" ++
  s!"  let t_len = max(1u, cfg.seq_len);\n" ++
  s!"  let total = b_sz * t_len * 128u;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let pos = idx / 128u;\n" ++
  s!"  let rem = idx - pos * 128u;\n" ++
  s!"  let lag = rem / 16u;\n" ++
  s!"  let d = rem - lag * 16u;\n" ++
  s!"  let t = pos % t_len;\n" ++
  s!"  var ok = t >= lag;\n" ++
  s!"  if (ok) \{\n" ++
  s!"    for (var k: u32 = 0u; k < lag; k = k + 1u) \{\n" ++
  s!"      if ((bitcast<u32>(seq_targets[pos - k]) & 256u) != 0u) \{ ok = false; }\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"  var out_v: i32 = 0i;\n" ++
  s!"  if (ok) \{\n" ++
  s!"    let b_lag = bitcast<u32>(seq_targets[pos - lag]) & 255u;\n" ++
  s!"    out_v = seq_inputs[(lag * 256u + b_lag) * 16u + d];\n" ++
  s!"  }\n" ++
  s!"  bptt_scratch[idx] = out_v;\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn conv8_scatter_update_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (idx >= 32768u) \{ return; }\n" ++
  s!"  let lag = idx / 4096u;\n" ++
  s!"  let rem = idx - lag * 4096u;\n" ++
  s!"  let b_val = rem / 16u;\n" ++
  s!"  let d = rem - b_val * 16u;\n" ++
  s!"  let b_sz = cfg.batch_size;\n" ++
  s!"  let t_len = max(1u, cfg.seq_len);\n" ++
  s!"  let bt = b_sz * t_len;\n" ++
  s!"  var acc: I64 = i64_zero();\n" ++
  s!"  for (var b: u32 = 0u; b < b_sz; b = b + 1u) \{\n" ++
  s!"    let b_base = b * t_len;\n" ++
  s!"    for (var t: u32 = lag; t < t_len; t = t + 1u) \{\n" ++
  s!"      let pos = b_base + t;\n" ++
  s!"      if ((bitcast<u32>(seq_targets[pos - lag]) & 255u) == b_val) \{\n" ++
  s!"        var ok = true;\n" ++
  s!"        for (var k: u32 = 0u; k < lag; k = k + 1u) \{\n" ++
  s!"          if ((bitcast<u32>(seq_targets[pos - k]) & 256u) != 0u) \{ ok = false; }\n" ++
  s!"        }\n" ++
  s!"        if (ok) \{\n" ++
  s!"          acc = i64_add(acc, i64_from_i32(seq_inputs[pos * 128u + lag * 16u + d]));\n" ++
  s!"        }\n" ++
  s!"      }\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"  let g_sum = i64_shr_clamp(acc, 0u, -131071i, 131071i);\n" ++
  s!"  let w_new = bitcast<i32>(w_step_{idLyapBias}(bitcast<u32>(weights_opt[idx]), bitcast<u32>(g_sum), bt, bitcast<u32>(cfg.lr_q12), bitcast<u32>(cfg.wd_shift), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.max_abs_w)));\n" ++
  s!"  weights_opt[idx] = w_new;\n" ++
  s!"  bptt_scratch[idx] = w_new;\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn embed_scatter_update_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let total = cfg.out_dim;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let df = max(1u, cfg.in_dim);\n" ++
  s!"  let bt = cfg.batch_size;\n" ++
  s!"  let r = idx / df;\n" ++
  s!"  let c = idx - r * df;\n" ++
  s!"  var acc: I64 = i64_zero();\n" ++
  s!"  for (var pos: u32 = 0u; pos < bt; pos = pos + 1u) \{\n" ++
  s!"    if ((bitcast<u32>(seq_targets[pos]) & 255u) == r) \{\n" ++
  s!"      acc = i64_add(acc, i64_from_i32(seq_inputs[pos * df + c]));\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"  let g_sum = i64_shr_clamp(acc, 0u, -131071i, 131071i);\n" ++
  s!"  let w_new = bitcast<i32>(w_step_{idLyapBias}(bitcast<u32>(weights_opt[idx]), bitcast<u32>(g_sum), bt, bitcast<u32>(cfg.lr_q12), bitcast<u32>(cfg.wd_shift), bitcast<u32>(cfg.a_q15), bitcast<u32>(cfg.max_abs_w)));\n" ++
  s!"  weights_opt[idx] = w_new;\n" ++
  s!"  bptt_scratch[idx] = w_new;\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn s4_fast_episode_fwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let df = max(1u, cfg.out_dim);\n" ++
  s!"  let total = cfg.batch_size * df;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let b = idx / df;\n" ++
  s!"  let c = idx - b * df;\n" ++
  s!"  let t_len = cfg.seq_len;\n" ++
  s!"  let a_q15 = weights_opt[c];\n" ++
  s!"  var h: i32 = 0i;\n" ++
  s!"  for (var t: u32 = 0u; t < t_len; t = t + 1u) \{\n" ++
  s!"    let pos = b * t_len + t;\n" ++
  s!"    let control = bitcast<u32>(seq_targets[pos]);\n" ++
  s!"    let rst = (control >> 8u) & 1u;\n" ++
  s!"    if ((control & 512u) != 0u) \{\n" ++
  s!"      if (rst != 0u) \{ h = 0i; }\n" ++
  s!"      bptt_scratch[pos * df + c] = 0i;\n" ++
  s!"    } else \{\n" ++
  s!"      h = bitcast<i32>(w_step_{idS4Fwd}(bitcast<u32>(h), bitcast<u32>(seq_inputs[pos * df + c]), bitcast<u32>(a_q15), rst));\n" ++
  s!"      bptt_scratch[pos * df + c] = h;\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn s4_fast_episode_bwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let df = max(1u, cfg.out_dim);\n" ++
  s!"  let total = cfg.batch_size * df;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let b = idx / df;\n" ++
  s!"  let c = idx - b * df;\n" ++
  s!"  let t_len = cfg.seq_len;\n" ++
  s!"  let bt_df = cfg.batch_size * t_len * df;\n" ++
  s!"  let a_q15 = weights_opt[c];\n" ++
  s!"  var dh: i32 = 0i;\n" ++
  s!"  for (var rev: u32 = 0u; rev < t_len; rev = rev + 1u) \{\n" ++
  s!"    let t = (t_len - 1u) - rev;\n" ++
  s!"    let pos = b * t_len + t;\n" ++
  s!"    let control = bitcast<u32>(seq_targets[pos]);\n" ++
  s!"    let rst = (control >> 8u) & 1u;\n" ++
  s!"    if ((control & 512u) != 0u) \{\n" ++
  s!"      if (rst != 0u) \{ dh = 0i; }\n" ++
  s!"      bptt_scratch[pos * df + c] = 0i;\n" ++
  s!"      bptt_scratch[bt_df + pos * df + c] = 0i;\n" ++
  s!"    } else \{\n" ++
  s!"      let res = w_step_{idS4Bwd}(bitcast<u32>(dh), bitcast<u32>(seq_inputs[pos * df + c]), bitcast<u32>(a_q15), rst);\n" ++
  s!"      bptt_scratch[pos * df + c] = bitcast<i32>(res.e1);\n" ++
  s!"      bptt_scratch[bt_df + pos * df + c] = bitcast<i32>(res.e2);\n" ++
  s!"      dh = bitcast<i32>(res.e0);\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"}\n\n" ++
  wgslDeltaEpisodeFwd delta ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn adjoint_target_shift_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (idx >= cfg.out_dim) \{ return; }\n" ++
  s!"  bptt_scratch[idx] = bitcast<i32>(w_step_{idAdjTgt}(bitcast<u32>(seq_inputs[idx]), bitcast<u32>(seq_targets[idx]), bitcast<u32>(cfg.wd_shift), bitcast<u32>(cfg.max_abs_w)));\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn vec_add_clamp_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  if (idx >= cfg.out_dim) \{ return; }\n" ++
  s!"  let sh = min(cfg.seq_len, 15u);\n" ++
  s!"  let bv = seq_targets[idx] >> sh;\n" ++
  s!"  bptt_scratch[idx] = bitcast<i32>(w_step_{idVecAdd}(bitcast<u32>(seq_inputs[idx]), bitcast<u32>(bv), bitcast<u32>(cfg.max_abs_w)));\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn embed_gather_fwd_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let df = max(1u, cfg.in_dim);\n" ++
  s!"  let total = cfg.batch_size * df;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let pos = idx / df;\n" ++
  s!"  let c = idx - pos * df;\n" ++
  s!"  let b_val = bitcast<u32>(seq_targets[pos]) & 255u;\n" ++
  s!"  bptt_scratch[idx] = seq_inputs[b_val * df + c];\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn clock_pool_mean_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let d_dim = max(1u, cfg.out_dim);\n" ++
  s!"  let t_src = max(1u, cfg.seq_len);\n" ++
  s!"  let t_dst = max(1u, cfg.in_dim);\n" ++
  s!"  let total = cfg.batch_size * t_dst * d_dim;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let slot = idx / d_dim;\n" ++
  s!"  let c = idx - slot * d_dim;\n" ++
  s!"  let b = slot / t_dst;\n" ++
  s!"  let kd = slot - b * t_dst;\n" ++
  s!"  let stride = max(1u, t_src / t_dst);\n" ++
  s!"  let s0 = min(kd * stride, t_src - 1u);\n" ++
  s!"  let s1 = max(s0 + 1u, min((kd + 1u) * stride, t_src));\n" ++
  s!"  let cnt = s1 - s0;\n" ++
  s!"  var acc: I64 = i64_zero();\n" ++
  s!"  for (var s: u32 = s0; s < s1; s = s + 1u) \{\n" ++
  s!"    acc = i64_add(acc, i64_from_i32(seq_inputs[(b * t_src + s) * d_dim + c]));\n" ++
  s!"  }\n" ++
  s!"  let mean_v = i64_div_u32_trunc(acc, cnt, 32767i);\n" ++
  s!"  let sh = min(cfg.loss_mode, 15u);\n" ++
  s!"  bptt_scratch[idx] = mean_v >> sh;\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn clock_broadcast_causal_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let d_dim = max(1u, cfg.out_dim);\n" ++
  s!"  let t_dst = max(1u, cfg.seq_len);\n" ++
  s!"  let t_src = max(1u, cfg.in_dim);\n" ++
  s!"  let total = cfg.batch_size * t_dst * d_dim;\n" ++
  s!"  if (idx >= total) \{ return; }\n" ++
  s!"  let pos = idx / d_dim;\n" ++
  s!"  let c = idx - pos * d_dim;\n" ++
  s!"  let b = pos / t_dst;\n" ++
  s!"  let t = pos - b * t_dst;\n" ++
  s!"  let stride = max(1u, t_dst / t_src);\n" ++
  s!"  let km = t / stride;\n" ++
  s!"  var out_v: i32 = 0i;\n" ++
  s!"  if (km > 0u) \{\n" ++
  s!"    var ok = true;\n" ++
  s!"    let k_prev = min(km - 1u, t_src - 1u);\n" ++
  s!"    let prev_end = k_prev * stride + stride - 1u;\n" ++
  s!"    for (var p: u32 = prev_end + 1u; p <= t; p = p + 1u) \{\n" ++
  s!"      if ((bitcast<u32>(seq_targets[b * t_dst + p]) & 256u) != 0u) \{ ok = false; }\n" ++
  s!"    }\n" ++
  s!"    if (ok) \{\n" ++
  s!"      let sh = min(cfg.loss_mode, 15u);\n" ++
  s!"      out_v = seq_inputs[(b * t_src + k_prev) * d_dim + c] >> sh;\n" ++
  s!"    }\n" ++
  s!"  }\n" ++
  s!"  bptt_scratch[idx] = out_v;\n" ++
  s!"}\n\n" ++
  s!"@compute @workgroup_size(64, 1, 1)\n" ++
  s!"fn clock_broadcast_pullback_main(\n" ++
  s!"  @builtin(workgroup_id) wgid: vec3<u32>,\n" ++
  s!"  @builtin(num_workgroups) num_wg: vec3<u32>,\n" ++
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let idx = (wgid.y * num_wg.x + wgid.x) * 64u + lid.x;\n" ++
  s!"  let d_dim = max(1u, cfg.out_dim);\n" ++
  s!"  let t_dst = max(1u, cfg.seq_len);\n" ++
  s!"  let t_src = max(1u, cfg.in_dim);\n" ++
  s!"  if (idx >= cfg.batch_size * t_src * d_dim) \{ return; }\n" ++
  s!"  let slot = idx / d_dim;\n" ++
  s!"  let c = idx - slot * d_dim;\n" ++
  s!"  let b = slot / t_src;\n" ++
  s!"  let k = slot - b * t_src;\n" ++
  s!"  let stride = max(1u, t_dst / t_src);\n" ++
  s!"  let begin = (k + 1u) * stride;\n" ++
  s!"  let end = select(min(t_dst, begin + stride), t_dst, k + 1u == t_src);\n" ++
  s!"  var acc: I64 = i64_zero();\n" ++
  s!"  for (var t: u32 = begin; t < end; t = t + 1u) \{\n" ++
  s!"    let pos = b * t_dst + t;\n" ++
  s!"    if ((bitcast<u32>(seq_targets[pos]) & 256u) != 0u) \{ break; }\n" ++
  s!"    acc = i64_add(acc, i64_from_i32(seq_inputs[pos * d_dim + c]));\n" ++
  s!"  }\n" ++
  s!"  bptt_scratch[idx] = i64_shr_clamp(acc, min(cfg.loss_mode, 15u), -2147483647i, 2147483647i);\n" ++
  s!"}\n"

/-- Fuse the already-resolved weight provider with the checked inverse CDF.
    Buffers: eight ordered logits, two raw i32 entropy words (lo, hi),
    one selected slot. The old weight-only entry remains unchanged. -/
private def wgslDraw8Entry (idBoltz idDraw : Nat) : String :=
  s!"@compute @workgroup_size(1, 1, 1)\n" ++
  s!"fn boltzmann_draw8_main() \{\n" ++
  s!"  var max_z: i32 = seq_inputs[0u];\n" ++
  s!"  for (var j: u32 = 0u; j < 8u; j = j + 1u) \{\n" ++
  s!"    let z = seq_inputs[j];\n" ++
  s!"    if (z < -32768i || z > 32767i) \{ bptt_scratch[0u] = -1i; return; }\n" ++
  s!"    max_z = max(max_z, z);\n" ++
  s!"  }\n" ++
  s!"  var w: array<u32, 8>;\n" ++
  s!"  for (var j: u32 = 0u; j < 8u; j = j + 1u) \{\n" ++
  s!"    w[j] = w_step_{idBoltz}(bitcast<u32>(seq_inputs[j]), bitcast<u32>(max_z), bitcast<u32>(cfg.lr_q12));\n" ++
  s!"  }\n" ++
  s!"  bptt_scratch[0u] = bitcast<i32>(w_step_{idDraw}(w[0u], w[1u], w[2u], w[3u], w[4u], w[5u], w[6u], w[7u], bitcast<u32>(seq_targets[0u]), bitcast<u32>(seq_targets[1u])));\n" ++
  s!"}\n"

private structure DraftEntries where
  draw : Option (Nat × Nat)
  rank : Option Nat
  frame : Option Nat

private def wgslPaidReplyFrameEntry (id : Nat) : String :=
  s!"@compute @workgroup_size(1, 1, 1)\nfn paid_reply_frame_plan_main() \{\n" ++
  s!"  let p = w_step_{id}(bitcast<u32>(seq_inputs[0u]), bitcast<u32>(seq_inputs[1u]), bitcast<u32>(seq_inputs[2u]));\n" ++
  String.join ((List.range 8).map fun i => s!"  bptt_scratch[{i}u] = bitcast<i32>(p.e{i});\n") ++
  "}\n"

private def wgslRank8Entry (id : Nat) : String :=
  let args := String.intercalate ", " ((List.range 9).map fun i => s!"bitcast<u32>(seq_inputs[{i}u])")
  s!"@compute @workgroup_size(1, 1, 1)\nfn draft_rank8_main() \{\n" ++
  s!"  bptt_scratch[0u] = bitcast<i32>(w_step_{id}({args}));\n}\n"

private def clockTapeSteps (p : ParProg) : Option (TypedStepDecl × TypedStepDecl) := do
  let step ← optionalStep p.prog "clock_tape4_step" 7 (.fiber8 .i32)
  let mean ← optionalStep p.prog "clock_tape4_mean" 4 .i32
  return (step, mean)

private def compileParADWgslCore (p : ParProg) (queryCredit : Bool) : Except Diag String := do
  if queryCredit then
    if let some why := WrelaLang.DeltaReadContract.diagnosticSourceMismatch p.prog then
      throw { code := "E9145", span := p.prog.span,
              message := s!"Delta read credit requires the canonical checked rails, reset and read/clip gates: {why}" }
  let ts ← resolveTrainerSteps p
  let extOpt := resolveExtendedSteps p
  let m18Opt := resolveM18Steps p
  let deltaOpt ← if m18Opt.isSome then some <$> resolveDeltaForwardSteps p else pure none
  let drawOpt := optionalStep p.prog "boltzmann_draw8_q15" 10 .i32
  let gates ← if queryCredit then
    pure (some (← requireStep p.prog p.prog.span "deltanet_episode_read_credit" 2 .i32,
                ← requireStep p.prog p.prog.span "deltanet_episode_clip_credit" 3 .i32))
    else pure none
  let action : WgslM (Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Option (Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat) × Option (Nat × Nat × Nat × Nat × Nat × Nat × Nat × DeltaForwardIds) × DraftEntries × Option (Nat × Nat) × Option (Nat × Nat)) := do
    let idFwd ← ensureWgslStep p ts.bpttForward 128
    let idMask ← ensureWgslStep p ts.bpttActiveMask 128
    let idLoss ← ensureWgslStep p ts.huberLossVal 128
    let idLossGrad ← ensureWgslStep p ts.huberLossGrad 128
    let idAdj ← ensureWgslStep p ts.bpttAdjoint 128
    let idMom ← ensureWgslStep p ts.muonMomentum 128
    let idNs ← ensureWgslStep p ts.muonNsCombine 128
    let idUpd ← ensureWgslStep p ts.muonWeightUpdate 128
    let idExp2 ← ensureWgslStep p ts.exp2Nonpos 128
    let idNegLog2 ← ensureWgslStep p ts.negLog2 128
    let idCeGrad ← ensureWgslStep p ts.ceLogitGrad 128
    let _ ← ensureWgslStep p ts.byteChunkTrigger 128
    let extIds ← match extOpt with
      | some ext =>
          let idBf ← ensureWgslStep p ext.bennaFusi 128
          let idLyap ← ensureWgslStep p ext.lyapunovMom 128
          let idBias ← ensureWgslStep p ext.addByteBias 128
          let idDense ← ensureWgslStep p ext.denseAccumClamp 128
          let idRmsScale ← ensureWgslStep p ext.rmsNormScale 128
          let idRmsBwd ← ensureWgslStep p ext.rmsNormBwdElem 128
          let idSwiglu ← ensureWgslStep p ext.swigluFwdBwd 128
          let _ ← ensureWgslStep p ext.conv8TapDecay 128
          let idMoeGate ← ensureWgslStep p ext.sparseMoeGate 128
          let idBoltz ← ensureWgslStep p ext.boltzmannWeight 128
          pure (some (idBf, idLyap, idBias, idDense, idRmsScale, idRmsBwd, idSwiglu, idMoeGate, idBoltz))
      | none => pure none
    let m18Ids ← match m18Opt, deltaOpt with
      | some m18, some delta =>
          let idMupMom ← ensureWgslStep p m18.mupHiddenMom 128
          let idLyapBias ← ensureWgslStep p m18.lyapunovBias 128
          let idCeSal ← ensureWgslStep p m18.ceSalientGrad 128
          let idS4Fwd ← ensureWgslStep p m18.s4FastFwd 128
          let idS4Bwd ← ensureWgslStep p m18.s4FastBwd 128
          let idAdjTgt ← ensureWgslStep p m18.adjointTarget 128
          let idVecAdd ← ensureWgslStep p m18.vecAddClamp 128
          let ids : DeltaForwardIds := ⟨delta.dotShift, delta.writeShift, ← ensureWgslStep p delta.clear 128,
            ← ensureWgslStep p delta.read 128, ← ensureWgslStep p delta.error 128,
            ← ensureWgslStep p delta.write 128⟩
          pure (some (idMupMom, idLyapBias, idCeSal, idS4Fwd, idS4Bwd, idAdjTgt, idVecAdd, ids))
      | _, _ => pure none
    let drawIds ← match extIds, drawOpt with
      | some (_, _, _, _, _, _, _, _, idBoltz), some select8 =>
          let idDraw ← ensureWgslStep p select8 128
          pure (some (idBoltz, idDraw))
      | _, _ => pure none
    let rankId ← match optionalStep p.prog "draft_rank8" 9 .i32 with
      | some step => do pure (some (← ensureWgslStep p step 128))
      | none => pure none
    let frameId ← match optionalStep p.prog "paid_reply_frame_plan" 3 (.fiber8 .i32) with
      | some step => do pure (some (← ensureWgslStep p step 128))
      | none => pure none
    let drafts : DraftEntries := { draw := drawIds, rank := rankId, frame := frameId }
    let tapeIds ← match clockTapeSteps p with
      | some (step, mean) => do
          let idStep ← ensureWgslStep p step 128
          let idMean ← ensureWgslStep p mean 128
          pure (some (idStep, idMean))
      | none => pure none
    let gateId ← gates.mapM (fun (read, clip) => do
      return (← ensureWgslStep p read 128, ← ensureWgslStep p clip 128))
    return (idFwd, idMask, idLoss, idLossGrad, idAdj, idMom, idNs, idUpd, idExp2, idNegLog2, idCeGrad, extIds, m18Ids, drafts, tapeIds, gateId)
  let ((idFwd, idMask, idLoss, idLossGrad, idAdj, idMom, idNs, idUpd, idExp2, idNegLog2, idCeGrad, extIds, m18Ids, drafts, tapeIds, gateId), st) ← action.run {}
  let stepsCode := String.join st.funcsRev.reverse
  let extCode := match extIds with
    | some (idBf, idLyap, idBias, idDense, idRmsScale, idRmsBwd, idSwiglu, idMoeGate, idBoltz) =>
        wgslExtendedEntries idBf idLyap idBias idDense idRmsScale idRmsBwd idSwiglu idMoeGate idBoltz
    | none => ""
  let m18Code := match extIds, m18Ids with
    | some (idBf, _, _, _, _, _, _, _, _), some (idMupMom, idLyapBias, idCeSal, idS4Fwd, idS4Bwd, idAdjTgt, idVecAdd, delta) =>
        wgslM18Entries idExp2 idNegLog2 idBf idMupMom idLyapBias idCeSal idS4Fwd idS4Bwd idAdjTgt idVecAdd delta
    | _, _ => ""
  let drawCode := match drafts.draw with
    | some (idBoltz, idDraw) => wgslDraw8Entry idBoltz idDraw
    | none => ""
  let tapeCode := match tapeIds with
    | some (idStep, idMean) => WrelaBackends.ParADTape.wgsl idStep idMean
    | none => ""
  let queryCode ← if queryCredit then
    match extIds, m18Ids, gateId with
    | some _, some (_, _, _, _, _, _, _, delta), some (gateId, clipId) =>
        pure (wgslDeltaEpisodeFwd delta true ++ wgslDeltaReadPull delta gateId ++ wgslDeltaClipCredit clipId)
    | _, _, _ => throw { code := "E9145", span := p.prog.span,
                          message := "Delta read credit requires the checked episode forward law" }
    else pure ""
  return wgslHeaderAndHelpers ++ "\n" ++ stepsCode ++ "\n" ++
    wgslEntries idFwd idMask idLoss idLossGrad idAdj idMom idNs idUpd idExp2 idNegLog2 idCeGrad ++
      extCode ++ m18Code ++ drawCode ++ tapeCode ++ (drafts.rank.map wgslRank8Entry).getD "" ++
      (drafts.frame.map wgslPaidReplyFrameEntry).getD "" ++ queryCode

def compileParADWgsl (p : ParProg) : Except Diag String := compileParADWgslCore p false

def compileParADWgslDeltaReadCredit (p : ParProg) : Except Diag String :=
  compileParADWgslCore p true

/-! ## 3. Zero-Float Modular Multi-Function WebAssembly Compiler -/

/- Fixed Wasm linear memory ABI (byte offsets):
   0..48     : TrainerCfg (12 x i32, identical to WGSL uniform)
   64..88    : 6 buffer base byte offsets:
               64=seq_inputs, 68=seq_targets, 72=weights_opt,
               76=bptt_scratch, 80=e8_codes, 84=e8_scales
   1024..1280: tile_x[64] (i32)
   1280..1536: tile_g[64] (i32)
   1536..1792: tile_next[64] (i32)
   2048..2080: e8_wv[8] (i32)
   2080..2112: e8_tv[8] (i32)
   2112..2144: e8_qe[8] (i32)
   2144..2176: e8_qo[8] (i32)
   4096..65536: fiber8 bump arena (global 0, reset per adjoint call)
   65536..   : host-allocated training buffers -/
private def offTileX : Nat := 1024
private def offTileG : Nat := 1280
private def offTileNext : Nat := 1536
private def offE8Wv : Nat := 2048
private def offE8Tv : Nat := 2080
private def offE8Qe : Nat := 2112
private def offE8Qo : Nat := 2144
private def offCeExp : Nat := 2176
private def f8ArenaStart : Int := 4096

private def fnDivS : Nat := 0
private def fnModS : Nat := 1
private def fnDivU : Nat := 2
private def fnModU : Nat := 3
private def fnShlS : Nat := 4
private def fnShrS : Nat := 5
private def fnShrU : Nat := 6
private def fnShrH : Nat := 7
private def fnSign16 : Nat := 8
private def fnSat16 : Nat := 9
private def fnAbs : Nat := 10
private def fnIsqrt : Nat := 11
private def fnAllocF8 : Nat := 12
private def fnCopyF8 : Nat := 13
private def fnDivTrunc : Nat := 14
private def fnIsqrt64 : Nat := 15
private def fnNormQ15 : Nat := 16
private def fnNearestD8 : Nat := 17
private def fnQuantE8Blk : Nat := 18
private def fnUserBase : Nat := 19

private def wasmCoreFuncs : List FuncDef :=
  -- 0: w_div_s (Euclidean floor division matching Wrela & WGSL)
  let fDivS : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := [.i32, .i32, .i32, .i32]
    body := [
      .localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [],
      .localGet 0, .i32Const 0, .i32LtS, .localTee 2,
      .ifElse (.val .i32) [.localGet 0, .i32Const (-1), .i32Xor] [.localGet 0],
      .localGet 1, .i32Const 0, .i32LtS, .localTee 3,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1],
      .i32DivU, .localSet 4,
      .localGet 2, .ifElse (.val .i32) [.localGet 4, .i32Const (-1), .i32Xor] [.localGet 4],
      .localSet 5,
      .localGet 3, .ifElse (.val .i32) [.i32Const 0, .localGet 5, .i32Sub] [.localGet 5] ] }
  -- 1: w_mod_s
  let fModS : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [],
      .localGet 0, .localGet 1, .localGet 0, .localGet 1, .call fnDivS, .i32Mul, .i32Sub ] }
  -- 2: w_div_u
  let fDivU : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [.localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [], .localGet 0, .localGet 1, .i32DivU] }
  -- 3: w_mod_u
  let fModU : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [.localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [], .localGet 0, .localGet 1, .i32RemU] }
  -- 4: w_shl_s
  let fShlS : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0,
      .localGet 1, .i32Const 0, .i32LtS,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1],
      .i32Const 31, .i32And, .i32Shl ] }
  -- 5: w_shr_s
  let fShrS : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0,
      .localGet 1, .i32Const 0, .i32LtS,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1],
      .i32Const 31, .i32And, .i32ShrS ] }
  -- 6: w_shr_u
  let fShrU : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0,
      .localGet 1, .i32Const 0, .i32LtS,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1],
      .i32Const 31, .i32And, .i32ShrU ] }
  -- 7: w_shr_h
  let fShrH : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0,
      .localGet 1, .i32Const 0, .i32LtS,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1],
      .i32Const 15, .i32And, .i32ShrS ] }
  -- 8: w_sign16
  let fSign16 : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := []
    body := [.localGet 0, .i32Const 16, .i32Shl, .i32Const 16, .i32ShrS] }
  -- 9: w_sat16
  let fSat16 : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0, .i32Const (-32768), .i32LtS,
      .ifElse (.val .i32) [.i32Const (-32768)] [
        .localGet 0, .i32Const 32767, .i32GtS,
        .ifElse (.val .i32) [.i32Const 32767] [.localGet 0]] ] }
  -- 10: w_abs
  let fAbs : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0, .i32Const 0, .i32LtS,
      .ifElse (.val .i32) [.i32Const 0, .localGet 0, .i32Sub] [.localGet 0] ] }
  -- 11: w_isqrt (exact 32-bit restoring)
  let fIsqrt : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := [.i32, .i32, .i32]
    body := [
      .localGet 0, .i32Const 0, .i32LeS, .ifElse .empty [.i32Const 0, .ret] [],
      .i32Const 0, .localSet 1, .i32Const 0, .localSet 2,
      .block .empty [.loop .empty [
        .localGet 2, .i32Const 16, .i32GeU, .brIf 1,
        .localGet 1, .i32Const 1, .i32Const 15, .localGet 2, .i32Sub, .i32Shl, .i32Or, .localTee 3,
        .localGet 3, .i32Mul, .localGet 0, .i32LeU,
        .ifElse .empty [.localGet 3, .localSet 1] [],
        .localGet 2, .i32Const 1, .i32Add, .localSet 2, .br 0]],
      .localGet 1 ] }
  -- 12: alloc_f8(bytes) -> ptr
  let fAllocF8 : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := [.i32]
    body := [
      .globalGet 0, .localTee 1, .localGet 0, .i32Add, .globalSet 0, .localGet 1 ] }
  -- 13: copy_f8(dst, src)
  let fCopyF8 : FuncDef := {
    sig := { params := [.i32, .i32], results := [] }
    locals := []
    body := [
      .localGet 0, .localGet 1, .i64Load 3 0, .i64Store 3 0,
      .localGet 0, .localGet 1, .i64Load 3 8, .i64Store 3 8,
      .localGet 0, .localGet 1, .i64Load 3 16, .i64Store 3 16,
      .localGet 0, .localGet 1, .i64Load 3 24, .i64Store 3 24 ] }
  -- 14: w_div_trunc(a, b) -> truncating signed division toward zero
  let fDivTrunc : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [],
      .localGet 0, .i32Const (-2147483648), .i32Eq,
      .localGet 1, .i32Const (-1), .i32Eq, .i32And,
      .ifElse .empty [.i32Const (-2147483648), .ret] [],
      .localGet 0, .localGet 1, .i32DivS ] }
  -- 15: isqrt64_bounded(sq_sum: i64) -> i32 (bit-exact match to WGSL)
  let fIsqrt64 : FuncDef := {
    sig := { params := [.i64], results := [.i32] }
    locals := [.i32, .i32, .i32] -- 1:r, 2:k, 3:cand
    body := [
      .i32Const 0, .localSet 1, .i32Const 0, .localSet 2,
      .block .empty [.loop .empty [
        .localGet 2, .i32Const 23, .i32GeU, .brIf 1,
        .localGet 1, .i32Const 1, .i32Const 22, .localGet 2, .i32Sub, .i32Shl, .i32Or, .localTee 3,
        .i64ExtendI32U, .localGet 3, .i64ExtendI32U, .i64Mul, .localGet 0, .i64LeU,
        .ifElse .empty [.localGet 3, .localSet 1] [],
        .localGet 2, .i32Const 1, .i32Add, .localSet 2, .br 0]],
      .localGet 1 ] }
  -- 16: norm_q15_entry(m: i32, norm: i32) -> i32 (bit-exact match to WGSL)
  let fNormQ15 : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := [.i32, .i32, .i32, .i32, .i64] -- 2:neg, 3:q, 4:k, 5:cand, 6:num
    body := [
      .localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [],
      .localGet 0, .i32Const 0, .i32LtS, .localTee 2,
      .ifElse (.val .i32) [.i32Const 0, .localGet 0, .i32Sub] [.localGet 0],
      .i64ExtendI32U, .i64Const 32768, .i64Mul, .localSet 6,
      .i32Const 0, .localSet 3, .i32Const 0, .localSet 4,
      .block .empty [.loop .empty [
        .localGet 4, .i32Const 16, .i32GeU, .brIf 1,
        .localGet 3, .i32Const 1, .i32Const 15, .localGet 4, .i32Sub, .i32Shl, .i32Or, .localTee 5,
        .i64ExtendI32U, .localGet 1, .i64ExtendI32U, .i64Mul, .localGet 6, .i64LeU,
        .ifElse .empty [.localGet 5, .localSet 3] [],
        .localGet 4, .i32Const 1, .i32Add, .localSet 4, .br 0]],
      .localGet 2, .ifElse (.val .i32) [.i32Const 0, .localGet 3, .i32Sub] [.localGet 3],
      .call fnSat16 ] }
  -- 17: nearest_shifted_d8(dst_ptr: i32, odd: i32) -> i64 (reads offE8Tv, writes dst_ptr[0..8], returns err:i64)
  -- params: 0=dst_ptr, 1=odd
  -- locals: 2:lo, 3:hi, 4:sum, 5:i, 6:shifted, 7:rh, 8:v, 9:best_idx, 10:best_val, 11:si, 12:cand,
  --         13:best_delta(i64), 14:cerr(i64), 15:delta(i64), 16:tot(i64), 17:diff(i64)
  let fNearestD8 : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i64] }
    locals := [
      .i32, .i32, .i32, .i32, .i32, .i32, .i32, .i32, .i32, .i32, .i32,
      .i64, .i64, .i64, .i64, .i64 ]
    body := [
      .localGet 1, .ifElse (.val .i32) [.i32Const (-119)] [.i32Const (-120)], .localSet 2,
      .localGet 1, .ifElse (.val .i32) [.i32Const 119] [.i32Const 120], .localSet 3,
      .i32Const 0, .localSet 4, .i32Const 0, .localSet 5,
      .block .empty [.loop .empty [
        .localGet 5, .i32Const 8, .i32GeU, .brIf 1,
        .i32Const offE8Tv, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 1, .ifElse (.val .i32) [.i32Const 256] [.i32Const 0], .i32Sub, .localTee 6,
        .i32Const 0, .i32GeS,
        .ifElse (.val .i32) [.localGet 6, .i32Const 256, .i32Add, .i32Const 512, .call fnDivTrunc]
                            [.localGet 6, .i32Const 256, .i32Sub, .i32Const 512, .call fnDivTrunc],
        .i32Const 2, .i32Mul, .localGet 1, .i32Add, .localSet 8,
        .localGet 8, .localGet 2, .i32LtS, .ifElse .empty [.localGet 2, .localSet 8] [],
        .localGet 8, .localGet 3, .i32GtS, .ifElse .empty [.localGet 3, .localSet 8] [],
        .localGet 0, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .localGet 8, .i32Store 2 0,
        .localGet 4, .localGet 8, .i32Add, .localSet 4,
        .localGet 5, .i32Const 1, .i32Add, .localSet 5, .br 0]],
      .localGet 4, .i32Const 3, .i32And, .i32Const 0, .i32Ne,
      .ifElse .empty [
        .i32Const 0, .localSet 9,
        .localGet 0, .i32Load 2 0, .localSet 10,
        .i64Const 9223372036854775807, .localSet 13,
        .i32Const 0, .localSet 5,
        .block .empty [.loop .empty [
          .localGet 5, .i32Const 8, .i32GeU, .brIf 1,
          .localGet 0, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 8,
          .i32Const 256, .i32Mul,
          .i32Const offE8Tv, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i32Sub,
          .i64ExtendI32S, .localTee 17, .localGet 17, .i64Mul, .localSet 14,
          .i32Const 0, .localSet 11,
          .block .empty [.loop .empty [
            .localGet 11, .i32Const 2, .i32GeU, .brIf 1,
            .localGet 8, .localGet 11, .ifElse (.val .i32) [.i32Const 2] [.i32Const (-2)], .i32Add, .localTee 12,
            .localGet 2, .i32GeS, .localGet 12, .localGet 3, .i32LeS, .i32And,
            .ifElse .empty [
              .localGet 12, .i32Const 256, .i32Mul,
              .i32Const offE8Tv, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i32Sub,
              .i64ExtendI32S, .localTee 17, .localGet 17, .i64Mul, .localGet 14, .i64Sub, .localTee 15,
              .localGet 13, .i64LtS,
              .ifElse .empty [
                .localGet 15, .localSet 13,
                .localGet 5, .localSet 9,
                .localGet 12, .localSet 10 ] [] ] [],
            .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0]],
          .localGet 5, .i32Const 1, .i32Add, .localSet 5, .br 0]],
        .localGet 0, .localGet 9, .i32Const 2, .i32Shl, .i32Add, .localGet 10, .i32Store 2 0 ] [],
      .i64Const 0, .localSet 16, .i32Const 0, .localSet 5,
      .block .empty [.loop .empty [
        .localGet 5, .i32Const 8, .i32GeU, .brIf 1,
        .localGet 0, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .i32Const 256, .i32Mul,
        .i32Const offE8Tv, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i32Sub,
        .i64ExtendI32S, .localTee 17, .localGet 17, .i64Mul,
        .localGet 16, .i64Add, .localSet 16,
        .localGet 5, .i32Const 1, .i32Add, .localSet 5, .br 0]],
      .localGet 16 ] }
  -- 18: quantize_e8_block_at(blk: i32) -> scale_u16 (writes e8_codes[blk*2..+1])
  -- params: 0=blk
  -- locals: 1:wbase_ptr, 2:codes_ptr, 3:i, 4:w, 5:a, 6:max_abs, 7:sc, 8:chosen_ptr, 9:w0, 10:w1, 11:ee(i64), 12:eo(i64)
  let fQuantE8Blk : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := [.i32, .i32, .i32, .i32, .i32, .i32, .i32, .i32, .i32, .i32, .i64, .i64]
    body := [
      .i32Const 72, .i32Load 2 0, .localGet 0, .i32Const 5, .i32Shl, .i32Add, .localSet 1, -- ptr_weights_opt + blk*32
      .i32Const 80, .i32Load 2 0, .localGet 0, .i32Const 3, .i32Shl, .i32Add, .localSet 2, -- ptr_e8_codes + blk*8
      .i32Const 0, .localSet 6, .i32Const 0, .localSet 3,
      .block .empty [.loop .empty [
        .localGet 3, .i32Const 8, .i32GeU, .brIf 1,
        .localGet 1, .localGet 3, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .call fnSat16, .localTee 4,
        .i32Const offE8Wv, .localGet 3, .i32Const 2, .i32Shl, .i32Add, .localGet 4, .i32Store 2 0,
        .call fnAbs, .localTee 5, .localGet 6, .i32GtS,
        .ifElse .empty [.localGet 5, .localSet 6] [],
        .localGet 3, .i32Const 1, .i32Add, .localSet 3, .br 0]],
      .localGet 6, .i32Eqz,
      .ifElse .empty [
        .localGet 2, .i32Const 0, .i32Store 2 0,
        .localGet 2, .i32Const 0, .i32Store 2 4,
        .i32Const 0, .ret ] [],
      .localGet 6, .i32Const 2, .i32Mul, .i32Const 117, .i32Add, .i32Const 118, .call fnDivTrunc, .localSet 7,
      .localGet 7, .i32Const 1, .i32LtS, .ifElse .empty [.i32Const 1, .localSet 7] [],
      .localGet 7, .i32Const 65535, .i32GtS, .ifElse .empty [.i32Const 65535, .localSet 7] [],
      .i32Const 0, .localSet 3,
      .block .empty [.loop .empty [
        .localGet 3, .i32Const 8, .i32GeU, .brIf 1,
        .i32Const offE8Tv, .localGet 3, .i32Const 2, .i32Shl, .i32Add,
        .i32Const offE8Wv, .localGet 3, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .i32Const 512, .i32Mul, .localGet 7, .call fnDivTrunc,
        .i32Store 2 0,
        .localGet 3, .i32Const 1, .i32Add, .localSet 3, .br 0]],
      .i32Const offE8Qe, .i32Const 0, .call fnNearestD8, .localSet 11,
      .i32Const offE8Qo, .i32Const 1, .call fnNearestD8, .localSet 12,
      .localGet 11, .localGet 12, .i64LeS,
      .ifElse (.val .i32) [.i32Const offE8Qe] [.i32Const offE8Qo], .localSet 8,
      .localGet 8, .i32Load 2 0, .i32Const 255, .i32And,
      .localGet 8, .i32Load 2 4, .i32Const 255, .i32And, .i32Const 8, .i32Shl, .i32Or,
      .localGet 8, .i32Load 2 8, .i32Const 255, .i32And, .i32Const 16, .i32Shl, .i32Or,
      .localGet 8, .i32Load 2 12, .i32Const 255, .i32And, .i32Const 24, .i32Shl, .i32Or, .localSet 9,
      .localGet 8, .i32Load 2 16, .i32Const 255, .i32And,
      .localGet 8, .i32Load 2 20, .i32Const 255, .i32And, .i32Const 8, .i32Shl, .i32Or,
      .localGet 8, .i32Load 2 24, .i32Const 255, .i32And, .i32Const 16, .i32Shl, .i32Or,
      .localGet 8, .i32Load 2 28, .i32Const 255, .i32And, .i32Const 24, .i32Shl, .i32Or, .localSet 10,
      .localGet 2, .localGet 9, .i32Store 2 0,
      .localGet 2, .localGet 10, .i32Store 2 4,
      .localGet 7, .i32Const 65535, .i32And ] }
  [fDivS, fModS, fDivU, fModU, fShlS, fShrS, fShrU, fShrH, fSign16, fSat16, fAbs, fIsqrt,
   fAllocF8, fCopyF8, fDivTrunc, fIsqrt64, fNormQ15, fNearestD8, fQuantE8Blk]

private structure WasmModState where
  stepIds : Std.HashMap String Nat := {}
  visiting : List String := []
  funcs : Array FuncDef := #[]
  nextFn : Nat := fnUserBase

private structure WasmFnBuild where
  localsRev : List ValTy := []
  nextLocal : Nat := 0

private abbrev WasmM := StateT WasmModState (StateT WasmFnBuild (Except Diag))

private def wasmErr {α} (sp : Span) (msg : String) : WasmM α :=
  throw { code := "E9143", span := sp, message := msg }

private def allocLocal (ty : ValTy := .i32) : WasmM Nat := do
  let st ← getThe WasmFnBuild
  set (m := WasmM) { st with localsRev := ty :: st.localsRev, nextLocal := st.nextLocal + 1 }
  return st.nextLocal

private def reserveWasmFunc (sig : FuncSig) : WasmM Nat := do
  let st ← get
  let idx := st.nextFn
  set { st with nextFn := idx + 1, funcs := st.funcs.push { sig, locals := [], body := [] } }
  return idx

private def commitWasmFunc (idx : Nat) (def_ : FuncDef) : WasmM Unit := do
  let st ← get
  let rel := idx - fnUserBase
  set { st with funcs := st.funcs.set! rel def_ }

private structure WasmEnv where
  p : ParProg
  locals : List (String × Nat) := []

mutual
private def emitWasmExpr (env : WasmEnv) : Nat → TypedExpr → WasmM (List Op)
  | 0, e => wasmErr e.span "ParAD Wasm expression recursion limit exceeded"
  | f + 1, e => do
    match e with
    | .boolLit _ _ _ b => return [.i32Const (if b then 1 else 0)]
    | .lit sp ty _ _ n =>
        if isHalfTy ty || ty == .i16 then return [.i32Const (halfLitI n)]
        unless isWordTy ty do wasmErr sp "Expected 32-bit literal"
        return [.i32Const (Int.ofNat n)]
    | .var sp _ _ _ name =>
        let some l := env.locals.lookup name | wasmErr sp s!"Unknown variable {name}"
        return [.localGet l]
    | .indexGet sp _ _ _ name _ _ =>
        wasmErr sp s!"ParAD training step cannot directly read field '{name}' (BlanketScope isolation)"
    | .unop _ ty _ _ .neg arg =>
        let oa ← emitWasmExpr env f arg
        let neg := [.i32Const 0] ++ oa ++ [.i32Sub]
        return if isHalfTy ty || ty == .i16 then neg ++ [.call fnSign16] else neg
    | .unop _ _ _ _ .bitNot arg => return (← emitWasmExpr env f arg) ++ [.i32Const (-1), .i32Xor]
    | .unop _ _ _ _ .not arg => return (← emitWasmExpr env f arg) ++ [.i32Eqz]
    | .unop sp _ _ _ .hold _ => wasmErr sp "ParAD step cannot read hold slots"
    | .unop sp _ _ _ .prev _ => wasmErr sp "ParAD step cannot read prev slots"
    | .binop sp _ _ _ op left right =>
        let ol ← emitWasmExpr env f left
        let or_ ← emitWasmExpr env f right
        if isHalfTy left.ty then
          let body ← match op with
            | .add => pure (ol ++ or_ ++ [.i32Add, .call fnSat16])
            | .sub => pure (ol ++ or_ ++ [.i32Sub, .call fnSat16])
            | .mul | .mulSat =>
                unless left.ty == .q15 do wasmErr sp "Expected Q15 product"
                pure (ol ++ or_ ++ [.i32Mul, .i32Const 15, .i32ShrS, .call fnSat16])
            | .lt => pure (ol ++ or_ ++ [.i32LtS])
            | .le => pure (ol ++ or_ ++ [.i32LeS])
            | .gt => pure (ol ++ or_ ++ [.i32GtS])
            | .ge => pure (ol ++ or_ ++ [.i32GeS])
            | .eq => pure (ol ++ or_ ++ [.i32Eq])
            | .ne => pure (ol ++ or_ ++ [.i32Ne])
            | .bitAnd => pure (ol ++ or_ ++ [.i32And])
            | .bitXor => pure (ol ++ or_ ++ [.i32Xor])
            | .shr => pure (ol ++ or_ ++ [.call fnShrH])
            | _ => wasmErr sp "Unsupported fixed-point operator"
          return body
        let signed := left.ty == .i32
        let tail ← match op with
          | .add => pure [.i32Add]
          | .sub => pure [.i32Sub]
          | .mul => pure [.i32Mul]
          | .div => pure [.call (if signed then fnDivS else fnDivU)]
          | .mod => pure [.call (if signed then fnModS else fnModU)]
          | .bitAnd | .and => pure [.i32And]
          | .bitOr | .or => pure [.i32Or]
          | .bitXor => pure [.i32Xor]
          | .eq => pure [.i32Eq]
          | .ne => pure [.i32Ne]
          | .lt => pure [if signed then .i32LtS else .i32LtU]
          | .le => pure [if signed then .i32LeS else .i32LeU]
          | .gt => pure [if signed then .i32GtS else .i32GtU]
          | .ge => pure [if signed then .i32GeS else .i32GeU]
          | .shl => pure (if right.ty == .i32 then [.call fnShlS] else [.i32Const 31, .i32And, .i32Shl])
          | .shr => pure [.call (if signed then fnShrS else fnShrU)]
          | _ => wasmErr sp "Unsupported word operator"
        return ol ++ or_ ++ tail
    | .letE sp _ _ _ name val body =>
        unless isValueTy val.ty do wasmErr sp "Unsupported let type"
        let ov ← emitWasmExpr env f val
        let v ← allocLocal
        let ob ← emitWasmExpr { env with locals := (name, v) :: env.locals } f body
        return ov ++ [.localSet v] ++ ob
    | .ifE sp ty _ _ c a b =>
        unless isValueTy ty do wasmErr sp "Unsupported if type"
        let oc ← emitWasmExpr env f c
        let oa ← emitWasmExpr env f a
        let ob ← emitWasmExpr env f b
        return oc ++ [.ifElse (.val .i32) oa ob]
    | .matchE sp ty _ _ scrut arms =>
        unless isValueTy ty do wasmErr sp "Unsupported match type"
        let os ← emitWasmExpr env f scrut
        let ks ← allocLocal
        let res ← allocLocal
        let initZero : List Op ← if isFiber8Ty ty then do
            let z ← allocLocal
            pure ([.i32Const 32, .call fnAllocF8, .localTee z,
                   .i64Const 0, .i64Store 3 0, .localGet z, .i64Const 0, .i64Store 3 8,
                   .localGet z, .i64Const 0, .i64Store 3 16, .localGet z, .i64Const 0, .i64Store 3 24,
                   .localGet z, .localSet res])
          else pure [.i32Const 0, .localSet res]
        let mut armOps : List Op := []
        for (pat, rhs) in arms.reverse do
          let orhs ← emitWasmExpr env f rhs
          match pat with
          | .wild => armOps := orhs ++ [.localSet res]
          | .lit n =>
              let limit := if scrut.ty == .i32 then 2^31 else if isHalfTy scrut.ty then 2^15 else 2^32
              if n < limit then
                armOps := [.localGet ks, .i32Const (Int.ofNat n), .i32Eq, .ifElse .empty (orhs ++ [.localSet res]) armOps]
          | .boolLit b =>
              let cmp := if b then [.localGet ks, .i32Const 0, .i32Ne] else [.localGet ks, .i32Eqz]
              armOps := cmp ++ [.ifElse .empty (orhs ++ [.localSet res]) armOps]
          | _ => wasmErr sp "Unsupported match pattern"
        return os ++ [.localSet ks] ++ initZero ++ armOps ++ [.localGet res]
    | .repeatE sp ty _ _ n name init body =>
        unless isValueTy ty do wasmErr sp "Unsupported repeat type"
        let oi ← emitWasmExpr env f init
        if n == 0 then return oi
        unless n ≤ 4096 do wasmErr sp "Repeat exceeds budget"
        let acc ← allocLocal
        let lp ← allocLocal
        let savedSp ← allocLocal
        if isFiber8Ty ty then
          let ob ← emitWasmExpr { env with locals := (name, acc) :: env.locals } f body
          return [.i32Const 32, .call fnAllocF8, .localSet acc,
                  .localGet acc] ++ oi ++ [.call fnCopyF8,
                  .i32Const 0, .localSet lp,
                  .block .empty [.loop .empty (
                    [.localGet lp, .i32Const n, .i32GeU, .brIf 1,
                     .globalGet 0, .localSet savedSp, .localGet acc] ++ ob ++
                    [.call fnCopyF8, .localGet savedSp, .globalSet 0,
                     .localGet lp, .i32Const 1, .i32Add, .localSet lp, .br 0])],
                  .localGet acc]
        else
          let ob ← emitWasmExpr { env with locals := (name, acc) :: env.locals } f body
          return oi ++ [.localSet acc, .i32Const 0, .localSet lp,
            .block .empty [.loop .empty (
              [.localGet lp, .i32Const n, .i32GeU, .brIf 1,
               .globalGet 0, .localSet savedSp] ++ ob ++
              [.localSet acc, .localGet savedSp, .globalSet 0,
               .localGet lp, .i32Const 1, .i32Add, .localSet lp, .br 0])],
            .localGet acc]
    | .call _ .q15 _ _ "q15_raw" [x] => return (← emitWasmExpr env f x) ++ [.call fnSat16]
    | .call _ .i16 _ _ "lo16" [x] | .call _ _ _ _ "to_fix16" [x] => return (← emitWasmExpr env f x) ++ [.call fnSign16]
    | .call _ _ _ _ "to_i32" [x] | .call _ _ _ _ "to_u32" [x] => emitWasmExpr env f x
    | .call _ .i32 _ _ "abs" [x] => return (← emitWasmExpr env f x) ++ [.call fnAbs]
    | .call _ _ _ _ "isqrt" [x] => return (← emitWasmExpr env f x) ++ [.call fnIsqrt]
    | .call _ ty _ _ "clamp" [x, lo, hi] =>
        let ox ← emitWasmExpr env f x; let ol ← emitWasmExpr env f lo; let oh ← emitWasmExpr env f hi
        let tx ← allocLocal; let tl ← allocLocal; let th ← allocLocal
        let ltOp := if ty == .u32 then .i32LtU else .i32LtS
        let gtOp := if ty == .u32 then .i32GtU else .i32GtS
        return ox ++ [.localSet tx] ++ ol ++ [.localSet tl] ++ oh ++ [.localSet th,
          .localGet tx, .localGet tl, ltOp, .ifElse .empty [.localGet tl, .localSet tx] [],
          .localGet tx, .localGet th, gtOp, .ifElse .empty [.localGet th, .localSet tx] [],
          .localGet tx]
    | .call sp (.fiber8 .i32) _ _ "pack8_i32" args =>
        unless args.length == 8 do wasmErr sp "pack8_i32 expects 8 args"
        let ptr ← allocLocal
        let mut ops : List Op := [.i32Const 32, .call fnAllocF8, .localSet ptr]
        for (arg, j) in args.zipIdx do
          let oa ← emitWasmExpr env f arg
          ops := ops ++ [.localGet ptr] ++ oa ++ [.i32Store 2 (j * 4)]
        return ops ++ [.localGet ptr]
    | .call sp .i32 _ _ "lane8_i32" [arg, .lit _ .i32 _ _ j] =>
        unless j < 8 && arg.ty == .fiber8 .i32 do wasmErr sp "lane8_i32 expects lane 0..7"
        return (← emitWasmExpr env f arg) ++ [.i32Load 2 (j * 4)]
    | .call sp ty _ _ name args =>
        if name == "min" || name == "max" then
          let [x, y] := args | wasmErr sp "Expected two arguments"
          let ox ← emitWasmExpr env f x; let oy ← emitWasmExpr env f y
          let tx ← allocLocal; let ty_ ← allocLocal
          let cmp := match name == "min", ty == .u32 with
            | true, true => .i32LtU | true, false => .i32LtS
            | false, true => .i32GtU | false, false => .i32GtS
          return ox ++ [.localSet tx] ++ oy ++ [.localSet ty_,
            .localGet tx, .localGet ty_, .localGet tx, .localGet ty_, cmp, .select]
        let some step := env.p.prog.steps.find? (·.name == name) | wasmErr sp s!"Unsupported call {name}"
        unless !step.snapshot && args.length == step.params.length && isValueTy step.retTy &&
            step.params.all (fun (_, pty) => isValueTy pty) do
          wasmErr sp s!"Unsupported step signature {name}"
        let mut ops : List Op := []
        for arg in args do ops := ops ++ (← emitWasmExpr env f arg)
        let fnId ← ensureWasmStep env.p step f
        return ops ++ [.call fnId]
    | e => wasmErr e.span "Unsupported expression in ParAD Wasm step"

private def ensureWasmStep (p : ParProg) (step : TypedStepDecl) : Nat → WasmM Nat
  | 0 => wasmErr step.span "ParAD Wasm step recursion limit exceeded"
  | f + 1 => do
      if let some id := (← get).stepIds.get? step.name then return id
      if (← get).visiting.contains step.name then wasmErr step.span s!"Recursive step {step.name}"
      let sig : FuncSig := { params := List.replicate step.params.length .i32, results := [.i32] }
      let id ← reserveWasmFunc sig
      modify fun s => { s with stepIds := s.stepIds.insert step.name id, visiting := step.name :: s.visiting }
      let savedFn ← getThe WasmFnBuild
      set (m := WasmM) ({ localsRev := [], nextLocal := step.params.length } : WasmFnBuild)
      let locals := step.params.zipIdx.map fun ((nm, _), i) => (nm, i)
      let body ← emitWasmExpr { p, locals } f step.body
      let built ← getThe WasmFnBuild
      set (m := WasmM) savedFn
      modify fun s => { s with visiting := s.visiting.filter (· != step.name) }
      commitWasmFunc id { sig, locals := built.localsRev.reverse, body }
      return id
end

/-- Clamp an `i64` on top of stack after arithmetic right shift `sh` to `[lo, hi]`, leaving `i32`. -/
private def opI64ShrClamp (tmp64 : Nat) (sh : Int) (lo hi : Int) : List Op :=
  (if sh == 0 then [] else [.i64Const sh, .i64ShrS]) ++
  [.localSet tmp64,
   .localGet tmp64, .i64Const lo, .i64LtS, .ifElse .empty [.i64Const lo, .localSet tmp64] [],
   .localGet tmp64, .i64Const hi, .i64GtS, .ifElse .empty [.i64Const hi, .localSet tmp64] [],
   .localGet tmp64, .i32WrapI64]

private def mkWasmEntryBptt (idFwd idMask idLoss idLossGrad idAdj : Nat) : FuncDef :=
  -- locals (i32 0..24, i64 25..27):
  -- 0:d_out, 1:d_in, 2:b_sz, 3:t_len, 4:a_q15, 5:b_q15, 6:delta,
  -- 7:p_in, 8:p_tgt, 9:p_w, 10:p_scr,
  -- 11:dh_base, 12:loss_base, 13:b, 14:r, 15:t, 16:c,
  -- 17:h_prev, 18:h_new, 19:drv_q12, 20:tape_lo, 21:tape_hi, 22:dh_next, 23:h_idx, 24:adj_ptr,
  -- 25:dot(i64), 26:loss_acc(i64), 27:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 25 .i32 ++ List.replicate 3 .i64
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 4, .i32Load 2 0, .localSet 1,
      .i32Const 8, .i32Load 2 0, .localSet 2,
      .i32Const 12, .i32Load 2 0, .localSet 3,
      .i32Const 16, .i32Load 2 0, .localSet 4,
      .i32Const 20, .i32Load 2 0, .localSet 5,
      .i32Const 24, .i32Load 2 0, .localSet 6,
      .i32Const 64, .i32Load 2 0, .localSet 7,
      .i32Const 68, .i32Load 2 0, .localSet 8,
      .i32Const 72, .i32Load 2 0, .localSet 9,
      .i32Const 76, .i32Load 2 0, .localSet 10,
      .localGet 2, .localGet 3, .i32Mul, .localGet 0, .i32Mul, .localTee 11,
      .i32Const 2, .i32Mul, .localSet 12,
      .i32Const 0, .localSet 13,
      .block .empty [.loop .empty [
        .localGet 13, .localGet 2, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 14,
        .block .empty [.loop .empty ([
          .localGet 14, .localGet 0, .i32GeU, .brIf 1,
          .i32Const 0, .localSet 17,
          .i32Const 0, .localSet 20,
          .i32Const 0, .localSet 21,
          .i64Const 0, .localSet 26,
          .i32Const 0, .localSet 15,
          -- Forward t = 0..t_len-1
          .block .empty [.loop .empty ([
            .localGet 15, .localGet 3, .i32GeU, .brIf 1,
            .i64Const 0, .localSet 25,
            .i32Const 0, .localSet 16,
            .block .empty [.loop .empty [
              .localGet 16, .localGet 1, .i32GeU, .brIf 1,
              -- weights_opt[r*d_in + c]
              .localGet 9, .localGet 14, .localGet 1, .i32Mul, .localGet 16, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
              -- seq_inputs[(b*t_len + t)*d_in + c]
              .localGet 7, .localGet 13, .localGet 3, .i32Mul, .localGet 15, .i32Add, .localGet 1, .i32Mul, .localGet 16, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
              .i64Mul, .localGet 25, .i64Add, .localSet 25,
              .localGet 16, .i32Const 1, .i32Add, .localSet 16, .br 0]],
            .localGet 25] ++ opI64ShrClamp 27 10 (-32768) 32767 ++ [
            .localSet 19,
            .localGet 17, .localGet 19, .localGet 4, .localGet 5, .call idFwd, .localSet 18,
            .localGet 17, .localGet 19, .localGet 4, .localGet 5, .call idMask, .i32Const 0, .i32Ne,
            .ifElse .empty [
              .localGet 15, .i32Const 32, .i32LtU,
              .ifElse .empty [
                .localGet 20, .i32Const 1, .localGet 15, .i32Shl, .i32Or, .localSet 20
              ] [
                .localGet 15, .i32Const 64, .i32LtU,
                .ifElse .empty [
                  .localGet 21, .i32Const 1, .localGet 15, .i32Const 32, .i32Sub, .i32Shl, .i32Or, .localSet 21
                ] [] ] ] [],
            .localGet 13, .localGet 3, .i32Mul, .localGet 15, .i32Add, .localGet 0, .i32Mul, .localGet 14, .i32Add, .localTee 23,
            .i32Const 2, .i32Shl, .localGet 10, .i32Add, .localGet 18, .i32Store 2 0,
            .localGet 18,
            .localGet 8, .localGet 23, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
            .localGet 6, .call idLoss, .i64ExtendI32S, .localGet 26, .i64Add, .localSet 26,
            .localGet 18, .localSet 17,
            .localGet 15, .i32Const 1, .i32Add, .localSet 15, .br 0])],
          -- store loss_out[b*d_out + r]
          .localGet 10, .localGet 12, .localGet 13, .localGet 0, .i32Mul, .i32Add, .localGet 14, .i32Add, .i32Const 2, .i32Shl, .i32Add,
          .localGet 26] ++ opI64ShrClamp 27 0 0 2147483647 ++ [.i32Store 2 0,
          -- Reverse t = t_len-1 .. 0
          .i32Const 0, .localSet 22,
          .localGet 3, .localSet 15,
          .block .empty [.loop .empty [
            .localGet 15, .i32Eqz, .brIf 1,
            .localGet 15, .i32Const 1, .i32Sub, .localSet 15,
            .localGet 13, .localGet 3, .i32Mul, .localGet 15, .i32Add, .localGet 0, .i32Mul, .localGet 14, .i32Add, .localTee 23,
            .i32Const 2, .i32Shl, .localGet 10, .i32Add, .i32Load 2 0, .localSet 18,
            .localGet 15, .i32Const 0, .i32GtU,
            .ifElse (.val .i32) [
              .localGet 10, .localGet 13, .localGet 3, .i32Mul, .localGet 15, .i32Const 1, .i32Sub, .i32Add,
              .localGet 0, .i32Mul, .localGet 14, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0
            ] [.i32Const 0], .localSet 17,
            .localGet 18, .localGet 8, .localGet 23, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
            .localGet 6, .call idLossGrad, .localGet 22, .i32Add, .call fnSat16, .localSet 19,
            .i32Const f8ArenaStart, .globalSet 0,
            .localGet 19, .localGet 17, .localGet 18, .localGet 4, .localGet 5,
            .localGet 15, .i32Const 32, .i32LtU,
            .ifElse (.val .i32) [.localGet 20, .localGet 15, .i32ShrU, .i32Const 1, .i32And] [
              .localGet 15, .i32Const 64, .i32LtU,
              .ifElse (.val .i32) [.localGet 21, .localGet 15, .i32Const 32, .i32Sub, .i32ShrU, .i32Const 1, .i32And] [.i32Const 0]],
            .call idAdj, .localSet 24,
            .localGet 10, .localGet 11, .localGet 23, .i32Add, .i32Const 2, .i32Shl, .i32Add,
            .localGet 24, .i32Load 2 4, .i32Store 2 0,
            .localGet 24, .i32Load 2 0, .localSet 22,
            .br 0]],
          .localGet 14, .i32Const 1, .i32Add, .localSet 14, .br 0])],
        .localGet 13, .i32Const 1, .i32Add, .localSet 13, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryGradReduce : FuncDef :=
  -- locals (i32 0..10, i64 11..12):
  -- 0:d_out, 1:d_in, 2:bt, 3:dh_base, 4:grad_base, 5:p_in, 6:p_w, 7:p_scr, 8:r, 9:c, 10:s, 11:acc(i64), 12:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 11 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 4, .i32Load 2 0, .localSet 1,
      .i32Const 8, .i32Load 2 0, .i32Const 12, .i32Load 2 0, .i32Mul, .localTee 2,
      .localGet 0, .i32Mul, .localSet 3,
      .i32Const 2, .localGet 0, .i32Mul, .localGet 1, .i32Mul, .localSet 4,
      .i32Const 64, .i32Load 2 0, .localSet 5,
      .i32Const 72, .i32Load 2 0, .localSet 6,
      .i32Const 76, .i32Load 2 0, .localSet 7,
      .i32Const 0, .localSet 8,
      .block .empty [.loop .empty [
        .localGet 8, .localGet 0, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 9,
        .block .empty [.loop .empty ([
          .localGet 9, .localGet 1, .i32GeU, .brIf 1,
          .i64Const 0, .localSet 11,
          .i32Const 0, .localSet 10,
          .block .empty [.loop .empty [
            .localGet 10, .localGet 2, .i32GeU, .brIf 1,
            .localGet 7, .localGet 3, .localGet 10, .localGet 0, .i32Mul, .i32Add, .localGet 8, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
            .localGet 5, .localGet 10, .localGet 1, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
            .i64Mul, .localGet 11, .i64Add, .localSet 11,
            .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
          .localGet 6, .localGet 4, .localGet 8, .localGet 1, .i32Mul, .i32Add, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add,
          .localGet 11] ++ opI64ShrClamp 12 12 (-524288) 524287 ++ [.i32Store 2 0,
          .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0])],
        .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryMuon (idMom idNs idUpd : Nat) : FuncDef :=
  -- locals (i32 0..20, i64 21..22):
  -- 0:d_out, 1:d_in, 2:n_w, 3:lr, 4:beta, 5:wd_sh, 6:max_w, 7:p_w,
  -- 8:r0, 9:c0, 10:lr_i, 11:lc_i, 12:r, 13:c, 14:w_idx, 15:tid, 16:norm, 17:it, 18:k, 19:v, 20:xg_q15,
  -- 21:acc64(i64), 22:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 21 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 4, .i32Load 2 0, .localSet 1,
      .localGet 0, .localGet 1, .i32Mul, .localSet 2,
      .i32Const 28, .i32Load 2 0, .localSet 3,
      .i32Const 32, .i32Load 2 0, .localSet 4,
      .i32Const 36, .i32Load 2 0, .localSet 5,
      .i32Const 40, .i32Load 2 0, .localSet 6,
      .i32Const 72, .i32Load 2 0, .localSet 7,
      .i32Const 0, .localSet 8,
      .block .empty [.loop .empty [
        .localGet 8, .localGet 0, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 9,
        .block .empty [.loop .empty [
          .localGet 9, .localGet 1, .i32GeU, .brIf 1,
          -- 1. Update momentum & load tile_x[64]
          .i32Const 0, .localSet 10,
          .block .empty [.loop .empty [
            .localGet 10, .i32Const 8, .i32GeU, .brIf 1,
            .i32Const 0, .localSet 11,
            .block .empty [.loop .empty [
              .localGet 11, .i32Const 8, .i32GeU, .brIf 1,
              .localGet 8, .localGet 10, .i32Add, .localSet 12,
              .localGet 9, .localGet 11, .i32Add, .localSet 13,
              .localGet 10, .i32Const 3, .i32Shl, .localGet 11, .i32Add, .localSet 15,
              .i32Const 0, .localSet 19,
              .localGet 12, .localGet 0, .i32LtU, .localGet 13, .localGet 1, .i32LtU, .i32And,
              .ifElse .empty [
                .localGet 12, .localGet 1, .i32Mul, .localGet 13, .i32Add, .localSet 14,
                .localGet 7, .localGet 2, .localGet 14, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
                .localGet 7, .localGet 2, .i32Const 2, .i32Mul, .localGet 14, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
                .localGet 4, .call idMom, .localSet 19,
                .localGet 7, .localGet 2, .localGet 14, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 19, .i32Store 2 0
              ] [],
              .i32Const offTileX, .localGet 15, .i32Const 2, .i32Shl, .i32Add, .localGet 19, .i32Store 2 0,
              .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0]],
            .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
          -- 2. Frobenius norm + Q15 normalization
          .i64Const 0, .localSet 21, .i32Const 0, .localSet 15,
          .block .empty [.loop .empty [
            .localGet 15, .i32Const 64, .i32GeU, .brIf 1,
            .i32Const offTileX, .localGet 15, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S, .localTee 22,
            .localGet 22, .i64Mul, .localGet 21, .i64Add, .localSet 21,
            .localGet 15, .i32Const 1, .i32Add, .localSet 15, .br 0]],
          .localGet 21, .call fnIsqrt64, .localSet 16,
          .i32Const 0, .localSet 15,
          .block .empty [.loop .empty [
            .localGet 15, .i32Const 64, .i32GeU, .brIf 1,
            .i32Const offTileX, .localGet 15, .i32Const 2, .i32Shl, .i32Add,
            .i32Const offTileX, .localGet 15, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
            .localGet 16, .call fnNormQ15, .i32Store 2 0,
            .localGet 15, .i32Const 1, .i32Add, .localSet 15, .br 0]],
          -- 3. 3-step exact Q15 Newton-Schulz
          .i32Const 0, .localSet 17,
          .block .empty [.loop .empty [
            .localGet 17, .i32Const 3, .i32GeU, .brIf 1,
            -- G = (X^T * X) >> 15
            .i32Const 0, .localSet 10,
            .block .empty [.loop .empty [
              .localGet 10, .i32Const 8, .i32GeU, .brIf 1,
              .i32Const 0, .localSet 11,
              .block .empty [.loop .empty ([
                .localGet 11, .i32Const 8, .i32GeU, .brIf 1,
                .i64Const 0, .localSet 21, .i32Const 0, .localSet 18,
                .block .empty [.loop .empty [
                  .localGet 18, .i32Const 8, .i32GeU, .brIf 1,
                  .i32Const offTileX, .localGet 18, .i32Const 3, .i32Shl, .localGet 10, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
                  .i32Const offTileX, .localGet 18, .i32Const 3, .i32Shl, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
                  .i64Mul, .localGet 21, .i64Add, .localSet 21,
                  .localGet 18, .i32Const 1, .i32Add, .localSet 18, .br 0]],
                .i32Const offTileG, .localGet 10, .i32Const 3, .i32Shl, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add,
                .localGet 21] ++ opI64ShrClamp 22 15 (-65536) 65536 ++ [.i32Store 2 0,
                .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0])],
              .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
            -- X_next = muon_ns_combine_q15(X, (X * G) >> 15)
            .i32Const 0, .localSet 10,
            .block .empty [.loop .empty [
              .localGet 10, .i32Const 8, .i32GeU, .brIf 1,
              .i32Const 0, .localSet 11,
              .block .empty [.loop .empty ([
                .localGet 11, .i32Const 8, .i32GeU, .brIf 1,
                .i64Const 0, .localSet 21, .i32Const 0, .localSet 18,
                .block .empty [.loop .empty [
                  .localGet 18, .i32Const 8, .i32GeU, .brIf 1,
                  .i32Const offTileX, .localGet 10, .i32Const 3, .i32Shl, .localGet 18, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
                  .i32Const offTileG, .localGet 18, .i32Const 3, .i32Shl, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
                  .i64Mul, .localGet 21, .i64Add, .localSet 21,
                  .localGet 18, .i32Const 1, .i32Add, .localSet 18, .br 0]],
                .localGet 21] ++ opI64ShrClamp 22 15 (-65536) 65536 ++ [.localSet 20,
                .localGet 10, .i32Const 3, .i32Shl, .localGet 11, .i32Add, .localSet 15,
                .i32Const offTileNext, .localGet 15, .i32Const 2, .i32Shl, .i32Add,
                .i32Const offTileX, .localGet 15, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
                .localGet 20, .call idNs, .i32Store 2 0,
                .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0])],
              .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
            -- Copy tile_next -> tile_x
            .i32Const 0, .localSet 15,
            .block .empty [.loop .empty [
              .localGet 15, .i32Const 64, .i32GeU, .brIf 1,
              .i32Const offTileX, .localGet 15, .i32Const 2, .i32Shl, .i32Add,
              .i32Const offTileNext, .localGet 15, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i32Store 2 0,
              .localGet 15, .i32Const 1, .i32Add, .localSet 15, .br 0]],
            .localGet 17, .i32Const 1, .i32Add, .localSet 17, .br 0]],
          -- 4. Apply Wrela-compiled muon_weight_update to master_w
          .i32Const 0, .localSet 10,
          .block .empty [.loop .empty [
            .localGet 10, .i32Const 8, .i32GeU, .brIf 1,
            .i32Const 0, .localSet 11,
            .block .empty [.loop .empty [
              .localGet 11, .i32Const 8, .i32GeU, .brIf 1,
              .localGet 8, .localGet 10, .i32Add, .localSet 12,
              .localGet 9, .localGet 11, .i32Add, .localSet 13,
              .localGet 12, .localGet 0, .i32LtU, .localGet 13, .localGet 1, .i32LtU, .i32And,
              .ifElse .empty [
                .localGet 12, .localGet 1, .i32Mul, .localGet 13, .i32Add, .localSet 14,
                .localGet 10, .i32Const 3, .i32Shl, .localGet 11, .i32Add, .localSet 15,
                .localGet 7, .localGet 14, .i32Const 2, .i32Shl, .i32Add,
                .localGet 7, .localGet 14, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
                .i32Const offTileX, .localGet 15, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
                .localGet 3, .localGet 5, .localGet 6, .call idUpd, .i32Store 2 0
              ] [],
              .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0]],
            .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
          .localGet 9, .i32Const 8, .i32Add, .localSet 9, .br 0]],
        .localGet 8, .i32Const 8, .i32Add, .localSet 8, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryE8Requant : FuncDef :=
  -- locals: 0:total_pairs, 1:pair_idx, 2:p_scales, 3:sc0, 4:sc1
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 5 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .i32Const 4, .i32Load 2 0, .i32Mul, .i32Const 4, .i32ShrU, .localSet 0,
      .i32Const 84, .i32Load 2 0, .localSet 2,
      .i32Const 0, .localSet 1,
      .block .empty [.loop .empty [
        .localGet 1, .localGet 0, .i32GeU, .brIf 1,
        .localGet 1, .i32Const 1, .i32Shl, .call fnQuantE8Blk, .localSet 3,
        .localGet 1, .i32Const 1, .i32Shl, .i32Const 1, .i32Add, .call fnQuantE8Blk, .localSet 4,
        .localGet 2, .localGet 1, .i32Const 2, .i32Shl, .i32Add,
        .localGet 3, .localGet 4, .i32Const 16, .i32Shl, .i32Or, .i32Store 2 0,
        .localGet 1, .i32Const 1, .i32Add, .localSet 1, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryGrow : FuncDef :=
  { sig := { params := [.i32], results := [.i32] }
    locals := []
    body := [.localGet 0, .memoryGrow] }

private def mkWasmEntryBpttCeFwd (idFwd idMask : Nat) : FuncDef :=
  -- locals (i32 0..21, i64 22..23):
  -- 0:d_out, 1:d_in, 2:b_sz, 3:t_len, 4:a_q15, 5:b_q15,
  -- 6:p_in, 7:p_w, 8:p_scr, 9:tape_base,
  -- 10:b, 11:r, 12:t, 13:c, 14:h_prev, 15:h_new, 16:drv_q12,
  -- 17:tape_lo, 18:tape_hi, 19:h_idx, 20:idx, 21:bt,
  -- 22:dot(i64), 23:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 22 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 4, .i32Load 2 0, .localSet 1,
      .i32Const 8, .i32Load 2 0, .localSet 2,
      .i32Const 12, .i32Load 2 0, .localSet 3,
      .i32Const 16, .i32Load 2 0, .localSet 4,
      .i32Const 20, .i32Load 2 0, .localSet 5,
      .i32Const 64, .i32Load 2 0, .localSet 6,
      .i32Const 72, .i32Load 2 0, .localSet 7,
      .i32Const 76, .i32Load 2 0, .localSet 8,
      .localGet 2, .localGet 3, .i32Mul, .localTee 21,
      .localGet 0, .i32Mul, .i32Const 2, .i32Mul,
      .localGet 21, .i32Const 2, .i32Mul, .i32Add, .localSet 9,
      .i32Const 0, .localSet 10,
      .block .empty [.loop .empty [
        .localGet 10, .localGet 2, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 11,
        .block .empty [.loop .empty ([
          .localGet 11, .localGet 0, .i32GeU, .brIf 1,
          .i32Const 0, .localSet 14,
          .i32Const 0, .localSet 17,
          .i32Const 0, .localSet 18,
          .i32Const 0, .localSet 12,
          .block .empty [.loop .empty ([
            .localGet 12, .localGet 3, .i32GeU, .brIf 1,
            .i64Const 0, .localSet 22,
            .i32Const 0, .localSet 13,
            .block .empty [.loop .empty [
              .localGet 13, .localGet 1, .i32GeU, .brIf 1,
              .localGet 7, .localGet 11, .localGet 1, .i32Mul, .localGet 13, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
              .localGet 6, .localGet 10, .localGet 3, .i32Mul, .localGet 12, .i32Add, .localGet 1, .i32Mul, .localGet 13, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
              .i64Mul, .localGet 22, .i64Add, .localSet 22,
              .localGet 13, .i32Const 1, .i32Add, .localSet 13, .br 0]],
            .localGet 22] ++ opI64ShrClamp 23 10 (-32768) 32767 ++ [
            .localSet 16,
            .localGet 14, .localGet 16, .localGet 4, .localGet 5, .call idFwd, .localSet 15,
            .localGet 14, .localGet 16, .localGet 4, .localGet 5, .call idMask, .i32Const 0, .i32Ne,
            .ifElse .empty [
              .localGet 12, .i32Const 32, .i32LtU,
              .ifElse .empty [
                .localGet 17, .i32Const 1, .localGet 12, .i32Shl, .i32Or, .localSet 17
              ] [
                .localGet 12, .i32Const 64, .i32LtU,
                .ifElse .empty [
                  .localGet 18, .i32Const 1, .localGet 12, .i32Const 32, .i32Sub, .i32Shl, .i32Or, .localSet 18
                ] [] ] ] [],
            .localGet 10, .localGet 3, .i32Mul, .localGet 12, .i32Add, .localGet 0, .i32Mul, .localGet 11, .i32Add, .localTee 19,
            .i32Const 2, .i32Shl, .localGet 8, .i32Add, .localGet 15, .i32Store 2 0,
            .localGet 15, .localSet 14,
            .localGet 12, .i32Const 1, .i32Add, .localSet 12, .br 0])],
          .localGet 10, .localGet 0, .i32Mul, .localGet 11, .i32Add, .localSet 20,
          .localGet 8, .localGet 9, .localGet 20, .i32Const 2, .i32Mul, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 17, .i32Store 2 0,
          .localGet 8, .localGet 9, .localGet 20, .i32Const 2, .i32Mul, .i32Add, .i32Const 1, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 18, .i32Store 2 0,
          .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0])],
        .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntrySoftmaxCe256 (idExp2 idNegLog2 idCeGrad : Nat) : FuncDef :=
  -- locals (i32 0..17, i64 18):
  -- 0:d_out, 1:bt, 2:dh_base, 3:loss_base, 4:theta,
  -- 5:p_tgt, 6:p_scr, 7:bt_idx, 8:r, 9:max_z, 10:z,
  -- 11:dz, 12:ev, 13:sum_exp, 14:tgt, 15:p_q15, 16:ce_q12, 17:d_logit,
  -- 18:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 18 .i32 ++ [.i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 8, .i32Load 2 0, .i32Const 12, .i32Load 2 0, .i32Mul, .localTee 1,
      .localGet 0, .i32Mul, .localTee 2,
      .i32Const 2, .i32Mul, .localSet 3,
      .i32Const 24, .i32Load 2 0, .localSet 4,
      .i32Const 68, .i32Load 2 0, .localSet 5,
      .i32Const 76, .i32Load 2 0, .localSet 6,
      .i32Const 0, .localSet 7,
      .block .empty [.loop .empty [
        .localGet 7, .localGet 1, .i32GeU, .brIf 1,
        -- 1. max_z
        .i32Const (-2147483647), .localSet 9,
        .i32Const 0, .localSet 8,
        .block .empty [.loop .empty [
          .localGet 8, .localGet 0, .i32GeU, .brIf 1,
          .localGet 6, .localGet 7, .localGet 0, .i32Mul, .localGet 8, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 10,
          .localGet 9, .i32GtS,
          .ifElse .empty [.localGet 10, .localSet 9] [],
          .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0]],
        -- 2. exp2 & sum_exp
        .i32Const 0, .localSet 13,
        .i32Const 0, .localSet 8,
        .block .empty [.loop .empty [
          .localGet 8, .localGet 0, .i32GeU, .brIf 1,
          .localGet 6, .localGet 7, .localGet 0, .i32Mul, .localGet 8, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
          .localGet 9, .i32Sub, .localTee 11,
          .i32Const (-65536), .i32LtS, .ifElse .empty [.i32Const (-65536), .localSet 11] [],
          .localGet 11, .i32Const 0, .i32GtS, .ifElse .empty [.i32Const 0, .localSet 11] [],
          .localGet 11, .i32Const 5909, .i32Mul, .i32Const 12, .i32ShrS,
          .call idExp2, .localTee 12,
          .localGet 13, .i32Add, .localSet 13,
          .i32Const offCeExp, .localGet 8, .i32Const 2, .i32Shl, .i32Add, .localGet 12, .i32Store 2 0,
          .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0]],
        .localGet 13, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 13] [],
        -- 3. target clamp
        .localGet 5, .localGet 7, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 14,
        .localGet 14, .i32Const 0, .i32LtS, .ifElse .empty [.i32Const 0, .localSet 14] [],
        .localGet 14, .localGet 0, .i32Const 1, .i32Sub, .i32GtS, .ifElse .empty [.localGet 0, .i32Const 1, .i32Sub, .localSet 14] [],
        -- 4. p_q15, d_logit, ce_q12, surprise_flag
        .i32Const 0, .localSet 8,
        .block .empty [.loop .empty [
          .localGet 8, .localGet 0, .i32GeU, .brIf 1,
          .i32Const offCeExp, .localGet 8, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
          .i64ExtendI32U, .i64Const 32768, .i64Mul,
          .localGet 13, .i64ExtendI32U, .i64DivU, .i32WrapI64, .localSet 15,
          .localGet 15, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 15] [],
          .localGet 15, .i32Const 32768, .i32GtU, .ifElse .empty [.i32Const 32768, .localSet 15] [],
          .localGet 15, .localGet 8, .localGet 14, .i32Eq, .call idCeGrad, .localSet 17,
          .localGet 6, .localGet 2, .localGet 7, .localGet 0, .i32Mul, .i32Add, .localGet 8, .i32Add, .i32Const 2, .i32Shl, .i32Add,
          .localGet 17, .i32Store 2 0,
          .localGet 8, .localGet 14, .i32Eq,
          .ifElse .empty [
            .localGet 15, .call idNegLog2, .localSet 16,
            .localGet 6, .localGet 3, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 16, .i32Store 2 0,
            .localGet 6, .localGet 3, .localGet 1, .i32Add, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add,
            .localGet 16, .localGet 4, .i32GeS, .i32Store 2 0
          ] [],
          .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0]],
        .localGet 7, .i32Const 1, .i32Add, .localSet 7, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryBpttCeBwd (idAdj : Nat) : FuncDef :=
  -- locals (i32 0..22):
  -- 0:d_out, 1:b_sz, 2:t_len, 3:a_q15, 4:b_q15, 5:p_scr,
  -- 6:bt, 7:dh_base, 8:tape_base,
  -- 9:b, 10:r, 11:t, 12:idx, 13:tape_lo, 14:tape_hi,
  -- 15:dh_next, 16:h_idx, 17:h_cur, 18:hp, 19:d_loss, 20:dh_tot, 21:adj_ptr, 22:act_bit
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 23 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 8, .i32Load 2 0, .localSet 1,
      .i32Const 12, .i32Load 2 0, .localSet 2,
      .i32Const 16, .i32Load 2 0, .localSet 3,
      .i32Const 20, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .localGet 1, .localGet 2, .i32Mul, .localTee 6,
      .localGet 0, .i32Mul, .localTee 7,
      .i32Const 2, .i32Mul, .localGet 6, .i32Const 2, .i32Mul, .i32Add, .localSet 8,
      .i32Const 0, .localSet 9,
      .block .empty [.loop .empty [
        .localGet 9, .localGet 1, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 10,
        .block .empty [.loop .empty [
          .localGet 10, .localGet 0, .i32GeU, .brIf 1,
          .localGet 9, .localGet 0, .i32Mul, .localGet 10, .i32Add, .localSet 12,
          .localGet 5, .localGet 8, .localGet 12, .i32Const 2, .i32Mul, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 13,
          .localGet 5, .localGet 8, .localGet 12, .i32Const 2, .i32Mul, .i32Add, .i32Const 1, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 14,
          .i32Const 0, .localSet 15,
          .localGet 2, .localSet 11,
          .block .empty [.loop .empty [
            .localGet 11, .i32Eqz, .brIf 1,
            .localGet 11, .i32Const 1, .i32Sub, .localSet 11,
            .localGet 9, .localGet 2, .i32Mul, .localGet 11, .i32Add, .localGet 0, .i32Mul, .localGet 10, .i32Add, .localTee 16,
            .i32Const 2, .i32Shl, .localGet 5, .i32Add, .i32Load 2 0, .localSet 17,
            .localGet 11, .i32Const 0, .i32GtU,
            .ifElse (.val .i32) [
              .localGet 5, .localGet 9, .localGet 2, .i32Mul, .localGet 11, .i32Const 1, .i32Sub, .i32Add,
              .localGet 0, .i32Mul, .localGet 10, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0
            ] [.i32Const 0], .localSet 18,
            .localGet 5, .localGet 7, .localGet 16, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 19,
            .localGet 15, .localGet 19, .i32Add, .call fnSat16, .localSet 20,
            .localGet 11, .i32Const 32, .i32LtU,
            .ifElse (.val .i32) [.localGet 13, .localGet 11, .i32ShrU, .i32Const 1, .i32And] [
              .localGet 11, .i32Const 64, .i32LtU,
              .ifElse (.val .i32) [.localGet 14, .localGet 11, .i32Const 32, .i32Sub, .i32ShrU, .i32Const 1, .i32And] [.i32Const 0]],
            .localSet 22,
            .i32Const f8ArenaStart, .globalSet 0,
            .localGet 20, .localGet 18, .localGet 17, .localGet 3, .localGet 4, .localGet 22,
            .call idAdj, .localSet 21,
            .localGet 5, .localGet 7, .localGet 16, .i32Add, .i32Const 2, .i32Shl, .i32Add,
            .localGet 21, .i32Load 2 4, .i32Store 2 0,
            .localGet 21, .i32Load 2 0, .localSet 15,
            .br 0]],
          .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
        .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
      .i32Const 0 ] }

/-- Clamp an `i64` on top of stack after runtime arithmetic right shift `shLocal` to `[-preLim, preLim]`, leaving `i32`. -/
private def opI64ShrClampDyn (tmp64 : Nat) (shLocal preLimLocal : Nat) : List Op :=
  [.localGet shLocal, .i64ExtendI32U, .i64ShrS, .localSet tmp64,
   .localGet tmp64, .i32Const 0, .localGet preLimLocal, .i32Sub, .i64ExtendI32S, .i64LtS,
   .ifElse .empty [.i32Const 0, .localGet preLimLocal, .i32Sub, .i64ExtendI32S, .localSet tmp64] [],
   .localGet tmp64, .localGet preLimLocal, .i64ExtendI32S, .i64GtS,
   .ifElse .empty [.localGet preLimLocal, .i64ExtendI32S, .localSet tmp64] [],
   .localGet tmp64, .i32WrapI64]

private def mkWasmEntryBennaFusiReconcile (idBf : Nat) : FuncDef :=
  -- 0:n, 1:surp, 2:clamp_abs, 3:mode, 4:p_w, 5:p_scr, 6:idx, 7:u0, 8:u1, 9:u2, 10:u3, 11:rp, 12:r0, 13:r1, 14:r2, 15:ptr
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 16 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 24, .i32Load 2 0, .localSet 1,
      .i32Const 40, .i32Load 2 0, .localSet 2,
      .i32Const 44, .i32Load 2 0, .localSet 3,
      .i32Const 72, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty [
        .localGet 6, .localGet 0, .i32GeU, .brIf 1,
        .localGet 5, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 7,
        .localGet 5, .localGet 0, .localGet 6, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 8,
        .localGet 5, .i32Const 2, .localGet 0, .i32Mul, .localGet 6, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 9,
        .localGet 5, .i32Const 3, .localGet 0, .i32Mul, .localGet 6, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 10,
        .localGet 5, .i32Const 4, .localGet 0, .i32Mul, .localGet 6, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 11,
        .i32Const 24, .i32Shl, .i32Const 24, .i32ShrS, .localSet 12,
        .localGet 11, .i32Const 16, .i32Shl, .i32Const 24, .i32ShrS, .localSet 13,
        .localGet 11, .i32Const 8, .i32Shl, .i32Const 24, .i32ShrS, .localSet 14,
        .i32Const f8ArenaStart, .globalSet 0,
        .localGet 7, .localGet 8, .localGet 9, .localGet 10,
        .localGet 12, .localGet 13, .localGet 14,
        .localGet 4, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localGet 7, .i32Sub,
        .localGet 1, .localGet 2, .localGet 3,
        .call idBf, .localSet 15,
        .localGet 5, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .localGet 15, .i32Load 2 0, .i32Store 2 0,
        .localGet 5, .localGet 0, .localGet 6, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 15, .i32Load 2 4, .i32Store 2 0,
        .localGet 5, .i32Const 2, .localGet 0, .i32Mul, .localGet 6, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 15, .i32Load 2 8, .i32Store 2 0,
        .localGet 5, .i32Const 3, .localGet 0, .i32Mul, .localGet 6, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 15, .i32Load 2 12, .i32Store 2 0,
        .localGet 5, .i32Const 4, .localGet 0, .i32Mul, .localGet 6, .i32Add, .i32Const 2, .i32Shl, .i32Add,
        .localGet 15, .i32Load 2 16, .i32Const 255, .i32And,
        .localGet 15, .i32Load 2 20, .i32Const 255, .i32And, .i32Const 8, .i32Shl, .i32Or,
        .localGet 15, .i32Load 2 24, .i32Const 255, .i32And, .i32Const 16, .i32Shl, .i32Or, .i32Store 2 0,
        .localGet 4, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .localGet 15, .i32Load 2 0, .i32Store 2 0,
        .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryBennaFusiMomentum (idLyap idBf : Nat) : FuncDef :=
  -- 0:n, 1:bt, 2:max_step, 3:surp, 4:lr, 5:wd_sh, 6:clamp_abs, 7:p_w, 8:p_scr,
  -- 9:idx, 10:u0, 11:u1, 12:u2, 13:u3, 14:rp, 15:r0, 16:r1, 17:r2, 18:lm_ptr, 19:bf_ptr
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 20 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 4, .i32Load 2 0, .localSet 1,
      .i32Const 16, .i32Load 2 0, .localSet 2,
      .i32Const 24, .i32Load 2 0, .localSet 3,
      .i32Const 28, .i32Load 2 0, .localSet 4,
      .i32Const 36, .i32Load 2 0, .localSet 5,
      .i32Const 40, .i32Load 2 0, .localSet 6,
      .i32Const 72, .i32Load 2 0, .localSet 7,
      .i32Const 76, .i32Load 2 0, .localSet 8,
      .i32Const 0, .localSet 9,
      .block .empty [.loop .empty [
        .localGet 9, .localGet 0, .i32GeU, .brIf 1,
        .localGet 8, .localGet 9, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 10,
        .localGet 8, .localGet 0, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 11,
        .localGet 8, .i32Const 2, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 12,
        .localGet 8, .i32Const 3, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 13,
        .localGet 8, .i32Const 4, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 14,
        .i32Const 24, .i32Shl, .i32Const 24, .i32ShrS, .localSet 15,
        .localGet 14, .i32Const 16, .i32Shl, .i32Const 24, .i32ShrS, .localSet 16,
        .localGet 14, .i32Const 8, .i32Shl, .i32Const 24, .i32ShrS, .localSet 17,
        .i32Const f8ArenaStart, .globalSet 0,
        .localGet 10,
        .localGet 7, .localGet 0, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 7, .i32Const 2, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 4, .localGet 1, .localGet 5, .localGet 2, .localGet 6,
        .call idLyap, .localSet 18,
        .localGet 7, .localGet 0, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 18, .i32Load 2 0, .i32Store 2 0,
        .localGet 10, .localGet 11, .localGet 12, .localGet 13,
        .localGet 15, .localGet 16, .localGet 17,
        .localGet 18, .i32Load 2 4,
        .localGet 3, .localGet 6, .i32Const 1,
        .call idBf, .localSet 19,
        .localGet 8, .localGet 9, .i32Const 2, .i32Shl, .i32Add, .localGet 19, .i32Load 2 0, .i32Store 2 0,
        .localGet 8, .localGet 0, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 19, .i32Load 2 4, .i32Store 2 0,
        .localGet 8, .i32Const 2, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 19, .i32Load 2 8, .i32Store 2 0,
        .localGet 8, .i32Const 3, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 19, .i32Load 2 12, .i32Store 2 0,
        .localGet 8, .i32Const 4, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add,
        .localGet 19, .i32Load 2 16, .i32Const 255, .i32And,
        .localGet 19, .i32Load 2 20, .i32Const 255, .i32And, .i32Const 8, .i32Shl, .i32Or,
        .localGet 19, .i32Load 2 24, .i32Const 255, .i32And, .i32Const 16, .i32Shl, .i32Or, .i32Store 2 0,
        .localGet 7, .localGet 9, .i32Const 2, .i32Shl, .i32Add, .localGet 19, .i32Load 2 0, .i32Store 2 0,
        .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryAddByteBias256 (idBias : Nat) : FuncDef :=
  -- 0:total, 1:p_in, 2:p_scr, 3:idx
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 4 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 64, .i32Load 2 0, .localSet 1,
      .i32Const 76, .i32Load 2 0, .localSet 2,
      .i32Const 0, .localSet 3,
      .block .empty [.loop .empty [
        .localGet 3, .localGet 0, .i32GeU, .brIf 1,
        .localGet 2, .localGet 3, .i32Const 2, .i32Shl, .i32Add,
        .localGet 2, .localGet 3, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 1, .localGet 3, .i32Const 255, .i32And, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .call idBias, .i32Store 2 0,
        .localGet 3, .i32Const 1, .i32Add, .localSet 3, .br 0]],
      .i32Const 0 ] }

-- Byte strides from the ParAD six-buffer ABI. For contiguous elements an immediate
-- offset covers the same address within the bounded Wasm allocation.
private def wasmDotLoad (ptr : Nat) (stride : Option Nat) (tap : Nat) : List Op :=
  match stride, tap with
  | _, 0 => [.localGet ptr, .i32Load 2 0]
  | none, n => [.localGet ptr, .i32Load 2 (n * 4)]
  | some s, n =>
    [.localGet ptr, .localGet s] ++
    (if n == 1 then [] else [.i32Const (Int.ofNat n), .i32Mul]) ++
    [.i32Add, .i32Load 2 0]

private def wasmDotAdvance (ptr : Nat) (stride : Option Nat) (taps : Nat) : List Op :=
  [.localGet ptr] ++ (match stride with
    | none => [.i32Const (Int.ofNat (4 * taps))]
    | some s =>
      [.localGet s] ++ (if taps == 1 then [] else [.i32Const (Int.ofNat taps), .i32Mul])) ++
    [.i32Add, .localSet ptr]

-- Arithmetic used by the split below: a, b, c, d are already widened
-- products, and every addition takes place in the Wasm i64 residue ring.
example (even odd a b c d : BitVec 64) :
    ((even + a) + c) + ((odd + b) + d) =
    (((((even + odd) + a) + b) + c) + d) := by
  ac_rfl

/-- Widening dense dot product over two strided, exposed host intervals.
The two accumulators only reassociate modulo-2^64 addition; all product widths,
visited taps, and the downstream shift/clamp order stay unchanged. -/
private def wasmDenseDot (n j pA pB sum0 sum1 : Nat) (sA sB : Option Nat)
    (afterTap : List Op := []) : List Op :=
  let tap (offset accum : Nat) :=
    wasmDotLoad pA sA offset ++ [.i64ExtendI32S] ++
    wasmDotLoad pB sB offset ++ [.i64ExtendI32S, .i64Mul, .localGet accum, .i64Add, .localSet accum] ++ afterTap
  let advance (count : Nat) :=
    wasmDotAdvance pA sA count ++ wasmDotAdvance pB sB count ++
    [.localGet j, .i32Const (Int.ofNat count), .i32Add, .localSet j]
  [.i64Const 0, .localSet sum0, .i64Const 0, .localSet sum1, .i32Const 0, .localSet j,
   -- j is a multiple of 4 in this loop, so j+3 never overflows.
   .block .empty [.loop .empty (
     [.localGet j, .i32Const 3, .i32Add, .localGet n, .i32GeU, .brIf 1] ++
     tap 0 sum0 ++ tap 1 sum1 ++ tap 2 sum0 ++ tap 3 sum1 ++ advance 4 ++ [.br 0])],
   .block .empty [.loop .empty (
     [.localGet j, .localGet n, .i32GeU, .brIf 1] ++ tap 0 sum0 ++ advance 1 ++ [.br 0])],
   .localGet sum0, .localGet sum1, .i64Add, .localSet sum0]

-- Forward and diagnostic admission read the same ABI dimension words:
-- outputs, input width, then actual submitted rows, including padding.
private def denseFwdShape (first : Nat) : List Op :=
  [.i32Const 0, .i32Load 2 0, .localSet first,
   .i32Const 4, .i32Load 2 0, .localSet (first + 1),
   .i32Const 8, .i32Load 2 0, .localSet (first + 2)]

private def denseWorkShapeGuard (first : Nat) : List Op :=
  [first, first + 1, first + 2].flatMap fun dim =>
    [.localGet dim, .i32Eqz,
     .localGet dim, .i32Const (Int.ofNat DenseWork.axisMax), .i32GtU, .i32Or,
     .ifElse .empty [.i32Const (-1), .ret] []]

/-- Diagnostic Wasm uses an extra private global to count the actual inner
    taps. It rejects zero/out-of-profile dimensions before touching payload
    buffers, and returns visits only after completing every output row.
    Ordinary artifacts use the same body without any meter or cap. -/
private def mkWasmEntryDenseFwd (idDense : Nat) (visits : Bool := false) : FuncDef :=
  let setup := if visits then denseWorkShapeGuard 0 ++
    [.i32Const 0, .globalSet 1] else []
  let tap : List Op := if visits then [.globalGet 1, .i32Const 1, .i32Add, .globalSet 1] else []
  let result : Op := if visits then .globalGet 1 else .i32Const 0
  -- 0:m, 1:k, 2:n, 3:sh, 4:lim, 5:pre_lim, 6:use_bias, 7:p_in, 8:p_tgt, 9:p_w, 10:p_scr, 11:t, 12:r, 13:j, 14:b_val, 15:beta_q12, 16:shifted, 17:acc(i64), 18:tmp64(i64), 19:in_row, 20:w_row, 21:odd_acc(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 17 .i32 ++ [.i64, .i64, .i32, .i32, .i64]
    body := denseFwdShape 0 ++ setup ++ [
      .i32Const 12, .i32Load 2 0, .localTee 3, .i32Const 30, .i32GtU, .ifElse .empty [.i32Const 30, .localSet 3] [],
      .i32Const 40, .i32Load 2 0, .localTee 4, .i32Const 1, .i32LtS, .ifElse .empty [.i32Const 1, .localSet 4] [],
      .localGet 4, .i32Const 65536, .i32GtS, .ifElse (.val .i32) [.localGet 4] [.i32Const 65536], .localSet 5,
      .i32Const 44, .i32Load 2 0, .localSet 6,
      .i32Const 64, .i32Load 2 0, .localSet 7,
      .i32Const 68, .i32Load 2 0, .localSet 8,
      .i32Const 72, .i32Load 2 0, .localSet 9,
      .i32Const 76, .i32Load 2 0, .localSet 10,
      .i32Const 32, .i32Load 2 0, .localSet 15,
      .i32Const 0, .localSet 11,
      .block .empty [.loop .empty [
        .localGet 11, .localGet 2, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 12,
        .block .empty [.loop .empty ([
          .localGet 12, .localGet 0, .i32GeU, .brIf 1,
          .localGet 8, .localGet 11, .localGet 1, .i32Mul, .i32Const 2, .i32Shl, .i32Add, .localSet 19,
          .localGet 7, .localGet 12, .localGet 1, .i32Mul, .i32Const 2, .i32Shl, .i32Add, .localSet 20] ++
          wasmDenseDot 1 13 20 19 17 21 none none tap ++ [
          .localGet 6, .ifElse (.val .i32) [.localGet 9, .localGet 12, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0] [.i32Const 0], .localSet 14,
          .localGet 17] ++ opI64ShrClampDyn 18 3 5 ++ [.localSet 16,
          .localGet 15, .i32Const 0, .i32GtS, .ifElse .empty ([
            .localGet 16, .i64ExtendI32S, .localGet 15, .i64ExtendI32S, .i64Mul,
            .i64Const 12, .i64ShrS, .localTee 18,
            .i32Const 0, .localGet 5, .i32Sub, .i64ExtendI32S, .i64LtS,
            .ifElse .empty [.i32Const 0, .localGet 5, .i32Sub, .i64ExtendI32S, .localSet 18] [],
            .localGet 18, .localGet 5, .i64ExtendI32S, .i64GtS,
            .ifElse .empty [.localGet 5, .i64ExtendI32S, .localSet 18] [],
            .localGet 18, .i32WrapI64, .localSet 16]) [],
          .localGet 10, .localGet 11, .localGet 0, .i32Mul, .localGet 12, .i32Add, .i32Const 2, .i32Shl, .i32Add,
          .localGet 16, .localGet 14, .localGet 4, .call idDense, .i32Store 2 0,
          .localGet 12, .i32Const 1, .i32Add, .localSet 12, .br 0])],
        .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0]],
      result ] }

/-- Opt-in admission for a single dense forward probe, in logical taps
    only. No payload memory or visit counter is touched on denial. Capacity
    is an explicit call argument, not a world balance or physical tariff.
    -1: unsupported dimensions; -2: not enough positive credits.
    An admitted call returns the actual visit count from the same emitter. -/
private def mkWasmEntryDenseWorkCap (meter : Nat) : FuncDef :=
  { sig := { params := [.i32], results := [.i32] }
    locals := List.replicate 3 .i32
    body := denseFwdShape 1 ++ denseWorkShapeGuard 1 ++ [
      .localGet 0, .i32Const 0, .i32LeS,
      .ifElse .empty [.i32Const (-2), .ret] [],
      -- The shape guard and DenseWork.count_fits_i32 bound each product.
      .localGet 1, .localGet 2, .i32Mul, .localGet 3, .i32Mul,
      .localGet 0, .i32GtU, .ifElse .empty [.i32Const (-2), .ret] [],
      .call meter ] }

private def mkWasmEntryDenseBwdIn (idDense : Nat) : FuncDef :=
  -- 0:m, 1:k, 2:n, 3:sh, 4:lim, 5:pre_lim, 6:p_in, 7:p_tgt, 8:p_scr, 9:t, 10:c, 11:r, 12:beta_q12, 13:shifted, 14:acc(i64), 15:tmp64(i64), 16:w_col, 17:dy_row, 18:w_stride, 19:odd_acc(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 14 .i32 ++ [.i64, .i64, .i32, .i32, .i32, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 4, .i32Load 2 0, .localSet 1,
      .i32Const 8, .i32Load 2 0, .localSet 2,
      .i32Const 12, .i32Load 2 0, .localTee 3, .i32Const 30, .i32GtU, .ifElse .empty [.i32Const 30, .localSet 3] [],
      .i32Const 40, .i32Load 2 0, .localTee 4, .i32Const 1, .i32LtS, .ifElse .empty [.i32Const 1, .localSet 4] [],
      .localGet 4, .i32Const 65536, .i32GtS, .ifElse (.val .i32) [.localGet 4] [.i32Const 65536], .localSet 5,
      .i32Const 64, .i32Load 2 0, .localSet 6,
      .i32Const 68, .i32Load 2 0, .localSet 7,
      .i32Const 76, .i32Load 2 0, .localSet 8,
      .i32Const 32, .i32Load 2 0, .localSet 12,
      .localGet 1, .i32Const 2, .i32Shl, .localSet 18,
      .i32Const 0, .localSet 9,
      .block .empty [.loop .empty [
        .localGet 9, .localGet 2, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 10,
        .block .empty [.loop .empty ([
          .localGet 10, .localGet 1, .i32GeU, .brIf 1,
          .localGet 6, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .localSet 16,
          .localGet 7, .localGet 9, .localGet 0, .i32Mul, .i32Const 2, .i32Shl, .i32Add, .localSet 17] ++
          wasmDenseDot 0 11 16 17 14 19 (some 18) none ++ [
          .localGet 14] ++ opI64ShrClampDyn 15 3 5 ++ [.localSet 13,
          .localGet 12, .i32Const 0, .i32GtS, .ifElse .empty ([
            .localGet 13, .i64ExtendI32S, .localGet 12, .i64ExtendI32S, .i64Mul,
            .i64Const 12, .i64ShrS, .localTee 15,
            .i32Const 0, .localGet 5, .i32Sub, .i64ExtendI32S, .i64LtS,
            .ifElse .empty [.i32Const 0, .localGet 5, .i32Sub, .i64ExtendI32S, .localSet 15] [],
            .localGet 15, .localGet 5, .i64ExtendI32S, .i64GtS,
            .ifElse .empty [.localGet 5, .i64ExtendI32S, .localSet 15] [],
            .localGet 15, .i32WrapI64, .localSet 13]) [],
          .localGet 8, .localGet 9, .localGet 1, .i32Mul, .localGet 10, .i32Add, .i32Const 2, .i32Shl, .i32Add,
          .localGet 13, .i32Const 0, .localGet 4, .call idDense, .i32Store 2 0,
          .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0])],
        .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryDenseOuterGrad (idDense : Nat) : FuncDef :=
  -- 0:m, 1:k, 2:n, 3:sh, 4:lim, 5:pre_lim, 6:p_in, 7:p_tgt, 8:p_scr, 9:r, 10:c, 11:t, 12:acc(i64), 13:tmp64(i64), 14:dy_col, 15:x_col, 16:dy_stride, 17:x_stride, 18:odd_acc(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 12 .i32 ++ [.i64, .i64, .i32, .i32, .i32, .i32, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 4, .i32Load 2 0, .localSet 1,
      .i32Const 8, .i32Load 2 0, .localSet 2,
      .i32Const 12, .i32Load 2 0, .localTee 3, .i32Const 30, .i32GtU, .ifElse .empty [.i32Const 30, .localSet 3] [],
      .i32Const 40, .i32Load 2 0, .localTee 4, .i32Const 1, .i32LtS, .ifElse .empty [.i32Const 1, .localSet 4] [],
      .localGet 4, .i32Const 65536, .i32GtS, .ifElse (.val .i32) [.localGet 4] [.i32Const 65536], .localSet 5,
      .i32Const 64, .i32Load 2 0, .localSet 6,
      .i32Const 68, .i32Load 2 0, .localSet 7,
      .i32Const 76, .i32Load 2 0, .localSet 8,
      .localGet 0, .i32Const 2, .i32Shl, .localSet 16,
      .localGet 1, .i32Const 2, .i32Shl, .localSet 17,
      .i32Const 0, .localSet 9,
      .block .empty [.loop .empty [
        .localGet 9, .localGet 0, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 10,
        .block .empty [.loop .empty ([
          .localGet 10, .localGet 1, .i32GeU, .brIf 1,
          .localGet 6, .localGet 9, .i32Const 2, .i32Shl, .i32Add, .localSet 14,
          .localGet 7, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .localSet 15] ++
          wasmDenseDot 2 11 14 15 12 18 (some 16) (some 17) ++ [
          .localGet 8, .localGet 9, .localGet 1, .i32Mul, .localGet 10, .i32Add, .i32Const 2, .i32Shl, .i32Add,
          .localGet 12] ++ opI64ShrClampDyn 13 3 5 ++ [.i32Const 0, .localGet 4, .call idDense, .i32Store 2 0,
          .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0])],
        .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryRmsNormFwd (idRmsScale : Nat) : FuncDef :=
  -- 0:dim, 1:bt, 2:tr, 3:p_in, 4:p_w, 5:p_scr, 6:t, 7:i, 8:base, 9:v, 10:inv_rms, 11:sq(i64), 12:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 11 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localTee 0, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 0] [],
      .i32Const 8, .i32Load 2 0, .localSet 1,
      .i32Const 24, .i32Load 2 0, .localSet 2,
      .i32Const 64, .i32Load 2 0, .localSet 3,
      .i32Const 72, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty ([
        .localGet 6, .localGet 1, .i32GeU, .brIf 1,
        .localGet 6, .localGet 0, .i32Mul, .localSet 8,
        .i64Const 0, .localSet 11,
        .i32Const 0, .localSet 7,
        .block .empty [.loop .empty [
          .localGet 7, .localGet 0, .i32GeU, .brIf 1,
          .localGet 3, .localGet 8, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 9,
          .i64ExtendI32S, .localGet 9, .i64ExtendI32S, .i64Mul, .localGet 11, .i64Add, .localSet 11,
          .localGet 7, .i32Const 1, .i32Add, .localSet 7, .br 0]],
        .localGet 11, .localGet 0, .i64ExtendI32U, .i64DivS, .localSet 12,
        .localGet 12, .i64Const 2147483647, .i64GtS, .ifElse .empty [.i64Const 2147483647, .localSet 12] [],
        .localGet 12, .i32WrapI64, .localGet 2, .call idRmsScale, .localTee 10,
        .localGet 4, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .localGet 10, .i32Store 2 0, .drop,
        .i32Const 0, .localSet 7,
        .block .empty [.loop .empty ([
          .localGet 7, .localGet 0, .i32GeU, .brIf 1,
          .localGet 5, .localGet 8, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add,
          .localGet 3, .localGet 8, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
          .localGet 10, .i64ExtendI32S, .i64Mul] ++ opI64ShrClamp 12 12 (-16384) 16384 ++ [.i32Store 2 0,
          .localGet 7, .i32Const 1, .i32Add, .localSet 7, .br 0])],
        .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0])],
      .i32Const 0 ] }

private def mkWasmEntryRmsNormBwd (idRmsBwd : Nat) : FuncDef :=
  -- 0:dim, 1:bt, 2:tr, 3:denom, 4:p_in, 5:p_tgt, 6:p_w, 7:p_scr, 8:t, 9:i, 10:base, 11:dot_q12, 12:inv_rms, 13:dot(i64), 14:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 13 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localTee 0, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 0] [],
      .i32Const 8, .i32Load 2 0, .localSet 1,
      .i32Const 24, .i32Load 2 0, .localTee 2, .i32Const 1, .i32LtS, .ifElse .empty [.i32Const 1, .localSet 2] [],
      .localGet 2, .localGet 2, .i32Mul, .i32Const 12, .i32ShrU, .localTee 3, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 3] [],
      .localGet 0, .localGet 3, .i32Mul, .localTee 3, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 3] [],
      .i32Const 64, .i32Load 2 0, .localSet 4,
      .i32Const 68, .i32Load 2 0, .localSet 5,
      .i32Const 72, .i32Load 2 0, .localSet 6,
      .i32Const 76, .i32Load 2 0, .localSet 7,
      .i32Const 0, .localSet 8,
      .block .empty [.loop .empty [
        .localGet 8, .localGet 1, .i32GeU, .brIf 1,
        .localGet 8, .localGet 0, .i32Mul, .localSet 10,
        .i64Const 0, .localSet 13,
        .i32Const 0, .localSet 9,
        .block .empty [.loop .empty [
          .localGet 9, .localGet 0, .i32GeU, .brIf 1,
          .localGet 4, .localGet 10, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
          .localGet 5, .localGet 10, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
          .i64Mul, .localGet 13, .i64Add, .localSet 13,
          .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
        .localGet 13, .localGet 3, .i64ExtendI32U, .i64DivS, .localSet 14,
        .localGet 14, .i64Const (-65536), .i64LtS, .ifElse .empty [.i64Const (-65536), .localSet 14] [],
        .localGet 14, .i64Const 65536, .i64GtS, .ifElse .empty [.i64Const 65536, .localSet 14] [],
        .localGet 14, .i32WrapI64, .localSet 11,
        .localGet 6, .localGet 8, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 12,
        .i32Const 0, .localSet 9,
        .block .empty [.loop .empty [
          .localGet 9, .localGet 0, .i32GeU, .brIf 1,
          .localGet 7, .localGet 10, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add,
          .localGet 4, .localGet 10, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
          .localGet 5, .localGet 10, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
          .localGet 12, .localGet 11, .localGet 2,
          .call idRmsBwd, .i32Store 2 0,
          .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
        .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntrySwigluFwdBwd (idSwiglu : Nat) : FuncDef :=
  -- 0:total, 1:mode, 2:p_in, 3:p_tgt, 4:p_w, 5:p_scr, 6:idx, 7:ptr
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 8 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 44, .i32Load 2 0, .localSet 1,
      .i32Const 64, .i32Load 2 0, .localSet 2,
      .i32Const 68, .i32Load 2 0, .localSet 3,
      .i32Const 72, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty [
        .localGet 6, .localGet 0, .i32GeU, .brIf 1,
        .i32Const f8ArenaStart, .globalSet 0,
        .localGet 2, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 3, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 1, .ifElse (.val .i32) [.localGet 4, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0] [.i32Const 0],
        .call idSwiglu, .localSet 7,
        .localGet 1, .i32Eqz,
        .ifElse .empty [
          .localGet 5, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .localGet 7, .i32Load 2 0, .i32Store 2 0
        ] [
          .localGet 5, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .localGet 7, .i32Load 2 4, .i32Store 2 0,
          .localGet 5, .localGet 0, .localGet 6, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 7, .i32Load 2 8, .i32Store 2 0
        ],
        .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntrySparseMoeRouteGate (idMoeGate : Nat) : FuncDef :=
  -- 0:n, 1:slot_e, 2:active_e, 3:p_in, 4:p_scr, 5:idx
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 6 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 16, .i32Load 2 0, .localSet 1,
      .i32Const 20, .i32Load 2 0, .localSet 2,
      .i32Const 64, .i32Load 2 0, .localSet 3,
      .i32Const 76, .i32Load 2 0, .localSet 4,
      .i32Const 0, .localSet 5,
      .block .empty [.loop .empty [
        .localGet 5, .localGet 0, .i32GeU, .brIf 1,
        .localGet 4, .localGet 5, .i32Const 2, .i32Shl, .i32Add,
        .localGet 1, .localGet 2,
        .localGet 3, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .call idMoeGate, .i32Store 2 0,
        .localGet 5, .i32Const 1, .i32Add, .localSet 5, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryBoltzmannCdfWeights (idBoltz : Nat) : FuncDef :=
  -- 0:k, 1:inv_t, 2:p_in, 3:p_scr, 4:j, 5:max_z, 6:v, 7:sum_w, 8:w
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 9 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localTee 0, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 0] [],
      .localGet 0, .i32Const 16, .i32GtU, .ifElse .empty [.i32Const 16, .localSet 0] [],
      .i32Const 28, .i32Load 2 0, .localSet 1,
      .i32Const 64, .i32Load 2 0, .localSet 2,
      .i32Const 76, .i32Load 2 0, .localSet 3,
      .localGet 2, .i32Load 2 0, .localSet 5,
      .i32Const 1, .localSet 4,
      .block .empty [.loop .empty [
        .localGet 4, .localGet 0, .i32GeU, .brIf 1,
        .localGet 2, .localGet 4, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 6,
        .localGet 5, .i32GtS, .ifElse .empty [.localGet 6, .localSet 5] [],
        .localGet 4, .i32Const 1, .i32Add, .localSet 4, .br 0]],
      .i32Const 0, .localSet 7,
      .i32Const 0, .localSet 4,
      .block .empty [.loop .empty [
        .localGet 4, .localGet 0, .i32GeU, .brIf 1,
        .localGet 2, .localGet 4, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 5, .localGet 1, .call idBoltz, .localTee 8,
        .localGet 7, .i32Add, .localSet 7,
        .localGet 3, .localGet 4, .i32Const 2, .i32Shl, .i32Add, .localGet 8, .i32Store 2 0,
        .localGet 4, .i32Const 1, .i32Add, .localSet 4, .br 0]],
      .localGet 3, .localGet 0, .i32Const 2, .i32Shl, .i32Add, .localGet 7, .i32Store 2 0,
      .i32Const 0 ] }

private def offDeltaRow : Nat := 3200

private def mkWasmEntryMupBennaFusiMomentum (idMupMom idBf : Nat) : FuncDef :=
  -- 0:n, 1:bt, 2:fan_in, 3:max_step, 4:surprise, 5:lr_q12, 6:wd_shift, 7:r_bound, 8:apply_gain,
  -- 9:p_w, 10:p_scr, 11:idx, 12:u0, 13:u1, 14:u2, 15:u3, 16:rp, 17:r0, 18:r1, 19:r2, 20:lm_ptr, 21:bf_ptr
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 22 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 4, .i32Load 2 0, .localSet 1,
      .i32Const 8, .i32Load 2 0, .localSet 2,
      .i32Const 16, .i32Load 2 0, .localSet 3,
      .i32Const 24, .i32Load 2 0, .localSet 4,
      .i32Const 28, .i32Load 2 0, .localSet 5,
      .i32Const 36, .i32Load 2 0, .localSet 6,
      .i32Const 40, .i32Load 2 0, .localSet 7,
      .i32Const 44, .i32Load 2 0, .localSet 8,
      .i32Const 72, .i32Load 2 0, .localSet 9,
      .i32Const 76, .i32Load 2 0, .localSet 10,
      .i32Const 0, .localSet 11,
      .block .empty [.loop .empty [
        .localGet 11, .localGet 0, .i32GeU, .brIf 1,
        .localGet 10, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 12,
        .localGet 10, .localGet 0, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 13,
        .localGet 10, .i32Const 2, .localGet 0, .i32Mul, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 14,
        .localGet 10, .i32Const 3, .localGet 0, .i32Mul, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 15,
        .localGet 10, .i32Const 4, .localGet 0, .i32Mul, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 16,
        .i32Const 24, .i32Shl, .i32Const 24, .i32ShrS, .localSet 17,
        .localGet 16, .i32Const 16, .i32Shl, .i32Const 24, .i32ShrS, .localSet 18,
        .localGet 16, .i32Const 8, .i32Shl, .i32Const 24, .i32ShrS, .localSet 19,
        .i32Const f8ArenaStart, .globalSet 0,
        .localGet 12,
        .localGet 9, .localGet 0, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 9, .i32Const 2, .localGet 0, .i32Mul, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 5, .localGet 1, .localGet 2, .localGet 6, .localGet 3, .localGet 7,
        .call idMupMom, .localSet 20,
        .localGet 9, .localGet 0, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 20, .i32Load 2 0, .i32Store 2 0,
        .localGet 12, .localGet 13, .localGet 14, .localGet 15,
        .localGet 17, .localGet 18, .localGet 19,
        .localGet 20, .i32Load 2 4,
        .localGet 4, .localGet 7, .localGet 8,
        .call idBf, .localSet 21,
        .localGet 10, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .localGet 21, .i32Load 2 0, .i32Store 2 0,
        .localGet 10, .localGet 0, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 21, .i32Load 2 4, .i32Store 2 0,
        .localGet 10, .i32Const 2, .localGet 0, .i32Mul, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 21, .i32Load 2 8, .i32Store 2 0,
        .localGet 10, .i32Const 3, .localGet 0, .i32Mul, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add, .localGet 21, .i32Load 2 12, .i32Store 2 0,
        .localGet 10, .i32Const 4, .localGet 0, .i32Mul, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add,
        .localGet 21, .i32Load 2 16, .i32Const 255, .i32And,
        .localGet 21, .i32Load 2 20, .i32Const 255, .i32And, .i32Const 8, .i32Shl, .i32Or,
        .localGet 21, .i32Load 2 24, .i32Const 255, .i32And, .i32Const 16, .i32Shl, .i32Or, .i32Store 2 0,
        .localGet 9, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .localGet 21, .i32Load 2 0, .i32Store 2 0,
        .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntrySoftmaxCeSalient (idExp2 idNegLog2 idCeSal : Nat) : FuncDef :=
  -- 0:d_out, 1:bt, 2:p_in, 3:p_tgt, 4:p_w, 5:p_scr, 6:bt_idx, 7:r, 8:max_z, 9:z, 10:sum_exp, 11:meta, 12:tgt, 13:sal, 14:p_q15, 15:ev
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 16 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 8, .i32Load 2 0, .localSet 1,
      .i32Const 64, .i32Load 2 0, .localSet 2,
      .i32Const 68, .i32Load 2 0, .localSet 3,
      .i32Const 72, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty [
        .localGet 6, .localGet 1, .i32GeU, .brIf 1,
        .i32Const (-2147483647), .localSet 8,
        .i32Const 0, .localSet 7,
        .block .empty [.loop .empty [
          .localGet 7, .localGet 0, .i32GeU, .brIf 1,
          .localGet 2, .localGet 6, .localGet 0, .i32Mul, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 9,
          .localGet 8, .i32GtS, .ifElse .empty [.localGet 9, .localSet 8] [],
          .localGet 7, .i32Const 1, .i32Add, .localSet 7, .br 0]],
        .i32Const 0, .localSet 10,
        .i32Const 0, .localSet 7,
        .block .empty [.loop .empty [
          .localGet 7, .localGet 0, .i32GeU, .brIf 1,
          .localGet 2, .localGet 6, .localGet 0, .i32Mul, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
          .localGet 8, .i32Sub, .localTee 9,
          .i32Const (-65536), .i32LtS, .ifElse .empty [.i32Const (-65536), .localSet 9] [],
          .localGet 9, .i32Const 0, .i32GtS, .ifElse .empty [.i32Const 0, .localSet 9] [],
          .localGet 9, .i32Const 5909, .i32Mul, .i32Const 12, .i32ShrS,
          .call idExp2, .localTee 15,
          .i32Const offCeExp, .localGet 7, .i32Const 2, .i32Shl, .i32Add, .localGet 15, .i32Store 2 0,
          .localGet 10, .i32Add, .localSet 10,
          .localGet 7, .i32Const 1, .i32Add, .localSet 7, .br 0]],
        .localGet 10, .i32Eqz, .ifElse .empty [.i32Const 1, .localSet 10] [],
        .localGet 3, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 11,
        .i32Const 255, .i32And, .localTee 12,
        .localGet 0, .i32Const 1, .i32Sub, .i32GtU, .ifElse .empty [.localGet 0, .i32Const 1, .i32Sub, .localSet 12] [],
        .localGet 11, .i32Const 8, .i32ShrU, .i32Const 1, .i32And, .localSet 13,
        .i32Const 0, .localSet 7,
        .block .empty [.loop .empty [
          .localGet 7, .localGet 0, .i32GeU, .brIf 1,
          .i32Const offCeExp, .localGet 7, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
          .i64ExtendI32U, .i64Const 32768, .i64Mul, .localGet 10, .i64ExtendI32U, .i64DivU, .i32WrapI64, .localTee 14,
          .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 14] [],
          .localGet 14, .i32Const 32768, .i32GtU, .ifElse .empty [.i32Const 32768, .localSet 14] [],
          .localGet 5, .localGet 6, .localGet 0, .i32Mul, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add,
          .localGet 14, .localGet 7, .localGet 12, .i32Eq, .localGet 13, .call idCeSal, .i32Store 2 0,
          .localGet 7, .localGet 12, .i32Eq,
          .ifElse .empty [
            .localGet 4, .localGet 6, .i32Const 2, .i32Shl, .i32Add,
            .localGet 14, .call idNegLog2, .i32Store 2 0
          ] [],
          .localGet 7, .i32Const 1, .i32Add, .localSet 7, .br 0]],
        .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryBiasLyapunovUpdate (idLyapBias : Nat) : FuncDef :=
  -- 0:dim, 1:bt, 2:sh, 3:max_step, 4:lr, 5:wd, 6:r_bound, 7:p_in, 8:p_w, 9:p_scr, 10:r, 11:t, 12:b_new, 13:acc(i64), 14:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 13 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 8, .i32Load 2 0, .localSet 1,
      .i32Const 12, .i32Load 2 0, .localTee 2, .i32Const 15, .i32GtU, .ifElse .empty [.i32Const 15, .localSet 2] [],
      .i32Const 16, .i32Load 2 0, .localSet 3,
      .i32Const 28, .i32Load 2 0, .localSet 4,
      .i32Const 36, .i32Load 2 0, .localSet 5,
      .i32Const 40, .i32Load 2 0, .localSet 6,
      .i32Const 64, .i32Load 2 0, .localSet 7,
      .i32Const 72, .i32Load 2 0, .localSet 8,
      .i32Const 76, .i32Load 2 0, .localSet 9,
      .i32Const 0, .localSet 10,
      .block .empty [.loop .empty ([
        .localGet 10, .localGet 0, .i32GeU, .brIf 1,
        .i64Const 0, .localSet 13,
        .i32Const 0, .localSet 11,
        .block .empty [.loop .empty [
          .localGet 11, .localGet 1, .i32GeU, .brIf 1,
          .localGet 7, .localGet 11, .localGet 0, .i32Mul, .localGet 10, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
          .localGet 2, .i32ShrS, .i64ExtendI32S, .localGet 13, .i64Add, .localSet 13,
          .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0]],
        .localGet 8, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 13] ++ opI64ShrClamp 14 0 (-131071) 131071 ++ [
        .localGet 1, .localGet 4, .localGet 5, .localGet 3, .localGet 6,
        .call idLyapBias, .localSet 12,
        .localGet 8, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .localGet 12, .i32Store 2 0,
        .localGet 9, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .localGet 12, .i32Store 2 0,
        .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0])],
      .i32Const 0 ] }

private def mkWasmEntryConv8GatherFwd : FuncDef :=
  -- 0:b_sz, 1:t_len, 2:total, 3:p_in, 4:p_tgt, 5:p_scr, 6:idx, 7:pos, 8:rem, 9:lag, 10:d, 11:t, 12:ok, 13:k, 14:out_v
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 15 .i32
    body := [
      .i32Const 8, .i32Load 2 0, .localSet 0,
      .i32Const 12, .i32Load 2 0, .localTee 1, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 1] [],
      .localGet 0, .localGet 1, .i32Mul, .i32Const 128, .i32Mul, .localSet 2,
      .i32Const 64, .i32Load 2 0, .localSet 3,
      .i32Const 68, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty [
        .localGet 6, .localGet 2, .i32GeU, .brIf 1,
        .localGet 6, .i32Const 7, .i32ShrU, .localSet 7,
        .localGet 6, .i32Const 127, .i32And, .localTee 8,
        .i32Const 4, .i32ShrU, .localSet 9,
        .localGet 8, .i32Const 15, .i32And, .localSet 10,
        .localGet 7, .localGet 1, .i32RemU, .localSet 11,
        .localGet 11, .localGet 9, .i32GeU, .localSet 12,
        .localGet 12, .ifElse .empty [
          .i32Const 0, .localSet 13,
          .block .empty [.loop .empty [
            .localGet 13, .localGet 9, .i32GeU, .brIf 1,
            .localGet 4, .localGet 7, .localGet 13, .i32Sub, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
            .i32Const 256, .i32And, .ifElse .empty [.i32Const 0, .localSet 12] [],
            .localGet 13, .i32Const 1, .i32Add, .localSet 13, .br 0]]
        ] [],
        .i32Const 0, .localSet 14,
        .localGet 12, .ifElse .empty [
          .localGet 3,
          .localGet 9, .i32Const 256, .i32Mul,
          .localGet 4, .localGet 7, .localGet 9, .i32Sub, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i32Const 255, .i32And, .i32Add,
          .i32Const 16, .i32Mul, .localGet 10, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 14
        ] [],
        .localGet 5, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .localGet 14, .i32Store 2 0,
        .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryConv8ScatterUpdate (idLyapBias : Nat) : FuncDef :=
  -- 0:b_sz, 1:t_len, 2:bt, 3:max_step, 4:lr, 5:wd, 6:r_bound, 7:p_in, 8:p_tgt, 9:p_w, 10:p_scr,
  -- 11:idx, 12:lag, 13:b_val, 14:d, 15:b, 16:t, 17:pos, 18:ok, 19:k, 20:w_new, 21:acc(i64), 22:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 21 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 8, .i32Load 2 0, .localSet 0,
      .i32Const 12, .i32Load 2 0, .localTee 1, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 1] [],
      .localGet 0, .localGet 1, .i32Mul, .localSet 2,
      .i32Const 16, .i32Load 2 0, .localSet 3,
      .i32Const 28, .i32Load 2 0, .localSet 4,
      .i32Const 36, .i32Load 2 0, .localSet 5,
      .i32Const 40, .i32Load 2 0, .localSet 6,
      .i32Const 64, .i32Load 2 0, .localSet 7,
      .i32Const 68, .i32Load 2 0, .localSet 8,
      .i32Const 72, .i32Load 2 0, .localSet 9,
      .i32Const 76, .i32Load 2 0, .localSet 10,
      .i32Const 0, .localSet 11,
      .block .empty [.loop .empty ([
        .localGet 11, .i32Const 32768, .i32GeU, .brIf 1,
        .localGet 11, .i32Const 12, .i32ShrU, .localSet 12,
        .localGet 11, .i32Const 4095, .i32And, .i32Const 4, .i32ShrU, .localSet 13,
        .localGet 11, .i32Const 15, .i32And, .localSet 14,
        .i64Const 0, .localSet 21,
        .i32Const 0, .localSet 15,
        .block .empty [.loop .empty [
          .localGet 15, .localGet 0, .i32GeU, .brIf 1,
          .localGet 12, .localSet 16,
          .block .empty [.loop .empty [
            .localGet 16, .localGet 1, .i32GeU, .brIf 1,
            .localGet 15, .localGet 1, .i32Mul, .localGet 16, .i32Add, .localSet 17,
            .localGet 8, .localGet 17, .localGet 12, .i32Sub, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
            .i32Const 255, .i32And, .localGet 13, .i32Eq,
            .ifElse .empty [
              .i32Const 1, .localSet 18,
              .i32Const 0, .localSet 19,
              .block .empty [.loop .empty [
                .localGet 19, .localGet 12, .i32GeU, .brIf 1,
                .localGet 8, .localGet 17, .localGet 19, .i32Sub, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
                .i32Const 256, .i32And, .ifElse .empty [.i32Const 0, .localSet 18] [],
                .localGet 19, .i32Const 1, .i32Add, .localSet 19, .br 0]],
              .localGet 18, .ifElse .empty [
                .localGet 7, .localGet 17, .i32Const 128, .i32Mul, .localGet 12, .i32Const 16, .i32Mul, .i32Add, .localGet 14, .i32Add,
                .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S, .localGet 21, .i64Add, .localSet 21
              ] []
            ] [],
            .localGet 16, .i32Const 1, .i32Add, .localSet 16, .br 0]],
          .localGet 15, .i32Const 1, .i32Add, .localSet 15, .br 0]],
        .localGet 9, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 21] ++ opI64ShrClamp 22 0 (-131071) 131071 ++ [
        .localGet 2, .localGet 4, .localGet 5, .localGet 3, .localGet 6,
        .call idLyapBias, .localSet 20,
        .localGet 9, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .localGet 20, .i32Store 2 0,
        .localGet 10, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .localGet 20, .i32Store 2 0,
        .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0])],
      .i32Const 0 ] }

private def mkWasmEntryEmbedScatterUpdate (idLyapBias : Nat) : FuncDef :=
  -- 0:total, 1:df, 2:bt, 3:max_step, 4:lr, 5:wd, 6:r_bound, 7:p_in, 8:p_tgt, 9:p_w, 10:p_scr,
  -- 11:idx, 12:r, 13:c, 14:pos, 15:w_new, 16:acc(i64), 17:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 16 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 4, .i32Load 2 0, .localTee 1, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 1] [],
      .i32Const 8, .i32Load 2 0, .localSet 2,
      .i32Const 16, .i32Load 2 0, .localSet 3,
      .i32Const 28, .i32Load 2 0, .localSet 4,
      .i32Const 36, .i32Load 2 0, .localSet 5,
      .i32Const 40, .i32Load 2 0, .localSet 6,
      .i32Const 64, .i32Load 2 0, .localSet 7,
      .i32Const 68, .i32Load 2 0, .localSet 8,
      .i32Const 72, .i32Load 2 0, .localSet 9,
      .i32Const 76, .i32Load 2 0, .localSet 10,
      .i32Const 0, .localSet 11,
      .block .empty [.loop .empty ([
        .localGet 11, .localGet 0, .i32GeU, .brIf 1,
        .localGet 11, .localGet 1, .i32DivU, .localSet 12,
        .localGet 11, .localGet 12, .localGet 1, .i32Mul, .i32Sub, .localSet 13,
        .i64Const 0, .localSet 16,
        .i32Const 0, .localSet 14,
        .block .empty [.loop .empty [
          .localGet 14, .localGet 2, .i32GeU, .brIf 1,
          .localGet 8, .localGet 14, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i32Const 255, .i32And, .localGet 12, .i32Eq,
          .ifElse .empty [
            .localGet 7, .localGet 14, .localGet 1, .i32Mul, .localGet 13, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
            .i64ExtendI32S, .localGet 16, .i64Add, .localSet 16
          ] [],
          .localGet 14, .i32Const 1, .i32Add, .localSet 14, .br 0]],
        .localGet 9, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 16] ++ opI64ShrClamp 17 0 (-131071) 131071 ++ [
        .localGet 2, .localGet 4, .localGet 5, .localGet 3, .localGet 6,
        .call idLyapBias, .localSet 15,
        .localGet 9, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .localGet 15, .i32Store 2 0,
        .localGet 10, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .localGet 15, .i32Store 2 0,
        .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0])],
      .i32Const 0 ] }

private def mkWasmEntryS4FastEpisodeFwd (idS4Fwd : Nat) : FuncDef :=
  -- 0:df, 1:b_sz, 2:t_len, 3:p_in, 4:p_tgt, 5:p_w, 6:p_scr, 7:b, 8:c, 9:t, 10:pos, 11:a, 12:h, 13:meta
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 14 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localTee 0, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 0] [],
      .i32Const 8, .i32Load 2 0, .localSet 1,
      .i32Const 12, .i32Load 2 0, .localSet 2,
      .i32Const 64, .i32Load 2 0, .localSet 3,
      .i32Const 68, .i32Load 2 0, .localSet 4,
      .i32Const 72, .i32Load 2 0, .localSet 5,
      .i32Const 76, .i32Load 2 0, .localSet 6,
      .i32Const 0, .localSet 7,
      .block .empty [.loop .empty [
        .localGet 7, .localGet 1, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 8,
        .block .empty [.loop .empty [
          .localGet 8, .localGet 0, .i32GeU, .brIf 1,
          .localGet 5, .localGet 8, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 11,
          .i32Const 0, .localSet 12,
          .i32Const 0, .localSet 9,
          .block .empty [.loop .empty [
            .localGet 9, .localGet 2, .i32GeU, .brIf 1,
            .localGet 7, .localGet 2, .i32Mul, .localGet 9, .i32Add, .localSet 10,
            .localGet 4, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 13,
            .localGet 6, .localGet 10, .localGet 0, .i32Mul, .localGet 8, .i32Add, .i32Const 2, .i32Shl, .i32Add,
            .localGet 13, .i32Const 512, .i32And, .ifElse (.val .i32) [
              .localGet 13, .i32Const 256, .i32And, .ifElse .empty [.i32Const 0, .localSet 12] [],
              .i32Const 0
            ] [
              .localGet 12,
              .localGet 3, .localGet 10, .localGet 0, .i32Mul, .localGet 8, .i32Add, .i32Const 2, .i32Shl,
              .i32Add, .i32Load 2 0, .localGet 11,
              .localGet 13, .i32Const 8, .i32ShrU, .i32Const 1, .i32And,
              .call idS4Fwd, .localTee 12
            ], .i32Store 2 0,
            .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
          .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0]],
        .localGet 7, .i32Const 1, .i32Add, .localSet 7, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryS4FastEpisodeBwd (idS4Bwd : Nat) : FuncDef :=
  -- 0:df, 1:b_sz, 2:t_len, 3:bt_df, 4:p_in, 5:p_tgt, 6:p_w, 7:p_scr, 8:b, 9:c, 10:rev, 11:pos, 12:a, 13:dh, 14:ptr 15:meta
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 16 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localTee 0, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 0] [],
      .i32Const 8, .i32Load 2 0, .localSet 1,
      .i32Const 12, .i32Load 2 0, .localSet 2,
      .localGet 1, .localGet 2, .i32Mul, .localGet 0, .i32Mul, .localSet 3,
      .i32Const 64, .i32Load 2 0, .localSet 4,
      .i32Const 68, .i32Load 2 0, .localSet 5,
      .i32Const 72, .i32Load 2 0, .localSet 6,
      .i32Const 76, .i32Load 2 0, .localSet 7,
      .i32Const 0, .localSet 8,
      .block .empty [.loop .empty [
        .localGet 8, .localGet 1, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 9,
        .block .empty [.loop .empty [
          .localGet 9, .localGet 0, .i32GeU, .brIf 1,
          .localGet 6, .localGet 9, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 12,
          .i32Const 0, .localSet 13,
          .i32Const 0, .localSet 10,
          .block .empty [.loop .empty [
            .localGet 10, .localGet 2, .i32GeU, .brIf 1,
            .localGet 8, .localGet 2, .i32Mul, .localGet 2, .i32Const 1, .i32Sub, .localGet 10, .i32Sub, .i32Add, .localSet 11,
            .localGet 5, .localGet 11, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localSet 15,
            .localGet 15, .i32Const 512, .i32And, .ifElse .empty [
              .localGet 15, .i32Const 256, .i32And, .ifElse .empty [.i32Const 0, .localSet 13] [],
              .localGet 7, .localGet 11, .localGet 0, .i32Mul, .localGet 9, .i32Add,
              .i32Const 2, .i32Shl, .i32Add, .i32Const 0, .i32Store 2 0,
              .localGet 7, .localGet 3, .localGet 11, .localGet 0, .i32Mul, .localGet 9, .i32Add,
              .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Const 0, .i32Store 2 0
            ] [
            .i32Const f8ArenaStart, .globalSet 0,
            .localGet 13,
            .localGet 4, .localGet 11, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
            .localGet 12,
            .localGet 15, .i32Const 8, .i32ShrU, .i32Const 1, .i32And,
            .call idS4Bwd, .localSet 14,
            .localGet 7, .localGet 11, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Const 2, .i32Shl, .i32Add,
            .localGet 14, .i32Load 2 4, .i32Store 2 0,
            .localGet 7, .localGet 3, .localGet 11, .localGet 0, .i32Mul, .localGet 9, .i32Add, .i32Add, .i32Const 2, .i32Shl, .i32Add,
            .localGet 14, .i32Load 2 8, .i32Store 2 0,
            .localGet 14, .i32Load 2 0, .localSet 13
            ],
            .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
          .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
        .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0]],
      .i32Const 0 ] }


/-- Diagnostic header counts (words 4–7): input, metadata, tape, output.
    Both calls use the disjoint host transport slices; the raw VM entry
    neither certifies provenance, reads another owner, nor grants authority. -/
private def wasmReadTapeShape (pull : Bool) : List Op :=
  let refuse := Op.ifElse .empty [.i32Const (-1), .ret] []
  let positive : Nat → Int → List Op := fun slot cap =>
    [.localGet slot, .i32Eqz, .localGet slot, .i32Const cap, .i32GtU, .i32Or, refuse]
  let field : Int → List Op → List Op := fun offset expected =>
    [.i32Const offset, .i32Load 2 0] ++ expected ++ [.i32Ne, refuse]
  positive 0 4 ++ positive 1 154 ++
    field 16 [.localGet 2, .i32Const (if pull then 32 else 96), .i32Mul] ++
    field 20 (if pull then [.i32Const 0] else [.localGet 2]) ++
    field 24 [.localGet 2, .i32Const deltaReadTapeWords, .i32Mul] ++
    field 28 [.localGet 2, .i32Const 32, .i32Mul]

private def mkWasmEntryDeltaNetEpisodeFwd (delta : DeltaForwardIds) (tape : Bool := false) : FuncDef :=
  -- 0:b_sz, 1:t_len, 2:bt, 3:p_in, 4:p_tgt, 5:p_scr, 6:b, 7:r, 8:t, 9:pos, 10:c, 11:q_base, 12:k_base, 13:err,
  -- 15:acc(i64), 16:tmp64(i64)
  -- Tape locals 17 (pointer), 18 (unclipped dot), 19 (row's tape base).
  let stateCell := [Op.i32Const offDeltaRow, .localGet 10, .i32Const 2, .i32Shl, .i32Add]
  let record := if tape then [
    .localSet 18,
    .localGet 17, .localGet 9, .i32Const deltaReadTapeWords, .i32Mul, .i32Const 2, .i32Shl, .i32Add, .localTee 19,
    .localGet 7, .i32Const 2, .i32Shl, .i32Add, .localGet 18, .i32Store 2 2048,
    .i32Const 0, .localSet 10,
    .block .empty [.loop .empty (
      [.localGet 10, .i32Const 32, .i32GeU, .brIf 1,
        .localGet 19, .localGet 7, .i32Const 6, .i32Shl, .i32Add,
        .localGet 10, .i32Const 1, .i32Shl, .i32Add] ++ stateCell ++
      [.i32Load 2 0, .i32Const 65535, .i32And] ++ stateCell ++
      [.i32Load 2 4, .i32Const 16, .i32Shl, .i32Or, .i32Store 2 0,
        .localGet 10, .i32Const 2, .i32Add, .localSet 10, .br 0])],
    .localGet 18] else []
  let tapeInit := if tape then wasmReadTapeShape false ++ [.i32Const 72, .i32Load 2 0, .localSet 17] else []
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 15 .i32 ++ [.i64, .i64] ++ (if tape then [.i32, .i32, .i32] else [])
    body := [
      .i32Const 8, .i32Load 2 0, .localSet 0,
      .i32Const 12, .i32Load 2 0, .localSet 1,
      .localGet 0, .localGet 1, .i32Mul, .localSet 2,
      .i32Const 64, .i32Load 2 0, .localSet 3,
      .i32Const 68, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5] ++ tapeInit ++ [
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty [
        .localGet 6, .localGet 0, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 7,
        .block .empty [.loop .empty [
          .localGet 7, .i32Const 32, .i32GeU, .brIf 1,
          .i32Const 0, .localSet 10,
          .block .empty [.loop .empty [
            .localGet 10, .i32Const 32, .i32GeU, .brIf 1,
            .i32Const offDeltaRow, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .i32Const 0, .i32Store 2 0,
            .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
          .i32Const 0, .localSet 8,
          .block .empty [.loop .empty ([
            .localGet 8, .localGet 1, .i32GeU, .brIf 1,
            .localGet 6, .localGet 1, .i32Mul, .localGet 8, .i32Add, .localSet 9,
            .localGet 4, .localGet 9, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .call delta.clear,
            .ifElse .empty [
              .i32Const 0, .localSet 10,
              .block .empty [.loop .empty [
                .localGet 10, .i32Const 32, .i32GeU, .brIf 1,
                .i32Const offDeltaRow, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .i32Const 0, .i32Store 2 0,
                .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]]
            ] [],
            .localGet 9, .i32Const 32, .i32Mul, .localSet 11,
            .localGet 2, .localGet 9, .i32Add, .i32Const 32, .i32Mul, .localSet 12,
            .i64Const 0, .localSet 15,
            .i32Const 0, .localSet 10,
            .block .empty [.loop .empty [
              .localGet 10, .i32Const 32, .i32GeU, .brIf 1,
              .i32Const offDeltaRow, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
              .localGet 3, .localGet 11, .localGet 10, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
              .i64Mul, .localGet 15, .i64Add, .localSet 15,
              .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
            .localGet 5, .localGet 9, .i32Const 32, .i32Mul, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add,
            .localGet 15] ++ opI64ShrClamp 16 delta.dotShift (-2147483648) 2147483647 ++ record ++ [.call delta.read, .i32Store 2 0,
            .i64Const 0, .localSet 15,
            .i32Const 0, .localSet 10,
            .block .empty [.loop .empty [
              .localGet 10, .i32Const 32, .i32GeU, .brIf 1,
              .i32Const offDeltaRow, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
              .localGet 3, .localGet 12, .localGet 10, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S,
              .i64Mul, .localGet 15, .i64Add, .localSet 15,
              .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
            .localGet 3, .i32Const 2, .localGet 2, .i32Mul, .localGet 9, .i32Add, .i32Const 32, .i32Mul, .localGet 7, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
            .localGet 15] ++ opI64ShrClamp 16 delta.dotShift (-2147483648) 2147483647 ++ [.call delta.error, .localSet 13,
            .i32Const 0, .localSet 10,
            .block .empty [.loop .empty ([
              .localGet 10, .i32Const 32, .i32GeU, .brIf 1,
              .i32Const offDeltaRow, .localGet 10, .i32Const 2, .i32Shl, .i32Add,
              .i32Const offDeltaRow, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
              .localGet 13, .i64ExtendI32S,
              .localGet 3, .localGet 12, .localGet 10, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
              .i64ExtendI32S, .i64Mul] ++ opI64ShrClamp 16 delta.writeShift (-2147483648) 2147483647 ++ [
              .call delta.write, .i32Store 2 0,
              .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0])],
            .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0])],
          .localGet 7, .i32Const 1, .i32Add, .localSet 7, .br 0]],
        .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryDeltaReadPull (delta : DeltaForwardIds) (gate : Nat) : FuncDef :=
  -- 0:b, 1:t, 2:bt, 3:dy pointer, 4:tape pointer, 5:out pointer,
  -- 6:idx, 7:pos, 8:k, 9:tapeBase, 10:r, 11:acc(i64), 12:tmp(i64).
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 11 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 8, .i32Load 2 0, .localSet 0,
      .i32Const 12, .i32Load 2 0, .localSet 1,
      .localGet 0, .localGet 1, .i32Mul, .localSet 2] ++ wasmReadTapeShape true ++ [
      .i32Const 64, .i32Load 2 0, .localSet 3,
      .i32Const 72, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty ([
        .localGet 6, .localGet 2, .i32Const 5, .i32Shl, .i32GeU, .brIf 1,
        .localGet 6, .i32Const 5, .i32ShrU, .localTee 7, .i32Const deltaReadTapeWords, .i32Mul,
        .i32Const 2, .i32Shl, .localGet 4, .i32Add, .localSet 9,
        .localGet 6, .i32Const 31, .i32And, .localSet 8,
        .i64Const 0, .localSet 11,
        .i32Const 0, .localSet 10,
        .block .empty [.loop .empty [
          .localGet 10, .i32Const 32, .i32GeU, .brIf 1,
          .localGet 9, .localGet 10, .i32Const 6, .i32Shl, .i32Add,
          .localGet 8, .i32Const 1, .i32ShrU, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
          .i32Const 16, .localGet 8, .i32Const 1, .i32And, .i32Const 4, .i32Shl, .i32Sub,
          .i32Shl, .i32Const 16, .i32ShrS, .i64ExtendI32S,
          .localGet 9, .localGet 10, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 2048,
          .localGet 3, .localGet 7, .i32Const 5, .i32Shl, .localGet 10, .i32Add, .i32Const 2,
          .i32Shl, .i32Add, .i32Load 2 0, .call gate, .i64ExtendI32S,
          .i64Mul, .localGet 11, .i64Add, .localSet 11,
          .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
        .localGet 5, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .localGet 11]
        ++ opI64ShrClamp 12 delta.dotShift (-2147483648) 2147483647 ++
        [.i32Store 2 0, .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0])],
      .i32Const 0] }

private def mkWasmEntryDeltaClipCredit (id : Nat) : FuncDef :=
  -- length, clip limit, dy pointer, forward clip pointer, output pointer, idx
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 6 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 40, .i32Load 2 0, .localSet 1,
      .i32Const 64, .i32Load 2 0, .localSet 2,
      .i32Const 68, .i32Load 2 0, .localSet 3,
      .i32Const 76, .i32Load 2 0, .localSet 4,
      .i32Const 0, .localSet 5,
      .block .empty [.loop .empty [
        .localGet 5, .localGet 0, .i32GeU, .brIf 1,
        .localGet 4, .localGet 5, .i32Const 2, .i32Shl, .i32Add,
        .localGet 2, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 3, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 1, .call id, .i32Store 2 0,
        .localGet 5, .i32Const 1, .i32Add, .localSet 5, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryAdjointTargetShift (idAdjTgt : Nat) : FuncDef :=
  -- 0:n, 1:alpha_sh, 2:lim, 3:p_in, 4:p_tgt, 5:p_scr, 6:idx
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 7 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 36, .i32Load 2 0, .localSet 1,
      .i32Const 40, .i32Load 2 0, .localSet 2,
      .i32Const 64, .i32Load 2 0, .localSet 3,
      .i32Const 68, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty [
        .localGet 6, .localGet 0, .i32GeU, .brIf 1,
        .localGet 5, .localGet 6, .i32Const 2, .i32Shl, .i32Add,
        .localGet 3, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 4, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 1, .localGet 2, .call idAdjTgt, .i32Store 2 0,
        .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryVecAddClamp (idVecAdd : Nat) : FuncDef :=
  -- 0:n, 1:sh, 2:lim, 3:p_in, 4:p_tgt, 5:p_scr, 6:idx
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 7 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localSet 0,
      .i32Const 12, .i32Load 2 0, .localTee 1, .i32Const 15, .i32GtU, .ifElse .empty [.i32Const 15, .localSet 1] [],
      .i32Const 40, .i32Load 2 0, .localSet 2,
      .i32Const 64, .i32Load 2 0, .localSet 3,
      .i32Const 68, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty [
        .localGet 6, .localGet 0, .i32GeU, .brIf 1,
        .localGet 5, .localGet 6, .i32Const 2, .i32Shl, .i32Add,
        .localGet 3, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .localGet 4, .localGet 6, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localGet 1, .i32ShrS,
        .localGet 2, .call idVecAdd, .i32Store 2 0,
        .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryEmbedGatherFwd : FuncDef :=
  -- 0:df, 1:bt, 2:total, 3:p_in, 4:p_tgt, 5:p_scr, 6:idx, 7:pos, 8:c, 9:b_val
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 10 .i32
    body := [
      .i32Const 4, .i32Load 2 0, .localTee 0, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 0] [],
      .i32Const 8, .i32Load 2 0, .localSet 1,
      .localGet 1, .localGet 0, .i32Mul, .localSet 2,
      .i32Const 64, .i32Load 2 0, .localSet 3,
      .i32Const 68, .i32Load 2 0, .localSet 4,
      .i32Const 76, .i32Load 2 0, .localSet 5,
      .i32Const 0, .localSet 6,
      .block .empty [.loop .empty [
        .localGet 6, .localGet 2, .i32GeU, .brIf 1,
        .localGet 6, .localGet 0, .i32DivU, .localSet 7,
        .localGet 6, .localGet 7, .localGet 0, .i32Mul, .i32Sub, .localSet 8,
        .localGet 4, .localGet 7, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i32Const 255, .i32And, .localSet 9,
        .localGet 5, .localGet 6, .i32Const 2, .i32Shl, .i32Add,
        .localGet 3, .localGet 9, .localGet 0, .i32Mul, .localGet 8, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
        .i32Store 2 0,
        .localGet 6, .i32Const 1, .i32Add, .localSet 6, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryClockPoolMean : FuncDef :=
  -- 0:d_dim, 1:t_dst, 2:b_sz, 3:t_src, 4:sh, 5:stride, 6:p_in, 7:p_scr, 8:b, 9:kd, 10:c, 11:s0, 12:s1, 13:s, 14:acc(i64), 15:tmp64(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 14 .i32 ++ [.i64, .i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localTee 0, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 0] [],
      .i32Const 4, .i32Load 2 0, .localTee 1, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 1] [],
      .i32Const 8, .i32Load 2 0, .localSet 2,
      .i32Const 12, .i32Load 2 0, .localTee 3, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 3] [],
      .i32Const 44, .i32Load 2 0, .localTee 4, .i32Const 15, .i32GtU, .ifElse .empty [.i32Const 15, .localSet 4] [],
      .localGet 3, .localGet 1, .i32DivU, .localTee 5, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 5] [],
      .i32Const 64, .i32Load 2 0, .localSet 6,
      .i32Const 76, .i32Load 2 0, .localSet 7,
      .i32Const 0, .localSet 8,
      .block .empty [.loop .empty [
        .localGet 8, .localGet 2, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 9,
        .block .empty [.loop .empty [
          .localGet 9, .localGet 1, .i32GeU, .brIf 1,
          .localGet 9, .localGet 5, .i32Mul, .localTee 11,
          .localGet 3, .i32Const 1, .i32Sub, .i32GtU, .ifElse .empty [.localGet 3, .i32Const 1, .i32Sub, .localSet 11] [],
          .localGet 9, .i32Const 1, .i32Add, .localGet 5, .i32Mul, .localTee 12,
          .localGet 3, .i32GtU, .ifElse .empty [.localGet 3, .localSet 12] [],
          .localGet 12, .localGet 11, .i32Const 1, .i32Add, .i32LtU, .ifElse .empty [.localGet 11, .i32Const 1, .i32Add, .localSet 12] [],
          .i32Const 0, .localSet 10,
          .block .empty [.loop .empty [
            .localGet 10, .localGet 0, .i32GeU, .brIf 1,
            .i64Const 0, .localSet 14,
            .localGet 11, .localSet 13,
            .block .empty [.loop .empty [
              .localGet 13, .localGet 12, .i32GeU, .brIf 1,
              .localGet 6, .localGet 8, .localGet 3, .i32Mul, .localGet 13, .i32Add, .localGet 0, .i32Mul, .localGet 10, .i32Add,
              .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i64ExtendI32S, .localGet 14, .i64Add, .localSet 14,
              .localGet 13, .i32Const 1, .i32Add, .localSet 13, .br 0]],
            .localGet 14, .localGet 12, .localGet 11, .i32Sub, .i64ExtendI32U, .i64DivS, .localSet 15,
            .localGet 15, .i64Const (-32767), .i64LtS, .ifElse .empty [.i64Const (-32767), .localSet 15] [],
            .localGet 15, .i64Const 32767, .i64GtS, .ifElse .empty [.i64Const 32767, .localSet 15] [],
            .localGet 7, .localGet 8, .localGet 1, .i32Mul, .localGet 9, .i32Add, .localGet 0, .i32Mul, .localGet 10, .i32Add,
            .i32Const 2, .i32Shl, .i32Add,
            .localGet 15, .i32WrapI64, .localGet 4, .i32ShrS, .i32Store 2 0,
            .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
          .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
        .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryClockBroadcastCausal : FuncDef :=
  -- 0:d_dim, 1:t_src, 2:b_sz, 3:t_dst, 4:sh, 5:stride, 6:p_in, 7:p_tgt, 8:p_scr,
  -- 9:b, 10:t, 11:c, 12:km, 13:k_prev, 14:ok, 15:p, 16:out_v
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 17 .i32
    body := [
      .i32Const 0, .i32Load 2 0, .localTee 0, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 0] [],
      .i32Const 4, .i32Load 2 0, .localTee 1, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 1] [],
      .i32Const 8, .i32Load 2 0, .localSet 2,
      .i32Const 12, .i32Load 2 0, .localTee 3, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 3] [],
      .i32Const 44, .i32Load 2 0, .localTee 4, .i32Const 15, .i32GtU, .ifElse .empty [.i32Const 15, .localSet 4] [],
      .localGet 3, .localGet 1, .i32DivU, .localTee 5, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 5] [],
      .i32Const 64, .i32Load 2 0, .localSet 6,
      .i32Const 68, .i32Load 2 0, .localSet 7,
      .i32Const 76, .i32Load 2 0, .localSet 8,
      .i32Const 0, .localSet 9,
      .block .empty [.loop .empty [
        .localGet 9, .localGet 2, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 10,
        .block .empty [.loop .empty [
          .localGet 10, .localGet 3, .i32GeU, .brIf 1,
          .localGet 10, .localGet 5, .i32DivU, .localSet 12,
          .i32Const 0, .localSet 14,
          .localGet 12, .i32Const 0, .i32GtU, .ifElse .empty [
            .localGet 12, .i32Const 1, .i32Sub, .localTee 13,
            .localGet 1, .i32Const 1, .i32Sub, .i32GtU, .ifElse .empty [.localGet 1, .i32Const 1, .i32Sub, .localSet 13] [],
            .i32Const 1, .localSet 14,
            .localGet 13, .localGet 5, .i32Mul, .localGet 5, .i32Add, .localSet 15,
            .block .empty [.loop .empty [
              .localGet 15, .localGet 10, .i32GtU, .brIf 1,
              .localGet 7, .localGet 9, .localGet 3, .i32Mul, .localGet 15, .i32Add, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0,
              .i32Const 256, .i32And, .ifElse .empty [.i32Const 0, .localSet 14] [],
              .localGet 15, .i32Const 1, .i32Add, .localSet 15, .br 0]]
          ] [],
          .i32Const 0, .localSet 11,
          .block .empty [.loop .empty [
            .localGet 11, .localGet 0, .i32GeU, .brIf 1,
            .i32Const 0, .localSet 16,
            .localGet 14, .ifElse .empty [
              .localGet 6, .localGet 9, .localGet 1, .i32Mul, .localGet 13, .i32Add, .localGet 0, .i32Mul, .localGet 11, .i32Add,
              .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localGet 4, .i32ShrS, .localSet 16
            ] [],
            .localGet 8, .localGet 9, .localGet 3, .i32Mul, .localGet 10, .i32Add, .localGet 0, .i32Mul, .localGet 11, .i32Add,
            .i32Const 2, .i32Shl, .i32Add, .localGet 16, .i32Store 2 0,
            .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0]],
          .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
        .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
      .i32Const 0 ] }

/-- Reverse only the existing clock-broadcast routing, not the full multiscale
    dynamics. `ClockFeedback.route_interval` identifies its inverse interval.
    The first reset disables the edge from then on. Sum before the configured
    straight-through shift; the rounded integer forward is not differentiable. -/
private def mkWasmEntryClockBroadcastPullback : FuncDef :=
  -- 0:dim, 1:t_src, 2:batch, 3:t_dst, 4:sh, 5:stride, 6:grad, 7:meta, 8:out,
  -- 9:b, 10:k, 11:c, 12:begin, 13:end, 14:t, 15:rail, 16:acc(i64)
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 16 .i32 ++ [.i64]
    body := [
      .i32Const 0, .i32Load 2 0, .localTee 0, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 0] [],
      .i32Const 4, .i32Load 2 0, .localTee 1, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 1] [],
      .i32Const 8, .i32Load 2 0, .localSet 2,
      .i32Const 12, .i32Load 2 0, .localTee 3, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 3] [],
      .i32Const 44, .i32Load 2 0, .localTee 4, .i32Const 15, .i32GtU, .ifElse .empty [.i32Const 15, .localSet 4] [],
      .localGet 3, .localGet 1, .i32DivU, .localTee 5, .i32Const 1, .i32LtU, .ifElse .empty [.i32Const 1, .localSet 5] [],
      .i32Const 64, .i32Load 2 0, .localSet 6,
      .i32Const 68, .i32Load 2 0, .localSet 7,
      .i32Const 76, .i32Load 2 0, .localSet 8,
      .i32Const 2147483647, .localSet 15,
      .i32Const 0, .localSet 9,
      .block .empty [.loop .empty [
        .localGet 9, .localGet 2, .i32GeU, .brIf 1,
        .i32Const 0, .localSet 10,
        .block .empty [.loop .empty [
          .localGet 10, .localGet 1, .i32GeU, .brIf 1,
          .localGet 10, .i32Const 1, .i32Add, .localGet 5, .i32Mul, .localSet 12,
          .localGet 3, .localSet 13,
          .localGet 10, .i32Const 1, .i32Add, .localGet 1, .i32LtU, .ifElse .empty [
            .localGet 12, .localGet 5, .i32Add, .localTee 13, .localGet 3, .i32GtU,
            .ifElse .empty [.localGet 3, .localSet 13] []
          ] [],
          .i32Const 0, .localSet 11,
          .block .empty [.loop .empty ([
            .localGet 11, .localGet 0, .i32GeU, .brIf 1,
            .i64Const 0, .localSet 16,
            .localGet 12, .localSet 14,
            .block .empty [.loop .empty [
              .localGet 14, .localGet 13, .i32GeU, .brIf 1,
              .localGet 7, .localGet 9, .localGet 3, .i32Mul, .localGet 14, .i32Add,
              .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .i32Const 256, .i32And, .brIf 1,
              .localGet 6, .localGet 9, .localGet 3, .i32Mul, .localGet 14, .i32Add,
              .localGet 0, .i32Mul, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add,
              .i32Load 2 0, .i64ExtendI32S, .localGet 16, .i64Add, .localSet 16,
              .localGet 14, .i32Const 1, .i32Add, .localSet 14, .br 0]],
            .localGet 8, .localGet 9, .localGet 1, .i32Mul, .localGet 10, .i32Add,
            .localGet 0, .i32Mul, .localGet 11, .i32Add, .i32Const 2, .i32Shl, .i32Add,
            .localGet 16] ++ opI64ShrClampDyn 16 4 15 ++ [
            .i32Store 2 0, .localGet 11, .i32Const 1, .i32Add, .localSet 11, .br 0])],
          .localGet 10, .i32Const 1, .i32Add, .localSet 10, .br 0]],
        .localGet 9, .i32Const 1, .i32Add, .localSet 9, .br 0]],
      .i32Const 0 ] }

private def mkWasmEntryPaidReplyFrame (id : Nat) : FuncDef :=
  let reads := (List.range 3).flatMap fun i => [.localGet 0, .i32Load 2 (4 * i)]
  let writes := (List.range 8).flatMap fun i =>
    [.localGet 1, .localGet 2, .i32Load 2 (4 * i), .i32Store 2 (4 * i)]
  { sig := { params := [], results := [.i32] }
    locals := [.i32, .i32, .i32]
    body := [
      .i32Const 64, .i32Load 2 0, .localSet 0,
      .i32Const 76, .i32Load 2 0, .localSet 1,
      .i32Const f8ArenaStart, .globalSet 0
    ] ++ reads ++ [.call id, .localSet 2] ++ writes ++ [.i32Const 0] }

private def mkWasmEntryRank8 (id : Nat) : FuncDef :=
  { sig := { params := [], results := [.i32] }
    locals := [.i32]
    body := [.i32Const 64, .i32Load 2 0, .localSet 0, .i32Const 76, .i32Load 2 0] ++
      ((List.range 9).flatMap fun i => [.localGet 0, .i32Load 2 (4*i)]) ++
      [.call id, .i32Store 2 0, .i32Const 0] }

private def mkWasmEntryBoltzmannDraw8 (idBoltz idDraw : Nat) : FuncDef :=
  -- 0:logits, 1:raw entropy words, 2:result, 3:invtemp, 4:max, 5:index, 6:value, 7:row valid
  { sig := { params := [], results := [.i32] }
    locals := List.replicate 8 .i32
    body := [
      .i32Const 64, .i32Load 2 0, .localSet 0,
      .i32Const 68, .i32Load 2 0, .localSet 1,
      .i32Const 76, .i32Load 2 0, .localSet 2,
      .i32Const 28, .i32Load 2 0, .localSet 3,
      .localGet 0, .i32Load 2 0, .localSet 4,
      .i32Const 0, .localSet 5, .i32Const 1, .localSet 7,
      .block .empty [.loop .empty [
        .localGet 5, .i32Const 8, .i32GeU, .brIf 1,
        .localGet 0, .localGet 5, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0, .localTee 6,
        .i32Const (-32768), .i32LtS, .localGet 6, .i32Const 32767, .i32GtS, .i32Or,
        .ifElse .empty [.i32Const 0, .localSet 7] [],
        .localGet 6, .localGet 4, .i32GtS, .ifElse .empty [.localGet 6, .localSet 4] [],
        .localGet 5, .i32Const 1, .i32Add, .localSet 5, .br 0]],
      .localGet 7, .ifElse .empty ([.localGet 2] ++
        ((List.range 8).flatMap fun j =>
          [.localGet 0, .i32Load 2 (4*j), .localGet 4, .localGet 3, .call idBoltz]) ++
        [.localGet 1, .i32Load 2 0, .localGet 1, .i32Load 2 4, .call idDraw, .i32Store 2 0])
        [.localGet 2, .i32Const (-1), .i32Store 2 0],
      .i32Const 0 ] }

private def compileParADWasmCore (p : ParProg) (denseVisits queryCredit : Bool) : Except Diag ByteArray := do
  if queryCredit then
    if let some why := WrelaLang.DeltaReadContract.diagnosticSourceMismatch p.prog then
      throw { code := "E9145", span := p.prog.span,
              message := s!"Delta read credit requires the canonical checked rails, reset and read/clip gates: {why}" }
  let ts ← resolveTrainerSteps p
  let extOpt := resolveExtendedSteps p
  let m18Opt := resolveM18Steps p
  let deltaOpt ← if m18Opt.isSome then some <$> resolveDeltaForwardSteps p else pure none
  let drawOpt := optionalStep p.prog "boltzmann_draw8_q15" 10 .i32
  let gates ← if queryCredit then
    pure (some (← requireStep p.prog p.prog.span "deltanet_episode_read_credit" 2 .i32,
                ← requireStep p.prog p.prog.span "deltanet_episode_clip_credit" 3 .i32))
    else pure none
  let action : WasmM (Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Option (Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat) × Option (Nat × Nat × Nat × Nat × Nat × Nat × Nat × DeltaForwardIds) × DraftEntries × Option (Nat × Nat) × Option (Nat × Nat)) := do
    let idFwd ← ensureWasmStep p ts.bpttForward 128
    let idMask ← ensureWasmStep p ts.bpttActiveMask 128
    let idLoss ← ensureWasmStep p ts.huberLossVal 128
    let idLossGrad ← ensureWasmStep p ts.huberLossGrad 128
    let idAdj ← ensureWasmStep p ts.bpttAdjoint 128
    let idMom ← ensureWasmStep p ts.muonMomentum 128
    let idNs ← ensureWasmStep p ts.muonNsCombine 128
    let idUpd ← ensureWasmStep p ts.muonWeightUpdate 128
    let idExp2 ← ensureWasmStep p ts.exp2Nonpos 128
    let idNegLog2 ← ensureWasmStep p ts.negLog2 128
    let idCeGrad ← ensureWasmStep p ts.ceLogitGrad 128
    let _ ← ensureWasmStep p ts.byteChunkTrigger 128
    let extIds ← match extOpt with
      | some ext =>
          let idBf ← ensureWasmStep p ext.bennaFusi 128
          let idLyap ← ensureWasmStep p ext.lyapunovMom 128
          let idBias ← ensureWasmStep p ext.addByteBias 128
          let idDense ← ensureWasmStep p ext.denseAccumClamp 128
          let idRmsScale ← ensureWasmStep p ext.rmsNormScale 128
          let idRmsBwd ← ensureWasmStep p ext.rmsNormBwdElem 128
          let idSwiglu ← ensureWasmStep p ext.swigluFwdBwd 128
          let _ ← ensureWasmStep p ext.conv8TapDecay 128
          let idMoeGate ← ensureWasmStep p ext.sparseMoeGate 128
          let idBoltz ← ensureWasmStep p ext.boltzmannWeight 128
          pure (some (idBf, idLyap, idBias, idDense, idRmsScale, idRmsBwd, idSwiglu, idMoeGate, idBoltz))
      | none => pure none
    let m18Ids ← match m18Opt, deltaOpt with
      | some m18, some delta =>
          let idMupMom ← ensureWasmStep p m18.mupHiddenMom 128
          let idLyapBias ← ensureWasmStep p m18.lyapunovBias 128
          let idCeSal ← ensureWasmStep p m18.ceSalientGrad 128
          let idS4Fwd ← ensureWasmStep p m18.s4FastFwd 128
          let idS4Bwd ← ensureWasmStep p m18.s4FastBwd 128
          let idAdjTgt ← ensureWasmStep p m18.adjointTarget 128
          let idVecAdd ← ensureWasmStep p m18.vecAddClamp 128
          let ids : DeltaForwardIds := ⟨delta.dotShift, delta.writeShift, ← ensureWasmStep p delta.clear 128,
            ← ensureWasmStep p delta.read 128, ← ensureWasmStep p delta.error 128,
            ← ensureWasmStep p delta.write 128⟩
          pure (some (idMupMom, idLyapBias, idCeSal, idS4Fwd, idS4Bwd, idAdjTgt, idVecAdd, ids))
      | _, _ => pure none
    let drawIds ← match extIds, drawOpt with
      | some (_, _, _, _, _, _, _, _, idBoltz), some select8 =>
          let idDraw ← ensureWasmStep p select8 128
          pure (some (idBoltz, idDraw))
      | _, _ => pure none
    let rankId ← match optionalStep p.prog "draft_rank8" 9 .i32 with
      | some step => do pure (some (← ensureWasmStep p step 128))
      | none => pure none
    let frameId ← match optionalStep p.prog "paid_reply_frame_plan" 3 (.fiber8 .i32) with
      | some step => do pure (some (← ensureWasmStep p step 128))
      | none => pure none
    let drafts : DraftEntries := { draw := drawIds, rank := rankId, frame := frameId }
    let tapeIds ← match clockTapeSteps p with
      | some (step, mean) => do
          let idStep ← ensureWasmStep p step 128
          let idMean ← ensureWasmStep p mean 128
          pure (some (idStep, idMean))
      | none => pure none
    let gateId ← gates.mapM (fun (read, clip) => do
      return (← ensureWasmStep p read 128, ← ensureWasmStep p clip 128))
    return (idFwd, idMask, idLoss, idLossGrad, idAdj, idMom, idNs, idUpd, idExp2, idNegLog2, idCeGrad, extIds, m18Ids, drafts, tapeIds, gateId)
  let (((idFwd, idMask, idLoss, idLossGrad, idAdj, idMom, idNs, idUpd, idExp2, idNegLog2, idCeGrad, extIds, m18Ids, drafts, tapeIds, gateId), st), _) ←
    (action.run {}).run {}
  let userFns := st.funcs.toList
  let baseEntry := fnUserBase + userFns.length
  let baseEntries := [
    mkWasmEntryBptt idFwd idMask idLoss idLossGrad idAdj,
    mkWasmEntryGradReduce,
    mkWasmEntryMuon idMom idNs idUpd,
    mkWasmEntryE8Requant,
    mkWasmEntryGrow,
    mkWasmEntryBpttCeFwd idFwd idMask,
    mkWasmEntrySoftmaxCe256 idExp2 idNegLog2 idCeGrad,
    mkWasmEntryBpttCeBwd idAdj ]
  let baseExports := [
    ("parad_bptt_fwd_bwd", baseEntry),
    ("parad_grad_reduce", baseEntry + 1),
    ("parad_muon_ortho_update", baseEntry + 2),
    ("parad_e8_requant", baseEntry + 3),
    ("parad_grow_pages", baseEntry + 4),
    ("parad_bptt_ce_fwd", baseEntry + 5),
    ("parad_softmax_ce_256", baseEntry + 6),
    ("parad_bptt_ce_bwd", baseEntry + 7) ]
  let (extEntries, extExports) := match extIds with
    | some (idBf, idLyap, idBias, idDense, idRmsScale, idRmsBwd, idSwiglu, idMoeGate, idBoltz) =>
        let eBase := baseEntry + 8
        ([
          mkWasmEntryBennaFusiReconcile idBf,
          mkWasmEntryBennaFusiMomentum idLyap idBf,
          mkWasmEntryAddByteBias256 idBias,
          mkWasmEntryDenseFwd idDense,
          mkWasmEntryDenseBwdIn idDense,
          mkWasmEntryDenseOuterGrad idDense,
          mkWasmEntryRmsNormFwd idRmsScale,
          mkWasmEntryRmsNormBwd idRmsBwd,
          mkWasmEntrySwigluFwdBwd idSwiglu,
          mkWasmEntrySparseMoeRouteGate idMoeGate,
          mkWasmEntryBoltzmannCdfWeights idBoltz
        ], [
          ("parad_benna_fusi_reconcile", eBase),
          ("parad_benna_fusi_momentum", eBase + 1),
          ("parad_add_byte_bias_256", eBase + 2),
          ("parad_dense_q12_fwd", eBase + 3),
          ("parad_dense_q12_bwd_in", eBase + 4),
          ("parad_dense_q12_outer_grad", eBase + 5),
          ("parad_rms_norm_fwd", eBase + 6),
          ("parad_rms_norm_bwd", eBase + 7),
          ("parad_swiglu_fwd_bwd", eBase + 8),
          ("parad_sparse_moe_route_gate", eBase + 9),
          ("parad_boltzmann_cdf_weights", eBase + 10)
        ])
    | none => ([], [])
  let (m18Entries, m18Exports) := match extIds, m18Ids with
    | some (idBf, _, _, _, _, _, _, _, _), some (idMupMom, idLyapBias, idCeSal, idS4Fwd, idS4Bwd, idAdjTgt, idVecAdd, delta) =>
        let mBase := baseEntry + 8 + extEntries.length
        ([
          mkWasmEntryMupBennaFusiMomentum idMupMom idBf,
          mkWasmEntrySoftmaxCeSalient idExp2 idNegLog2 idCeSal,
          mkWasmEntryBiasLyapunovUpdate idLyapBias,
          mkWasmEntryConv8GatherFwd,
          mkWasmEntryConv8ScatterUpdate idLyapBias,
          mkWasmEntryEmbedScatterUpdate idLyapBias,
          mkWasmEntryS4FastEpisodeFwd idS4Fwd,
          mkWasmEntryS4FastEpisodeBwd idS4Bwd,
          mkWasmEntryDeltaNetEpisodeFwd delta,
          mkWasmEntryAdjointTargetShift idAdjTgt,
          mkWasmEntryVecAddClamp idVecAdd,
          mkWasmEntryEmbedGatherFwd,
          mkWasmEntryClockPoolMean,
          mkWasmEntryClockBroadcastCausal,
          mkWasmEntryClockBroadcastPullback
        ], [
          ("parad_mup_benna_fusi_momentum", mBase),
          ("parad_softmax_ce_salient", mBase + 1),
          ("parad_bias_lyapunov_update", mBase + 2),
          ("parad_conv8_gather_fwd", mBase + 3),
          ("parad_conv8_scatter_update", mBase + 4),
          ("parad_embed_scatter_update", mBase + 5),
          ("parad_s4_fast_episode_fwd", mBase + 6),
          ("parad_s4_fast_episode_bwd", mBase + 7),
          ("parad_deltanet_episode_fwd", mBase + 8),
          ("parad_adjoint_target_shift", mBase + 9),
          ("parad_vec_add_clamp", mBase + 10),
          ("parad_embed_gather_fwd", mBase + 11),
          ("parad_clock_pool_mean", mBase + 12),
          ("parad_clock_broadcast_causal", mBase + 13),
          ("parad_clock_broadcast_pullback", mBase + 14)
        ])
    | _, _ => ([], [])
  let (drawEntries, drawExports) := match drafts.draw with
    | some (idBoltz, idDraw) =>
        ([mkWasmEntryBoltzmannDraw8 idBoltz idDraw],
         [("parad_boltzmann_draw8", baseEntry + baseEntries.length + extEntries.length + m18Entries.length)])
    | none => ([], [])
  let (visitEntries, visitExports) := match extIds with
    | some (_, _, _, idDense, _, _, _, _, _) =>
        if denseVisits then
          let id := baseEntry + baseEntries.length + extEntries.length + m18Entries.length +
            drawEntries.length
          ([mkWasmEntryDenseFwd idDense true, mkWasmEntryDenseWorkCap id],
           [("parad_probe_dense_q12_work", id), ("parad_probe_dense_q12_work_cap", id + 1)])
        else ([], [])
    | none => ([], [])
  if denseVisits && visitEntries.isEmpty then
    throw { code := "E9143", span := p.prog.span,
            message := "Dense work probe requires the resolved ParAD dense forward step" }
  let visitGlobals : List GlobalDef := if denseVisits then [{ ty := .i32, mutable := true, init := 0 }] else []
  let tape := match tapeIds with
    | some (idStep, idMean) => WrelaBackends.ParADTape.wasmEntries idStep idMean f8ArenaStart
    | none => []
  let extra := tape ++ (drafts.rank.toList.map fun id => ("parad_draft_rank8", mkWasmEntryRank8 id)) ++
    (drafts.frame.toList.map fun id => ("parad_paid_reply_frame_plan", mkWasmEntryPaidReplyFrame id))
  let queryEntries ← if queryCredit then
    match extIds, m18Ids, gateId with
    | some _, some (_, _, _, _, _, _, _, delta), some (gateId, clipId) =>
        pure [("parad_deltanet_episode_read_tape", mkWasmEntryDeltaNetEpisodeFwd delta true),
              ("parad_deltanet_episode_read_pull", mkWasmEntryDeltaReadPull delta gateId),
              ("parad_deltanet_clip_credit", mkWasmEntryDeltaClipCredit clipId)]
    | _, _, _ => throw { code := "E9145", span := p.prog.span,
                          message := "Delta read credit requires the checked episode forward law" }
    else pure []
  let extra := extra ++ queryEntries
  let tapeBase := baseEntry + baseEntries.length + extEntries.length + m18Entries.length +
    drawEntries.length + visitEntries.length
  let mod : ModuleDef := {
    memPages := 64
    globals := [{ ty := .i32, mutable := true, init := f8ArenaStart }] ++ visitGlobals
    funcs := wasmCoreFuncs ++ userFns ++ baseEntries ++ extEntries ++ m18Entries ++ drawEntries ++
      visitEntries ++ extra.map Prod.snd
    exports := baseExports ++ extExports ++ m18Exports ++ drawExports ++ visitExports ++
      extra.zipIdx.map (fun ((name, _), i) => (name, tapeBase + i))
  }
  return encodeModule mod

def compileParADWasm (p : ParProg) : Except Diag ByteArray :=
  compileParADWasmCore p false false

/-- Opt-in evidence variant of the checked artifact. The same dense emitter
    adds one integer increment after each actual tap (not each padded lane,
    post-dot beta multiply or requested token). Never accepted as a tariff. -/
def compileParADWasmDenseWork (p : ParProg) : Except Diag ByteArray :=
  compileParADWasmCore p true false

def compileParADWasmDeltaReadCredit (p : ParProg) : Except Diag ByteArray :=
  compileParADWasmCore p false true

end WrelaBackends.ParADCode
