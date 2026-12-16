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
import WrelaBackends.WgslCodec
import Std.Data.HashMap

namespace WrelaBackends.ParADCode
open WrelaIR WrelaLang WrelaCore WrelaBackends.WasmMulti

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

def findTrainerStep (prog : TypedDeclProg) (base : String) : Option TypedStepDecl :=
  (prog.steps.find? fun st => st.name == "MindTrainer__" ++ base) <|>
  (prog.steps.find? fun st => st.name == base) <|>
  (prog.steps.find? fun st => st.name.endsWith ("__" ++ base))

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
  s!"fn bptt_fwd_bwd_main(@builtin(global_invocation_id) gid: vec3<u32>) \{\n" ++
  s!"  let total = cfg.batch_size * cfg.out_dim;\n" ++
  s!"  let idx = gid.x;\n" ++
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
  s!"fn e8_requant_main(@builtin(global_invocation_id) gid: vec3<u32>) \{\n" ++
  s!"  let total_pairs = (cfg.out_dim * cfg.in_dim) / 16u;\n" ++
  s!"  let pair_idx = gid.x;\n" ++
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
  s!"fn bptt_ce_fwd_main(@builtin(global_invocation_id) gid: vec3<u32>) \{\n" ++
  s!"  let total = cfg.batch_size * cfg.out_dim;\n" ++
  s!"  let idx = gid.x;\n" ++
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
  s!"  @builtin(local_invocation_id) lid: vec3<u32>\n" ++
  s!") \{\n" ++
  s!"  let bt = cfg.batch_size * cfg.seq_len;\n" ++
  s!"  let bt_idx = wgid.x;\n" ++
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
  s!"fn bptt_ce_bwd_main(@builtin(global_invocation_id) gid: vec3<u32>) \{\n" ++
  s!"  let total = cfg.batch_size * cfg.out_dim;\n" ++
  s!"  let idx = gid.x;\n" ++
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

def compileParADWgsl (p : ParProg) : Except Diag String := do
  let ts ← resolveTrainerSteps p
  let action : WgslM (Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat) := do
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
    return (idFwd, idMask, idLoss, idLossGrad, idAdj, idMom, idNs, idUpd, idExp2, idNegLog2, idCeGrad)
  let ((idFwd, idMask, idLoss, idLossGrad, idAdj, idMom, idNs, idUpd, idExp2, idNegLog2, idCeGrad), st) ← action.run {}
  let stepsCode := String.join st.funcsRev.reverse
  return wgslHeaderAndHelpers ++ "\n" ++ stepsCode ++ "\n" ++
    wgslEntries idFwd idMask idLoss idLossGrad idAdj idMom idNs idUpd idExp2 idNegLog2 idCeGrad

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

def compileParADWasm (p : ParProg) : Except Diag ByteArray := do
  let ts ← resolveTrainerSteps p
  let action : WasmM (Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat × Nat) := do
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
    return (idFwd, idMask, idLoss, idLossGrad, idAdj, idMom, idNs, idUpd, idExp2, idNegLog2, idCeGrad)
  let (((idFwd, idMask, idLoss, idLossGrad, idAdj, idMom, idNs, idUpd, idExp2, idNegLog2, idCeGrad), st), _) ←
    (action.run {}).run {}
  let userFns := st.funcs.toList
  let baseEntry := fnUserBase + userFns.length
  let entries := [
    mkWasmEntryBptt idFwd idMask idLoss idLossGrad idAdj,
    mkWasmEntryGradReduce,
    mkWasmEntryMuon idMom idNs idUpd,
    mkWasmEntryE8Requant,
    mkWasmEntryGrow,
    mkWasmEntryBpttCeFwd idFwd idMask,
    mkWasmEntrySoftmaxCe256 idExp2 idNegLog2 idCeGrad,
    mkWasmEntryBpttCeBwd idAdj ]
  let mod : ModuleDef := {
    memPages := 64
    globals := [{ ty := .i32, mutable := true, init := f8ArenaStart }]
    funcs := wasmCoreFuncs ++ userFns ++ entries
    exports := [
      ("parad_bptt_fwd_bwd", baseEntry),
      ("parad_grad_reduce", baseEntry + 1),
      ("parad_muon_ortho_update", baseEntry + 2),
      ("parad_e8_requant", baseEntry + 3),
      ("parad_grow_pages", baseEntry + 4),
      ("parad_bptt_ce_fwd", baseEntry + 5),
      ("parad_softmax_ce_256", baseEntry + 6),
      ("parad_bptt_ce_bwd", baseEntry + 7) ]
  }
  return encodeModule mod

end WrelaBackends.ParADCode
