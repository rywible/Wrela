/- Multi-pass read-only pure-integer observation film compiler emitting BOTH:
   1. One zero-float multi-entry WGSL shader (`gbuf_main`, `denoise_main`, `tonemap_main`)
   2. One zero-float modular multi-function WebAssembly binary (`observe_gbuf`,
      `observe_denoise`, `observe_tonemap`)

   Guaranteed 0-LSB bit-exact parity across Apple M4 Metal, AMD RADV Vulkan,
   and Wasmtime, with strict read-only non-perturbing world snapshot access. -/
import WrelaIR.AuthoredFilm
import WrelaBackends.FilmModular
import WrelaBackends.BvhCode
import Std.Data.HashMap

namespace WrelaBackends.MultiPassFilm
open WrelaIR WrelaLang WrelaCore WrelaIR.WordRegion WrelaBackends.WasmMulti WrelaBackends.BvhCode

/-! ## 1. Multi-Pass Entrypoints, Signatures & `@world` BVH Bank Discovery -/

private def isWordTy (t : DeclTy) : Bool := t == .i32 || t == .u32
private def isHalfTy (t : DeclTy) : Bool :=
  t == .fix16 || t == .q15 || t == .q12 || t == .bam16
private def isScalarTy (t : DeclTy) : Bool :=
  isWordTy t || isHalfTy t || t == .i16 || t == .bool ||
  match t with | .idx _ => true | _ => false
private def isScalarRetTy (t : DeclTy) : Bool :=
  isWordTy t || isHalfTy t || t == .i16 || t == .bool
private def isFiber8Ty (t : DeclTy) : Bool :=
  t == .fiber8 .i32 || t == .fiber8 .u32
private def isValueTy (t : DeclTy) : Bool := isScalarTy t || isFiber8Ty t
private def isRetValTy (t : DeclTy) : Bool := isScalarRetTy t || isFiber8Ty t
private def wgslValTy (t : DeclTy) : String := if isFiber8Ty t then "WrelaF8" else "u32"
private def wgslZeroVal (t : DeclTy) : String :=
  if isFiber8Ty t then "WrelaF8(0u,0u,0u,0u,0u,0u,0u,0u)" else "0u"

private def hasSubstr (s sub : String) : Bool := (s.splitOn sub).length > 1
private def isPlainIdent (s : String) : Bool :=
  !s.isEmpty && s.all fun c => ('a' ≤ c && c ≤ 'z') || ('A' ≤ c && c ≤ 'Z') || ('0' ≤ c && c ≤ '9') || c == '_'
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

def gbufStep (prog : TypedDeclProg) (shape : String) : Option TypedStepDecl :=
  prog.steps.find? fun st => st.name == shape ++ "_gbuf"

def denoiseStep (prog : TypedDeclProg) (shape : String) : Option TypedStepDecl :=
  prog.steps.find? fun st => st.name == shape ++ "_denoise"

def tonemapStep (prog : TypedDeclProg) (shape : String) : Option TypedStepDecl :=
  prog.steps.find? fun st => st.name == shape ++ "_tonemap"

def gbufSignature (st : TypedStepDecl) : Bool :=
  st.retTy == .fiber8 .i32 &&
  st.params.length ≥ 11 &&
  (st.params.take 11).all (fun (_, t) => t == .i32) &&
  (st.params.drop 11).all (fun (_, t) => match t with | .idx _ => st.snapshot | _ => false)

def denoiseSignature (st : TypedStepDecl) : Bool :=
  !st.snapshot &&
  st.retTy == .fiber8 .i32 &&
  st.params.length == 6 &&
  st.params.all (fun (_, t) => t == .i32)

def tonemapSignature (st : TypedStepDecl) : Bool :=
  !st.snapshot &&
  st.retTy == .i32 &&
  st.params.length == 4 &&
  st.params.all (fun (_, t) => t == .i32)

private def isPublicDenseI32Col (p : ParProg) (f : FieldDecl) : Option (Nat × Nat) := do
  guard (f.blanket == .world && f.ty == .i32 && (p.prog.env.findPool f.indexSet).isNone)
  let col ← p.layout.findCol ("field." ++ f.name)
  guard (col.seg == .state && col.elemTy == .i32 && col.elemBytes == 4 && col.elemMult == 1 &&
         col.off ≥ 4 && col.off % 4 == 0 && col.card > 0 &&
         p.prog.env.domCard? f.indexSet == some col.card &&
         col.bytes == col.card * 4 && col.off + col.bytes ≤ p.layout.memLayout.stateBytes)
  return (col.off / 4, col.card)

private def isBvhField (f : FieldDecl) : Bool :=
  let low := f.name.toLower
  if hasSubstr low "bvh" then true
  else
    match f.initHex with
    | some hex => hex.toLower.startsWith "57425648" || hex.toLower.startsWith "31564257"
    | none => false

/-- Discover all `@world` dense `i32` `WBVH1` banks in deterministic declaration order. -/
def bvhBanks (p : ParProg) : List (Nat × Nat) :=
  p.prog.raw.items.filterMap fun
    | .fieldDecl f => if isBvhField f then isPublicDenseI32Col p f else none
    | _ => none

def stateBytes (p : ParProg) (shape : String) : Nat :=
  let usesSnap := (gbufStep p.prog shape).any (·.snapshot)
  let hasBvh := !(bvhBanks p).isEmpty
  if usesSnap || hasBvh then p.layout.memLayout.stateBytes else 0

private def publicColumnOff (p : ParProg) (off : Nat) : Bool :=
  p.prog.raw.items.any fun
    | .fieldDecl f => (isPublicDenseI32Col p f).any fun (wOff, _) => wOff * 4 == off
    | _ => false

inductive PassKind where
  | gbuf
  | denoise
  | tonemap
  deriving DecidableEq, Repr

/-! ## 2. Zero-Float Multi-Entry WGSL Compiler -/

private structure WgslState where
  stepIds : Std.HashMap String Nat := {}
  visiting : List String := []
  shapeIds : Std.HashMap String Nat := {}
  marchIds : Std.HashMap String Nat := {}
  funcsRev : List String := []
  usedFold : Bool := false
  usedBvh : Bool := false
  usedExtBvh : Bool := false
  usedExtTex : Bool := false
  usedGather : Bool := false
  usedIsqrt : Bool := false
  tmpCount : Nat := 0

private abbrev WgslM := StateT WgslState (Except Diag)

private def wErr {α} (sp : Span) (msg : String) : WgslM α :=
  throw { code := "E9120", span := sp, message := msg }

private def wFresh : WgslM String := do
  let s ← get
  set { s with tmpCount := s.tmpCount + 1 }
  return s!"t{s.tmpCount}"

private def wgslShapeExpr (px py pz : String) : ShapeExpr → WgslM (String × String)
  | .varS sp _ => wErr sp "Unresolved shape"
  | .sphereS _ r => return ("", s!"(w_sphere_norm({px},{py},{pz})-{u32Lit r})")
  | .boxS _ a b c => do
      let v ← wFresh
      let code :=
        s!"let {v}x=bitcast<i32>(w_abs({px})-{u32Lit a});\n" ++
        s!"let {v}y=bitcast<i32>(w_abs({py})-{u32Lit b});\n" ++
        s!"let {v}z=bitcast<i32>(w_abs({pz})-{u32Lit c});\n"
      return (code, s!"bitcast<u32>(max({v}x,max({v}y,{v}z)))")
  | .moveS _ part a b c => do
      let v ← wFresh
      let pre := s!"let {v}x=({px}-{i32LitU a});let {v}y=({py}-{i32LitU b});let {v}z=({pz}-{i32LitU c});\n"
      let (body, expr) ← wgslShapeExpr s!"{v}x" s!"{v}y" s!"{v}z" part
      return (pre ++ body, expr)
  | .repS _ part a b c => do
      modify fun s => { s with usedFold := true }
      let v ← wFresh
      let pre := s!"let {v}x=w_fold({px},{u32Lit a});let {v}y=w_fold({py},{u32Lit b});let {v}z=w_fold({pz},{u32Lit c});\n"
      let (body, expr) ← wgslShapeExpr s!"{v}x" s!"{v}y" s!"{v}z" part
      return (pre ++ body, expr)
  | .rotorS _ part rx ry rz s => do
      let m := shapeRotor rx ry rz s
      let q := { m with b23 := -m.b23, b31 := -m.b31, b12 := -m.b12 }
      let n := q.rotNormSq.toNat
      if n == 0 || (q.b23 == (0 : Int) && q.b31 == (0 : Int) && q.b12 == (0 : Int)) then
        wgslShapeExpr px py pz part
      else
        let (ra, rb, rc) := sandwichRows q.s q.b23 q.b31 q.b12
        let v ← wFresh
        let row := fun (r : IntTriple) =>
          let dot := s!"(({px}*{i32LitU r.1})+(({py}*{i32LitU r.2.1})+({pz}*{i32LitU r.2.2})))"
          if n ≤ 1 then dot
          else if isPow2 n then s!"bitcast<u32>(bitcast<i32>({dot})>>{log2Floor n}u)"
          else s!"w_div_s({dot},{u32Lit n})"
        let pre := s!"let {v}x={row ra};let {v}y={row rb};let {v}z={row rc};\n"
        let (body, expr) ← wgslShapeExpr s!"{v}x" s!"{v}y" s!"{v}z" part
        return (pre ++ body, expr)
  | .unionS _ a b => do
      let (ca, ea) ← wgslShapeExpr px py pz a
      let (cb, eb) ← wgslShapeExpr px py pz b
      let v ← wFresh
      return (ca ++ cb ++ s!"let {v}=bitcast<u32>(min(bitcast<i32>({ea}),bitcast<i32>({eb})));\n", v)
  | .interS _ a b => do
      let (ca, ea) ← wgslShapeExpr px py pz a
      let (cb, eb) ← wgslShapeExpr px py pz b
      let v ← wFresh
      return (ca ++ cb ++ s!"let {v}=bitcast<u32>(max(bitcast<i32>({ea}),bitcast<i32>({eb})));\n", v)
  | .diffS _ a b => do
      let (ca, ea) ← wgslShapeExpr px py pz a
      let (cb, eb) ← wgslShapeExpr px py pz b
      let v ← wFresh
      return (ca ++ cb ++ s!"let {v}=bitcast<u32>(max(bitcast<i32>({ea}),bitcast<i32>(0u-{eb})));\n", v)

private def ensureWgslShape (sh : ShapeDecl) : WgslM Nat := do
  if let some id := (← get).shapeIds.get? sh.name then return id
  let id := (← get).shapeIds.size
  modify fun s => { s with shapeIds := s.shapeIds.insert sh.name id }
  let savedTmp := (← get).tmpCount
  modify fun s => { s with tmpCount := 0 }
  let (code, expr) ← wgslShapeExpr "px" "py" "pz" (resolveShape sh)
  let fnText := s!"fn w_shape_{id}(px:u32,py:u32,pz:u32)->u32\{\n{code}return {expr};\n}\n"
  modify fun s => { s with funcsRev := fnText :: s.funcsRev, tmpCount := savedTmp }
  return id

private def ensureWgslMarch (sh : ShapeDecl) : WgslM Nat := do
  if let some id := (← get).marchIds.get? sh.name then return id
  let shId ← ensureWgslShape sh
  let id := (← get).marchIds.size
  modify fun s => { s with marchIds := s.marchIds.insert sh.name id }
  let fnText :=
    s!"fn w_march_{id}(ox:u32,oy:u32,oz:u32,dx:u32,dy:u32,dz:u32,steps:u32)->u32\{\n" ++
    "var t:u32=0u;\nfor(var k:u32=0u;k<steps;k=k+1u){\n" ++
    "if(bitcast<i32>(t)<0i){break;}\n" ++
    "let px=ox+bitcast<u32>(bitcast<i32>(t*dx)>>8u);\n" ++
    "let py=oy+bitcast<u32>(bitcast<i32>(t*dy)>>8u);\n" ++
    "let pz=oz+bitcast<u32>(bitcast<i32>(t*dz)>>8u);\n" ++
    s!"let d=w_shape_{shId}(px,py,pz);\n" ++
    "if(bitcast<i32>(d)<=0i){t=4294967294u-t;}\n" ++
    "else{let adv=d+t;t=select(adv,4294967295u,adv>16384u);}\n}\n" ++
    "return w_sign16(select(4294967295u,4294967294u-t,bitcast<i32>(t)<0i));\n}\n"
  modify fun s => { s with funcsRev := fnText :: s.funcsRev }
  return id

private structure WgslEnv where
  p : ParProg
  kind : PassKind
  snapshot : Bool
  locals : List (String × String) := []
  component : String := ""

private def checkWgslField (env : WgslEnv) (sp : Span) (name dom : String) (ty : DeclTy) :
    WgslM (Nat × Nat) := do
  unless env.kind == .gbuf && env.snapshot do
    wErr sp "World snapshot loads are only permitted in @snapshot _gbuf passes"
  let some n := domainCardOf env.p.prog.env dom | wErr sp "Missing index domain"
  unless (env.p.prog.env.findPool dom).isNone && n > 0 && n < 4294967296 do
    wErr sp "Stored indices require a dense word domain"
  let some info := env.p.prog.env.findField name | wErr sp s!"Missing field {name}"
  let some col := env.p.layout.findCol ("field." ++ name) | wErr sp s!"Missing storage for {name}"
  unless isWordTy ty && info.ty == ty && info.dom == dom && col.seg == .state &&
      col.elemTy == ty && col.card == n && col.elemBytes == 4 && col.off ≥ 4 &&
      col.off % 4 == 0 && col.off + 4 * n ≤ env.p.layout.memLayout.stateBytes &&
      publicColumnOff env.p col.off do
    wErr sp s!"Unsupported or private field {name}"
  modify fun s => { s with usedGather := true }
  return (col.off / 4, n)

private def isCheapWgslSel (s : String) : Bool :=
  s.length ≤ 40 && !(hasSubstr s "w_step_") && !(hasSubstr s "w_march_") &&
  !(hasSubstr s "w_shape_") && !(hasSubstr s "w_gather") && !(hasSubstr s "w_bvh_") &&
  !(hasSubstr s "w_gbuf_") && !(hasSubstr s "w_div_") && !(hasSubstr s "w_mod_") &&
  !(hasSubstr s "w_isqrt") && !(hasSubstr s "WrelaF8")

mutual
private def emitWgslExpr (env : WgslEnv) : Nat → TypedExpr → WgslM (String × String)
  | 0, e => wErr e.span "Expression recursion limit exceeded"
  | f + 1, e => do
    match e with
    | .boolLit _ _ _ b => return ("", if b then "1u" else "0u")
    | .lit sp ty _ _ n =>
        if isHalfTy ty || ty == .i16 then return ("", halfLitU n)
        unless isWordTy ty do wErr sp "Expected 32-bit literal"
        return ("", u32Lit n)
    | .var sp _ _ _ name =>
        let some v := env.locals.lookup name | wErr sp s!"Unknown variable {name}"
        return ("", v)
    | .vec3Lit sp .fix16 _ _ x y z =>
        let arg ← match env.component with
          | "x" => pure x | "y" => pure y | "z" => pure z
          | _ => wErr sp "Missing vec3 component"
        let (c, r) ← emitWgslExpr { env with component := "" } f arg
        return (c, s!"w_sign16({r})")
    | .fieldGet _ _ _ _ obj fld => emitWgslExpr { env with component := fld } f obj
    | .indexGet sp ty _ _ name dom idx@(.call _ (.idx dest) _ _ "$index_at" _)
    | .indexGet sp ty _ _ name dom idx@(.indexGet _ (.idx dest) ..) =>
        unless dom == dest do wErr sp "Index domain mismatch"
        let (baseWord, card) ← checkWgslField env sp name dom ty
        let (ci, ei) ← emitWgslExpr env f idx
        return (ci, s!"w_gather({baseWord}u,{card}u,{ei})")
    | .indexGet sp ty _ _ name dom (.var _ indexTy _ _ i) =>
        let some bound := env.locals.lookup i | wErr sp s!"Unknown index {i}"
        unless indexTy == .idx dom do wErr sp "Index domain mismatch"
        let (baseWord, card) ← checkWgslField env sp name dom ty
        return ("", s!"w_gather({baseWord}u,{card}u,{bound})")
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
    | .unop sp _ _ _ .hold _ => wErr sp "Observation cannot read hold slots"
    | .unop sp _ _ _ .prev _ => wErr sp "Observation cannot read prev slots"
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
          | _ => wErr sp "Unsupported word operator"
        return (cl ++ cr, expr)
    | .letE sp _ _ _ name val body =>
        unless isValueTy val.ty do wErr sp "Unsupported let value type"
        let (cv, ev) ← emitWgslExpr env f val
        let v ← wFresh
        let (cb, eb) ← emitWgslExpr { env with locals := (name, v) :: env.locals } f body
        return (cv ++ s!"let {v}:{wgslValTy val.ty}={ev};\n" ++ cb, eb)
    | .ifE sp ty _ _ c a b =>
        unless isValueTy ty do wErr sp "Unsupported if result type"
        let (cc, ec) ← emitWgslExpr env f c
        let (ca, ea) ← emitWgslExpr env f a
        let (cb, eb) ← emitWgslExpr env f b
        if !isFiber8Ty ty && ca.isEmpty && cb.isEmpty && isCheapWgslSel ea && isCheapWgslSel eb then
          return (cc, s!"select({eb},{ea},{ec}!=0u)")
        else
          let v ← wFresh
          return (cc ++ s!"var {v}:{wgslValTy ty}={wgslZeroVal ty};\nif({ec}!=0u)\{\n{ca}{v}={ea};\n}else\{\n{cb}{v}={eb};\n}\n", v)
    | .matchE sp ty _ _ scrut arms =>
        unless isValueTy ty do wErr sp "Unsupported match result type"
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
        unless n ≤ 4096 do wErr sp "Repeat exceeds direct budget"
        let acc ← wFresh
        let lp ← wFresh
        if !isFiber8Ty ty then
          if let some active := nonnegativeBody name body then
            let (cb, eb) ← emitWgslExpr { env with locals := (name, acc) :: env.locals } f active
            return (ci ++ s!"var {acc}:u32={ei};\nfor(var {lp}:u32=0u;{lp}<{n}u;{lp}={lp}+1u)\{\nif(bitcast<i32>({acc})<0i)\{break;}\n{cb}{acc}={eb};\n}\n", acc)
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
        modify fun s => { s with usedIsqrt := true }
        let (c, a) ← emitWgslExpr env f x
        return (c, s!"w_isqrt({a})")
    | .call sp (.idx dom) _ _ "$index_at" [anchor, x, .lit _ .i32 _ _ hi] =>
        unless anchor.ty == .idx dom && x.ty == .i32 && (env.p.prog.env.findPool dom).isNone &&
            env.p.prog.env.domCard? dom == some (hi + 1) && hi < 2^31 do
          wErr sp "Invalid index_at bound"
        let (ca, _) ← emitWgslExpr env f anchor
        let (cx, ex) ← emitWgslExpr env f x
        return (ca ++ cx, s!"bitcast<u32>(clamp(bitcast<i32>({ex}),0i,{hi}i))")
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
    | .call sp (.fiber8 .i32) _ _ "bvh_trace" args =>
        unless env.kind == .gbuf do wErr sp "bvh_trace is only allowed in _gbuf passes"
        unless args.length == 8 do wErr sp "bvh_trace expects 8 args"
        modify fun s => { s with usedBvh := true }
        let mut pre := ""; let mut es := []
        for arg in args do
          let (ca, ea) ← emitWgslExpr env f arg
          if ca.isEmpty then es := ea :: es
          else let tmp ← wFresh; pre := pre ++ ca ++ s!"let {tmp}:u32={ea};\n"; es := tmp :: es
        return (pre, "w_bvh_trace(" ++ String.intercalate "," es.reverse ++ ")")
    | .call sp .i32 _ _ "bvh_occluded" args =>
        unless env.kind == .gbuf do wErr sp "bvh_occluded is only allowed in _gbuf passes"
        unless args.length == 8 do wErr sp "bvh_occluded expects 8 args"
        modify fun s => { s with usedBvh := true }
        let mut pre := ""; let mut es := []
        for arg in args do
          let (ca, ea) ← emitWgslExpr env f arg
          if ca.isEmpty then es := ea :: es
          else let tmp ← wFresh; pre := pre ++ ca ++ s!"let {tmp}:u32={ea};\n"; es := tmp :: es
        return (pre, "w_bvh_occluded(" ++ String.intercalate "," es.reverse ++ ")")
    | .call sp (.fiber8 .i32) _ _ "bvh_trace_ext" args =>
        unless env.kind == .gbuf do wErr sp "bvh_trace_ext is only allowed in _gbuf passes"
        unless args.length == 8 do wErr sp "bvh_trace_ext expects 8 args"
        modify fun s => { s with usedExtBvh := true }
        let mut pre := ""; let mut es := []
        for arg in args do
          let (ca, ea) ← emitWgslExpr env f arg
          if ca.isEmpty then es := ea :: es
          else let tmp ← wFresh; pre := pre ++ ca ++ s!"let {tmp}:u32={ea};\n"; es := tmp :: es
        return (pre, "w_bvh_trace_ext(" ++ String.intercalate "," es.reverse ++ ")")
    | .call sp .i32 _ _ "bvh_occluded_ext" args =>
        unless env.kind == .gbuf do wErr sp "bvh_occluded_ext is only allowed in _gbuf passes"
        unless args.length == 8 do wErr sp "bvh_occluded_ext expects 8 args"
        modify fun s => { s with usedExtBvh := true }
        let mut pre := ""; let mut es := []
        for arg in args do
          let (ca, ea) ← emitWgslExpr env f arg
          if ca.isEmpty then es := ea :: es
          else let tmp ← wFresh; pre := pre ++ ca ++ s!"let {tmp}:u32={ea};\n"; es := tmp :: es
        return (pre, "w_bvh_occluded_ext(" ++ String.intercalate "," es.reverse ++ ")")
    | .call sp .i32 _ _ "tex_bilerp_rgba" [slot, plane, uq, vq] =>
        unless env.kind == .gbuf do wErr sp "tex_bilerp_rgba is only allowed in _gbuf passes"
        modify fun s => { s with usedExtTex := true }
        let (cs, es) ← emitWgslExpr env f slot
        let (cp, ep) ← emitWgslExpr env f plane
        let (cu, eu) ← emitWgslExpr env f uq
        let (cv, ev) ← emitWgslExpr env f vq
        return (cs ++ cp ++ cu ++ cv, s!"w_tex_bilerp({es},{ep},{eu},{ev})")
    | .call sp .i32 _ _ "asset_tex_load" [idx] =>
        unless env.kind == .gbuf do wErr sp "asset_tex_load is only allowed in _gbuf passes"
        modify fun s => { s with usedExtTex := true }
        let (ci, ei) ← emitWgslExpr env f idx
        return (ci, s!"w_asset_tex_load({ei})")
    | .call sp (.fiber8 .i32) _ _ "gbuf_load" [px, py] =>
        unless env.kind == .denoise || env.kind == .tonemap do
          wErr sp "gbuf_load is only allowed in _denoise and _tonemap passes"
        let (cx, ex) ← emitWgslExpr env f px
        let (cy, ey) ← emitWgslExpr env f py
        return (cx ++ cy, s!"w_gbuf_load({ex},{ey})")
    | .call sp _ _ _ "sdf_raymarch" [.var _ _ _ _ name, origin, dir, .lit _ _ _ _ count] =>
        let some sh := env.p.prog.raw.items.findSome? (fun | .shapeDecl a => if a.name == name then some a else none | _ => none) |
          wErr sp "Missing ray shape"
        let scene := resolveShape sh
        let radius := 32768 + rayLimit
        let some step := distanceBound radius scene | wErr sp "Ray shape out of range"
        unless count ≤ 4096 && (distanceBound (radius + step) scene).isSome do wErr sp "Unbounded ray"
        let (cx, ox) ← emitWgslExpr { env with component := "x" } f origin
        let (cy, oy) ← emitWgslExpr { env with component := "y" } f origin
        let (cz, oz) ← emitWgslExpr { env with component := "z" } f origin
        let .vec3Lit _ .fix16 _ _ dx dy dz := dir | wErr dir.span "Expected vec3 Q8.8 dir"
        let (cdx, edx) ← emitWgslExpr env f dx
        let (cdy, edy) ← emitWgslExpr env f dy
        let (cdz, edz) ← emitWgslExpr env f dz
        let mId ← ensureWgslMarch sh
        return (cx ++ cy ++ cz ++ cdx ++ cdy ++ cdz,
                s!"w_march_{mId}({ox},{oy},{oz},w_sign16({edx}),w_sign16({edy}),w_sign16({edz}),{count}u)")
    | .call sp ty _ _ name args =>
        if name == "min" || name == "max" then
          let [x, y] := args | wErr sp "Expected two arguments"
          let (cx, ex) ← emitWgslExpr env f x
          let (cy, ey) ← emitWgslExpr env f y
          let fn := if name == "min" then "min" else "max"
          if ty == .u32 then return (cx ++ cy, s!"{fn}({ex},{ey})")
          else return (cx ++ cy, s!"bitcast<u32>({fn}(bitcast<i32>({ex}),bitcast<i32>({ey})))")
        if let some sh := env.p.prog.raw.items.findSome? (fun | .shapeDecl a => if a.name == name then some a else none | _ => none) then
          let [point] := args | wErr sp "Expected shape point"
          let (cx, px) ← emitWgslExpr { env with component := "x" } f point
          let (cy, py) ← emitWgslExpr { env with component := "y" } f point
          let (cz, pz) ← emitWgslExpr { env with component := "z" } f point
          let shId ← ensureWgslShape sh
          return (cx ++ cy ++ cz, s!"w_sign16(w_shape_{shId}({px},{py},{pz}))")
        let some step := env.p.prog.steps.find? (·.name == name) | wErr sp s!"Unsupported call {name}"
        unless args.length == step.params.length && isRetValTy step.retTy &&
            step.params.all (fun (_, pty) => isValueTy pty) do wErr sp s!"Unsupported step signature {name}"
        let mut pre := ""; let mut argExprs := []
        for (arg, (_, pty)) in args.zip step.params do
          let (ca, ea) ← emitWgslExpr env f arg
          if ca.isEmpty then argExprs := ea :: argExprs
          else
            let tmp ← wFresh
            pre := pre ++ ca ++ s!"let {tmp}:{wgslValTy pty}={ea};\n"
            argExprs := tmp :: argExprs
        let fnId ← ensureWgslStep env.p env.kind env.snapshot step f
        return (pre, s!"w_step_{fnId}(" ++ String.intercalate "," argExprs.reverse ++ ")")
    | e => wErr e.span "Unsupported expression in multi-pass observation film"

private def ensureWgslStep (p : ParProg) (kind : PassKind) (snapshot : Bool) (step : TypedStepDecl) :
    Nat → WgslM Nat
  | 0 => wErr step.span "Step recursion limit exceeded"
  | f + 1 => do
      let key := s!"{repr kind}:{step.name}"
      if let some id := (← get).stepIds.get? key then return id
      if (← get).visiting.contains key then wErr step.span s!"Recursive step {step.name}"
      modify fun s => { s with visiting := key :: s.visiting }
      let savedTmp := (← get).tmpCount
      modify fun s => { s with tmpCount := 0 }
      let locals := step.params.zipIdx.map fun ((nm, _), i) => (nm, s!"p{i}")
      let (bodyCode, retExpr) ← emitWgslExpr { p, kind, snapshot, locals } f step.body
      let id := (← get).stepIds.size
      let paramDecls := step.params.zipIdx.map fun ((_, pty), i) => s!"p{i}:{wgslValTy pty}"
      let fnText :=
        s!"fn w_step_{id}(" ++ String.intercalate "," paramDecls ++ s!")->{wgslValTy step.retTy}\{\n" ++
        bodyCode ++ s!"return {retExpr};\n}\n"
      modify fun s => { s with
        stepIds := s.stepIds.insert key id
        visiting := s.visiting.filter (· != key)
        funcsRev := fnText :: s.funcsRev
        tmpCount := savedTmp }
      return id
end

private def wgslCoreHelpers : String := r#"
struct WrelaF8{e0:u32,e1:u32,e2:u32,e3:u32,e4:u32,e5:u32,e6:u32,e7:u32}
struct Camera{position:vec4i,rotation:vec4i}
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
fn w_isqrt(x:u32)->u32{
  let s=bitcast<i32>(x);
  if(s<=0i){return 0u;}
  var r=0u;
  for(var bit=32768u;bit>0u;bit=bit>>1u){
    let q=r|bit;
    if(q*q<=x){r=q;}
  }
  return r;
}
fn wide_add(a:vec2u,b:vec2u)->vec2u{let lo=a.x+b.x;return vec2u(lo,a.y+b.y+select(0u,1u,lo<a.x));}
fn wide_square(a:u32)->vec2u{let lo=a&65535u;let hi=a>>16u;let mid=(lo*hi)<<1u;return wide_add(vec2u(lo*lo,hi*hi),vec2u(mid<<16u,mid>>16u));}
fn distance3(p:vec3i)->i32{
  let a=vec3u(abs(p));var root=0u;
  if(all(a<=vec3u(32767u))){
    let sq=a.x*a.x+a.y*a.y+a.z*a.z;
    for(var bit=32768u;bit>0u;bit=bit>>1u){let q=root|bit;if(q*q<=sq){root=q;}}
  }else{
    let sq=wide_add(wide_add(wide_square(a.x),wide_square(a.y)),wide_square(a.z));
    for(var bit=4194304u;bit>0u;bit=bit>>1u){let q=root|bit;let tr=wide_square(q);if(tr.y<sq.y||(tr.y==sq.y&&tr.x<=sq.x)){root=q;}}
  }
  return i32(root);
}
fn w_sphere_norm(x:u32,y:u32,z:u32)->u32{return u32(distance3(vec3i(bitcast<i32>(x),bitcast<i32>(y),bitcast<i32>(z))));}
"#

/-- Compile `<shape>_gbuf`, `<shape>_denoise`, `<shape>_tonemap` into ONE zero-float
    multi-entry WGSL shader with disjoint `@group(0) @binding(0..5)` layout. -/
def compileWgsl (p : ParProg) (shape : String) (pose : Pga16Motor) (w h rows : Nat) (view : Bool) :
    Except Diag (String × Nat × Bool × Bool) := do
  let some stGbuf := gbufStep p.prog shape |
    throw { code := "E9120", span := p.prog.span, message := s!"Missing {shape}_gbuf step" }
  let some stDen := denoiseStep p.prog shape |
    throw { code := "E9120", span := p.prog.span, message := s!"Missing {shape}_denoise step" }
  let some stTone := tonemapStep p.prog shape |
    throw { code := "E9120", span := p.prog.span, message := s!"Missing {shape}_tonemap step" }
  unless gbufSignature stGbuf && denoiseSignature stDen && tonemapSignature stTone do
    throw { code := "E9120", span := stGbuf.span, message := "Invalid multi-pass film step signatures" }
  let banks := bvhBanks p
  let job : WgslM (String × String × String) := do
    let gLocals := (stGbuf.params.take 11).zipIdx.map (fun ((nm, _), i) => (nm, s!"a{i}")) ++
      (stGbuf.params.drop 11).map (fun (nm, _) => (nm, "0u"))
    let (gBody, gRet) ← emitWgslExpr { p, kind := .gbuf, snapshot := stGbuf.snapshot, locals := gLocals } 512 stGbuf.body
    modify fun s => { s with tmpCount := 0 }
    let dLocals := stDen.params.zipIdx.map fun ((nm, _), i) => (nm, s!"d{i}")
    let (dBody, dRet) ← emitWgslExpr { p, kind := .denoise, snapshot := false, locals := dLocals } 512 stDen.body
    modify fun s => { s with tmpCount := 0 }
    let tLocals := stTone.params.zipIdx.map fun ((nm, _), i) => (nm, s!"tp{i}")
    let (tBody, tRet) ← emitWgslExpr { p, kind := .tonemap, snapshot := false, locals := tLocals } 512 stTone.body
    return (gBody ++ s!"return {gRet};\n", dBody ++ s!"return {dRet};\n", tBody ++ s!"return {tRet};\n")
  let ((gCode, dCode, tCode), st) ← job.run {}
  let hasState := stateBytes p shape > 0
  let crop := (h - rows) / 2
  let camArgs := if view then
      ["position.x","position.y","position.z","rotation.x","rotation.y","rotation.z","rotation.w"].map
        fun s => s!"bitcast<u32>(camera.{s})"
    else ((filmArgs pose w h 0 0).take 7).map i32LitU
  let bindings :=
    "@group(0) @binding(0) var<storage,read_write> pixels:array<u32>;\n" ++
    (if view then "@group(0) @binding(1) var<uniform> camera:Camera;\n" else "") ++
    (if hasState then "@group(0) @binding(2) var<storage,read> seg_state:array<u32>;\n" else "") ++
    "@group(0) @binding(3) var<storage,read> gbuf_in:array<u32>;\n" ++
    "@group(0) @binding(4) var<storage,read_write> gbuf_out:array<u32>;\n" ++
    "@group(0) @binding(5) var<uniform> pass_cfg:vec4u;\n" ++
    (if st.usedExtBvh then "@group(0) @binding(6) var<storage,read> ext_bvh:array<u32>;\n" else "") ++
    (if st.usedExtTex then "@group(0) @binding(7) var<storage,read> ext_tex:array<u32>;\n" else "")
  let gbufLoadFn :=
    "fn w_gbuf_load(px:u32,py:u32)->WrelaF8{\n" ++
    "let cx=u32(clamp(bitcast<i32>(px),0i,i32(pass_cfg.z)-1i));\n" ++
    "let cy=u32(clamp(bitcast<i32>(py),0i,i32(pass_cfg.w)-1i));\n" ++
    "let b=(cy*pass_cfg.z+cx)*8u;\n" ++
    "return WrelaF8(gbuf_in[b],gbuf_in[b+1u],gbuf_in[b+2u],gbuf_in[b+3u],gbuf_in[b+4u],gbuf_in[b+5u],gbuf_in[b+6u],gbuf_in[b+7u]);\n}\n"
  let gatherFn := if hasState then
    "fn w_gather(base:u32,card:u32,idx:u32)->u32{let ok=idx<card;return select(0u,seg_state[base+select(0u,idx,ok)],ok);}\n"
    else ""
  let foldFn := if st.usedFold then
    "fn w_fold(v:u32,d:u32)->u32{if(d==0u){return v;}return v-w_div_s(v+(d>>1u),d)*d;}\n" else ""
  let useStateBvh := st.usedBvh && hasState
  let bvhFn := if useStateBvh || st.usedExtBvh then wgslBvhHelpers banks useStateBvh st.usedExtBvh else ""
  let texFn := if st.usedExtTex then wgslTexHelpers else ""
  let gParams := String.intercalate "," ((List.range 11).map fun i => s!"a{i}:u32")
  let gCall := String.intercalate "," (camArgs ++ ["gid.x", s!"(py+{crop}u)", s!"{w}u", s!"{h}u"])
  let entries :=
    s!"fn w_entry_gbuf({gParams})->WrelaF8\{\n{gCode}}\n" ++
    s!"fn w_entry_denoise(d0:u32,d1:u32,d2:u32,d3:u32,d4:u32,d5:u32)->WrelaF8\{\n{dCode}}\n" ++
    s!"fn w_entry_tonemap(tp0:u32,tp1:u32,tp2:u32,tp3:u32)->u32\{\n{tCode}}\n" ++
    s!"@compute @workgroup_size(8,8,1)\nfn gbuf_main(@builtin(global_invocation_id) gid:vec3u)\{\n" ++
    s!"let py=gid.y+pass_cfg.x;\nif(gid.x>={w}u||py>=pass_cfg.y||py>={rows}u)\{return;}\n" ++
    s!"let v=w_entry_gbuf({gCall});\nlet b=(py*{w}u+gid.x)*8u;\n" ++
    "gbuf_out[b]=v.e0;gbuf_out[b+1u]=v.e1;gbuf_out[b+2u]=v.e2;gbuf_out[b+3u]=v.e3;\n" ++
    "gbuf_out[b+4u]=v.e4;gbuf_out[b+5u]=v.e5;gbuf_out[b+6u]=v.e6;gbuf_out[b+7u]=v.e7;\n}\n" ++
    "@compute @workgroup_size(8,8,1)\nfn denoise_main(@builtin(global_invocation_id) gid:vec3u){\n" ++
    "if(gid.x>=pass_cfg.z||gid.y>=pass_cfg.w){return;}\n" ++
    "let v=w_entry_denoise(pass_cfg.x,pass_cfg.y,gid.x,gid.y,pass_cfg.z,pass_cfg.w);\n" ++
    "let b=(gid.y*pass_cfg.z+gid.x)*8u;\n" ++
    "gbuf_out[b]=v.e0;gbuf_out[b+1u]=v.e1;gbuf_out[b+2u]=v.e2;gbuf_out[b+3u]=v.e3;\n" ++
    "gbuf_out[b+4u]=v.e4;gbuf_out[b+5u]=v.e5;gbuf_out[b+6u]=v.e6;gbuf_out[b+7u]=v.e7;\n}\n" ++
    "@compute @workgroup_size(8,8,1)\nfn tonemap_main(@builtin(global_invocation_id) gid:vec3u){\n" ++
    "if(gid.x>=pass_cfg.z||gid.y>=pass_cfg.w){return;}\n" ++
    "let pix=w_entry_tonemap(gid.x,gid.y,pass_cfg.z,pass_cfg.w);\n" ++
    "let pitch=((pass_cfg.z+63u)/64u)*64u;\n" ++
    "pixels[gid.y*pitch+gid.x]=(pix&16777215u)|4278190080u;\n}\n"
  let src := wgslCoreHelpers ++ bindings ++ gatherFn ++ foldFn ++ gbufLoadFn ++ bvhFn ++ texFn ++
    String.join st.funcsRev.reverse ++ entries
  return (src, st.funcsRev.length + 3, st.usedExtBvh, st.usedExtTex)

/-! ## 3. Zero-Float Modular Multi-Function WebAssembly Compiler (0-LSB Parity to WGSL!) -/

-- Linear memory layout for row-banded multi-pass Wasm execution:
--   [0 .. 16384):            fiber8<i32> scratch stack (global 0 = $sp)
--   [16384 .. 16384 + w*32): output row buffer (w*32 B for gbuf/denoise, w*4 B for tonemap)
--   [131072 .. ):            read-only seg_state (for observe_gbuf) OR
--                            read-only gbuf_in row band (for observe_denoise / observe_tonemap)
-- Globals:
--   0: $sp (i32, mut, init 0)
--   1: $band_y0 (i32, mut, init 0)
--   2: $band_rows (i32, mut, init 1)
--   3..9: camera pose (ox, oy, oz, rx, ry, rz, rw) (i32, mut)

def wasmOutRowOffset : Nat := 16384
def wasmDataOffset : Nat := 131072

-- Fixed runtime helper function indices (0..18):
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
private def fnDist3 : Nat := 12
private def fnFold : Nat := 13
private def fnGbufLoad : Nat := 14
private def fnAllocF8 : Nat := 15
private def fnCopyF8 : Nat := 16
private def fnBvhBase : Nat := 17 -- occupies 17..28 (12 funcs)
private def fnBvhDisp : Nat := 25
private def fnBvhExtDisp : Nat := 26
private def fnAssetTexLoad : Nat := 27
private def fnTexBilerp : Nat := 28
private def fnUserBase : Nat := 29

private def wasmRuntimeFuncs (w rows stateOffset : Nat) (banks : List (Nat × Nat)) : List FuncDef :=
  let (bvhFns, _) := wasmBvhFuncs fnBvhBase stateOffset banks
  -- 0: w_div_s(a, b) exact Euclidean/floor-symmetric match to WGSL w_div_s!
  let fDivS : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := [.i32, .i32, .i32, .i32, .i32] -- 2:l, 3:n, 4:r, 5:d, 6:s
    body := [
      .localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [],
      .localGet 0, .i32Const 0, .i32LtS, .localTee 2,
      .ifElse (.val .i32) [.localGet 0, .i32Const (-1), .i32Xor] [.localGet 0], .localSet 3,
      .localGet 1, .i32Const 0, .i32LtS, .localTee 4,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1], .localSet 5,
      .localGet 3, .localGet 5, .i32DivU, .localSet 6,
      .localGet 2, .ifElse .empty [.localGet 6, .i32Const (-1), .i32Xor, .localSet 6] [],
      .localGet 4, .ifElse (.val .i32) [.i32Const 0, .localGet 6, .i32Sub] [.localGet 6] ] }
  -- 1: w_mod_s(a, b) = a - b * w_div_s(a, b)
  let fModS : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [],
      .localGet 0, .localGet 1, .localGet 0, .localGet 1, .call fnDivS, .i32Mul, .i32Sub ] }
  -- 2: w_div_u(a, b)
  let fDivU : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [.localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [], .localGet 0, .localGet 1, .i32DivU] }
  -- 3: w_mod_u(a, b)
  let fModU : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [.localGet 1, .i32Eqz, .ifElse .empty [.i32Const 0, .ret] [], .localGet 0, .localGet 1, .i32RemU] }
  -- 4: w_shl_s(a, b)
  let fShlS : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0,
      .localGet 1, .i32Const 0, .i32LtS,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1],
      .i32Const 31, .i32And, .i32Shl ] }
  -- 5: w_shr_s(a, b)
  let fShrS : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0,
      .localGet 1, .i32Const 0, .i32LtS,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1],
      .i32Const 31, .i32And, .i32ShrS ] }
  -- 6: w_shr_u(a, b)
  let fShrU : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0,
      .localGet 1, .i32Const 0, .i32LtS,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1],
      .i32Const 31, .i32And, .i32ShrU ] }
  -- 7: w_shr_h(a, b)
  let fShrH : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0,
      .localGet 1, .i32Const 0, .i32LtS,
      .ifElse (.val .i32) [.i32Const 0, .localGet 1, .i32Sub] [.localGet 1],
      .i32Const 15, .i32And, .i32ShrS ] }
  -- 8: w_sign16(x)
  let fSign16 : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := []
    body := [.localGet 0, .i32Const 16, .i32Shl, .i32Const 16, .i32ShrS] }
  -- 9: w_sat16(x)
  let fSat16 : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0, .i32Const (-32768), .i32LtS, .ifElse .empty [.i32Const (-32768), .ret] [],
      .localGet 0, .i32Const 32767, .i32GtS, .ifElse .empty [.i32Const 32767, .ret] [],
      .localGet 0 ] }
  -- 10: w_abs(x)
  let fAbs : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := []
    body := [.localGet 0, .i32Const 0, .i32LtS,
             .ifElse (.val .i32) [.i32Const 0, .localGet 0, .i32Sub] [.localGet 0]] }
  -- 11: w_isqrt(x)
  let fIsqrt : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := [.i32, .i32, .i32] -- 1:r, 2:bit, 3:q
    body := [
      .localGet 0, .i32Const 0, .i32LeS, .ifElse .empty [.i32Const 0, .ret] [],
      .i32Const 0, .localSet 1, .i32Const 32768, .localSet 2,
      .block .empty [.loop .empty [
        .localGet 2, .i32Eqz, .brIf 1,
        .localGet 1, .localGet 2, .i32Or, .localTee 3, .localGet 3, .i32Mul,
        .localGet 0, .i32LeU, .ifElse .empty [.localGet 3, .localSet 1] [],
        .localGet 2, .i32Const 1, .i32ShrU, .localSet 2, .br 0]],
      .localGet 1 ] }
  -- 12: w_dist3(x, y, z) exact floor sqrt(x^2+y^2+z^2) using i64!
  let fDist3 : FuncDef := {
    sig := { params := [.i32, .i32, .i32], results := [.i32] }
    locals := [.i64] -- 3:sq
    body := [
      .localGet 0, .i64ExtendI32S, .localGet 0, .i64ExtendI32S, .i64Mul,
      .localGet 1, .i64ExtendI32S, .localGet 1, .i64ExtendI32S, .i64Mul, .i64Add,
      .localGet 2, .i64ExtendI32S, .localGet 2, .i64ExtendI32S, .i64Mul, .i64Add,
      .call fnBvhBase ] } -- fnBvhBase = isqrt64!
  -- 13: w_fold(v, d)
  let fFold : FuncDef := {
    sig := { params := [.i32, .i32], results := [.i32] }
    locals := []
    body := [
      .localGet 1, .i32Eqz, .ifElse .empty [.localGet 0, .ret] [],
      .localGet 0, .localGet 0, .localGet 1, .i32Const 1, .i32ShrU, .i32Add,
      .localGet 1, .call fnDivS, .localGet 1, .i32Mul, .i32Sub ] }
  -- 14: w_gbuf_load(px, py, out_ptr) -> out_ptr (reads from row-banded gbuf_in at wasmDataOffset)
  let fGbufLoad : FuncDef := {
    sig := { params := [.i32, .i32, .i32], results := [.i32] }
    locals := [.i32, .i32, .i32] -- 3:cx, 4:cy, 5:src_ptr
    body := [
      -- cx = clamp(px, 0, w-1)
      .localGet 0, .localSet 3,
      .localGet 3, .i32Const 0, .i32LtS, .ifElse .empty [.i32Const 0, .localSet 3] [],
      .localGet 3, .i32Const (w - 1), .i32GtS, .ifElse .empty [.i32Const (w - 1), .localSet 3] [],
      -- cy = clamp(py, 0, rows-1) - band_y0, clamped to [0, band_rows-1]
      .localGet 1, .localSet 4,
      .localGet 4, .i32Const 0, .i32LtS, .ifElse .empty [.i32Const 0, .localSet 4] [],
      .localGet 4, .i32Const (rows - 1), .i32GtS, .ifElse .empty [.i32Const (rows - 1), .localSet 4] [],
      .localGet 4, .globalGet 1, .i32Sub, .localSet 4,
      .localGet 4, .i32Const 0, .i32LtS, .ifElse .empty [.i32Const 0, .localSet 4] [],
      .localGet 4, .globalGet 2, .i32Const 1, .i32Sub, .i32GtS,
        .ifElse .empty [.globalGet 2, .i32Const 1, .i32Sub, .localSet 4] [],
      -- src = wasmDataOffset + (cy * w + cx) * 32
      .i32Const wasmDataOffset, .localGet 4, .i32Const w, .i32Mul, .localGet 3, .i32Add,
      .i32Const 5, .i32Shl, .i32Add, .localSet 5,
      .localGet 2, .localGet 5, .call fnCopyF8, .localGet 2 ] }
  -- 15: alloc_f8(bytes) -> ptr (bumps global 0 $sp)
  let fAllocF8 : FuncDef := {
    sig := { params := [.i32], results := [.i32] }
    locals := [.i32]
    body := [.globalGet 0, .localTee 1, .localGet 0, .i32Add, .globalSet 0, .localGet 1] }
  -- 16: copy_f8(dst, src)
  let fCopyF8 : FuncDef := {
    sig := { params := [.i32, .i32], results := [] }
    locals := []
    body := [
      .localGet 0, .localGet 1, .i64Load 3 0, .i64Store 3 0,
      .localGet 0, .localGet 1, .i64Load 3 8, .i64Store 3 8,
      .localGet 0, .localGet 1, .i64Load 3 16, .i64Store 3 16,
      .localGet 0, .localGet 1, .i64Load 3 24, .i64Store 3 24 ] }
  [fDivS, fModS, fDivU, fModU, fShlS, fShrS, fShrU, fShrH, fSign16, fSat16, fAbs, fIsqrt,
   fDist3, fFold, fGbufLoad, fAllocF8, fCopyF8] ++ bvhFns

private structure WasmModState where
  stepIds : Std.HashMap String Nat := {}
  visiting : List String := []
  shapeIds : Std.HashMap String Nat := {}
  marchIds : Std.HashMap String Nat := {}
  funcs : Array FuncDef := #[]
  nextFn : Nat := fnUserBase
  usedExtBvh : Bool := false
  usedExtTex : Bool := false

private structure WasmFnBuild where
  localsRev : List ValTy := []
  nextLocal : Nat := 0

private abbrev WasmM := StateT WasmModState (StateT WasmFnBuild (Except Diag))

private def wasmErr {α} (sp : Span) (msg : String) : WasmM α :=
  throw { code := "E9121", span := sp, message := msg }

private def allocLocal (ty : ValTy := .i32) : WasmM Nat := do
  let st ← getThe WasmFnBuild
  set (m := WasmM) { st with localsRev := ty :: st.localsRev, nextLocal := st.nextLocal + 1 }
  return st.nextLocal

private def emitWasmShapeExpr (px py pz : Nat) : ShapeExpr → WasmM (List Op)
  | .varS sp _ => wasmErr sp "Unresolved shape"
  | .sphereS _ r => return [.localGet px, .localGet py, .localGet pz, .call fnDist3, .i32Const r, .i32Sub]
  | .boxS _ a b c => do
      let vx ← allocLocal; let vy ← allocLocal; let vz ← allocLocal
      return [
        .localGet px, .call fnAbs, .i32Const a, .i32Sub, .localSet vx,
        .localGet py, .call fnAbs, .i32Const b, .i32Sub, .localSet vy,
        .localGet pz, .call fnAbs, .i32Const c, .i32Sub, .localSet vz,
        .localGet vx, .localGet vy, .localGet vx, .localGet vy, .i32GtS, .select, .localTee vx,
        .localGet vz, .localGet vx, .localGet vz, .i32GtS, .select ]
  | .moveS _ part a b c => do
      let vx ← allocLocal; let vy ← allocLocal; let vz ← allocLocal
      let sub ← emitWasmShapeExpr vx vy vz part
      return [.localGet px, .i32Const a, .i32Sub, .localSet vx,
              .localGet py, .i32Const b, .i32Sub, .localSet vy,
              .localGet pz, .i32Const c, .i32Sub, .localSet vz] ++ sub
  | .repS _ part a b c => do
      let vx ← allocLocal; let vy ← allocLocal; let vz ← allocLocal
      let sub ← emitWasmShapeExpr vx vy vz part
      return [.localGet px, .i32Const a, .call fnFold, .localSet vx,
              .localGet py, .i32Const b, .call fnFold, .localSet vy,
              .localGet pz, .i32Const c, .call fnFold, .localSet vz] ++ sub
  | .rotorS _ part rx ry rz s => do
      let m := shapeRotor rx ry rz s
      let q := { m with b23 := -m.b23, b31 := -m.b31, b12 := -m.b12 }
      let n := q.rotNormSq.toNat
      if n == 0 || (q.b23 == (0 : Int) && q.b31 == (0 : Int) && q.b12 == (0 : Int)) then
        emitWasmShapeExpr px py pz part
      else
        let (ra, rb, rc) := sandwichRows q.s q.b23 q.b31 q.b12
        let vx ← allocLocal; let vy ← allocLocal; let vz ← allocLocal
        let rowOps (r : IntTriple) : List Op :=
          let dot := [.localGet px, .i32Const r.1, .i32Mul,
                      .localGet py, .i32Const r.2.1, .i32Mul,
                      .localGet pz, .i32Const r.2.2, .i32Mul, .i32Add, .i32Add]
          if n ≤ 1 then dot else dot ++ [.i32Const n, .call fnDivS]
        let sub ← emitWasmShapeExpr vx vy vz part
        return rowOps ra ++ [.localSet vx] ++ rowOps rb ++ [.localSet vy] ++ rowOps rc ++ [.localSet vz] ++ sub
  | .unionS _ a b => do
      let oa ← emitWasmShapeExpr px py pz a; let ob ← emitWasmShapeExpr px py pz b
      let t1 ← allocLocal; let t2 ← allocLocal
      return oa ++ [.localSet t1] ++ ob ++ [.localSet t2, .localGet t1, .localGet t2, .localGet t1, .localGet t2, .i32LtS, .select]
  | .interS _ a b => do
      let oa ← emitWasmShapeExpr px py pz a; let ob ← emitWasmShapeExpr px py pz b
      let t1 ← allocLocal; let t2 ← allocLocal
      return oa ++ [.localSet t1] ++ ob ++ [.localSet t2, .localGet t1, .localGet t2, .localGet t1, .localGet t2, .i32GtS, .select]
  | .diffS _ a b => do
      let oa ← emitWasmShapeExpr px py pz a; let ob ← emitWasmShapeExpr px py pz b
      let t1 ← allocLocal; let t2 ← allocLocal
      return oa ++ [.localSet t1, .i32Const 0] ++ ob ++ [.i32Sub, .localSet t2,
        .localGet t1, .localGet t2, .localGet t1, .localGet t2, .i32GtS, .select]

private def reserveWasmFunc (sig : FuncSig) : WasmM Nat := do
  let st ← get
  let idx := st.nextFn
  set { st with nextFn := idx + 1, funcs := st.funcs.push { sig, locals := [], body := [] } }
  return idx

private def commitWasmFunc (idx : Nat) (def_ : FuncDef) : WasmM Unit := do
  let st ← get
  let rel := idx - fnUserBase
  set { st with funcs := st.funcs.set! rel def_ }

private def ensureWasmShape (sh : ShapeDecl) : WasmM Nat := do
  if let some id := (← get).shapeIds.get? sh.name then return id
  let id ← reserveWasmFunc { params := [.i32, .i32, .i32], results := [.i32] }
  modify fun s => { s with shapeIds := s.shapeIds.insert sh.name id }
  let savedFn ← getThe WasmFnBuild
  set (m := WasmM) ({ localsRev := [], nextLocal := 3 } : WasmFnBuild)
  let body ← emitWasmShapeExpr 0 1 2 (resolveShape sh)
  let built ← getThe WasmFnBuild
  set (m := WasmM) savedFn
  commitWasmFunc id { sig := { params := [.i32, .i32, .i32], results := [.i32] }, locals := built.localsRev.reverse, body }
  return id

private def ensureWasmMarch (sh : ShapeDecl) : WasmM Nat := do
  if let some id := (← get).marchIds.get? sh.name then return id
  let shId ← ensureWasmShape sh
  let id ← reserveWasmFunc { params := List.replicate 7 .i32, results := [.i32] }
  modify fun s => { s with marchIds := s.marchIds.insert sh.name id }
  -- params 0..6: ox,oy,oz, dx,dy,dz, steps; locals 7:t, 8:k, 9:d, 10:adv
  let body : List Op := [
    .i32Const 0, .localSet 7, .i32Const 0, .localSet 8,
    .block .empty [.loop .empty [
      .localGet 8, .localGet 6, .i32GeU, .brIf 1,
      .localGet 7, .i32Const 0, .i32LtS, .brIf 1,
      .localGet 0, .localGet 7, .localGet 3, .i32Mul, .i32Const 8, .i32ShrS, .i32Add,
      .localGet 1, .localGet 7, .localGet 4, .i32Mul, .i32Const 8, .i32ShrS, .i32Add,
      .localGet 2, .localGet 7, .localGet 5, .i32Mul, .i32Const 8, .i32ShrS, .i32Add,
      .call shId, .localTee 9, .i32Const 0, .i32LeS,
      .ifElse .empty [.i32Const (-2), .localGet 7, .i32Sub, .localSet 7] [
        .localGet 9, .localGet 7, .i32Add, .localTee 10, .i32Const 16384, .i32GtU,
        .ifElse (.val .i32) [.i32Const (-1)] [.localGet 10], .localSet 7],
      .localGet 8, .i32Const 1, .i32Add, .localSet 8, .br 0]],
    .localGet 7, .i32Const 0, .i32LtS,
    .ifElse (.val .i32) [.i32Const (-2), .localGet 7, .i32Sub] [.i32Const (-1)], .call fnSign16 ]
  commitWasmFunc id { sig := { params := List.replicate 7 .i32, results := [.i32] }, locals := List.replicate 4 .i32, body }
  return id

private structure WasmEnv where
  p : ParProg
  kind : PassKind
  snapshot : Bool
  locals : List (String × Nat) := []
  component : String := ""

private def checkWasmField (env : WasmEnv) (sp : Span) (name dom : String) (ty : DeclTy) :
    WasmM (Nat × Nat) := do
  unless env.kind == .gbuf && env.snapshot do
    wasmErr sp "World snapshot loads are only permitted in @snapshot _gbuf passes"
  let some n := domainCardOf env.p.prog.env dom | wasmErr sp "Missing index domain"
  let some info := env.p.prog.env.findField name | wasmErr sp s!"Missing field {name}"
  let some col := env.p.layout.findCol ("field." ++ name) | wasmErr sp s!"Missing storage for {name}"
  unless isWordTy ty && info.ty == ty && info.dom == dom && col.seg == .state &&
      col.elemTy == ty && col.card == n && col.elemBytes == 4 && col.off ≥ 4 &&
      col.off % 4 == 0 && col.off + 4 * n ≤ env.p.layout.memLayout.stateBytes &&
      publicColumnOff env.p col.off do
    wasmErr sp s!"Unsupported or private field {name}"
  return (col.off, n)

mutual
private def emitWasmExpr (env : WasmEnv) : Nat → TypedExpr → WasmM (List Op)
  | 0, e => wasmErr e.span "Wasm recursion limit exceeded"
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
    | .vec3Lit sp .fix16 _ _ x y z =>
        let arg ← match env.component with
          | "x" => pure x | "y" => pure y | "z" => pure z
          | _ => wasmErr sp "Missing vec3 component"
        let o ← emitWasmExpr { env with component := "" } f arg
        return o ++ [.call fnSign16]
    | .fieldGet _ _ _ _ obj fld => emitWasmExpr { env with component := fld } f obj
    | .indexGet sp ty _ _ name dom idx@(.call _ (.idx dest) _ _ "$index_at" _)
    | .indexGet sp ty _ _ name dom idx@(.indexGet _ (.idx dest) ..) =>
        unless dom == dest do wasmErr sp "Index domain mismatch"
        let (off, card) ← checkWasmField env sp name dom ty
        let oi ← emitWasmExpr env f idx
        let ti ← allocLocal
        return oi ++ [.localTee ti, .i32Const card, .i32LtU,
          .ifElse (.val .i32) [.i32Const (wasmDataOffset + off), .localGet ti, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0]
            [.i32Const 0]]
    | .indexGet sp ty _ _ name dom (.var _ indexTy _ _ i) =>
        let some l := env.locals.lookup i | wasmErr sp s!"Unknown index {i}"
        unless indexTy == .idx dom do wasmErr sp "Index domain mismatch"
        let (off, card) ← checkWasmField env sp name dom ty
        return [.localGet l, .i32Const card, .i32LtU,
          .ifElse (.val .i32) [.i32Const (wasmDataOffset + off), .localGet l, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0]
            [.i32Const 0]]
    | .unop _ ty _ _ .neg arg =>
        let oa ← emitWasmExpr env f arg
        let neg := [.i32Const 0] ++ oa ++ [.i32Sub]
        return if isHalfTy ty || ty == .i16 then neg ++ [.call fnSign16] else neg
    | .unop _ _ _ _ .bitNot arg => return (← emitWasmExpr env f arg) ++ [.i32Const (-1), .i32Xor]
    | .unop _ _ _ _ .not arg => return (← emitWasmExpr env f arg) ++ [.i32Eqz]
    | .unop sp _ _ _ .hold _ => wasmErr sp "Observation cannot read hold slots"
    | .unop sp _ _ _ .prev _ => wasmErr sp "Observation cannot read prev slots"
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
        unless n ≤ 4096 do wasmErr sp "Repeat exceeds direct budget"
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
          let earlyBreak := nonnegativeBody name body
          let activeBody := earlyBreak.getD body
          let ob ← emitWasmExpr { env with locals := (name, acc) :: env.locals } f activeBody
          let brChk := if earlyBreak.isSome then [.localGet acc, .i32Const 0, .i32LtS, .brIf 1] else []
          return oi ++ [.localSet acc, .i32Const 0, .localSet lp,
            .block .empty [.loop .empty (
              [.localGet lp, .i32Const n, .i32GeU, .brIf 1] ++ brChk ++
              [.globalGet 0, .localSet savedSp] ++ ob ++
              [.localSet acc, .localGet savedSp, .globalSet 0,
               .localGet lp, .i32Const 1, .i32Add, .localSet lp, .br 0])],
            .localGet acc]
    | .call _ .q15 _ _ "q15_raw" [x] => return (← emitWasmExpr env f x) ++ [.call fnSat16]
    | .call _ .i16 _ _ "lo16" [x] | .call _ _ _ _ "to_fix16" [x] => return (← emitWasmExpr env f x) ++ [.call fnSign16]
    | .call _ _ _ _ "to_i32" [x] | .call _ _ _ _ "to_u32" [x] => emitWasmExpr env f x
    | .call _ .i32 _ _ "abs" [x] => return (← emitWasmExpr env f x) ++ [.call fnAbs]
    | .call _ _ _ _ "isqrt" [x] => return (← emitWasmExpr env f x) ++ [.call fnIsqrt]
    | .call sp (.idx dom) _ _ "$index_at" [anchor, x, .lit _ .i32 _ _ hi] =>
        unless anchor.ty == .idx dom && x.ty == .i32 && (env.p.prog.env.findPool dom).isNone &&
            env.p.prog.env.domCard? dom == some (hi + 1) && hi < 2^31 do
          wasmErr sp "Invalid index_at bound"
        let oa ← emitWasmExpr env f anchor
        let ox ← emitWasmExpr env f x
        let t ← allocLocal
        return oa ++ [.drop] ++ ox ++ [.localSet t,
          .localGet t, .i32Const 0, .i32LtS, .ifElse .empty [.i32Const 0, .localSet t] [],
          .localGet t, .i32Const hi, .i32GtS, .ifElse .empty [.i32Const hi, .localSet t] [],
          .localGet t]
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
    | .call sp (.fiber8 .i32) _ _ "bvh_trace" args =>
        unless env.kind == .gbuf && args.length == 8 do wasmErr sp "Invalid bvh_trace call"
        let ptr ← allocLocal
        let mut ops : List Op := [.i32Const 64, .call fnAllocF8, .localSet ptr]
        for arg in args do ops := ops ++ (← emitWasmExpr env f arg)
        return ops ++ [.i32Const 0, .localGet ptr, .call fnBvhDisp, .drop, .localGet ptr]
    | .call sp .i32 _ _ "bvh_occluded" args =>
        unless env.kind == .gbuf && args.length == 8 do wasmErr sp "Invalid bvh_occluded call"
        let ptr ← allocLocal
        let savedSp ← allocLocal
        let mut ops : List Op := [.globalGet 0, .localSet savedSp, .i32Const 64, .call fnAllocF8, .localSet ptr]
        for arg in args do ops := ops ++ (← emitWasmExpr env f arg)
        return ops ++ [.i32Const 1, .localGet ptr, .call fnBvhDisp, .i32Const 0, .i32GeS,
                       .localGet savedSp, .globalSet 0]
    | .call sp (.fiber8 .i32) _ _ "bvh_trace_ext" args =>
        unless env.kind == .gbuf && args.length == 8 do wasmErr sp "Invalid bvh_trace_ext call"
        modify fun s => { s with usedExtBvh := true }
        let ptr ← allocLocal
        let mut ops : List Op := [.i32Const 64, .call fnAllocF8, .localSet ptr]
        for arg in args do ops := ops ++ (← emitWasmExpr env f arg)
        return ops ++ [.i32Const 0, .localGet ptr, .call fnBvhExtDisp, .drop, .localGet ptr]
    | .call sp .i32 _ _ "bvh_occluded_ext" args =>
        unless env.kind == .gbuf && args.length == 8 do wasmErr sp "Invalid bvh_occluded_ext call"
        modify fun s => { s with usedExtBvh := true }
        let ptr ← allocLocal
        let savedSp ← allocLocal
        let mut ops : List Op := [.globalGet 0, .localSet savedSp, .i32Const 64, .call fnAllocF8, .localSet ptr]
        for arg in args do ops := ops ++ (← emitWasmExpr env f arg)
        return ops ++ [.i32Const 1, .localGet ptr, .call fnBvhExtDisp, .i32Const 0, .i32GeS,
                       .localGet savedSp, .globalSet 0]
    | .call sp .i32 _ _ "tex_bilerp_rgba" [slot, plane, uq, vq] =>
        unless env.kind == .gbuf do wasmErr sp "tex_bilerp_rgba is only allowed in _gbuf passes"
        modify fun s => { s with usedExtTex := true }
        let os ← emitWasmExpr env f slot
        let op ← emitWasmExpr env f plane
        let ou ← emitWasmExpr env f uq
        let ov ← emitWasmExpr env f vq
        return os ++ op ++ ou ++ ov ++ [.call fnTexBilerp]
    | .call sp .i32 _ _ "asset_tex_load" [idx] =>
        unless env.kind == .gbuf do wasmErr sp "asset_tex_load is only allowed in _gbuf passes"
        modify fun s => { s with usedExtTex := true }
        return (← emitWasmExpr env f idx) ++ [.call fnAssetTexLoad]
    | .call sp (.fiber8 .i32) _ _ "gbuf_load" [px, py] =>
        unless env.kind == .denoise || env.kind == .tonemap do wasmErr sp "Invalid gbuf_load call"
        let ptr ← allocLocal
        let ox ← emitWasmExpr env f px; let oy ← emitWasmExpr env f py
        return [.i32Const 32, .call fnAllocF8, .localSet ptr] ++ ox ++ oy ++ [.localGet ptr, .call fnGbufLoad]
    | .call sp _ _ _ "sdf_raymarch" [.var _ _ _ _ name, origin, dir, .lit _ _ _ _ count] =>
        let some sh := env.p.prog.raw.items.findSome? (fun | .shapeDecl a => if a.name == name then some a else none | _ => none) |
          wasmErr sp "Missing ray shape"
        let mId ← ensureWasmMarch sh
        let ox ← emitWasmExpr { env with component := "x" } f origin
        let oy ← emitWasmExpr { env with component := "y" } f origin
        let oz ← emitWasmExpr { env with component := "z" } f origin
        let .vec3Lit _ .fix16 _ _ dx dy dz := dir | wasmErr dir.span "Expected vec3 Q8.8 dir"
        let odx ← emitWasmExpr env f dx; let ody ← emitWasmExpr env f dy; let odz ← emitWasmExpr env f dz
        return ox ++ oy ++ oz ++ odx ++ [.call fnSign16] ++ ody ++ [.call fnSign16] ++ odz ++ [.call fnSign16, .i32Const count, .call mId]
    | .call sp ty _ _ name args =>
        if name == "min" || name == "max" then
          let [x, y] := args | wasmErr sp "Expected two arguments"
          let ox ← emitWasmExpr env f x; let oy ← emitWasmExpr env f y
          let t1 ← allocLocal; let t2 ← allocLocal
          let cmp := if name == "min" then (if ty == .u32 then .i32LtU else .i32LtS)
                     else (if ty == .u32 then .i32GtU else .i32GtS)
          return ox ++ [.localSet t1] ++ oy ++ [.localSet t2, .localGet t1, .localGet t2, .localGet t1, .localGet t2, cmp, .select]
        if let some sh := env.p.prog.raw.items.findSome? (fun | .shapeDecl a => if a.name == name then some a else none | _ => none) then
          let [point] := args | wasmErr sp "Expected shape point"
          let shId ← ensureWasmShape sh
          let ox ← emitWasmExpr { env with component := "x" } f point
          let oy ← emitWasmExpr { env with component := "y" } f point
          let oz ← emitWasmExpr { env with component := "z" } f point
          return ox ++ oy ++ oz ++ [.call shId, .call fnSign16]
        let some step := env.p.prog.steps.find? (·.name == name) | wasmErr sp s!"Unsupported call {name}"
        let fnId ← ensureWasmStep env.p env.kind env.snapshot step f
        let mut ops : List Op := []
        for arg in args do ops := ops ++ (← emitWasmExpr env f arg)
        if isFiber8Ty step.retTy then
          let retPtr ← allocLocal
          return [.i32Const 32, .call fnAllocF8, .localSet retPtr] ++ ops ++ [.localGet retPtr, .call fnId, .localGet retPtr]
        else
          return ops ++ [.call fnId]
    | e => wasmErr e.span "Unsupported Wasm expression"

private def ensureWasmStep (p : ParProg) (kind : PassKind) (snapshot : Bool) (step : TypedStepDecl) :
    Nat → WasmM Nat
  | 0 => wasmErr step.span "Wasm step recursion limit exceeded"
  | f + 1 => do
      let key := s!"{repr kind}:{step.name}"
      if let some id := (← get).stepIds.get? key then return id
      if (← get).visiting.contains key then wasmErr step.span s!"Recursive step {step.name}"
      let retF8 := isFiber8Ty step.retTy
      let nParams := step.params.length + (if retF8 then 1 else 0)
      let sig : FuncSig := { params := List.replicate nParams .i32, results := if retF8 then [] else [.i32] }
      let id ← reserveWasmFunc sig
      modify fun s => { s with stepIds := s.stepIds.insert key id, visiting := key :: s.visiting }
      let savedFn ← getThe WasmFnBuild
      set (m := WasmM) ({ localsRev := [], nextLocal := nParams } : WasmFnBuild)
      let savedSp ← allocLocal
      let locals := step.params.zipIdx.map fun ((nm, _), i) => (nm, i)
      let bodyOps ← emitWasmExpr { p, kind, snapshot, locals } f step.body
      let fullBody ← if retF8 then do
          let retPtr := step.params.length
          pure ([.globalGet 0, .localSet savedSp, .localGet retPtr] ++ bodyOps ++
                [.call fnCopyF8, .localGet savedSp, .globalSet 0])
        else do
          let res ← allocLocal
          pure ([.globalGet 0, .localSet savedSp] ++ bodyOps ++
                [.localSet res, .localGet savedSp, .globalSet 0, .localGet res])
      let built ← getThe WasmFnBuild
      set (m := WasmM) savedFn
      commitWasmFunc id { sig, locals := built.localsRev.reverse, body := fullBody }
      modify fun s => { s with visiting := s.visiting.filter (· != key) }
      return id
end

/-- Compile `<shape>_gbuf`, `<shape>_denoise`, `<shape>_tonemap` into ONE zero-float
    modular multi-function WebAssembly binary (`observe_gbuf`, `observe_denoise`,
    `observe_tonemap`, `observe_set_camera`), bit-exact `0-LSB` to `compileWgsl`. -/
def compileWasm (p : ParProg) (shape : String) (pose : Pga16Motor) (w h rows : Nat) (maxBandRows : Nat) :
    Except Diag (ByteArray × Nat × Nat × Bool × Bool) := do
  let some stGbuf := gbufStep p.prog shape |
    throw { code := "E9121", span := p.prog.span, message := s!"Missing {shape}_gbuf step" }
  let some stDen := denoiseStep p.prog shape |
    throw { code := "E9121", span := p.prog.span, message := s!"Missing {shape}_denoise step" }
  let some stTone := tonemapStep p.prog shape |
    throw { code := "E9121", span := p.prog.span, message := s!"Missing {shape}_tonemap step" }
  unless gbufSignature stGbuf && denoiseSignature stDen && tonemapSignature stTone do
    throw { code := "E9121", span := stGbuf.span, message := "Invalid multi-pass film step signatures" }
  let banks := bvhBanks p
  let crop := (h - rows) / 2
  let initCam := (filmArgs pose w h 0 0).take 7
  let job : WasmM (Nat × Nat × Nat × Nat × Nat × Nat) := do
    let fnGbuf ← ensureWasmStep p .gbuf stGbuf.snapshot stGbuf 512
    let fnDen ← ensureWasmStep p .denoise false stDen 512
    let fnTone ← ensureWasmStep p .tonemap false stTone 512
    -- Export 0: observe_gbuf(y: i32) -> i32
    let eGbuf ← reserveWasmFunc { params := [.i32], results := [.i32] }
    let extraZeros := List.replicate (stGbuf.params.length - 11) (Op.i32Const 0)
    commitWasmFunc eGbuf {
      sig := { params := [.i32], results := [.i32] }
      locals := [.i32] -- 1: x
      body := [
        .localGet 0, .i32Const rows, .i32GeU, .ifElse .empty [.i32Const 1, .ret] [],
        .i32Const 0, .localSet 1,
        .block .empty [.loop .empty (
          [.localGet 1, .i32Const w, .i32GeU, .brIf 1,
           .i32Const 0, .globalSet 0,
           .globalGet 3, .globalGet 4, .globalGet 5,
           .globalGet 6, .globalGet 7, .globalGet 8, .globalGet 9,
           .localGet 1, .localGet 0, .i32Const crop, .i32Add, .i32Const w, .i32Const h] ++
          extraZeros ++
          [.i32Const wasmOutRowOffset, .localGet 1, .i32Const 5, .i32Shl, .i32Add,
           .call fnGbuf,
           .localGet 1, .i32Const 1, .i32Add, .localSet 1, .br 0])],
        .i32Const 0 ] }
    -- Export 1: observe_denoise(pass_idx, step_stride, y, band_y0, band_rows) -> i32
    let eDen ← reserveWasmFunc { params := List.replicate 5 .i32, results := [.i32] }
    commitWasmFunc eDen {
      sig := { params := List.replicate 5 .i32, results := [.i32] }
      locals := [.i32] -- 5: x
      body := [
        .localGet 2, .i32Const rows, .i32GeU, .ifElse .empty [.i32Const 1, .ret] [],
        .localGet 3, .globalSet 1, .localGet 4, .globalSet 2,
        .i32Const 0, .localSet 5,
        .block .empty [.loop .empty [
          .localGet 5, .i32Const w, .i32GeU, .brIf 1,
          .i32Const 0, .globalSet 0,
          .localGet 0, .localGet 1, .localGet 5, .localGet 2, .i32Const w, .i32Const rows,
          .i32Const wasmOutRowOffset, .localGet 5, .i32Const 5, .i32Shl, .i32Add,
          .call fnDen,
          .localGet 5, .i32Const 1, .i32Add, .localSet 5, .br 0]],
        .i32Const 0 ] }
    -- Export 2: observe_tonemap(y, band_y0, band_rows) -> i32
    let eTone ← reserveWasmFunc { params := [.i32, .i32, .i32], results := [.i32] }
    commitWasmFunc eTone {
      sig := { params := [.i32, .i32, .i32], results := [.i32] }
      locals := [.i32] -- 3: x
      body := [
        .localGet 0, .i32Const rows, .i32GeU, .ifElse .empty [.i32Const 1, .ret] [],
        .localGet 1, .globalSet 1, .localGet 2, .globalSet 2,
        .i32Const 0, .localSet 3,
        .block .empty [.loop .empty [
          .localGet 3, .i32Const w, .i32GeU, .brIf 1,
          .i32Const 0, .globalSet 0,
          .i32Const wasmOutRowOffset, .localGet 3, .i32Const 2, .i32Shl, .i32Add,
          .localGet 3, .localGet 0, .i32Const w, .i32Const rows, .call fnTone,
          .i32Const 16777215, .i32And, .i32Const (-16777216), .i32Or,
          .i32Store 2 0,
          .localGet 3, .i32Const 1, .i32Add, .localSet 3, .br 0]],
        .i32Const 0 ] }
    -- Export 3: observe_set_camera(ox, oy, oz, rx, ry, rz, rw) -> i32
    let eCam ← reserveWasmFunc { params := List.replicate 7 .i32, results := [.i32] }
    commitWasmFunc eCam {
      sig := { params := List.replicate 7 .i32, results := [.i32] }
      locals := []
      body := [
        .localGet 0, .globalSet 3, .localGet 1, .globalSet 4, .localGet 2, .globalSet 5,
        .localGet 3, .globalSet 6, .localGet 4, .globalSet 7, .localGet 5, .globalSet 8,
        .localGet 6, .globalSet 9, .i32Const 0 ] }
    -- Export 4: observe_grow_pages(delta_pages: i32) -> i32
    let eGrow ← reserveWasmFunc { params := [.i32], results := [.i32] }
    commitWasmFunc eGrow {
      sig := { params := [.i32], results := [.i32] }
      locals := []
      body := [.localGet 0, .memoryGrow] }
    -- Export 5: observe_set_ext(bvh_off, bvh_words, tex_off, tex_words: i32) -> i32
    let eExt ← reserveWasmFunc { params := List.replicate 4 .i32, results := [.i32] }
    commitWasmFunc eExt {
      sig := { params := List.replicate 4 .i32, results := [.i32] }
      locals := []
      body := [
        .localGet 0, .globalSet 10, .localGet 1, .globalSet 11,
        .localGet 2, .globalSet 12, .localGet 3, .globalSet 13, .i32Const 0 ] }
    return (eGbuf, eDen, eTone, eCam, eGrow, eExt)
  let (((eGbuf, eDen, eTone, eCam, eGrow, eExt), modSt), _) ← (job.run {}).run {}
  let stBytes := stateBytes p shape
  let bandBytes := maxBandRows * w * 32
  let dataBytes := max stBytes bandBytes
  let totalPages := (wasmDataOffset + dataBytes + 65535) / 65536
  let globals : List GlobalDef :=
    [ { ty := .i32, mutable := true, init := 0 },
      { ty := .i32, mutable := true, init := 0 },
      { ty := .i32, mutable := true, init := 1 } ] ++
    ((List.range 7).map fun i => { ty := .i32, mutable := true, init := initCam[i]?.getD 0 }) ++
    [ { ty := .i32, mutable := true, init := 0 },
      { ty := .i32, mutable := true, init := 0 },
      { ty := .i32, mutable := true, init := 0 },
      { ty := .i32, mutable := true, init := 0 } ]
  let allFuncs := wasmRuntimeFuncs w rows wasmDataOffset banks ++ modSt.funcs.toList
  let bin := encodeModule {
    memPages := totalPages
    globals
    funcs := allFuncs
    exports := [
      ("observe_gbuf", eGbuf),
      ("observe_denoise", eDen),
      ("observe_tonemap", eTone),
      ("observe_set_camera", eCam),
      ("observe_grow_pages", eGrow),
      ("observe_set_ext", eExt) ] }
  return (bin, allFuncs.length, totalPages, modSt.usedExtBvh, modSt.usedExtTex)

end WrelaBackends.MultiPassFilm
