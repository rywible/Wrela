/- Modular pure-integer WGSL compiler for authored Wrela films.
   Preserves Wrela `step` and `shape` boundaries as separate WGSL helper
   functions instead of flattening every call site into one monolithic body,
   avoiding exponential code duplication and quadratic shader-compiler latency
   while keeping bit-identical 32-bit two's-complement semantics. -/
import WrelaIR.AuthoredFilm
import WrelaIR.WordScalar
import WrelaBackends.WordRegion
import Std.Data.HashMap

namespace WrelaBackends.FilmModular
open WrelaIR WrelaLang WrelaCore WrelaIR.WordRegion

private def publicColumn (p : ParProg) (off : Nat) : Bool :=
  p.prog.raw.items.any fun
    | .fieldDecl f =>
      f.blanket == .world && f.ty == .i32 && (p.prog.env.findPool f.indexSet).isNone &&
      (p.layout.findCol ("field." ++ f.name)).any fun col =>
        col.seg == .state && col.elemTy == .i32 && col.elemBytes == 4 && col.elemMult == 1 &&
        off == col.off && off ≥ 4 && off % 4 == 0 &&
        col.card > 0 && p.prog.env.domCard? f.indexSet == some col.card &&
        col.bytes == col.card * 4 && off + col.bytes ≤ p.layout.memLayout.stateBytes
    | _ => false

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

private def isValueTy (t : DeclTy) : Bool :=
  isScalarTy t || isFiber8Ty t

private def isRetValTy (t : DeclTy) : Bool :=
  isScalarRetTy t || isFiber8Ty t

private def wgslValTy (t : DeclTy) : String :=
  if isFiber8Ty t then "WrelaF8" else "u32"

private def wgslZeroVal (t : DeclTy) : String :=
  if isFiber8Ty t then "WrelaF8(0u,0u,0u,0u,0u,0u,0u,0u)" else "0u"

private def isPlainIdent (s : String) : Bool :=
  !s.isEmpty && s.all fun c => ('a' ≤ c && c ≤ 'z') || ('A' ≤ c && c ≤ 'Z') || ('0' ≤ c && c ≤ '9') || c == '_'

private def hasSubstr (s sub : String) : Bool :=
  (s.splitOn sub).length > 1

private def isCheapSelectExpr (s : String) : Bool :=
  s.length ≤ 40 &&
  !(hasSubstr s "w_step_") &&
  !(hasSubstr s "w_march_") &&
  !(hasSubstr s "w_shape_") &&
  !(hasSubstr s "w_gather") &&
  !(hasSubstr s "w_div_") &&
  !(hasSubstr s "w_mod_") &&
  !(hasSubstr s "WrelaF8")

private def u32Lit (n : Nat) : String :=
  s!"{n % 4294967296}u"

private def i32LitU (z : Int) : String :=
  s!"{(z % 4294967296).toNat}u"

private def halfLitU (n : Nat) : String :=
  let v := n % 65536
  let s : Nat := if v ≥ 32768 then v + 4294901760 else v
  s!"{s}u"

private def helpersBase : String :=
  "fn w_neg(x:u32)->u32{return 0u-x;}\n" ++
  "fn w_add(a:u32,b:u32)->u32{return a+b;}\n" ++
  "fn w_sub(a:u32,b:u32)->u32{return a-b;}\n" ++
  "fn w_mul(a:u32,b:u32)->u32{return a*b;}\n" ++
  "fn w_sign16(x:u32)->u32{return bitcast<u32>((bitcast<i32>(x)<<16u)>>16u);}\n" ++
  "fn w_sat16(x:u32)->u32{return bitcast<u32>(clamp(bitcast<i32>(x),-32768i,32767i));}\n" ++
  "fn w_abs(x:u32)->u32{return select(x,0u-x,bitcast<i32>(x)<0i);}\n" ++
  "fn w_div_s(a:u32,b:u32)->u32{\n" ++
  "if(b==0u){return 0u;}\n" ++
  "let l=bitcast<i32>(a)<0i;let n=select(a,a^4294967295u,l);\n" ++
  "let r=bitcast<i32>(b)<0i;let d=select(b,0u-b,r);\n" ++
  "let u=n/d;let s=select(u,u^4294967295u,l);\n" ++
  "return select(s,0u-s,r);\n}\n" ++
  "fn w_mod_s(a:u32,b:u32)->u32{if(b==0u){return 0u;}return a-b*w_div_s(a,b);}\n" ++
  "fn w_div_u(a:u32,b:u32)->u32{if(b==0u){return 0u;}return a/b;}\n" ++
  "fn w_mod_u(a:u32,b:u32)->u32{if(b==0u){return 0u;}return a-b*(a/b);}\n" ++
  "fn w_shl_s(a:u32,b:u32)->u32{let m=select(b,0u-b,bitcast<i32>(b)<0i)&31u;return a<<m;}\n" ++
  "fn w_shr_s(a:u32,b:u32)->u32{let m=select(b,0u-b,bitcast<i32>(b)<0i)&31u;return bitcast<u32>(bitcast<i32>(a)>>m);}\n" ++
  "fn w_shr_u(a:u32,b:u32)->u32{let m=select(b,0u-b,bitcast<i32>(b)<0i)&31u;return a>>m;}\n" ++
  "fn w_shr_h(a:u32,b:u32)->u32{let m=select(b,0u-b,bitcast<i32>(b)<0i)&15u;return bitcast<u32>(bitcast<i32>(a)>>m);}\n" ++
  "fn w_sphere_norm(x:u32,y:u32,z:u32)->u32{return u32(distance3(vec3i(bitcast<i32>(x),bitcast<i32>(y),bitcast<i32>(z))));}\n"

private def helperGather : String :=
  "fn w_gather(base:u32,card:u32,idx:u32)->u32{let ok=idx<card;return select(0u,seg_state[base+select(0u,idx,ok)],ok);}\n"

private def helperFold : String :=
  "fn w_fold(v:u32,d:u32)->u32{if(d==0u){return v;}return v-w_div_s(v+(d>>1u),d)*d;}\n"

private def helperFiber8 : String :=
  "struct WrelaF8{e0:u32,e1:u32,e2:u32,e3:u32,e4:u32,e5:u32,e6:u32,e7:u32}\n"

private inductive ModErr where
  | reject (d : Diag)
  | fallback

private structure ModState where
  stepIds : Std.HashMap String Nat := {}
  visiting : List String := []
  shapeIds : Std.HashMap String Nat := {}
  marchIds : Std.HashMap String Nat := {}
  funcsRev : List String := []
  publicReads : List Nat := []
  usedFold : Bool := false
  usedFiber8 : Bool := false
  tmpCount : Nat := 0

private abbrev ModM := StateT ModState (Except ModErr)

private def reject {α} (sp : Span) (msg : String) : ModM α :=
  throw (.reject { code := "E9110", span := sp, message := msg })

private def fallback {α} : ModM α :=
  throw .fallback

private def freshTmp : ModM String := do
  let s ← get
  set { s with tmpCount := s.tmpCount + 1 }
  return s!"t{s.tmpCount}"

private def emitShapeExpr (px py pz : String) : ShapeExpr → ModM (String × String)
  | .varS sp _ => reject sp "Unresolved shape"
  | .sphereS _ r => do
    return ("", s!"(w_sphere_norm({px},{py},{pz})-{u32Lit r})")
  | .boxS _ a b c => do
    let v ← freshTmp
    let code :=
      s!"let {v}x=bitcast<i32>(w_abs({px})-{u32Lit a});\n" ++
      s!"let {v}y=bitcast<i32>(w_abs({py})-{u32Lit b});\n" ++
      s!"let {v}z=bitcast<i32>(w_abs({pz})-{u32Lit c});\n"
    return (code, s!"bitcast<u32>(max({v}x,max({v}y,{v}z)))")
  | .moveS _ part a b c => do
    let v ← freshTmp
    let pre :=
      s!"let {v}x=({px}-{i32LitU a});let {v}y=({py}-{i32LitU b});let {v}z=({pz}-{i32LitU c});\n"
    let (body, expr) ← emitShapeExpr s!"{v}x" s!"{v}y" s!"{v}z" part
    return (pre ++ body, expr)
  | .repS _ part a b c => do
    modify fun s => { s with usedFold := true }
    let v ← freshTmp
    let pre :=
      s!"let {v}x=w_fold({px},{u32Lit a});let {v}y=w_fold({py},{u32Lit b});let {v}z=w_fold({pz},{u32Lit c});\n"
    let (body, expr) ← emitShapeExpr s!"{v}x" s!"{v}y" s!"{v}z" part
    return (pre ++ body, expr)
  | .rotorS _ part rx ry rz s => do
    let m := shapeRotor rx ry rz s
    let q := { m with b23 := -m.b23, b31 := -m.b31, b12 := -m.b12 }
    let n := q.rotNormSq.toNat
    if n == 0 || (q.b23 == (0 : Int) && q.b31 == (0 : Int) && q.b12 == (0 : Int)) then
      emitShapeExpr px py pz part
    else
      let (ra, rb, rc) := sandwichRows q.s q.b23 q.b31 q.b12
      let v ← freshTmp
      let row := fun (r : IntTriple) =>
        let dot := s!"(({px}*{i32LitU r.1})+(({py}*{i32LitU r.2.1})+({pz}*{i32LitU r.2.2})))"
        if n ≤ 1 then dot
        else if isPow2 n then s!"bitcast<u32>(bitcast<i32>({dot})>>{log2Floor n}u)"
        else s!"w_div_s({dot},{u32Lit n})"
      let pre :=
        s!"let {v}x={row ra};let {v}y={row rb};let {v}z={row rc};\n"
      let (body, expr) ← emitShapeExpr s!"{v}x" s!"{v}y" s!"{v}z" part
      return (pre ++ body, expr)
  | .unionS _ a b => do
    let (ca, ea) ← emitShapeExpr px py pz a
    let (cb, eb) ← emitShapeExpr px py pz b
    let v ← freshTmp
    return (ca ++ cb ++ s!"let {v}=bitcast<u32>(min(bitcast<i32>({ea}),bitcast<i32>({eb})));\n", v)
  | .interS _ a b => do
    let (ca, ea) ← emitShapeExpr px py pz a
    let (cb, eb) ← emitShapeExpr px py pz b
    let v ← freshTmp
    return (ca ++ cb ++ s!"let {v}=bitcast<u32>(max(bitcast<i32>({ea}),bitcast<i32>({eb})));\n", v)
  | .diffS _ a b => do
    let (ca, ea) ← emitShapeExpr px py pz a
    let (cb, eb) ← emitShapeExpr px py pz b
    let v ← freshTmp
    return (ca ++ cb ++ s!"let {v}=bitcast<u32>(max(bitcast<i32>({ea}),bitcast<i32>(0u-{eb})));\n", v)

private def ensureShape (sh : ShapeDecl) : ModM Nat := do
  if let some id := (← get).shapeIds.get? sh.name then
    return id
  let id := (← get).shapeIds.size
  modify fun s => { s with shapeIds := s.shapeIds.insert sh.name id }
  let savedTmp := (← get).tmpCount
  modify fun s => { s with tmpCount := 0 }
  let scene := resolveShape sh
  let (code, expr) ← emitShapeExpr "px" "py" "pz" scene
  let fnText := s!"fn w_shape_{id}(px:u32,py:u32,pz:u32)->u32\{\n{code}return {expr};\n}\n"
  modify fun s => { s with funcsRev := fnText :: s.funcsRev, tmpCount := savedTmp }
  return id

private def ensureMarch (sh : ShapeDecl) : ModM Nat := do
  if let some id := (← get).marchIds.get? sh.name then
    return id
  let shId ← ensureShape sh
  let id := (← get).marchIds.size
  modify fun s => { s with marchIds := s.marchIds.insert sh.name id }
  let fnText :=
    s!"fn w_march_{id}(ox:u32,oy:u32,oz:u32,dx:u32,dy:u32,dz:u32,steps:u32)->u32\{\n" ++
    "var t:u32=0u;\n" ++
    "for(var k:u32=0u;k<steps;k=k+1u){\n" ++
    "if(bitcast<i32>(t)<0i){break;}\n" ++
    "let px=ox+bitcast<u32>(bitcast<i32>(t*dx)>>8u);\n" ++
    "let py=oy+bitcast<u32>(bitcast<i32>(t*dy)>>8u);\n" ++
    "let pz=oz+bitcast<u32>(bitcast<i32>(t*dz)>>8u);\n" ++
    s!"let d=w_shape_{shId}(px,py,pz);\n" ++
    "if(bitcast<i32>(d)<=0i){t=4294967294u-t;}\n" ++
    "else{let adv=d+t;t=select(adv,4294967295u,adv>16384u);}\n" ++
    "}\n" ++
    "return w_sign16(select(4294967295u,4294967294u-t,bitcast<i32>(t)<0i));\n}\n"
  modify fun s => { s with funcsRev := fnText :: s.funcsRev }
  return id

private structure LocalEnv where
  p : ParProg
  snapshot : Bool
  locals : List (String × String) := []
  component : String := ""

private def checkPublicField (env : LocalEnv) (sp : Span) (name dom : String) (ty : DeclTy) :
    ModM (Nat × Nat) := do
  let some n := domainCardOf env.p.prog.env dom | reject sp "Missing index domain"
  unless (env.p.prog.env.findPool dom).isNone && n > 0 && n < 4294967296 do
    reject sp "Stored indices require a dense word domain"
  let some info := env.p.prog.env.findField name | reject sp s!"Missing field {name}"
  let some col := env.p.layout.findCol ("field." ++ name) | reject sp s!"Missing storage for {name}"
  unless isWordTy ty && info.ty == ty && info.dom == dom && col.seg == .state &&
      col.elemTy == ty && col.card == n && col.elemBytes == 4 && col.off ≥ 4 &&
      col.off % 4 == 0 && col.off + 4 * n ≤ env.p.layout.memLayout.stateBytes do
    reject sp s!"Unsupported field {name}"
  unless env.snapshot && publicColumn env.p col.off do
    reject sp "A snapshot requires an explicitly @world dense i32 column"
  modify fun s => { s with publicReads := col.off :: s.publicReads }
  return (col.off / 4, n)

private def isConstWgsl (s : String) : Bool :=
  s.all fun c => ('0' ≤ c && c ≤ '9') || c == 'u' || c == '(' || c == ')' ||
    c == '+' || c == '-' || c == '*' || c == '&' || c == '|' || c == '^' ||
    c == '<' || c == '>'

private def isSimpleExpr (s : String) : Bool := s.isEmpty

mutual
private def emitExpr (env : LocalEnv) : Nat → TypedExpr → ModM (String × String)
  | 0, _ => fallback
  | f + 1, e => do
    match e with
    | .boolLit _ _ _ b => return ("", if b then "1u" else "0u")
    | .lit sp ty _ _ n =>
      if isHalfTy ty || ty == .i16 then return ("", halfLitU n)
      unless isWordTy ty do reject sp "Expected a 32-bit literal"
      return ("", u32Lit n)
    | .var sp _ _ _ name =>
      match env.locals.lookup name with
      | some v => return ("", v)
      | none => reject sp s!"Unknown variable {name}"
    | .vec3Lit sp .fix16 _ _ x y z =>
      let arg ← match env.component with
        | "x" => pure x
        | "y" => pure y
        | "z" => pure z
        | _ => reject sp "Missing component of vector"
      let (c, r) ← emitExpr { env with component := "" } f arg
      return (c, s!"w_sign16({r})")
    | .fieldGet _ _ _ _ obj fld =>
      emitExpr { env with component := fld } f obj
    | .indexGet sp ty _ _ name dom idx@(.call _ (.idx dest) _ _ "$index_at" _)
    | .indexGet sp ty _ _ name dom idx@(.indexGet _ (.idx dest) ..) =>
      unless dom == dest do reject sp "Index domain mismatch"
      let (baseWord, card) ← checkPublicField env sp name dom ty
      let (ci, ei) ← emitExpr env f idx
      return (ci, s!"w_gather({baseWord}u,{card}u,{ei})")
    | .indexGet sp ty _ _ name dom (.var _ indexTy _ _ i) =>
      let some bound := env.locals.lookup i | reject sp s!"Unknown index {i}"
      unless indexTy == .idx dom do reject sp "Shadowed or mismatched stored index"
      let (baseWord, card) ← checkPublicField env sp name dom ty
      return ("", s!"w_gather({baseWord}u,{card}u,{bound})")
    | .unop _ ty _ _ .neg arg =>
      match arg with
      | .lit _ _ _ _ n =>
        if isHalfTy ty || ty == .i16 then
          return ("", halfLitU ((65536 - (n % 65536)) % 65536))
        else return ("", i32LitU (-(Int.ofNat n)))
      | _ =>
        let (c, a) ← emitExpr env f arg
        let expr := s!"w_neg({a})"
        return (c, if isHalfTy ty || ty == .i16 then s!"w_sign16({expr})" else expr)
    | .unop _ _ _ _ .bitNot arg =>
      let (c, a) ← emitExpr env f arg
      return (c, s!"({a}^4294967295u)")
    | .unop _ _ _ _ .not arg =>
      let (c, a) ← emitExpr env f arg
      return (c, s!"select(0u,1u,{a}==0u)")
    | .unop sp _ _ _ .hold _ => reject sp "An observation cannot read hold slots"
    | .unop sp _ _ _ .prev _ => reject sp "An observation cannot read prev slots"
    | .binop sp _ _ _ op left right =>
      let (cl, a) ← emitExpr env f left
      let (cr, b) ← emitExpr env f right
      let bothConst := isConstWgsl a && isConstWgsl b
      if isHalfTy left.ty then
        let expr ← match op with
          | .add => pure (if bothConst then s!"w_sat16(w_add({a},{b}))" else s!"w_sat16({a}+{b})")
          | .sub => pure (if bothConst then s!"w_sat16(w_sub({a},{b}))" else s!"w_sat16({a}-{b})")
          | .mul | .mulSat =>
            unless left.ty == .q15 do reject sp "Expected a Q15 product"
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
          | _ => reject sp "Unsupported fixed-point operator"
        return (cl ++ cr, expr)
      unless isWordTy left.ty || left.ty == .bool || (match left.ty with | .idx .. => true | _ => false) do
        reject sp "Unsupported operand type"
      let signed := left.ty == .i32
      let mut preDiv := ""
      let expr ← match op with
        | .add => pure (if bothConst then s!"w_add({a},{b})" else s!"({a}+{b})")
        | .sub => pure (if bothConst then s!"w_sub({a},{b})" else s!"({a}-{b})")
        | .mul => pure (if bothConst then s!"w_mul({a},{b})" else s!"({a}*{b})")
        | .div =>
          if signed then
            match right with
            | .lit _ .i32 _ _ d =>
              if d == 1 then pure a
              else if d > 1 && d < 2147483648 && isPow2 d then
                let sh := log2Floor d
                pure (if isConstWgsl a then s!"w_shr_s({a},{sh}u)"
                      else s!"bitcast<u32>(bitcast<i32>({a})>>{sh}u)")
              else if d > 1 && d < 2147483648 then
                if isPlainIdent a then
                  pure s!"((select({a},{a}^4294967295u,bitcast<i32>({a})<0i)/{d}u)^select(0u,4294967295u,bitcast<i32>({a})<0i))"
                else
                  let tmp ← freshTmp
                  preDiv := s!"let {tmp}:u32={a};\n"
                  pure s!"((select({tmp},{tmp}^4294967295u,bitcast<i32>({tmp})<0i)/{d}u)^select(0u,4294967295u,bitcast<i32>({tmp})<0i))"
              else pure s!"w_div_s({a},{b})"
            | _ => pure s!"w_div_s({a},{b})"
          else
            match right with
            | .lit _ _ _ _ d =>
              if d == 1 then pure a
              else if d > 1 && d < 4294967296 && isPow2 d then
                let sh := log2Floor d
                pure (if isConstWgsl a then s!"w_shr_u({a},{sh}u)" else s!"({a}>>{sh}u)")
              else if d > 1 && d < 4294967296 then
                pure s!"({a}/{d}u)"
              else pure s!"w_div_u({a},{b})"
            | _ => pure s!"w_div_u({a},{b})"
        | .mod =>
          if signed then
            match right with
            | .lit _ .i32 _ _ d =>
              if d == 1 then pure "0u"
              else if d > 1 && d < 2147483648 && isPow2 d then
                pure s!"({a}&{d - 1}u)"
              else pure s!"w_mod_s({a},{b})"
            | _ => pure s!"w_mod_s({a},{b})"
          else
            match right with
            | .lit _ _ _ _ d =>
              if d == 1 then pure "0u"
              else if d > 1 && d < 4294967296 && isPow2 d then
                pure s!"({a}&{d - 1}u)"
              else pure s!"w_mod_u({a},{b})"
            | _ => pure s!"w_mod_u({a},{b})"
        | .bitAnd | .and => pure s!"({a}&{b})"
        | .bitOr | .or => pure s!"({a}|{b})"
        | .bitXor => pure s!"({a}^{b})"
        | .eq => pure s!"select(0u,1u,{a}=={b})"
        | .ne => pure s!"select(0u,1u,{a}!={b})"
        | .lt =>
          pure (if signed then s!"select(0u,1u,bitcast<i32>({a})<bitcast<i32>({b}))"
                else s!"select(0u,1u,{a}<{b})")
        | .le =>
          pure (if signed then s!"select(0u,1u,bitcast<i32>({a})<=bitcast<i32>({b}))"
                else s!"select(0u,1u,{a}<={b})")
        | .gt =>
          pure (if signed then s!"select(0u,1u,bitcast<i32>({a})>bitcast<i32>({b}))"
                else s!"select(0u,1u,{a}>{b})")
        | .ge =>
          pure (if signed then s!"select(0u,1u,bitcast<i32>({a})>=bitcast<i32>({b}))"
                else s!"select(0u,1u,{a}>={b})")
        | .shl =>
          match right with
          | .lit _ _ _ _ k =>
            if k < 2147483648 || right.ty != .i32 then
              let sh := k % 32
              if isConstWgsl a then pure s!"w_shl_s({a},{sh}u)" else pure s!"({a}<<{sh}u)"
            else pure s!"w_shl_s({a},{b})"
          | _ =>
            if right.ty == .i32 then pure s!"w_shl_s({a},{b})"
            else pure s!"({a}<<({b}&31u))"
        | .shr =>
          match right with
          | .lit _ _ _ _ k =>
            if k < 2147483648 || right.ty != .i32 then
              let sh := k % 32
              if isConstWgsl a then
                pure (if signed then s!"w_shr_s({a},{sh}u)" else s!"w_shr_u({a},{sh}u)")
              else
                pure (if signed then s!"bitcast<u32>(bitcast<i32>({a})>>{sh}u)" else s!"({a}>>{sh}u)")
            else
              pure (if signed then s!"w_shr_s({a},{b})" else s!"w_shr_u({a},{b})")
          | _ =>
            if right.ty == .i32 then
              pure (if signed then s!"w_shr_s({a},{b})" else s!"w_shr_u({a},{b})")
            else
              pure (if signed then s!"bitcast<u32>(bitcast<i32>({a})>>({b}&31u))" else s!"({a}>>({b}&31u))")
        | _ => reject sp "Unsupported word operator"
      return (cl ++ cr ++ preDiv, expr)
    | .letE _ _ _ _ name val body =>
      unless isValueTy val.ty do fallback
      if isFiber8Ty val.ty then
        modify fun s => { s with usedFiber8 := true }
      let (cv, ev) ← emitExpr env f val
      let v ← freshTmp
      let (cb, eb) ← emitExpr { env with locals := (name, v) :: env.locals } f body
      return (cv ++ s!"let {v}:{wgslValTy val.ty}={ev};\n" ++ cb, eb)
    | .ifE _ ty _ _ c a b =>
      unless isValueTy ty do fallback
      if isFiber8Ty ty then
        modify fun s => { s with usedFiber8 := true }
      let (cc, ec) ← emitExpr env f c
      let (ca, ea) ← emitExpr env f a
      let (cb, eb) ← emitExpr env f b
      if !isFiber8Ty ty && isSimpleExpr ca && isSimpleExpr cb &&
          isCheapSelectExpr ea && isCheapSelectExpr eb then
        return (cc, s!"select({eb},{ea},{ec}!=0u)")
      else
        let v ← freshTmp
        let code := cc ++ s!"var {v}:{wgslValTy ty}={wgslZeroVal ty};\nif({ec}!=0u)\{\n{ca}{v}={ea};\n}else\{\n{cb}{v}={eb};\n}\n"
        return (code, v)
    | .matchE sp ty _ _ scrut arms =>
      unless isValueTy ty do fallback
      if isFiber8Ty ty then
        modify fun s => { s with usedFiber8 := true }
      let (cs, es) ← emitExpr env f scrut
      let ks ← freshTmp
      let res ← freshTmp
      let mut chain := ""
      let mut hasDefault := false
      for (pat, rhs) in arms do
        if hasDefault then continue
        let (cr, er) ← emitExpr env f rhs
        match pat with
        | .wild =>
          let branch := s!"{cr}{res}={er};\n"
          if chain.isEmpty then chain := branch
          else chain := chain ++ s!"else\{\n{branch}}\n"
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
        | _ => reject sp "Only integer literal and wildcard cases are word matches"
      let _ := hasDefault
      let code := cs ++ s!"let {ks}:u32={es};\nvar {res}:{wgslValTy ty}={wgslZeroVal ty};\n" ++ chain
      return (code, res)
    | .repeatE sp _ _ _ n name init body =>
      let (ci, ei) ← emitExpr env f init
      if n == 0 then return (ci, ei)
      unless n ≤ 4096 do reject sp "Repeat exceeds direct budget"
      let acc ← freshTmp
      let lp ← freshTmp
      if let some active := nonnegativeBody name body then
        let (cb, eb) ← emitExpr { env with locals := (name, acc) :: env.locals } f active
        if n == 1 then
          let code := ci ++ s!"var {acc}:u32={ei};\nif(bitcast<i32>({acc})>=0i)\{\n{cb}{acc}={eb};\n}\n"
          return (code, acc)
        else
          let code := ci ++ s!"var {acc}:u32={ei};\nfor(var {lp}:u32=0u;{lp}<{n}u;{lp}={lp}+1u)\{\nif(bitcast<i32>({acc})<0i)\{break;}\n{cb}{acc}={eb};\n}\n"
          return (code, acc)
      else
        let (cb, eb) ← emitExpr { env with locals := (name, acc) :: env.locals } f body
        let code := ci ++ s!"var {acc}:u32={ei};\nfor(var {lp}:u32=0u;{lp}<{n}u;{lp}={lp}+1u)\{\n{cb}{acc}={eb};\n}\n"
        return (code, acc)
    | .call _ .q15 _ _ "q15_raw" [x] =>
      let (c, a) ← emitExpr env f x
      return (c, s!"w_sat16({a})")
    | .call _ .i16 _ _ "lo16" [x] | .call _ _ _ _ "to_fix16" [x] =>
      let (c, a) ← emitExpr env f x
      return (c, s!"w_sign16({a})")
    | .call _ _ _ _ "to_i32" [x] | .call _ _ _ _ "to_u32" [x] =>
      emitExpr env f x
    | .call _ .i32 _ _ "abs" [x] =>
      let (c, a) ← emitExpr env f x
      return (c, s!"w_abs({a})")
    | .call sp (.idx dom) _ _ "$index_at" [anchor, x, .lit _ .i32 _ _ hi] =>
      unless anchor.ty == .idx dom && x.ty == .i32 && (env.p.prog.env.findPool dom).isNone &&
          env.p.prog.env.domCard? dom == some (hi + 1) && hi < 2^31 do
        reject sp "Invalid index_at bound"
      let (ca, _) ← emitExpr env f anchor
      let (cx, ex) ← emitExpr env f x
      return (ca ++ cx, s!"bitcast<u32>(clamp(bitcast<i32>({ex}),0i,{hi}i))")
    | .call sp ty _ _ "clamp" [x, lo, hi] =>
      unless isWordTy ty || isHalfTy ty do reject sp "Expected numeric clamp"
      let (cx, ex) ← emitExpr env f x
      let (cl, el) ← emitExpr env f lo
      let (ch, eh) ← emitExpr env f hi
      if ty == .u32 then
        return (cx ++ cl ++ ch, s!"max({el},min({ex},{eh}))")
      else
        return (cx ++ cl ++ ch, s!"bitcast<u32>(max(bitcast<i32>({el}),min(bitcast<i32>({ex}),bitcast<i32>({eh}))))")
    | .call sp _ _ _ "sdf_raymarch" [.var _ _ _ _ name, origin, dir, .lit _ _ _ _ count] =>
      let some sh := env.p.prog.raw.items.findSome? (fun
        | .shapeDecl a => if a.name == name then some a else none
        | _ => none) | reject sp "Missing ray shape"
      let scene := resolveShape sh
      let radius := 32768 + rayLimit
      let some step := distanceBound radius scene | reject sp "Ray scene outside exact arithmetic range"
      unless count ≤ 4096 && (distanceBound (radius + step) scene).isSome do
        reject sp "Unbounded ray or step count"
      let (cx, ox) ← emitExpr { env with component := "x" } f origin
      let (cy, oy) ← emitExpr { env with component := "y" } f origin
      let (cz, oz) ← emitExpr { env with component := "z" } f origin
      let .vec3Lit _ .fix16 _ _ dx dy dz := dir |
        reject dir.span "Expected three Q8.8 ray components"
      for d in [dx, dy, dz] do
        unless boundedAxis d do
          reject d.span "Ray component needs a [-256,256] bound. Use an explicit clamp."
      let (cdx, edx) ← emitExpr env f dx
      let (cdy, edy) ← emitExpr env f dy
      let (cdz, edz) ← emitExpr env f dz
      let mId ← ensureMarch sh
      return (cx ++ cy ++ cz ++ cdx ++ cdy ++ cdz,
              s!"w_march_{mId}({ox},{oy},{oz},w_sign16({edx}),w_sign16({edy}),w_sign16({edz}),{count}u)")
    | .call sp (.fiber8 .i32) _ _ "pack8_i32" args =>
      unless args.length == 8 && args.all (·.ty == .i32) do
        reject sp "Expected eight i32 lanes for pack8_i32"
      modify fun s => { s with usedFiber8 := true }
      let mut pre := ""
      let mut elems := []
      for arg in args do
        let (ca, ea) ← emitExpr env f arg
        if isSimpleExpr ca then
          elems := ea :: elems
        else
          let tmp ← freshTmp
          pre := pre ++ ca ++ s!"let {tmp}:u32={ea};\n"
          elems := tmp :: elems
      return (pre, "WrelaF8(" ++ String.intercalate "," elems.reverse ++ ")")
    | .call sp .i32 _ _ "lane8_i32" [arg, .lit _ .i32 _ _ j] =>
      unless j < 8 && arg.ty == .fiber8 .i32 do
        reject sp "Expected i32 lane 0..7"
      modify fun s => { s with usedFiber8 := true }
      let (ca, ea) ← emitExpr env f arg
      if isPlainIdent ea then
        return (ca, s!"{ea}.e{j}")
      else
        let tmp ← freshTmp
        return (ca ++ s!"let {tmp}:WrelaF8={ea};\n", s!"{tmp}.e{j}")
    | .call sp ty _ _ name args =>
      if name == "min" || name == "max" then
        let [x, y] := args | reject sp "Expected two arguments"
        unless isWordTy ty || isHalfTy ty || ty == .i16 do reject sp "Expected comparable numeric words"
        let (cx, ex) ← emitExpr env f x
        let (cy, ey) ← emitExpr env f y
        let fn := if name == "min" then "min" else "max"
        if ty == .u32 then return (cx ++ cy, s!"{fn}({ex},{ey})")
        else return (cx ++ cy, s!"bitcast<u32>({fn}(bitcast<i32>({ex}),bitcast<i32>({ey})))")
      if let some sh := env.p.prog.raw.items.findSome? (fun
        | .shapeDecl a => if a.name == name then some a else none
        | _ => none) then
        let [point] := args | reject sp "Expected a shape point"
        let scene := resolveShape sh
        unless (distanceBound 32768 scene).isSome do reject sp "Shape outside arithmetic range"
        let (cx, px) ← emitExpr { env with component := "x" } f point
        let (cy, py) ← emitExpr { env with component := "y" } f point
        let (cz, pz) ← emitExpr { env with component := "z" } f point
        let shId ← ensureShape sh
        return (cx ++ cy ++ cz, s!"w_sign16(w_shape_{shId}({px},{py},{pz}))")
      let some step := env.p.prog.steps.find? (·.name == name) | fallback
      unless args.length == step.params.length && isRetValTy step.retTy &&
          step.params.all (fun (_, pty) => isValueTy pty) do fallback
      let mut pre := ""
      let mut argExprs := []
      for (arg, (_, pty)) in args.zip step.params do
        unless arg.ty == pty do reject arg.span "Step argument type mismatch"
        if isFiber8Ty pty then
          modify fun s => { s with usedFiber8 := true }
        let (ca, ea) ← emitExpr env f arg
        if isSimpleExpr ca then
          argExprs := ea :: argExprs
        else
          let tmp ← freshTmp
          pre := pre ++ ca ++ s!"let {tmp}:{wgslValTy pty}={ea};\n"
          argExprs := tmp :: argExprs
      let fnId ← ensureStep env.p env.snapshot step f
      return (pre, s!"w_step_{fnId}(" ++ String.intercalate "," argExprs.reverse ++ ")")
    | _ => fallback

private def ensureStep (p : ParProg) (snapshot : Bool) (step : TypedStepDecl) :
    Nat → ModM Nat
  | 0 => fallback
  | f + 1 => do
    if let some id := (← get).stepIds.get? step.name then
      return id
    if (← get).visiting.contains step.name then fallback
    if isFiber8Ty step.retTy || step.params.any (fun (_, pty) => isFiber8Ty pty) then
      modify fun s => { s with usedFiber8 := true }
    modify fun s => { s with visiting := step.name :: s.visiting }
    let savedTmp := (← get).tmpCount
    modify fun s => { s with tmpCount := 0 }
    let locals := step.params.zipIdx.map fun ((nm, _), i) => (nm, s!"p{i}")
    let (bodyCode, retExpr) ← emitExpr { p, snapshot, locals } f step.body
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

private def inputs (t : ObserveTarget) (rows : Option Nat) : List String :=
  let a := match rows with
    | some _ => ["position.x","position.y","position.z","rotation.x","rotation.y","rotation.z",
                 "rotation.w"].map fun s => s!"bitcast<u32>(camera.{s})"
    | none => ((filmArgs t.pose t.width t.height 0 0).take 7).map i32LitU
  let crop := (t.height - rows.getD t.height) / 2
  a ++ [s!"u32(x)", s!"(u32(row)+{crop}u)", s!"{t.width}u", s!"{t.height}u"]

/-- Emit modular multi-function WGSL for an authored film entry.
    Returns `.ok (some (code, fnCount))` when modular compilation succeeds,
    `.ok none` if an unsupported construct requires fallback to flat `FilmCode`,
    or `.error diag` on an explicit security/privacy/range rejection. -/
def compile (p : ParProg) (st : TypedStepDecl) (t : ObserveTarget) (rows : Option Nat) :
    Except Diag (Option (String × Nat)) := do
  unless filmSignature st do
    throw { code := "E9110", span := st.span,
            message := "Film entry must be (origin, rotor, xy, extent), all i32, returning packed i32" }
  for (_, ty) in st.params.drop 11 do
    let .idx dom := ty |
      throw { code := "E9110", span := st.span, message := "Expected a domain witness" }
    unless (p.prog.env.findPool dom).isNone && (p.prog.env.domCard? dom).any
        (fun n => n > 0 && n ≤ 2^31) do
      throw { code := "E9110", span := st.span, message := "A snapshot requires a nonempty dense index domain" }
  let job : ModM (String × String) := do
    let locals := (st.params.take 11).zipIdx.map (fun ((nm, _), i) => (nm, s!"a{i}")) ++
      (st.params.drop 11).map (fun (nm, _) => (nm, "0u"))
    emitExpr { p, snapshot := st.snapshot, locals } 512 st.body
  match job.run {} with
  | .error (.reject d) => throw d
  | .error .fallback => return none
  | .ok ((bodyCode, retExpr), state) =>
    unless st.snapshot == !state.publicReads.isEmpty do
      throw { code := "E9110", span := st.span,
              message := "Only indexed public snapshot loads are allowed in a film" }
    let bindings := if st.snapshot then
      "@group( 0 ) @binding( 2 ) var<storage, read> seg_state : array<u32> ;\n"
      else ""
    let helpers :=
      (if state.usedFiber8 then helperFiber8 else "") ++
      helpersBase ++
      (if st.snapshot then helperGather else "") ++
      (if state.usedFold then helperFold else "")
    let funcs := String.join state.funcsRev.reverse
    let params := (List.range 11).map fun i => s!"a{i}:u32"
    let callArgs := inputs t rows
    let filmFn :=
      "fn film(" ++ String.intercalate "," params ++ ")->vec3i{\n" ++
      bodyCode ++
      s!"let pix:u32={retExpr};\n" ++
      "return vec3i(i32(pix&255u),i32((pix>>8u)&255u),i32((pix>>16u)&255u));\n}\n" ++
      "fn shade(x:i32,row:i32)->vec3i{return film(" ++ String.intercalate "," callArgs ++ ");}\n"
    return some (bindings ++ helpers ++ funcs ++ filmFn, state.funcsRev.length + 1)

end WrelaBackends.FilmModular
