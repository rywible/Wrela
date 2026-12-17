import WrelaIR.ParObserve
import WrelaIR.ShapeRange
import WrelaBackends.FilmCode
import WrelaBackends.FilmModular

namespace WrelaBackends
open WrelaIR WrelaLang

/- The fixed camera takes a motor translation. An interactive viewport
   takes a bounded eye position and a rotor. All coordinate divisions
   use Euclidean rounding, including rays left of the centre. -/
private def scanoutHelpers := r#"
@group(0) @binding(0) var<storage,read_write> pixels: array<u32>;
fn div_e(a: i32, d: i32) -> i32 {
    return a / d - select(0i, 1i, (a % d) < 0i);
}
fn fold_axis(x: i32, period: i32) -> i32 {
    if period <= 0i { return x; }
    return x - div_e(x + period / 2i, period) * period;
}
fn repeat3(p: vec3i, r: vec3i) -> vec3i {
    return vec3i(fold_axis(p.x,r.x),fold_axis(p.y,r.y),fold_axis(p.z,r.z));
}
// Low limb first. For 23-bit inputs the middle product fits in 24 bits.
fn wide_add(a:vec2u, b:vec2u) -> vec2u {
    let low = a.x + b.x;
    return vec2u(low, a.y + b.y + select(0u, 1u, low < a.x));
}
fn wide_square(a:u32) -> vec2u {
    let lo = a & 65535u;
    let hi = a >> 16u;
    let mid = (lo * hi) << 1u;
    return wide_add(vec2u(lo*lo, hi*hi), vec2u(mid << 16u, mid >> 16u));
}
fn distance3(p: vec3i) -> i32 {
    let a = vec3u(abs(p));
    var root = 0u;
    if all(a <= vec3u(32767u)) {
        let sq = a.x*a.x + a.y*a.y + a.z*a.z;
        for (var bit = 32768u; bit > 0u; bit >>= 1u) {
            let q = root | bit;
            if q*q <= sq { root = q; }
        }
    } else {
        let sq = wide_add(wide_add(wide_square(a.x),wide_square(a.y)),wide_square(a.z));
        for (var bit = 4194304u; bit > 0u; bit >>= 1u) {
            let q = root | bit;
            let trial = wide_square(q);
            if trial.y < sq.y || (trial.y == sq.y && trial.x <= sq.x) { root = q; }
        }
    }
    return i32(root);
}
fn box3(p: vec3i, h: vec3i) -> i32 {
    let d = abs(p) - h;
    return max(d.x,max(d.y,d.z));
}
fn dot3(a: vec3i, b: vec3i) -> i32 { return a.x*b.x + a.y*b.y + a.z*b.z; }
fn inv_rotate(p: vec3i, q: vec4i) -> vec3i {
    let s=q.w; let x= -q.x; let y= -q.y; let z= -q.z;
    let n=s*s+x*x+y*y+z*z;
    if n == 0i { return p; }
    let a=vec3i(s*s+x*x-y*y-z*z,2i*(x*y-s*z),2i*(x*z+s*y));
    let b=vec3i(2i*(x*y+s*z),s*s-x*x+y*y-z*z,2i*(y*z-s*x));
    let c=vec3i(2i*(x*z-s*y),2i*(y*z+s*x),s*s-x*x-y*y+z*z);
    return vec3i(div_e(dot3(p,a),n),div_e(dot3(p,b),n),div_e(dot3(p,c),n));
}
"#

private def shadeExact := r#"
fn shade(x:i32, row:i32) -> vec3i {
    let y=row+(film_h-h)/2i;
    let u=div_e((2i*x-w+1i)*256i,w);
    let v=div_e((film_h-1i-2i*y)*256i,film_h);
    let view=orient(vec3i(u,v,256i));
    let len=max(1i,distance3(view));
    let dir=vec3i(div_e(view.x*256i,len),div_e(view.y*256i,len),div_e(view.z*256i,len));
    var t=0i;
    for (var k=0i; k<32i; k+=1i) {
        if t>ray_limit { break; }
        let p=eye()+vec3i(div_e(dir.x*t,256i),div_e(dir.y*t,256i),div_e(dir.z*t,256i));
        let d=scene(p);
        if d<=0i {
            let a=vec3i(4i,0i,0i);
            let n=vec3i(scene(p+a)-scene(p-a),
                scene(p+a.zxy)-scene(p-a.zxy),scene(p+a.yzx)-scene(p-a.yzx));
            let l=max(0i,dot3(n,vec3i(148i,180i,-108i))/max(1i,distance3(n))/2i);
            let fog=min(120i,t/32i);
            return clamp(vec3i(42i+l-fog/2i,42i+l*5i/4i-fog/3i,66i+l*3i/4i-fog/4i),
                         vec3i(0i),vec3i(255i));
        }
        t+=d;
    }
    return vec3i(24i+y*32i/film_h,36i+y*48i/film_h,64i+y*96i/film_h);
}
"#

/-- Three independent signed H₈ transforms per octet. A flat array
    avoids the fourth padding word of a vector in shared storage.
    The same inverse accepts externally supplied signed predictions. -/
private def colorSpectrum := r#"
var<workgroup> planes: array<i32, 192>;
fn color_walsh(value:vec3i, lane:u32) -> vec3i {
    var v=value;
    for (var stride=1u; stride<8u; stride*=2u) {
        planes[lane]=v.x;
        planes[lane+64u]=v.y;
        planes[lane+128u]=v.z;
        workgroupBarrier();
        let j=lane ^ stride;
        let other=vec3i(planes[j],planes[j+64u],planes[j+128u]);
        workgroupBarrier();
        v=select(v+other,other-v,(lane & stride)!=0u);
    }
    return v;
}
fn decode_octet(spectrum:vec3i, lane:u32) -> u32 {
    let raw=color_walsh(spectrum,lane);
    let rgb=vec3u(clamp(raw/vec3i(8i),vec3i(0i),vec3i(255i)));
    return rgb.x | (rgb.y<<8u) | (rgb.z<<16u) | 0xff000000u;
}
"#

/-- Two read-only WHT blocks per row. The workgroup still executes
    both barriers at every butterfly stage on padded rows. -/
def packetLensShader := colorSpectrum ++ r#"
@group(0) @binding(0) var<storage,read_write> pixels:array<u32>;
@group(0) @binding(1) var<storage,read> coefficients:array<i32>;
@compute @workgroup_size(8,8,1)
fn scanout(@builtin(global_invocation_id) gid: vec3u,
           @builtin(local_invocation_index) lane: u32) {
    let i=gid.y*16u+gid.x;
    let inside=i<arrayLength(&coefficients);
    var value=0i;
    if inside { value=coefficients[i]; }
    let rgba=decode_octet(vec3i(value),lane);
    if inside { pixels[gid.y*64u+gid.x]=rgba; }
}
"#

private def scanoutMain := colorSpectrum ++ r#"
@compute @workgroup_size(8,8,1)
fn scanout(@builtin(global_invocation_id) gid: vec3u,
           @builtin(local_invocation_index) lane: u32) {
    let inside=gid.x<u32(w) && gid.y<u32(h);
    var samples=vec3i(0i);
    if inside { samples=shade(i32(gid.x),i32(gid.y)); }
    let coeff=color_walsh(samples,lane);
    let rgba=decode_octet(coeff,lane);
    if inside {
        let pitch=((u32(w)+63u)/64u)*64u;
        pixels[gid.y*pitch+gid.x]=rgba;
    }
}
"#

/-- One H₈ per row of an 8×8 tile, following evalFwhtVec on the
    row-major frame. Each lane owns one coefficient. Both barriers are
    necessary before reusing the 256-byte tile. No RGBA readback feeds it. -/
private def sensorMain := r#"
var<workgroup> tile: array<i32,64>;
@compute @workgroup_size(8,8,1)
fn sensor_wht(@builtin(global_invocation_id) gid: vec3u,
              @builtin(local_invocation_index) lane: u32) {
    let rgb=shade(i32(gid.x),i32(gid.y));
    var v=(rgb.x+2i*rgb.y+rgb.z)/4i;
    for (var stride=1u; stride<8u; stride*=2u) {
        tile[lane]=v;
        workgroupBarrier();
        let other=tile[lane ^ stride];
        workgroupBarrier();
        v=select(v+other,other-v,(lane & stride)!=0u);
    }
    pixels[gid.y*u32(w)+gid.x]=bitcast<u32>(v);
}
"#

private def vecLit (x y z : Int) := s!"vec3i({x}i,{y}i,{z}i)"

/-- For an input with every coordinate bounded by b ≤ limit, the
    result magnitude is bounded by gain*b + bias. A let carries this
    contract to all uses, including uses under further transforms. -/
private structure ScenePart where
  text : String
  limit : Nat := 1048576
  gain : Nat := 1
  bias : Nat := 0

private def combine (op : String) (a b : ScenePart) : ScenePart :=
  ⟨s!"{op}({a.text},{b.text})", min a.limit b.limit, max a.gain b.gain, max a.bias b.bias⟩

private def largest (x y z : Nat) := max x (max y z)

private def sceneExpr (env : List (String × ScenePart)) (p : String) : ShapeExpr → Option ScenePart
  | .boxS _ x y z => do
      guard (largest x y z ≤ 1048576)
      return { text := s!"box3({p},{vecLit x y z})", bias := largest x y z }
  | .sphereS _ r => do
      guard (r ≤ 1048576)
      return { text := s!"(distance3({p})-{r}i)", gain := 2, bias := r }
  | .moveS _ a x y z => do
      let part ← sceneExpr env s!"({p}-{vecLit x y z})" a
      let shift := largest x.natAbs y.natAbs z.natAbs
      guard (shift ≤ part.limit)
      return {part with limit := part.limit - shift, bias := part.bias + part.gain * shift}
  | .repS _ a x y z => do
      -- Euclidean folding cannot increase |p|. Bound p + period/2 and
      -- the intermediate period multiple as well as the folded result.
      guard (largest x y z ≤ 1048576)
      sceneExpr env s!"repeat3({p},{vecLit x y z})" a
  | .rotorS _ a x y z s => do
      let q := WordRegion.shapeRotor x y z s
      let (x,y,z,s) := (q.b23, q.b31, q.b12, q.s)
      let n := q.rotNormSq.toNat
      guard (n ≤ 32768)
      let part ← sceneExpr env s!"inv_rotate({p}, vec4i({x}i,{y}i,{z}i,{s}i))" a
      -- Each matrix coefficient has magnitude ≤ n. Thus all partial
      -- dot products fit when 3*n*b fits and each quotient is ≤ 3*b.
      return {part with limit := min (part.limit / 3) (2147483647 / (3 * max 1 n)),
                        gain := part.gain * 3}
  | .unionS _ a b => do return combine "min" (← sceneExpr env p a) (← sceneExpr env p b)
  | .interS _ a b => do return combine "max" (← sceneExpr env p a) (← sceneExpr env p b)
  | .diffS _ a b => do
      let rhs ← sceneExpr env p b
      return combine "max" (← sceneExpr env p a) {rhs with text := s!"-({rhs.text})"}
  | .varS _ name => do
      let (_, fn) ← env.find? (·.1 == name)
      return {fn with text := s!"{fn.text}({p})"}

/-- Integer limits used by the ray, normal, root and lighting code. Even
    a normal crossing a repetition seam needs only a 23-bit root. -/
theorem scanout_word_limits :
    3 * 32767^2 < 2^32 ∧ 65535^2 < 2^32 ∧
    3 * (4 * 1048576)^2 < (2^23)^2 ∧
    2 * 65535 * 127 < 2^32 ∧
    (148 + 180 + 108) * (4 * 1048576) < 2^31 ∧
    256 * (16384 + 2 * 1048576) < 2^31 := by decide

/-- The incoming vector uses the same motor convention as rotateDir.
    inv_rotate conjugates a shape-space rotor, so pass its conjugate. -/
private def eyeUniform := r#"
struct Camera { position:vec4i, rotation:vec4i }
@group(0) @binding(1) var<uniform> camera: Camera;
fn eye() -> vec3i { return camera.position.xyz; }
fn orient(p:vec3i) -> vec3i {
    let q=camera.rotation;
    return inv_rotate(p,vec4i(-q.xyz,q.w));
}
"#

def eyeLimit : Nat := 8192
def rotorLimit : Nat := 2097152

/-- The authored film and its nested SDF rays use signed fixed16 entry
    points. Keep the horizontal eye coordinates strictly inside that
    range; retain the independent vertical and legacy bound. -/
def horizontalEyeMax : Nat := 32767

/-- Typed source may ask for a wider horizontal view for this film.
    This is an opt-in request, never a range certificate by itself. -/
def authoredViewEyeLimit (pipe : ParProg) (target : ObserveTarget) : Option Nat := do
  let name := target.shapeName
  match pipe.prog.steps.find? (·.name == name ++ "_eye_limit") with
  | none => some eyeLimit
  | some st =>
    guard ((filmStep pipe.prog name).isSome && st.params.isEmpty && !st.snapshot)
    match st.body with
    | .lit _ .i32 _ _ n => do
      guard (eyeLimit ≤ n && n ≤ horizontalEyeMax)
      return n
    | _ => none

theorem horizontal_view_word_limits :
    horizontalEyeMax + 3072 < 2^31 ∧
    horizontalEyeMax + rayLimit + 4 = 49155 ∧
    256 * rayLimit < 2^31 ∧
    3 * rotorLimit * 256 < 2^31 := by decide

/-- Rebase the motor about the required eye point. Rotation alone moves
    the canonical camera origin, even when its translation is zero. -/
def eyePose (x y z a b c d : Int) : Pga16Motor :=
  let q : Pga16Motor := {s := d,b23 := a,b31 := b,b12 := c,tx := 0,ty := 0,tz := 0}
  let (u,v,w) := q.rotateDir 0 0 (-1024)
  {q with tx := x-u,ty := y-v,tz := z-w}

theorem eyePose_origin (x y z a b c d : Int) :
    (eyePose x y z a b c d).applyPoint 0 0 (-1024) = (x,y,z) := by
  have cancel (v w : Int) : v + (w - v) = w := by omega
  let q : Pga16Motor := {s := d,b23 := a,b31 := b,b12 := c,tx := 0,ty := 0,tz := 0}
  let o := q.rotateDir 0 0 (-1024)
  exact Prod.ext (cancel o.1 x) (Prod.ext (cancel o.2.1 y) (cancel o.2.2 z))

def eyeRadius (pose : Pga16Motor) (viewHeight : Option Nat) :=
  let (x,y,z) := pose.applyPoint 0 0 (-1024)
  if viewHeight.isSome then eyeLimit else max x.natAbs (max y.natAbs z.natAbs)

def observationRadius (pose : Pga16Motor) (viewHeight : Option Nat) :=
  eyeRadius pose viewHeight + rayLimit

def cameraFits (pose : Pga16Motor) (bound : Nat) : Bool :=
  let (x,y,z) := pose.applyPoint 0 0 (-1024)
  max x.natAbs (max y.natAbs z.natAbs) ≤ bound && 0 < pose.rotNormSq &&
    pose.rotNormSq.toNat ≤ rotorLimit && pose.p == 0

def checkedViewEyeRadius (pose : Pga16Motor) (viewHeight : Option Nat) (horizontal : Nat) : Nat :=
  if viewHeight.isSome then horizontal else eyeRadius pose none

def checkedViewCamera (pose : Pga16Motor) (viewHeight : Option Nat) (horizontal : Nat) : Bool :=
  cameraFits pose (checkedViewEyeRadius pose viewHeight horizontal) &&
    (!viewHeight.isSome || (pose.applyPoint 0 0 (-1024)).2.1.natAbs ≤ eyeLimit)

theorem checkedViewCamera_cube {q : Pga16Motor} {view : Option Nat} {horizontal : Nat}
    (fits : checkedViewCamera q view horizontal = true) :
    cameraFits q (checkedViewEyeRadius q view horizontal) = true := by
  simp only [checkedViewCamera, Bool.and_eq_true] at fits
  exact fits.1

def opticalShape (pipe : ParProg) (target : ObserveTarget) :=
  pipe.prog.raw.items.findSome? fun
    | .shapeDecl sh => if sh.name == target.shapeName then some sh else none
    | _ => none

-- Positive/negative at the old failed walk point, new rail, and unchanged
-- vertical rail, with the real scene still checked by distanceBound below.
#guard !(checkedViewCamera (eyePose 8226 862 (-2310) 73 0 0 1021) (some 72) eyeLimit)
#guard checkedViewCamera (eyePose 8226 862 (-2310) 73 0 0 1021) (some 72) 30304
#guard !(checkedViewCamera (eyePose 30305 862 (-2310) 73 0 0 1021) (some 72) 30304)
#guard !(checkedViewCamera (eyePose 8226 8193 (-2310) 73 0 0 1021) (some 72) 30304)

private def scanoutFor (sh : ShapeDecl) (code : String) (target : ObserveTarget) (cert : ScanoutCert)
    (viewHeight : Option Nat) (horizontal : Nat := eyeLimit) : Option String := do
  let pose := target.pose
  let mut env := []
  let mut text := scanoutHelpers
  for (name, rhs) in sh.lets do
    let fn := "part_" ++ toString env.length
    let part ← sceneExpr env "p" rhs
    text := text ++ "fn " ++ fn ++ "(p:vec3i)->i32 { return " ++ part.text ++ "; }\n"
    env := (name,{part with text := fn}) :: env
  let body ← sceneExpr env "p" sh.body
  let (x,y,z) := pose.applyPoint 0 0 (-1024)
  let camera ← match viewHeight with
    | some height => do
      let .humanScanout .. := target | none
      guard (height > 0 && height ≤ cert.height && cert.height == cert.width &&
        (cert.height-height)%2 == 0)
      -- The compiler's admitted range travels with these exact shader bytes.
      -- Do not change legacy WGSL, including its hash, for an old envelope.
      pure (if horizontal == eyeLimit then eyeUniform else
        s!"// wrela-checked-view-eye xz={horizontal} y={eyeLimit}\n" ++ eyeUniform)
    | none => do
      guard ({ pose with tx := 0, ty := 0, tz := 0 } == Pga16Motor.identity)
      pure ("fn eye()->vec3i { return " ++ vecLit x y z ++ "; }\nfn orient(p:vec3i)->vec3i { return p; }\n")
  -- Include the largest possible final advance and every ±4 normal sample.
  let first := checkedViewEyeRadius pose viewHeight horizontal + rayLimit
  let step := min (2 * 1048576) (body.gain * first + body.bias)
  guard (first + step + 4 ≤ body.limit)
  let main ← match target with
    | .humanScanout .. => pure scanoutMain
    | .agentSensorium .. => do
      guard (cert.whtTileSize == 8 && cert.width % 8 == 0 && cert.height % 8 == 0)
      pure sensorMain
  return text ++ "fn scene(p:vec3i)->i32 { return " ++ body.text ++ "; }\n" ++
    s!"const ray_limit={rayLimit}i; const w={cert.width}i; const h={viewHeight.getD cert.height}i; const film_h={cert.height}i;\n" ++
    camera ++ code ++ main

/-- Run the shared range analysis on the resolved expression, including
    every normal query. A let used at a transformed point must pass there. -/
def emitScanout (pipe : ParProg) (target : ObserveTarget) (cert : ScanoutCert)
    (viewHeight : Option Nat := none) : Option String := do
  guard (checkScanoutCert pipe target cert && cert.defectEps == 0 && cert.losMaxSteps == 32 &&
    cert.width ≤ 8192 && cert.height ≤ 8192 &&
    cameraFits target.pose (eyeRadius target.pose viewHeight))
  let sh ← opticalShape pipe target
  let _ ← WordRegion.distanceBound (observationRadius target.pose viewHeight + 4)
    (resolveShapeDecl sh)
  let code ← match filmStep pipe.prog target.shapeName with
    | none => pure shadeExact
    | some st => do
      guard (AuthoredFilm.accepted pipe target cert)
      FilmCode.shader pipe st target viewHeight
  scanoutFor sh code target cert viewHeight

/-- Same checked preconditions and emitter as `emitScanout`, accepting either
    modular WGSL output or an already-lowered flat film graph so callers never
    lower twice. -/
def emitScanoutWithFilm (pipe : ParProg) (target : ObserveTarget) (cert : ScanoutCert)
    (viewHeight : Option Nat := none)
    (lowered : Option ((Nat × Nat × Nat) × WordRegion.Graph) := none)
    (modular : Option String := none)
    (needText : Bool := true) (horizontal : Nat := eyeLimit) : Option String := do
  guard (checkScanoutCert pipe target cert && cert.defectEps == 0 && cert.losMaxSteps == 32 &&
    cert.width ≤ 8192 && cert.height ≤ 8192 &&
    eyeLimit ≤ horizontal && horizontal ≤ horizontalEyeMax &&
    (horizontal == eyeLimit || (viewHeight.isSome && authoredViewEyeLimit pipe target == some horizontal)) &&
    checkedViewCamera target.pose viewHeight horizontal)
  let sh ← opticalShape pipe target
  let _ ← WordRegion.distanceBound (checkedViewEyeRadius target.pose viewHeight horizontal + rayLimit + 4)
    (resolveShapeDecl sh)
  let code ← match filmStep pipe.prog target.shapeName with
    | none => pure shadeExact
    | some st => do
      guard (AuthoredFilm.accepted pipe target cert)
      match modular with
      | some modCode => pure (if needText then modCode else "")
      | none =>
        if needText then
          match lowered with
          | some ((r,g,b), graph) => FilmCode.shaderFrom st target viewHeight r g b graph
          | none => FilmCode.shader pipe st target viewHeight
        else
          let ((r,g,b), graph) ← match lowered with
            | some x => some x
            | none => (FilmCode.lowerFilm pipe st).toOption
          let ops := graph.ops
          guard (ops.length < 65534 && graph.holds.isEmpty && graph.writes.isEmpty &&
            graph.effect.ports.isEmpty && graph.effect.stores.isEmpty &&
            graph.effect.stream.isNone && graph.effect.guardReg.isNone &&
            ops.all (fun
              | .axis d => d < 11
              | .gather .. => st.snapshot
              | .literal .. | .carry .. | .ordinal | .finish .. | .binary .. | .choose .. => true
              | _ => false))
          let region : WordRegion := {
            name := st.name, span := st.span, card := 1, period := 1,
            ops, requested := graph.requested, axes := 11, writes := [(0,r),(4,g),(8,b)]}
          guard region.wellScoped
          pure ""
  scanoutFor sh code target cert viewHeight horizontal

/-- The artifact consumes the same horizontal bound by which admission
    checked its complete causal shape cone, not merely its launch eye. -/
theorem emitScanoutWithFilm_view_range {pipe : ParProg} {target : ObserveTarget} {cert : ScanoutCert}
    {view : Option Nat} {lowered : Option ((Nat × Nat × Nat) × WordRegion.Graph)}
    {modular : Option String} {needText : Bool} {horizontal : Nat} {shader : String}
    (ok : emitScanoutWithFilm pipe target cert view lowered modular needText horizontal = some shader) :
    checkedViewCamera target.pose view horizontal = true ∧
      ∃ sh d, opticalShape pipe target = some sh ∧
        WordRegion.distanceBound (checkedViewEyeRadius target.pose view horizontal + rayLimit + 4)
          (resolveShapeDecl sh) = some d := by
  unfold emitScanoutWithFilm at ok
  cases h : opticalShape pipe target with
  | none => simp [h, guard] at ok
  | some sh =>
    cases hd : WordRegion.distanceBound
        (checkedViewEyeRadius target.pose view horizontal + rayLimit + 4) (resolveShapeDecl sh) with
    | none => simp [h, hd, guard] at ok
    | some d =>
      simp only [h, guard, Bool.and_eq_true, decide_eq_true_eq] at ok
      split at ok
      · rename_i h
        exact ⟨h.2, sh, d, rfl, hd⟩
      · contradiction

theorem emitScanout_camera {pipe : ParProg} {target : ObserveTarget} {cert : ScanoutCert}
    {view : Option Nat} {shader : String} (ok : emitScanout pipe target cert view = some shader) :
    cert.width ≤ 8192 ∧ cert.height ≤ 8192 ∧
    cameraFits target.pose (eyeRadius target.pose view) = true := by
  simp only [emitScanout,guard, Bool.and_eq_true,decide_eq_true_eq] at ok
  split at ok
  · rename_i h
    exact ⟨h.1.1.2,h.1.2,h.2⟩
  · contradiction

theorem emitScanout_range {pipe : ParProg} {target : ObserveTarget} {cert : ScanoutCert}
    {view : Option Nat} {shader : String} (ok : emitScanout pipe target cert view = some shader) :
    ∃ sh d, opticalShape pipe target = some sh ∧
      WordRegion.distanceBound (observationRadius target.pose view + 4)
        (resolveShapeDecl sh) = some d := by
  unfold emitScanout at ok
  cases h : opticalShape pipe target with
  | none => simp [h,guard] at ok
  | some sh =>
    cases hd : WordRegion.distanceBound (observationRadius target.pose view + 4) (resolveShapeDecl sh) with
    | none => simp [h,hd,guard] at ok
    | some d => exact ⟨sh,d,rfl,hd⟩

/-- Word pairs are little endian. The carry is the wrapped low word
    comparing below its first addend, as in wide_add. -/
def joinWords (pair : Nat × Nat) := pair.1 + 4294967296 * pair.2

def wideAdd (a b : Nat × Nat) : Nat × Nat :=
  let low := (a.1 + b.1) % 4294967296
  (low, a.2 + b.2 + (if low < a.1 then 1 else 0))

theorem wideAdd_value (a b : Nat × Nat) (ha : a.1 < 4294967296) (hb : b.1 < 4294967296) :
    joinWords (wideAdd a b) = joinWords a + joinWords b := by
  simp only [joinWords, wideAdd]
  split <;> omega

def wideSquare (x : Nat) : Nat × Nat :=
  let lo := x % 65536
  let hi := x / 65536
  let mid := 2 * lo * hi
  wideAdd (lo*lo, hi*hi) ((mid*65536) % 4294967296, mid / 65536)

theorem wideSquare_value (x : Nat) (h : x < 8388608) :
    joinWords (wideSquare x) = x*x ∧ (wideSquare x).2 < 4294967296 := by
  let lo := x % 65536
  let hi := x / 65536
  let mid := 2 * lo * hi
  have hlo : lo < 65536 := Nat.mod_lt _ (by decide)
  have hs : lo*lo < 4294967296 := Nat.mul_lt_mul_of_lt_of_lt hlo hlo
  have eq : x = lo + 65536 * hi := (Nat.mod_add_div _ _).symm
  have val : joinWords (wideSquare x) = x*x := by
    unfold wideSquare
    dsimp only
    rw [wideAdd_value _ _ hs (Nat.mod_lt _ (by decide))]
    change (lo*lo + 4294967296 * (hi*hi)) + ((mid*65536)%4294967296 + 4294967296 * (mid / 65536)) = _
    have hc : (mid*65536)%4294967296 + 4294967296*(mid/65536) = mid*65536 := by omega
    rw [hc]
    calc
      _ = (lo + 65536*hi)*(lo + 65536*hi) := by unfold mid; grind
      _ = x*x := by rw [← eq]
  refine ⟨val, ?_⟩
  have bound := Nat.mul_lt_mul_of_lt_of_lt h h
  unfold joinWords at val
  omega


/-- Compare each trial in the wide-root loop to the same squared norm
    used by the reference. Both carry additions fit in two words. -/
def wideNormSquared (x y z : Nat) : Nat × Nat :=
  wideAdd (wideAdd (wideSquare x) (wideSquare y)) (wideSquare z)

theorem wideRoot_trial (x y z q : Nat)
    (hx : x ≤ 4194304) (hy : y ≤ 4194304) (hz : z ≤ 4194304) (hq : q < 8388608) :
    let sq := wideNormSquared x y z
    let trial := wideSquare q
    sq.2 < 4294967296 ∧
    ((trial.2 < sq.2 ∨ (trial.2 = sq.2 ∧ trial.1 ≤ sq.1)) ↔
      q ≤ isqrt (x*x + y*y + z*z)) := by
  have lo (a : Nat) : (wideSquare a).1 < 4294967296 := Nat.mod_lt _ (by decide)
  have xy : (wideAdd (wideSquare x) (wideSquare y)).1 < 4294967296 := Nat.mod_lt _ (by decide)
  have sn : (wideNormSquared x y z).1 < 4294967296 := Nat.mod_lt _ (by decide)
  have he : joinWords (wideNormSquared x y z) = x*x + y*y + z*z := by
    unfold wideNormSquared
    rw [wideAdd_value _ _ xy (lo z), wideAdd_value _ _ (lo x) (lo y),
      (wideSquare_value x (by omega)).1, (wideSquare_value y (by omega)).1,
      (wideSquare_value z (by omega)).1]
  have ht := (wideSquare_value q hq).1
  have hqlo := lo q
  have bx := Nat.mul_le_mul hx hx
  have by' := Nat.mul_le_mul hy hy
  have bz := Nat.mul_le_mul hz hz
  unfold joinWords at he ht
  dsimp only
  have le (n : Nat) : q ≤ isqrt n ↔ q*q ≤ n := by
    obtain ⟨floor, ceil⟩ := isqrt_spec n
    constructor
    · intro hn; exact Nat.le_trans (Nat.mul_le_mul hn hn) floor
    · intro hn
      by_cases hq : q ≤ isqrt n
      · exact hq
      · have hi : isqrt n + 1 ≤ q := by omega
        exact False.elim (Nat.not_le.mpr ceil (Nat.le_trans (Nat.mul_le_mul hi hi) hn))
  rw [le]
  omega
end WrelaBackends
