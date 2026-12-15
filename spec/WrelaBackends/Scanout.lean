import WrelaIR.ParObserve

namespace WrelaBackends
open WrelaIR WrelaLang

/- Exact-mode scanout supports translation of the identity camera. All coordinate divisions use
   Euclidean rounding, including negative coordinates left of the centre ray. -/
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

private def scanoutMain := r#"
fn shade(x:i32, y:i32) -> vec3i {
    let u=div_e((2i*x-w+1i)*256i,w);
    let v=div_e((h-1i-2i*y)*256i,h);
    let len=max(1i,distance3(vec3i(u,v,256i)));
    let dir=vec3i(div_e(u*256i,len),div_e(v*256i,len),65536i/len);
    var t=0i;
    for (var k=0i; k<32i; k+=1i) {
        let p=origin+vec3i(div_e(dir.x*t,256i),div_e(dir.y*t,256i),div_e(dir.z*t,256i));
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
        if t>16384i { break; }
        t+=d;
    }
    return vec3i(24i+y*32i/h,36i+y*48i/h,64i+y*96i/h);
}
@compute @workgroup_size(8,8,1)
fn scanout(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x>=u32(w) || gid.y>=u32(h) { return; }
    let rgb=vec3u(shade(i32(gid.x),i32(gid.y)));
    let pitch=((u32(w)+63u)/64u)*64u;
    pixels[gid.y*pitch+gid.x]=rgb.x | (rgb.y<<8u) | (rgb.z<<16u) | 0xff000000u;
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
      let g := max 1 (Nat.gcd (Nat.gcd x.natAbs y.natAbs) (Nat.gcd z.natAbs s.natAbs))
      let (x,y,z,s) := (x / g, y / g, z / g, s / g)
      let n := (x*x + y*y + z*z + s*s).toNat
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

def emitScanout (pipe : ParProg) (target : ObserveTarget) (cert : ScanoutCert) : Option String := do
  let pose := target.pose
  guard (checkScanoutCert pipe target cert && cert.defectEps == 0 && cert.losMaxSteps == 32 &&
    { pose with tx := 0, ty := 0, tz := 0 } == Pga16Motor.identity &&
    cert.width ≤ 8192 && cert.height ≤ 8192)
  let sh ← pipe.prog.raw.items.findSome? fun
    | .shapeDecl sh => if sh.name == target.shapeName then some sh else none
    | _ => none
  let mut env := []
  let mut text := scanoutHelpers
  for (name, rhs) in sh.lets do
    let fn := "part_" ++ toString env.length
    let part ← sceneExpr env "p" rhs
    text := text ++ "fn " ++ fn ++ "(p:vec3i)->i32 { return " ++ part.text ++ "; }\n"
    env := (name,{part with text := fn}) :: env
  let body ← sceneExpr env "p" sh.body
  let (x,y,z) := pose.applyPoint 0 0 (-1024)
  -- The reference tests for a hit *before* stopping at t > 16384.
  -- Include that extra evaluation and every ±4 normal sample.
  let first := largest x.natAbs y.natAbs z.natAbs + 16384
  let step := min (2 * 1048576) (body.gain * first + body.bias)
  guard (first + step + 4 ≤ body.limit)
  return text ++ "fn scene(p:vec3i)->i32 { return " ++ body.text ++ "; }\n" ++
    s!"const origin={vecLit x y z}; const w={cert.width}i; const h={cert.height}i;\n" ++ scanoutMain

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
