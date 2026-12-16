/- Exact pure-integer `WBVH1` (2-level stackless skip-pointer LBVH + watertight
   integer triangles + tapered Palubicki capsules + 4×4×4 Morton sparse bricks)
   code generators for BOTH zero-float WGSL and native-i64 WebAssembly.

   Every integer operation uses exact 64-bit signed arithmetic (`vec2<u32>` limbs
   in WGSL, native `i64` in Wasm), guaranteeing 0-LSB bit-exact parity across
   Apple M4 Metal, AMD RADV Vulkan, and Wasmtime. -/
import WrelaBackends.WasmMulti

namespace WrelaBackends.BvhCode
open WrelaBackends.WasmMulti

/-! ## 1. Zero-Float WGSL `WBVH1` Helpers -/

private def wgslS64 : String := r#"
fn s64_from_i32(x:i32)->vec2u{
  return vec2u(bitcast<u32>(x), select(0u, 4294967295u, x < 0i));
}
fn s64_to_i32(a:vec2u)->i32{ return bitcast<i32>(a.x); }
fn s64_is_neg(a:vec2u)->bool{ return (a.y & 2147483648u) != 0u; }
fn s64_is_zero(a:vec2u)->bool{ return (a.x | a.y) == 0u; }
fn s64_add(a:vec2u, b:vec2u)->vec2u{
  let lo = a.x + b.x;
  let c = select(0u, 1u, lo < a.x);
  return vec2u(lo, a.y + b.y + c);
}
fn s64_neg(a:vec2u)->vec2u{
  return s64_add(vec2u(~a.x, ~a.y), vec2u(1u, 0u));
}
fn s64_sub(a:vec2u, b:vec2u)->vec2u{ return s64_add(a, s64_neg(b)); }
fn s64_abs(a:vec2u)->vec2u{ return select(a, s64_neg(a), s64_is_neg(a)); }
fn u64_lt(a:vec2u, b:vec2u)->bool{ return (a.y < b.y) || (a.y == b.y && a.x < b.x); }
fn u64_le(a:vec2u, b:vec2u)->bool{ return (a.y < b.y) || (a.y == b.y && a.x <= b.x); }
fn s64_lt(a:vec2u, b:vec2u)->bool{
  let an = s64_is_neg(a); let bn = s64_is_neg(b);
  if(an != bn){ return an; }
  return u64_lt(a, b);
}
fn s64_le(a:vec2u, b:vec2u)->bool{ return !s64_lt(b, a); }
fn s64_gt(a:vec2u, b:vec2u)->bool{ return s64_lt(b, a); }
fn s64_ge(a:vec2u, b:vec2u)->bool{ return !s64_lt(a, b); }
fn u32_mul_wide(a:u32, b:u32)->vec2u{
  let a0 = a & 65535u; let a1 = a >> 16u;
  let b0 = b & 65535u; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid1 = p01 + (p00 >> 16u);
  let mid2 = p10 + (mid1 & 65535u);
  let lo = (p00 & 65535u) | (mid2 << 16u);
  let hi = p11 + (mid1 >> 16u) + (mid2 >> 16u);
  return vec2u(lo, hi);
}
fn s64_mul(a:vec2u, b:vec2u)->vec2u{
  let p = u32_mul_wide(a.x, b.x);
  return vec2u(p.x, p.y + a.x * b.y + a.y * b.x);
}
fn s64_mul_i32(a:i32, b:i32)->vec2u{
  return s64_mul(s64_from_i32(a), s64_from_i32(b));
}
fn s64_shl12(a:vec2u)->vec2u{
  return vec2u(a.x << 12u, (a.y << 12u) | (a.x >> 20u));
}
fn s64_shr12_s(a:vec2u)->vec2u{
  let lo = (a.x >> 12u) | (a.y << 20u);
  let hi = bitcast<u32>(bitcast<i32>(a.y) >> 12u);
  return vec2u(lo, hi);
}
fn u64_shl1(a:vec2u)->vec2u{
  return vec2u(a.x << 1u, (a.y << 1u) | (a.x >> 31u));
}
fn u64_div(n:vec2u, d:vec2u)->vec2u{
  if((d.x | d.y) == 0u){ return vec2u(0u, 0u); }
  if(n.y == 0u && d.y == 0u){ return vec2u(n.x / d.x, 0u); }
  if(u64_lt(n, d)){ return vec2u(0u, 0u); }
  var q = vec2u(0u, 0u);
  var r = vec2u(0u, 0u);
  var cur_n = n;
  var bits = 64u;
  if(cur_n.y == 0u){
    let lz = countLeadingZeros(cur_n.x);
    cur_n = vec2u(0u, cur_n.x << lz);
    bits = 32u - lz;
  } else {
    let lz = countLeadingZeros(cur_n.y);
    if(lz > 0u){
      cur_n = vec2u(cur_n.x << lz, (cur_n.y << lz) | (cur_n.x >> (32u - lz)));
      bits = 64u - lz;
    }
  }
  for(var i = 0u; i < bits; i = i + 1u){
    r = u64_shl1(r);
    r.x = r.x | (cur_n.y >> 31u);
    cur_n = u64_shl1(cur_n);
    q = u64_shl1(q);
    if(u64_le(d, r)){
      r = s64_sub(r, d);
      q.x = q.x | 1u;
    }
  }
  return q;
}
fn s64_div_s(a:vec2u, b:vec2u)->vec2u{
  if(s64_is_zero(b)){ return vec2u(0u, 0u); }
  let an = s64_abs(a);
  let ad = s64_abs(b);
  let q = u64_div(an, ad);
  let neg = ((a.y ^ b.y) & 2147483648u) != 0u;
  return select(q, s64_neg(q), neg);
}
fn isqrt64(n:vec2u)->u32{
  if((n.x | n.y) == 0u){ return 0u; }
  var r = 0u;
  var bit = 2147483648u;
  for(var k = 0u; k < 32u; k = k + 1u){
    let cand = r | bit;
    if(u64_le(u32_mul_wide(cand, cand), n)){ r = cand; }
    bit = bit >> 1u;
  }
  return r;
}
fn w_pack_n_q9(nx:i32, ny:i32, nz:i32)->u32{
  let cx = u32(clamp(nx + 512i, 0i, 1023i));
  let cy = u32(clamp(ny + 512i, 0i, 1023i));
  let cz = u32(clamp(nz + 512i, 0i, 1023i));
  return cx | (cy << 10u) | (cz << 20u);
}
fn w_normalize_q9_64(nx:vec2u, ny:vec2u, nz:vec2u)->u32{
  let len2 = s64_add(s64_add(s64_mul(nx, nx), s64_mul(ny, ny)), s64_mul(nz, nz));
  if(s64_is_zero(len2)){ return w_pack_n_q9(0i, 511i, 0i); }
  let len = max(1u, isqrt64(len2));
  let len64 = vec2u(len, 0u);
  let k511 = vec2u(511u, 0u);
  let rx = clamp(s64_to_i32(s64_div_s(s64_mul(nx, k511), len64)), -511i, 511i);
  let ry = clamp(s64_to_i32(s64_div_s(s64_mul(ny, k511), len64)), -511i, 511i);
  let rz = clamp(s64_to_i32(s64_div_s(s64_mul(nz, k511), len64)), -511i, 511i);
  return w_pack_n_q9(rx, ry, rz);
}
"#

private def wgslBvhBody : String := r#"
fn w_bvh_slab(ox:i32, oy:i32, oz:i32, dx:i32, dy:i32, dz:i32,
              bx0:i32, by0:i32, bz0:i32, bx1:i32, by1:i32, bz1:i32,
              tmin:i32, tmax:i32)->vec2i{
  var te = tmin;
  var tx = tmax;
  if(dx == 0i){
    if(ox < bx0 || ox > bx1){ return vec2i(1i, 0i); }
  } else {
    let t0 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(bx0), s64_from_i32(ox))), s64_from_i32(dx)));
    let t1 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(bx1), s64_from_i32(ox))), s64_from_i32(dx)));
    te = max(te, min(t0, t1) - 1i);
    tx = min(tx, max(t0, t1) + 1i);
  }
  if(dy == 0i){
    if(oy < by0 || oy > by1){ return vec2i(1i, 0i); }
  } else {
    let t0 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(by0), s64_from_i32(oy))), s64_from_i32(dy)));
    let t1 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(by1), s64_from_i32(oy))), s64_from_i32(dy)));
    te = max(te, min(t0, t1) - 1i);
    tx = min(tx, max(t0, t1) + 1i);
  }
  if(dz == 0i){
    if(oz < bz0 || oz > bz1){ return vec2i(1i, 0i); }
  } else {
    let t0 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(bz0), s64_from_i32(oz))), s64_from_i32(dz)));
    let t1 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(bz1), s64_from_i32(oz))), s64_from_i32(dz)));
    te = max(te, min(t0, t1) - 1i);
    tx = min(tx, max(t0, t1) + 1i);
  }
  return vec2i(te, tx);
}
fn w_bvh_test_sphere(ox:i32, oy:i32, oz:i32, dx:i32, dy:i32, dz:i32,
                     cx:i32, cy:i32, cz:i32, rad:i32, tmin:i32, best_t:i32)->vec2i{
  let ocx = s64_sub(s64_from_i32(ox), s64_from_i32(cx));
  let ocy = s64_sub(s64_from_i32(oy), s64_from_i32(cy));
  let ocz = s64_sub(s64_from_i32(oz), s64_from_i32(cz));
  let d6x = s64_from_i32(dx); let d6y = s64_from_i32(dy); let d6z = s64_from_i32(dz);
  let a = s64_add(s64_add(s64_mul(d6x, d6x), s64_mul(d6y, d6y)), s64_mul(d6z, d6z));
  if(s64_is_zero(a)){ return vec2i(-1i, 0i); }
  let b = s64_add(s64_add(s64_mul(ocx, d6x), s64_mul(ocy, d6y)), s64_mul(ocz, d6z));
  let r6 = s64_from_i32(rad);
  let c = s64_sub(s64_add(s64_add(s64_mul(ocx, ocx), s64_mul(ocy, ocy)), s64_mul(ocz, ocz)), s64_mul(r6, r6));
  let disc = s64_sub(s64_mul(b, b), s64_mul(a, c));
  if(s64_is_neg(disc)){ return vec2i(-1i, 0i); }
  let sq = vec2u(isqrt64(disc), 0u);
  let t6 = s64_div_s(s64_shl12(s64_sub(s64_neg(b), sq)), a);
  let t = s64_to_i32(t6);
  if(t < tmin || t >= best_t){ return vec2i(-1i, 0i); }
  let px = s64_add(ocx, s64_shr12_s(s64_mul(d6x, t6)));
  let py = s64_add(ocy, s64_shr12_s(s64_mul(d6y, t6)));
  let pz = s64_add(ocz, s64_shr12_s(s64_mul(d6z, t6)));
  let np = w_normalize_q9_64(px, py, pz);
  return vec2i(t, bitcast<i32>(np));
}
fn w_bvh_trace_blas(src:u32, base:u32, card:u32, node_off:u32, prim_off:u32, node_count:u32,
                    smooth_off:u32, smooth_cnt:u32,
                    root_node:i32, ox:i32, oy:i32, oz:i32, dx:i32, dy:i32, dz:i32,
                    tmin:i32, init_best_t:i32, is_shadow:u32)->WrelaF8{
  var best_t = init_best_t;
  var best_prim = -1i;
  var best_mat = 0u;
  var best_norm = 0u;
  var best_alb = 0u;
  var best_u = 0i;
  var best_v = 0i;
  var cur = root_node;
  for(var step = 0u; step < 1024u; step = step + 1u){
    if(cur < 0i || u32(cur) >= node_count){ break; }
    let nb = node_off + u32(cur) * 8u;
    let b0x = w_bvh_rd(src, base, card, nb + 0u);
    let b0y = w_bvh_rd(src, base, card, nb + 1u);
    let b0z = w_bvh_rd(src, base, card, nb + 2u);
    let b1x = w_bvh_rd(src, base, card, nb + 3u);
    let b1y = w_bvh_rd(src, base, card, nb + 4u);
    let b1z = w_bvh_rd(src, base, card, nb + 5u);
    let miss_next = w_bvh_rd(src, base, card, nb + 6u);
    let leaf_info = w_bvh_rd(src, base, card, nb + 7u);
    let sl = w_bvh_slab(ox, oy, oz, dx, dy, dz, b0x, b0y, b0z, b1x, b1y, b1z, tmin, best_t - 1i);
    if(sl.x > sl.y){
      cur = miss_next;
      continue;
    }
    if(leaf_info >= 0i){
      cur = cur + 1i;
      continue;
    }
    let code = ~bitcast<u32>(leaf_info);
    let p_start = code & 4194303u;
    let p_count = ((code >> 22u) & 255u) + 1u;
    for(var pi = 0u; pi < p_count; pi = pi + 1u){
      let pid = p_start + pi;
      let pb = prim_off + pid * 12u;
      if(pb + 12u > card){ break; }
      let w0 = bitcast<u32>(w_bvh_rd(src, base, card, pb + 0u));
      let kind = w0 & 3u;
      let mat_id = (w0 >> 2u) & 16383u;
      let flags = (w0 >> 16u) & 65535u;
      let mat_flags = mat_id | (flags << 16u);
      let w1 = w_bvh_rd(src, base, card, pb + 1u);
      let w2 = w_bvh_rd(src, base, card, pb + 2u);
      let w3 = w_bvh_rd(src, base, card, pb + 3u);
      let w4 = w_bvh_rd(src, base, card, pb + 4u);
      let w5 = w_bvh_rd(src, base, card, pb + 5u);
      let w6 = w_bvh_rd(src, base, card, pb + 6u);
      let w7 = w_bvh_rd(src, base, card, pb + 7u);
      let w8 = w_bvh_rd(src, base, card, pb + 8u);
      let w9 = w_bvh_rd(src, base, card, pb + 9u);
      let w10 = w_bvh_rd(src, base, card, pb + 10u);
      let w11 = bitcast<u32>(w_bvh_rd(src, base, card, pb + 11u));
      if(kind == 0u || kind == 3u){
        // Watertight integer Moller-Trumbore triangle (kind=0 flat, kind=3 smooth vertex normals + UVs)
        let d6x = s64_from_i32(dx); let d6y = s64_from_i32(dy); let d6z = s64_from_i32(dz);
        let e1x = s64_from_i32(w4); let e1y = s64_from_i32(w5); let e1z = s64_from_i32(w6);
        let e2x = s64_from_i32(w7); let e2y = s64_from_i32(w8); let e2z = s64_from_i32(w9);
        let px = s64_sub(s64_mul(d6y, e2z), s64_mul(d6z, e2y));
        let py = s64_sub(s64_mul(d6z, e2x), s64_mul(d6x, e2z));
        let pz = s64_sub(s64_mul(d6x, e2y), s64_mul(d6y, e2x));
        let det = s64_add(s64_add(s64_mul(e1x, px), s64_mul(e1y, py)), s64_mul(e1z, pz));
        if(!s64_is_zero(det)){
          let det_neg = s64_is_neg(det);
          let dbl = (flags & 1u) != 0u;
          if(dbl || !det_neg){
            let adet = select(det, s64_neg(det), det_neg);
            let tvx = s64_sub(s64_from_i32(ox), s64_from_i32(w1));
            let tvy = s64_sub(s64_from_i32(oy), s64_from_i32(w2));
            let tvz = s64_sub(s64_from_i32(oz), s64_from_i32(w3));
            let uraw = s64_add(s64_add(s64_mul(tvx, px), s64_mul(tvy, py)), s64_mul(tvz, pz));
            let un = select(uraw, s64_neg(uraw), det_neg);
            if(!s64_is_neg(un) && s64_le(un, adet)){
              let qx = s64_sub(s64_mul(tvy, e1z), s64_mul(tvz, e1y));
              let qy = s64_sub(s64_mul(tvz, e1x), s64_mul(tvx, e1z));
              let qz = s64_sub(s64_mul(tvx, e1y), s64_mul(tvy, e1x));
              let vraw = s64_add(s64_add(s64_mul(d6x, qx), s64_mul(d6y, qy)), s64_mul(d6z, qz));
              let vn = select(vraw, s64_neg(vraw), det_neg);
              if(!s64_is_neg(vn) && s64_le(s64_add(un, vn), adet)){
                let traw = s64_add(s64_add(s64_mul(e2x, qx), s64_mul(e2y, qy)), s64_mul(e2z, qz));
                let tn = select(traw, s64_neg(traw), det_neg);
                if(!s64_is_neg(tn)){
                  let thit = s64_to_i32(s64_div_s(s64_shl12(tn), adet));
                  if(thit >= tmin && thit < best_t){
                    best_t = thit;
                    best_prim = i32(pid);
                    best_mat = mat_flags;
                    best_alb = w11;
                    let uq = clamp(s64_to_i32(s64_div_s(s64_shl12(un), adet)), 0i, 4096i);
                    let vq = clamp(s64_to_i32(s64_div_s(s64_shl12(vn), adet)), 0i, 4096i);
                    if(kind == 3u){
                      let sidx = u32(max(0i, w10));
                      let aux = smooth_off + sidx * 6u;
                      if(smooth_off >= 12u && w10 >= 0i && sidx < smooth_cnt && aux + 6u <= card){
                        let wq = 4096i - uq - vq;
                        let n0p = bitcast<u32>(w_bvh_rd(src, base, card, aux + 0u));
                        let n1p = bitcast<u32>(w_bvh_rd(src, base, card, aux + 1u));
                        let n2p = bitcast<u32>(w_bvh_rd(src, base, card, aux + 2u));
                        var nx = wq * (i32(n0p & 1023u) - 512i) + uq * (i32(n1p & 1023u) - 512i) + vq * (i32(n2p & 1023u) - 512i);
                        var ny = wq * (i32((n0p >> 10u) & 1023u) - 512i) + uq * (i32((n1p >> 10u) & 1023u) - 512i) + vq * (i32((n2p >> 10u) & 1023u) - 512i);
                        var nz = wq * (i32((n0p >> 20u) & 1023u) - 512i) + uq * (i32((n1p >> 20u) & 1023u) - 512i) + vq * (i32((n2p >> 20u) & 1023u) - 512i);
                        let nd = s64_add(s64_add(s64_mul_i32(nx, dx), s64_mul_i32(ny, dy)), s64_mul_i32(nz, dz));
                        if(dbl && s64_gt(nd, vec2u(0u, 0u))){
                          nx = -nx; ny = -ny; nz = -nz;
                        }
                        best_norm = w_normalize_q9_64(s64_from_i32(nx), s64_from_i32(ny), s64_from_i32(nz));
                        let uv0 = w_bvh_rd(src, base, card, aux + 3u);
                        let uv1 = w_bvh_rd(src, base, card, aux + 4u);
                        let uv2 = w_bvh_rd(src, base, card, aux + 5u);
                        let u0 = (uv0 << 16u) >> 16u; let v0 = uv0 >> 16u;
                        let u1 = (uv1 << 16u) >> 16u; let v1 = uv1 >> 16u;
                        let u2 = (uv2 << 16u) >> 16u; let v2 = uv2 >> 16u;
                        best_u = (wq * u0 + uq * u1 + vq * u2) >> 12u;
                        best_v = (wq * v0 + uq * v1 + vq * v2) >> 12u;
                      } else {
                        best_norm = w_pack_n_q9(0i, 511i, 0i);
                        best_u = uq;
                        best_v = vq;
                      }
                    } else {
                      let npu = bitcast<u32>(w10);
                      var nx = i32(npu & 1023u) - 512i;
                      var ny = i32((npu >> 10u) & 1023u) - 512i;
                      var nz = i32((npu >> 20u) & 1023u) - 512i;
                      let nd = s64_add(s64_add(s64_mul_i32(nx, dx), s64_mul_i32(ny, dy)), s64_mul_i32(nz, dz));
                      if(dbl && s64_gt(nd, vec2u(0u, 0u))){
                        nx = -nx; ny = -ny; nz = -nz;
                      }
                      best_norm = w_pack_n_q9(nx, ny, nz);
                      best_u = uq;
                      best_v = vq;
                    }
                    if(is_shadow != 0u){ return WrelaF8(bitcast<u32>(best_t), u32(best_prim), 0u, best_mat, best_norm, best_alb, bitcast<u32>(best_u), bitcast<u32>(best_v)); }
                  }
                }
              }
            }
          }
        }
      } else if(kind == 1u){
        // Tapered Palubicki capsule (cone frustum + 2 spherical endcaps)
        let r0 = max(1i, w7);
        let r1 = max(1i, w8);
        let bax = s64_sub(s64_from_i32(w4), s64_from_i32(w1));
        let bay = s64_sub(s64_from_i32(w5), s64_from_i32(w2));
        let baz = s64_sub(s64_from_i32(w6), s64_from_i32(w3));
        let baba = s64_add(s64_add(s64_mul(bax, bax), s64_mul(bay, bay)), s64_mul(baz, baz));
        let bseed = w9 & 4095i;
        if(!s64_is_zero(baba)){
          let len = max(1u, isqrt64(baba));
          let len6 = vec2u(len, 0u);
          let axx = s64_div_s(s64_shl12(bax), len6);
          let axy = s64_div_s(s64_shl12(bay), len6);
          let axz = s64_div_s(s64_shl12(baz), len6);
          let d6x = s64_from_i32(dx); let d6y = s64_from_i32(dy); let d6z = s64_from_i32(dz);
          let oax = s64_sub(s64_from_i32(ox), s64_from_i32(w1));
          let oay = s64_sub(s64_from_i32(oy), s64_from_i32(w2));
          let oaz = s64_sub(s64_from_i32(oz), s64_from_i32(w3));
          let d_par = s64_shr12_s(s64_add(s64_add(s64_mul(d6x, axx), s64_mul(d6y, axy)), s64_mul(d6z, axz)));
          let dpx = s64_sub(d6x, s64_shr12_s(s64_mul(axx, d_par)));
          let dpy = s64_sub(d6y, s64_shr12_s(s64_mul(axy, d_par)));
          let dpz = s64_sub(d6z, s64_shr12_s(s64_mul(axz, d_par)));
          let o_par = s64_shr12_s(s64_add(s64_add(s64_mul(oax, axx), s64_mul(oay, axy)), s64_mul(oaz, axz)));
          let opx = s64_sub(oax, s64_shr12_s(s64_mul(axx, o_par)));
          let opy = s64_sub(oay, s64_shr12_s(s64_mul(axy, o_par)));
          let opz = s64_sub(oaz, s64_shr12_s(s64_mul(axz, o_par)));
          let kq = s64_div_s(s64_shl12(s64_sub(s64_from_i32(r1), s64_from_i32(r0))), len6);
          let r_o = s64_add(s64_from_i32(r0), s64_shr12_s(s64_mul(o_par, kq)));
          let dr_dt = s64_shr12_s(s64_mul(d_par, kq));
          let qa = s64_sub(s64_add(s64_add(s64_mul(dpx, dpx), s64_mul(dpy, dpy)), s64_mul(dpz, dpz)), s64_mul(dr_dt, dr_dt));
          let qb = s64_sub(s64_add(s64_add(s64_mul(opx, dpx), s64_mul(opy, dpy)), s64_mul(opz, dpz)), s64_mul(r_o, dr_dt));
          let qc = s64_sub(s64_add(s64_add(s64_mul(opx, opx), s64_mul(opy, opy)), s64_mul(opz, opz)), s64_mul(r_o, r_o));
          let disc = s64_sub(s64_mul(qb, qb), s64_mul(qa, qc));
          if(!s64_is_zero(qa) && !s64_is_neg(disc)){
            let sq = vec2u(isqrt64(disc), 0u);
            let num = select(s64_sub(s64_neg(qb), sq), s64_add(s64_neg(qb), sq), s64_is_neg(qa));
            let t6 = s64_div_s(s64_shl12(num), qa);
            let tc = s64_to_i32(t6);
            if(tc >= tmin && tc < best_t){
              let z = s64_add(o_par, s64_shr12_s(s64_mul(t6, d_par)));
              if(!s64_is_neg(z) && s64_le(z, len6)){
                let ppx = s64_add(opx, s64_shr12_s(s64_mul(dpx, t6)));
                let ppy = s64_add(opy, s64_shr12_s(s64_mul(dpy, t6)));
                let ppz = s64_add(opz, s64_shr12_s(s64_mul(dpz, t6)));
                let r_hit = s64_add(s64_from_i32(r0), s64_shr12_s(s64_mul(z, kq)));
                let tilt = s64_shr12_s(s64_mul(r_hit, kq));
                let nx = s64_sub(ppx, s64_shr12_s(s64_mul(axx, tilt)));
                let ny = s64_sub(ppy, s64_shr12_s(s64_mul(axy, tilt)));
                let nz = s64_sub(ppz, s64_shr12_s(s64_mul(axz, tilt)));
                best_t = tc;
                best_prim = i32(pid);
                best_mat = mat_flags;
                best_alb = w11;
                best_norm = w_normalize_q9_64(nx, ny, nz);
                best_u = clamp(s64_to_i32(s64_div_s(s64_shl12(z), len6)), 0i, 4096i);
                best_v = bseed;
                if(is_shadow != 0u){ return WrelaF8(bitcast<u32>(best_t), u32(best_prim), 0u, best_mat, best_norm, best_alb, u32(best_u), u32(best_v)); }
              }
            }
          }
          let s0 = w_bvh_test_sphere(ox, oy, oz, dx, dy, dz, w1, w2, w3, r0, tmin, best_t);
          if(s0.x >= 0i){
            best_t = s0.x; best_prim = i32(pid); best_mat = mat_flags; best_alb = w11;
            best_norm = bitcast<u32>(s0.y); best_u = 0i; best_v = bseed;
            if(is_shadow != 0u){ return WrelaF8(bitcast<u32>(best_t), u32(best_prim), 0u, best_mat, best_norm, best_alb, u32(best_u), u32(best_v)); }
          }
          let s1 = w_bvh_test_sphere(ox, oy, oz, dx, dy, dz, w4, w5, w6, r1, tmin, best_t);
          if(s1.x >= 0i){
            best_t = s1.x; best_prim = i32(pid); best_mat = mat_flags; best_alb = w11;
            best_norm = bitcast<u32>(s1.y); best_u = 4096i; best_v = bseed;
            if(is_shadow != 0u){ return WrelaF8(bitcast<u32>(best_t), u32(best_prim), 0u, best_mat, best_norm, best_alb, u32(best_u), u32(best_v)); }
          }
        } else {
          let s0 = w_bvh_test_sphere(ox, oy, oz, dx, dy, dz, w1, w2, w3, max(r0, r1), tmin, best_t);
          if(s0.x >= 0i){
            best_t = s0.x; best_prim = i32(pid); best_mat = mat_flags; best_alb = w11;
            best_norm = bitcast<u32>(s0.y); best_u = 0i; best_v = bseed;
            if(is_shadow != 0u){ return WrelaF8(bitcast<u32>(best_t), u32(best_prim), 0u, best_mat, best_norm, best_alb, u32(best_u), u32(best_v)); }
          }
        }
      } else if(kind == 2u){
        // 4x4x4 Morton sparse brick (exact integer 3D DDA)
        let vs = max(1i, w4);
        let span = vs * 4i;
        let slb = w_bvh_slab(ox, oy, oz, dx, dy, dz, w1, w2, w3, w1 + span, w2 + span, w3 + span, tmin, best_t - 1i);
        if(slb.x <= slb.y){
          var t_cur = slb.x;
          let p0x = ox + s64_to_i32(s64_shr12_s(s64_mul_i32(dx, t_cur)));
          let p0y = oy + s64_to_i32(s64_shr12_s(s64_mul_i32(dy, t_cur)));
          let p0z = oz + s64_to_i32(s64_shr12_s(s64_mul_i32(dz, t_cur)));
          var vx = clamp(s64_to_i32(s64_div_s(s64_sub(s64_from_i32(p0x), s64_from_i32(w1)), s64_from_i32(vs))), 0i, 3i);
          var vy = clamp(s64_to_i32(s64_div_s(s64_sub(s64_from_i32(p0y), s64_from_i32(w2)), s64_from_i32(vs))), 0i, 3i);
          var vz = clamp(s64_to_i32(s64_div_s(s64_sub(s64_from_i32(p0z), s64_from_i32(w3)), s64_from_i32(vs))), 0i, 3i);
          var tx0 = -1073741823i;
          if(dx != 0i){
            let a0 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(w1), s64_from_i32(ox))), s64_from_i32(dx)));
            let a1 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(w1 + span), s64_from_i32(ox))), s64_from_i32(dx)));
            tx0 = min(a0, a1) - 1i;
          }
          var ty0 = -1073741823i;
          if(dy != 0i){
            let a0 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(w2), s64_from_i32(oy))), s64_from_i32(dy)));
            let a1 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(w2 + span), s64_from_i32(oy))), s64_from_i32(dy)));
            ty0 = min(a0, a1) - 1i;
          }
          var tz0 = -1073741823i;
          if(dz != 0i){
            let a0 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(w3), s64_from_i32(oz))), s64_from_i32(dz)));
            let a1 = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(w3 + span), s64_from_i32(oz))), s64_from_i32(dz)));
            tz0 = min(a0, a1) - 1i;
          }
          var face = select(select(4i, 5i, dz < 0i), select(2i, 3i, dy < 0i), ty0 >= tz0);
          if(tx0 >= ty0 && tx0 >= tz0){ face = select(0i, 1i, dx < 0i); }
          let stx = select(select(0i, -1i, dx < 0i), 1i, dx > 0i);
          let sty = select(select(0i, -1i, dy < 0i), 1i, dy > 0i);
          let stz = select(select(0i, -1i, dz < 0i), 1i, dz > 0i);
          var tmx = 1073741823i; var tdx = 1073741823i;
          if(dx != 0i){
            let nbx = w1 + (vx + select(0i, 1i, dx > 0i)) * vs;
            tmx = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(nbx), s64_from_i32(ox))), s64_from_i32(dx)));
            tdx = abs(s64_to_i32(s64_div_s(s64_shl12(s64_from_i32(vs)), s64_from_i32(dx))));
          }
          var tmy = 1073741823i; var tdy = 1073741823i;
          if(dy != 0i){
            let nby = w2 + (vy + select(0i, 1i, dy > 0i)) * vs;
            tmy = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(nby), s64_from_i32(oy))), s64_from_i32(dy)));
            tdy = abs(s64_to_i32(s64_div_s(s64_shl12(s64_from_i32(vs)), s64_from_i32(dy))));
          }
          var tmz = 1073741823i; var tdz = 1073741823i;
          if(dz != 0i){
            let nbz = w3 + (vz + select(0i, 1i, dz > 0i)) * vs;
            tmz = s64_to_i32(s64_div_s(s64_shl12(s64_sub(s64_from_i32(nbz), s64_from_i32(oz))), s64_from_i32(dz)));
            tdz = abs(s64_to_i32(s64_div_s(s64_shl12(s64_from_i32(vs)), s64_from_i32(dz))));
          }
          let occ_lo = bitcast<u32>(w5);
          let occ_hi = bitcast<u32>(w6);
          for(var ds = 0u; ds < 12u; ds = ds + 1u){
            if(vx < 0i || vx > 3i || vy < 0i || vy > 3i || vz < 0i || vz > 3i || t_cur >= best_t){ break; }
            let uvx = u32(vx); let uvy = u32(vy); let uvz = u32(vz);
            let m = (uvx & 1u) | ((uvy & 1u) << 1u) | ((uvz & 1u) << 2u) |
                    ((uvx & 2u) << 2u) | ((uvy & 2u) << 3u) | ((uvz & 2u) << 4u);
            let occ = select((occ_hi >> (m - 32u)) & 1u, (occ_lo >> m) & 1u, m < 32u);
            if(occ != 0u){
              let fnx = select(select(0i, 511i, face == 1i), -511i, face == 0i);
              let fny = select(select(0i, 511i, face == 3i), -511i, face == 2i);
              let fnz = select(select(0i, 511i, face == 5i), -511i, face == 4i);
              var np = w_pack_n_q9(fnx, fny, fnz);
              if((w8 | w9 | w10) != 0i){
                np = w_normalize_q9_64(s64_from_i32(fnx + w8), s64_from_i32(fny + w9), s64_from_i32(fnz + w10));
              }
              best_t = t_cur; best_prim = i32(pid); best_mat = mat_flags; best_alb = w11;
              best_norm = np; best_u = i32(m); best_v = face;
              if(is_shadow != 0u){ return WrelaF8(bitcast<u32>(best_t), u32(best_prim), 0u, best_mat, best_norm, best_alb, u32(best_u), u32(best_v)); }
              break;
            }
            if(tmx <= tmy && tmx <= tmz){
              t_cur = max(t_cur, tmx); tmx = tmx + tdx; vx = vx + stx; face = select(1i, 0i, stx > 0i);
            } else if(tmy <= tmz){
              t_cur = max(t_cur, tmy); tmy = tmy + tdy; vy = vy + sty; face = select(3i, 2i, sty > 0i);
            } else {
              t_cur = max(t_cur, tmz); tmz = tmz + tdz; vz = vz + stz; face = select(5i, 4i, stz > 0i);
            }
          }
        }
      }
    }
    cur = miss_next;
  }
  if(best_prim < 0i){
    return WrelaF8(4294967295u, 4294967295u, 0u, 0u, 0u, 0u, 0u, 0u);
  }
  return WrelaF8(bitcast<u32>(best_t), bitcast<u32>(best_prim), 0u, best_mat, best_norm, best_alb, bitcast<u32>(best_u), bitcast<u32>(best_v));
}
fn w_bvh_trace_bank(src:u32, base:u32, card:u32, root_sel:u32, ox:i32, oy:i32, oz:i32,
                    dx:i32, dy:i32, dz:i32, t_max:i32, is_shadow:u32)->WrelaF8{
  let miss = WrelaF8(4294967295u, 4294967295u, 0u, 0u, 0u, 0u, 0u, 0u);
  if(card < 8u || t_max <= 0i || (dx | dy | dz) == 0i){ return miss; }
  let magic = w_bvh_rd(src, base, card, 0u);
  let is_v2 = magic == 1463965234i;
  if(magic != 1463965233i && !is_v2){ return miss; }
  if(is_v2 && card < 12u){ return miss; }
  let hdr_min = select(8u, 12u, is_v2);
  let node_count = u32(max(0i, w_bvh_rd(src, base, card, 2u)));
  let node_off = u32(max(0i, w_bvh_rd(src, base, card, 4u)));
  let prim_off = u32(max(0i, w_bvh_rd(src, base, card, 5u)));
  let inst_off = u32(max(0i, w_bvh_rd(src, base, card, 6u)));
  let inst_count = u32(max(0i, w_bvh_rd(src, base, card, 7u)));
  let smooth_off = select(0u, u32(max(0i, w_bvh_rd(src, base, card, 8u))), is_v2);
  let smooth_cnt = select(0u, u32(max(0i, w_bvh_rd(src, base, card, 9u))), is_v2);
  var start_root = -1i;
  if(is_v2){
    if(root_sel == 0u){ start_root = w_bvh_rd(src, base, card, 10u); }
    else if(root_sel == 1u){ start_root = w_bvh_rd(src, base, card, 11u); }
  } else if(root_sel == 0u){
    start_root = 0i;
  }
  if(node_count == 0u || node_off < hdr_min || node_off + node_count * 8u > card){ return miss; }
  if(start_root < 0i || u32(start_root) >= node_count){ return miss; }
  let tmin = select(1i, 2i, is_shadow != 0u);
  let init_best = t_max + 1i;
  if(inst_count == 0u){
    return w_bvh_trace_blas(src, base, card, node_off, prim_off, node_count, smooth_off, smooth_cnt, start_root, ox, oy, oz, dx, dy, dz, tmin, init_best, is_shadow);
  }
  var best = miss;
  var best_t = init_best;
  var cur = start_root;
  for(var step = 0u; step < 1024u; step = step + 1u){
    if(cur < 0i || u32(cur) >= node_count){ break; }
    let nb = node_off + u32(cur) * 8u;
    let b0x = w_bvh_rd(src, base, card, nb + 0u);
    let b0y = w_bvh_rd(src, base, card, nb + 1u);
    let b0z = w_bvh_rd(src, base, card, nb + 2u);
    let b1x = w_bvh_rd(src, base, card, nb + 3u);
    let b1y = w_bvh_rd(src, base, card, nb + 4u);
    let b1z = w_bvh_rd(src, base, card, nb + 5u);
    let miss_next = w_bvh_rd(src, base, card, nb + 6u);
    let leaf_info = w_bvh_rd(src, base, card, nb + 7u);
    let sl = w_bvh_slab(ox, oy, oz, dx, dy, dz, b0x, b0y, b0z, b1x, b1y, b1z, tmin, best_t - 1i);
    if(sl.x > sl.y){
      cur = miss_next;
      continue;
    }
    if(leaf_info >= 0i){
      cur = cur + 1i;
      continue;
    }
    let code = ~bitcast<u32>(leaf_info);
    let i_start = code & 4194303u;
    let i_count = ((code >> 22u) & 255u) + 1u;
    let is_tlas = (code & 1073741824u) != 0u;
    if(!is_tlas){
      let sub = w_bvh_trace_blas(src, base, card, node_off, prim_off, node_count, smooth_off, smooth_cnt, cur, ox, oy, oz, dx, dy, dz, tmin, best_t, is_shadow);
      if(bitcast<i32>(sub.e0) >= 0i && bitcast<i32>(sub.e0) < best_t){
        best_t = bitcast<i32>(sub.e0);
        best = sub;
        if(is_shadow != 0u){ return best; }
      }
      cur = miss_next;
      continue;
    }
    for(var ii = 0u; ii < i_count; ii = ii + 1u){
      let iid = i_start + ii;
      if(iid >= inst_count){ break; }
      let ib = inst_off + iid * 16u;
      if(ib + 16u > card){ break; }
      let blas_root = w_bvh_rd(src, base, card, ib + 0u);
      let w1 = bitcast<u32>(w_bvh_rd(src, base, card, ib + 1u));
      let mat_ov = (w1 >> 16u) & 16383u;
      let tx = w_bvh_rd(src, base, card, ib + 2u);
      let ty = w_bvh_rd(src, base, card, ib + 3u);
      let tz = w_bvh_rd(src, base, card, ib + 4u);
      let m00 = w_bvh_rd(src, base, card, ib + 5u);
      let m01 = w_bvh_rd(src, base, card, ib + 6u);
      let m02 = w_bvh_rd(src, base, card, ib + 7u);
      let m10 = w_bvh_rd(src, base, card, ib + 8u);
      let m11 = w_bvh_rd(src, base, card, ib + 9u);
      let m12 = w_bvh_rd(src, base, card, ib + 10u);
      let m20 = w_bvh_rd(src, base, card, ib + 11u);
      let m21 = w_bvh_rd(src, base, card, ib + 12u);
      let m22 = w_bvh_rd(src, base, card, ib + 13u);
      let rx = ox - tx; let ry = oy - ty; let rz = oz - tz;
      let olx = s64_to_i32(s64_shr12_s(s64_add(s64_add(s64_mul_i32(m00, rx), s64_mul_i32(m01, ry)), s64_mul_i32(m02, rz))));
      let oly = s64_to_i32(s64_shr12_s(s64_add(s64_add(s64_mul_i32(m10, rx), s64_mul_i32(m11, ry)), s64_mul_i32(m12, rz))));
      let olz = s64_to_i32(s64_shr12_s(s64_add(s64_add(s64_mul_i32(m20, rx), s64_mul_i32(m21, ry)), s64_mul_i32(m22, rz))));
      let dlx = s64_to_i32(s64_shr12_s(s64_add(s64_add(s64_mul_i32(m00, dx), s64_mul_i32(m01, dy)), s64_mul_i32(m02, dz))));
      let dly = s64_to_i32(s64_shr12_s(s64_add(s64_add(s64_mul_i32(m10, dx), s64_mul_i32(m11, dy)), s64_mul_i32(m12, dz))));
      let dlz = s64_to_i32(s64_shr12_s(s64_add(s64_add(s64_mul_i32(m20, dx), s64_mul_i32(m21, dy)), s64_mul_i32(m22, dz))));
      let sub = w_bvh_trace_blas(src, base, card, node_off, prim_off, node_count, smooth_off, smooth_cnt, blas_root, olx, oly, olz, dlx, dly, dlz, tmin, best_t, is_shadow);
      if(bitcast<i32>(sub.e0) >= 0i && bitcast<i32>(sub.e0) < best_t){
        best_t = bitcast<i32>(sub.e0);
        let lnx = i32(sub.e4 & 1023u) - 512i;
        let lny = i32((sub.e4 >> 10u) & 1023u) - 512i;
        let lnz = i32((sub.e4 >> 20u) & 1023u) - 512i;
        let wnx = s64_add(s64_add(s64_mul_i32(m00, lnx), s64_mul_i32(m10, lny)), s64_mul_i32(m20, lnz));
        let wny = s64_add(s64_add(s64_mul_i32(m01, lnx), s64_mul_i32(m11, lny)), s64_mul_i32(m21, lnz));
        let wnz = s64_add(s64_add(s64_mul_i32(m02, lnx), s64_mul_i32(m12, lny)), s64_mul_i32(m22, lnz));
        let wn = w_normalize_q9_64(wnx, wny, wnz);
        var mf = sub.e3;
        if(mat_ov != 0u){ mf = (mf & 4294950912u) | mat_ov; }
        best = WrelaF8(sub.e0, sub.e1, iid, mf, wn, sub.e5, sub.e6, sub.e7);
        if(is_shadow != 0u){ return best; }
      }
    }
    cur = miss_next;
  }
  return best;
}
"#

/-- Emit complete zero-float WGSL `WBVH1`/`WBVH2` runtime supporting both state-backed
    `@world` BVH banks (`useStateBvh`) and external read-only `.wbvh2` buffers (`useExtBvh`). -/
def wgslBvhHelpers (banks : List (Nat × Nat)) (useStateBvh : Bool := true) (useExtBvh : Bool := false) : String :=
  let rdFn :=
    if useStateBvh && useExtBvh then
      "fn w_bvh_rd(src:u32, base:u32, card:u32, idx:u32)->i32{\n" ++
      "  if(idx >= card){ return 0i; }\n" ++
      "  if(src != 0u){ return bitcast<i32>(ext_bvh[base + idx]); }\n" ++
      "  return bitcast<i32>(seg_state[base + idx]);\n}\n"
    else if useExtBvh then
      "fn w_bvh_rd(src:u32, base:u32, card:u32, idx:u32)->i32{\n" ++
      "  if(idx >= card){ return 0i; }\n" ++
      "  return bitcast<i32>(ext_bvh[base + idx]);\n}\n"
    else
      "fn w_bvh_rd(src:u32, base:u32, card:u32, idx:u32)->i32{\n" ++
      "  if(idx >= card){ return 0i; }\n" ++
      "  return bitcast<i32>(seg_state[base + idx]);\n}\n"
  let stateDispatch :=
    if useStateBvh then
      let cases := banks.zipIdx.foldl (fun acc ((baseWord, card), idx) =>
        acc ++ s!"if(bank=={idx}u)\{return w_bvh_trace_bank(0u,{baseWord}u,{card}u,0u,bitcast<i32>(ox),bitcast<i32>(oy),bitcast<i32>(oz),bitcast<i32>(dx),bitcast<i32>(dy),bitcast<i32>(dz),bitcast<i32>(tmax),is_shadow);}\n") ""
      "fn w_bvh_dispatch(bank:u32,ox:u32,oy:u32,oz:u32,dx:u32,dy:u32,dz:u32,tmax:u32,is_shadow:u32)->WrelaF8{\n" ++
      cases ++
      "return WrelaF8(4294967295u,4294967295u,0u,0u,0u,0u,0u,0u);\n}\n" ++
      "fn w_bvh_trace(bank:u32,ox:u32,oy:u32,oz:u32,dx:u32,dy:u32,dz:u32,tmax:u32)->WrelaF8{\n" ++
      "return w_bvh_dispatch(bank,ox,oy,oz,dx,dy,dz,tmax,0u);\n}\n" ++
      "fn w_bvh_occluded(bank:u32,ox:u32,oy:u32,oz:u32,dx:u32,dy:u32,dz:u32,tmax:u32)->u32{\n" ++
      "let r=w_bvh_dispatch(bank,ox,oy,oz,dx,dy,dz,tmax,1u);\n" ++
      "return select(0u,1u,bitcast<i32>(r.e0)>=0i);\n}\n"
    else ""
  let extDispatch :=
    if useExtBvh then
      "fn w_bvh_trace_ext(bank:u32,ox:u32,oy:u32,oz:u32,dx:u32,dy:u32,dz:u32,tmax:u32)->WrelaF8{\n" ++
      "return w_bvh_trace_bank(1u,0u,arrayLength(&ext_bvh),bank,bitcast<i32>(ox),bitcast<i32>(oy),bitcast<i32>(oz),bitcast<i32>(dx),bitcast<i32>(dy),bitcast<i32>(dz),bitcast<i32>(tmax),0u);\n}\n" ++
      "fn w_bvh_occluded_ext(bank:u32,ox:u32,oy:u32,oz:u32,dx:u32,dy:u32,dz:u32,tmax:u32)->u32{\n" ++
      "let r=w_bvh_trace_bank(1u,0u,arrayLength(&ext_bvh),bank,bitcast<i32>(ox),bitcast<i32>(oy),bitcast<i32>(oz),bitcast<i32>(dx),bitcast<i32>(dy),bitcast<i32>(dz),bitcast<i32>(tmax),1u);\n" ++
      "return select(0u,1u,bitcast<i32>(r.e0)>=0i);\n}\n"
    else ""
  wgslS64 ++ rdFn ++ wgslBvhBody ++ stateDispatch ++ extDispatch

/-- Emit pure-integer WGSL `WPBR1` external PBR atlas helpers (`tex_bilerp_rgba`, `asset_tex_load`). -/
def wgslTexHelpers : String := r#"
fn w_asset_tex_load(idx:u32)->u32{
  if(idx >= arrayLength(&ext_tex)){ return 0u; }
  return ext_tex[idx];
}
fn w_tex_bilerp(slot:u32, plane:u32, u_q12:u32, v_q12:u32)->u32{
  let len = arrayLength(&ext_tex);
  if(len < 8u || ext_tex[0u] != 1464877617u){ return 0u; }
  let slots = ext_tex[2u];
  let dim = ext_tex[3u];
  let planes = ext_tex[4u];
  let data_off = ext_tex[5u];
  if(slot >= slots || plane >= planes || dim == 0u || dim > 4096u || planes > 8u || (dim & (dim - 1u)) != 0u || data_off < 8u){ return 0u; }
  let area = dim * dim;
  let slot_base = data_off + slot * area * planes;
  if(slot_base + area * planes > len){ return 0u; }
  let mask = dim - 1u;
  let fx = (u_q12 & 4095u) * dim;
  let fy = (v_q12 & 4095u) * dim;
  let x0 = (fx >> 12u) & mask; let x1 = (x0 + 1u) & mask; let wx = (fx >> 4u) & 255u;
  let y0 = (fy >> 12u) & mask; let y1 = (y0 + 1u) & mask; let wy = (fy >> 4u) & 255u;
  let p00 = ext_tex[slot_base + (y0 * dim + x0) * planes + plane];
  let p10 = ext_tex[slot_base + (y0 * dim + x1) * planes + plane];
  let p01 = ext_tex[slot_base + (y1 * dim + x0) * planes + plane];
  let p11 = ext_tex[slot_base + (y1 * dim + x1) * planes + plane];
  let ix = 256u - wx; let iy = 256u - wy;
  let w00 = ix * iy; let w10 = wx * iy; let w01 = ix * wy; let w11 = wx * wy;
  let c0 = (((p00 & 255u) * w00 + (p10 & 255u) * w10 + (p01 & 255u) * w01 + (p11 & 255u) * w11 + 32768u) >> 16u) & 255u;
  let c1 = ((((p00 >> 8u) & 255u) * w00 + ((p10 >> 8u) & 255u) * w10 + ((p01 >> 8u) & 255u) * w01 + ((p11 >> 8u) & 255u) * w11 + 32768u) >> 16u) & 255u;
  let c2 = ((((p00 >> 16u) & 255u) * w00 + ((p10 >> 16u) & 255u) * w10 + ((p01 >> 16u) & 255u) * w01 + ((p11 >> 16u) & 255u) * w11 + 32768u) >> 16u) & 255u;
  let c3 = ((((p00 >> 24u) & 255u) * w00 + ((p10 >> 24u) & 255u) * w10 + ((p01 >> 24u) & 255u) * w01 + ((p11 >> 24u) & 255u) * w11 + 32768u) >> 16u) & 255u;
  return c0 | (c1 << 8u) | (c2 << 16u) | (c3 << 24u);
}
"#

/-! ## 2. Zero-Float Native-`i64` WebAssembly `WBVH1` Emitter (Bit-Exact to WGSL!) -/

-- Helper combinators for readable, bug-free Wasm bytecode construction.
private abbrev Ops := List Op

private def lg (i : Nat) : Ops := [.localGet i]
private def ls (i : Nat) : Ops := [.localSet i]
private def lt (i : Nat) : Ops := [.localTee i]
private def c32 (v : Int) : Ops := [.i32Const v]
private def c64 (v : Int) : Ops := [.i64Const v]
private def extS (xs : Ops) : Ops := xs ++ [.i64ExtendI32S]
private def extU (xs : Ops) : Ops := xs ++ [.i64ExtendI32U]
private def wrap (xs : Ops) : Ops := xs ++ [.i32WrapI64]

private def clampI32 (v lo hi : Ops) (tmp : Nat) : Ops :=
  v ++ [.localSet tmp] ++
  [.localGet tmp] ++ lo ++ [.i32LtS, .ifElse .empty (lo ++ [.localSet tmp]) []] ++
  [.localGet tmp] ++ hi ++ [.i32GtS, .ifElse .empty (hi ++ [.localSet tmp]) []] ++
  [.localGet tmp]

private def minI32 (a b : Ops) (t1 t2 : Nat) : Ops :=
  a ++ [.localSet t1] ++ b ++ [.localSet t2] ++
  [.localGet t1, .localGet t2, .localGet t1, .localGet t2, .i32LtS, .select]

private def maxI32 (a b : Ops) (t1 t2 : Nat) : Ops :=
  a ++ [.localSet t1] ++ b ++ [.localSet t2] ++
  [.localGet t1, .localGet t2, .localGet t1, .localGet t2, .i32GtS, .select]

private def absI32 (a : Ops) (t : Nat) : Ops :=
  a ++ [.localTee t, .i32Const 0, .i32LtS,
        .ifElse (.val .i32) ([.i32Const 0, .localGet t, .i32Sub]) ([.localGet t])]

/-- Build `isqrt64(n: i64) -> i32`: exact 32-step floor integer square root. -/
private def fnIsqrt64 : FuncDef :=
  -- param 0: n (i64)
  -- locals: 1: r (i32), 2: bit (i32), 3: cand (i32), 4: k (i32)
  { sig := { params := [.i64], results := [.i32] }
    locals := [.i32, .i32, .i32, .i32]
    body :=
      lg 0 ++ [.i64Eqz, .ifElse .empty (c32 0 ++ [.ret]) []] ++
      c32 0 ++ ls 1 ++
      c32 (-2147483648) ++ ls 2 ++
      c32 0 ++ ls 4 ++
      [.block .empty [.loop .empty (
        lg 4 ++ c32 32 ++ [.i32GeU, .brIf 1] ++
        lg 1 ++ lg 2 ++ [.i32Or] ++ ls 3 ++
        extU (lg 3) ++ extU (lg 3) ++ [.i64Mul] ++ lg 0 ++ [.i64LeU,
          .ifElse .empty (lg 3 ++ ls 1) []] ++
        lg 2 ++ c32 1 ++ [.i32ShrU] ++ ls 2 ++
        lg 4 ++ c32 1 ++ [.i32Add] ++ ls 4 ++
        [.br 0])]] ++
      lg 1 }

/-- Build `pack_n_q9(nx, ny, nz: i32) -> i32`: exact offset-binary Q9 packing. -/
private def fnPackNQ9 : FuncDef :=
  -- params 0..2: nx, ny, nz (i32); local 3: tmp (i32)
  { sig := { params := [.i32, .i32, .i32], results := [.i32] }
    locals := [.i32]
    body :=
      clampI32 (lg 0 ++ c32 512 ++ [.i32Add]) (c32 0) (c32 1023) 3 ++
      clampI32 (lg 1 ++ c32 512 ++ [.i32Add]) (c32 0) (c32 1023) 3 ++ c32 10 ++ [.i32Shl, .i32Or] ++
      clampI32 (lg 2 ++ c32 512 ++ [.i32Add]) (c32 0) (c32 1023) 3 ++ c32 20 ++ [.i32Shl, .i32Or] }

/-- Build `normalize_q9_64(nx, ny, nz: i64) -> i32` calling `isqrt64` and `pack_n_q9`. -/
private def fnNormalizeQ9 (fnIsqrt fnPack : Nat) : FuncDef :=
  -- params 0..2: nx, ny, nz (i64); locals: 3: len2 (i64), 4: len64 (i64), 5..7: rx,ry,rz (i32), 8: tmp (i32)
  { sig := { params := [.i64, .i64, .i64], results := [.i32] }
    locals := [.i64, .i64, .i32, .i32, .i32, .i32]
    body :=
      lg 0 ++ lg 0 ++ [.i64Mul] ++ lg 1 ++ lg 1 ++ [.i64Mul, .i64Add] ++
      lg 2 ++ lg 2 ++ [.i64Mul, .i64Add] ++ ls 3 ++
      lg 3 ++ [.i64Eqz, .ifElse .empty (c32 0 ++ c32 511 ++ c32 0 ++ [.call fnPack, .ret]) []] ++
      lg 3 ++ [.call fnIsqrt] ++ ls 8 ++
      lg 8 ++ c32 1 ++ [.i32LtU, .ifElse .empty (c32 1 ++ ls 8) []] ++
      extU (lg 8) ++ ls 4 ++
      clampI32 (wrap (lg 0 ++ c64 511 ++ [.i64Mul] ++ lg 4 ++ [.i64DivS])) (c32 (-511)) (c32 511) 8 ++ ls 5 ++
      clampI32 (wrap (lg 1 ++ c64 511 ++ [.i64Mul] ++ lg 4 ++ [.i64DivS])) (c32 (-511)) (c32 511) 8 ++ ls 6 ++
      clampI32 (wrap (lg 2 ++ c64 511 ++ [.i64Mul] ++ lg 4 ++ [.i64DivS])) (c32 (-511)) (c32 511) 8 ++ ls 7 ++
      lg 5 ++ lg 6 ++ lg 7 ++ [.call fnPack] }

/-- Build `bvh_rd(base_bytes, card, idx: i32) -> i32` reading from Wasm linear memory. -/
private def fnBvhRd : FuncDef :=
  -- params: 0: base_bytes, 1: card, 2: idx
  { sig := { params := [.i32, .i32, .i32], results := [.i32] }
    locals := []
    body :=
      lg 2 ++ lg 1 ++ [.i32GeU, .ifElse .empty (c32 0 ++ [.ret]) []] ++
      lg 0 ++ lg 2 ++ c32 2 ++ [.i32Shl, .i32Add, .i32Load 2 0] }

/-- Build `bvh_slab(ox,oy,oz, dx,dy,dz, bx0,by0,bz0, bx1,by1,bz1, tmin, tmax, out_ptr) -> i32`
    (writes `te` at `out_ptr`, `tx` at `out_ptr+4`, returns `1` iff `te <= tx`). -/
private def fnBvhSlab : FuncDef :=
  -- params 0..14: ox,oy,oz, dx,dy,dz, bx0,by0,bz0, bx1,by1,bz1, tmin, tmax, out_ptr
  -- locals: 15: te, 16: tx, 17: t0, 18: t1, 19: tmp1, 20: tmp2
  let axisCheck (o d b0 b1 : Nat) : Ops :=
    lg d ++ [.i32Eqz, .ifElse .empty
      (lg o ++ lg b0 ++ [.i32LtS] ++ lg o ++ lg b1 ++ [.i32GtS, .i32Or,
        .ifElse .empty (lg 14 ++ c32 1 ++ [.i32Store 2 0] ++ lg 14 ++ c32 0 ++ [.i32Store 2 4] ++ c32 0 ++ [.ret]) []])
      (wrap (extS (lg b0) ++ extS (lg o) ++ [.i64Sub] ++ c64 12 ++ [.i64Shl] ++ extS (lg d) ++ [.i64DivS]) ++ ls 17 ++
       wrap (extS (lg b1) ++ extS (lg o) ++ [.i64Sub] ++ c64 12 ++ [.i64Shl] ++ extS (lg d) ++ [.i64DivS]) ++ ls 18 ++
       maxI32 (lg 15) (minI32 (lg 17) (lg 18) 19 20 ++ c32 1 ++ [.i32Sub]) 21 22 ++ ls 15 ++
       minI32 (lg 16) (maxI32 (lg 17) (lg 18) 19 20 ++ c32 1 ++ [.i32Add]) 21 22 ++ ls 16)]
  { sig := { params := List.replicate 15 .i32, results := [.i32] }
    locals := List.replicate 8 .i32
    body :=
      lg 12 ++ ls 15 ++ lg 13 ++ ls 16 ++
      axisCheck 0 3 6 9 ++
      axisCheck 1 4 7 10 ++
      axisCheck 2 5 8 11 ++
      lg 14 ++ lg 15 ++ [.i32Store 2 0] ++
      lg 14 ++ lg 16 ++ [.i32Store 2 4] ++
      lg 15 ++ lg 16 ++ [.i32LeS] }

/-- Build `bvh_test_sphere(ox,oy,oz, dx,dy,dz, cx,cy,cz, rad, tmin, best_t, out_ptr) -> i32`
    (returns hit `t >= 0` and stores `norm_pack` at `out_ptr`, or returns `-1` on miss). -/
private def fnBvhTestSphere (fnIsqrt fnNorm : Nat) : FuncDef :=
  -- params 0..12: ox,oy,oz, dx,dy,dz, cx,cy,cz, rad, tmin, best_t, out_ptr
  -- locals (i64): 13:ocx, 14:ocy, 15:ocz, 16:d6x, 17:d6y, 18:d6z, 19:a, 20:b, 21:c, 22:disc, 23:t6
  -- locals (i32): 24:t
  { sig := { params := List.replicate 13 .i32, results := [.i32] }
    locals := List.replicate 11 .i64 ++ [.i32]
    body :=
      extS (lg 0) ++ extS (lg 6) ++ [.i64Sub] ++ ls 13 ++
      extS (lg 1) ++ extS (lg 7) ++ [.i64Sub] ++ ls 14 ++
      extS (lg 2) ++ extS (lg 8) ++ [.i64Sub] ++ ls 15 ++
      extS (lg 3) ++ ls 16 ++ extS (lg 4) ++ ls 17 ++ extS (lg 5) ++ ls 18 ++
      lg 16 ++ lg 16 ++ [.i64Mul] ++ lg 17 ++ lg 17 ++ [.i64Mul, .i64Add] ++ lg 18 ++ lg 18 ++ [.i64Mul, .i64Add] ++ ls 19 ++
      lg 19 ++ [.i64Eqz, .ifElse .empty (c32 (-1) ++ [.ret]) []] ++
      lg 13 ++ lg 16 ++ [.i64Mul] ++ lg 14 ++ lg 17 ++ [.i64Mul, .i64Add] ++ lg 15 ++ lg 18 ++ [.i64Mul, .i64Add] ++ ls 20 ++
      lg 13 ++ lg 13 ++ [.i64Mul] ++ lg 14 ++ lg 14 ++ [.i64Mul, .i64Add] ++ lg 15 ++ lg 15 ++ [.i64Mul, .i64Add] ++
      extS (lg 9) ++ extS (lg 9) ++ [.i64Mul, .i64Sub] ++ ls 21 ++
      lg 20 ++ lg 20 ++ [.i64Mul] ++ lg 19 ++ lg 21 ++ [.i64Mul, .i64Sub] ++ ls 22 ++
      lg 22 ++ c64 0 ++ [.i64LtS, .ifElse .empty (c32 (-1) ++ [.ret]) []] ++
      c64 0 ++ lg 20 ++ [.i64Sub] ++ extU (lg 22 ++ [.call fnIsqrt]) ++ [.i64Sub] ++
      c64 12 ++ [.i64Shl] ++ lg 19 ++ [.i64DivS] ++ ls 23 ++
      wrap (lg 23) ++ ls 24 ++
      lg 24 ++ lg 10 ++ [.i32LtS] ++ lg 24 ++ lg 11 ++ [.i32GeS, .i32Or,
        .ifElse .empty (c32 (-1) ++ [.ret]) []] ++
      lg 12 ++
      lg 13 ++ lg 16 ++ lg 23 ++ [.i64Mul] ++ c64 12 ++ [.i64ShrS, .i64Add] ++
      lg 14 ++ lg 17 ++ lg 23 ++ [.i64Mul] ++ c64 12 ++ [.i64ShrS, .i64Add] ++
      lg 15 ++ lg 18 ++ lg 23 ++ [.i64Mul] ++ c64 12 ++ [.i64ShrS, .i64Add] ++
      [.call fnNorm, .i32Store 2 0] ++
      lg 24 }

private def cat (parts : List Ops) : Ops := parts.flatten

/-- Build `bvh_trace_blas(base_bytes, card, node_off, prim_off, node_count, root_node,
                          ox,oy,oz, dx,dy,dz, tmin, init_best_t, is_shadow, out_ptr) -> i32`
    (writes 8 `i32` lanes to `out_ptr`, returns `best_t` or `-1` on miss). -/
private def blasWriteOut : Ops :=
  cat [
    lg 17, c32 0, [.i32LtS, .ifElse .empty
      (cat [lg 15, c32 (-1), [.i32Store 2 0], lg 15, c32 (-1), [.i32Store 2 4],
            lg 15, c32 0, [.i32Store 2 8], lg 15, c32 0, [.i32Store 2 12],
            lg 15, c32 0, [.i32Store 2 16], lg 15, c32 0, [.i32Store 2 20],
            lg 15, c32 0, [.i32Store 2 24], lg 15, c32 0, [.i32Store 2 28], c32 (-1), [.ret]])
      (cat [lg 15, lg 16, [.i32Store 2 0], lg 15, lg 17, [.i32Store 2 4],
            lg 15, c32 0, [.i32Store 2 8], lg 15, lg 18, [.i32Store 2 12],
            lg 15, lg 19, [.i32Store 2 16], lg 15, lg 20, [.i32Store 2 20],
            lg 15, lg 21, [.i32Store 2 24], lg 15, lg 22, [.i32Store 2 28], lg 16, [.ret]])] ]

private def blasTriBlock (fnRd fnPack fnNorm : Nat) : Ops :=
  let rdWord (off : Ops) : Ops := cat [lg 0, lg 1, off, [.call fnRd]]
  let unpackAxis (loc shift : Nat) : Ops :=
    if shift == 0 then cat [lg loc, c32 1023, [.i32And], c32 512, [.i32Sub]]
    else cat [lg loc, c32 shift, [.i32ShrU], c32 1023, [.i32And], c32 512, [.i32Sub]]
  let smoothHit : Ops := cat [
    lg 114, c32 12, [.i32GeU], lg 47, c32 0, [.i32GeS, .i32And],
    lg 47, lg 115, [.i32LtU, .i32And],
    lg 114, lg 47, c32 6, [.i32Mul, .i32Add], ls 120,
    lg 120, c32 6, [.i32Add], lg 1, [.i32LeU, .i32And, .ifElse .empty (cat [
      c32 4096, lg 116, [.i32Sub], lg 117, [.i32Sub], ls 118,
      rdWord (lg 120), ls 121,
      rdWord (cat [lg 120, c32 1, [.i32Add]]), ls 122,
      rdWord (cat [lg 120, c32 2, [.i32Add]]), ls 123,
      lg 118, unpackAxis 121 0, [.i32Mul], lg 116, unpackAxis 122 0, [.i32Mul, .i32Add], lg 117, unpackAxis 123 0, [.i32Mul, .i32Add], ls 124,
      lg 118, unpackAxis 121 10, [.i32Mul], lg 116, unpackAxis 122 10, [.i32Mul, .i32Add], lg 117, unpackAxis 123 10, [.i32Mul, .i32Add], ls 125,
      lg 118, unpackAxis 121 20, [.i32Mul], lg 116, unpackAxis 122 20, [.i32Mul, .i32Add], lg 117, unpackAxis 123 20, [.i32Mul, .i32Add], ls 126,
      extS (lg 124), lg 76, [.i64Mul], extS (lg 125), lg 77, [.i64Mul, .i64Add],
      extS (lg 126), lg 78, [.i64Mul, .i64Add], c64 0, [.i64GtS], lg 50, [.i32And,
        .ifElse .empty (cat [c32 0, lg 124, [.i32Sub], ls 124, c32 0, lg 125, [.i32Sub], ls 125, c32 0, lg 126, [.i32Sub], ls 126]) []],
      extS (lg 124), extS (lg 125), extS (lg 126), [.call fnNorm], ls 19,
      rdWord (cat [lg 120, c32 3, [.i32Add]]), ls 121,
      rdWord (cat [lg 120, c32 4, [.i32Add]]), ls 122,
      rdWord (cat [lg 120, c32 5, [.i32Add]]), ls 123,
      lg 118, lg 121, c32 16, [.i32Shl], c32 16, [.i32ShrS, .i32Mul],
      lg 116, lg 122, c32 16, [.i32Shl], c32 16, [.i32ShrS, .i32Mul, .i32Add],
      lg 117, lg 123, c32 16, [.i32Shl], c32 16, [.i32ShrS, .i32Mul, .i32Add], c32 12, [.i32ShrS], ls 21,
      lg 118, lg 121, c32 16, [.i32ShrS, .i32Mul],
      lg 116, lg 122, c32 16, [.i32ShrS, .i32Mul, .i32Add],
      lg 117, lg 123, c32 16, [.i32ShrS, .i32Mul, .i32Add], c32 12, [.i32ShrS], ls 22])
      (cat [c32 0, c32 511, c32 0, [.call fnPack], ls 19, lg 116, ls 21, lg 117, ls 22])] ]
  let flatHit : Ops := cat [
    lg 47, c32 1023, [.i32And], c32 512, [.i32Sub], ls 51,
    lg 47, c32 10, [.i32ShrU], c32 1023, [.i32And], c32 512, [.i32Sub], ls 52,
    lg 47, c32 20, [.i32ShrU], c32 1023, [.i32And], c32 512, [.i32Sub], ls 53,
    extS (lg 51), lg 76, [.i64Mul], extS (lg 52), lg 77, [.i64Mul, .i64Add],
    extS (lg 53), lg 78, [.i64Mul, .i64Add], c64 0, [.i64GtS], lg 50, [.i32And,
      .ifElse .empty (cat [c32 0, lg 51, [.i32Sub], ls 51, c32 0, lg 52, [.i32Sub], ls 52, c32 0, lg 53, [.i32Sub], ls 53]) []],
    lg 51, lg 52, lg 53, [.call fnPack], ls 19,
    lg 116, ls 21, lg 117, ls 22 ]
  let onHit : Ops := cat [
    lg 51, ls 16, lg 32, ls 17, lg 36, ls 18, lg 48, ls 20,
    clampI32 (wrap (cat [lg 93, c64 12, [.i64Shl], lg 89, [.i64DivS]])) (c32 0) (c32 4096) 51, ls 116,
    clampI32 (wrap (cat [lg 97, c64 12, [.i64Shl], lg 89, [.i64DivS]])) (c32 0) (c32 4096) 51, ls 117,
    lg 35, c32 3, [.i32Eq, .ifElse .empty smoothHit flatHit],
    lg 14, [.ifElse .empty blasWriteOut []] ]
  let checkT : Ops := cat [
    lg 82, lg 94, [.i64Mul], lg 83, lg 95, [.i64Mul, .i64Add], lg 84, lg 96, [.i64Mul, .i64Add], ls 98,
    lg 49, [.ifElse .empty (cat [c64 0, lg 98, [.i64Sub], ls 98]) []],
    lg 98, c64 0, [.i64GeS, .ifElse .empty (cat [
      wrap (cat [lg 98, c64 12, [.i64Shl], lg 89, [.i64DivS]]), ls 51,
      lg 51, lg 12, [.i32GeS], lg 51, lg 16, [.i32LtS, .i32And, .ifElse .empty onHit []]]) []] ]
  let checkV : Ops := cat [
    lg 91, lg 81, [.i64Mul], lg 92, lg 80, [.i64Mul, .i64Sub], ls 94,
    lg 92, lg 79, [.i64Mul], lg 90, lg 81, [.i64Mul, .i64Sub], ls 95,
    lg 90, lg 80, [.i64Mul], lg 91, lg 79, [.i64Mul, .i64Sub], ls 96,
    lg 76, lg 94, [.i64Mul], lg 77, lg 95, [.i64Mul, .i64Add], lg 78, lg 96, [.i64Mul, .i64Add], ls 97,
    lg 49, [.ifElse .empty (cat [c64 0, lg 97, [.i64Sub], ls 97]) []],
    lg 97, c64 0, [.i64GeS], lg 93, lg 97, [.i64Add], lg 89, [.i64LeS, .i32And, .ifElse .empty checkT []] ]
  let checkU : Ops := cat [
    lg 49, [.ifElse (.val .i64) (cat [c64 0, lg 88, [.i64Sub]]) (lg 88)], ls 89,
    extS (lg 6), extS (lg 38), [.i64Sub], ls 90,
    extS (lg 7), extS (lg 39), [.i64Sub], ls 91,
    extS (lg 8), extS (lg 40), [.i64Sub], ls 92,
    lg 90, lg 85, [.i64Mul], lg 91, lg 86, [.i64Mul, .i64Add], lg 92, lg 87, [.i64Mul, .i64Add], ls 93,
    lg 49, [.ifElse .empty (cat [c64 0, lg 93, [.i64Sub], ls 93]) []],
    lg 93, c64 0, [.i64GeS], lg 93, lg 89, [.i64LeS, .i32And, .ifElse .empty checkV []] ]
  cat [
    extS (lg 9), ls 76, extS (lg 10), ls 77, extS (lg 11), ls 78,
    extS (lg 41), ls 79, extS (lg 42), ls 80, extS (lg 43), ls 81,
    extS (lg 44), ls 82, extS (lg 45), ls 83, extS (lg 46), ls 84,
    lg 77, lg 84, [.i64Mul], lg 78, lg 83, [.i64Mul, .i64Sub], ls 85,
    lg 78, lg 82, [.i64Mul], lg 76, lg 84, [.i64Mul, .i64Sub], ls 86,
    lg 76, lg 83, [.i64Mul], lg 77, lg 82, [.i64Mul, .i64Sub], ls 87,
    lg 79, lg 85, [.i64Mul], lg 80, lg 86, [.i64Mul, .i64Add], lg 81, lg 87, [.i64Mul, .i64Add], ls 88,
    lg 88, c64 0, [.i64Ne, .ifElse .empty (cat [
      lg 88, c64 0, [.i64LtS], ls 49,
      lg 37, c32 1, [.i32And], ls 50,
      lg 50, lg 49, [.i32Eqz, .i32Or, .ifElse .empty checkU []]]) []] ]

private def blasCapSphere (fnSphere : Nat) (cx cy cz rad uVal : Ops) : Ops :=
  cat [
    lg 6, lg 7, lg 8, lg 9, lg 10, lg 11, cx, cy, cz, rad,
    lg 12, lg 16, lg 15, [.call fnSphere], ls 51,
    lg 51, c32 0, [.i32GeS, .ifElse .empty (cat [
      lg 51, ls 16, lg 32, ls 17, lg 36, ls 18, lg 48, ls 20,
      lg 15, [.i32Load 2 0], ls 19, uVal, ls 21,
      lg 46, c32 4095, [.i32And], ls 22,
      lg 14, [.ifElse .empty blasWriteOut []]]) []] ]

private def blasCapBlock (fnSphere fnIsqrt fnNorm : Nat) : Ops :=
  let bodyHit : Ops := cat [
    lg 85, lg 82, lg 112, [.i64Mul], c64 12, [.i64ShrS, .i64Add], ls 94,
    lg 86, lg 83, lg 112, [.i64Mul], c64 12, [.i64ShrS, .i64Add], ls 95,
    lg 87, lg 84, lg 112, [.i64Mul], c64 12, [.i64ShrS, .i64Add], ls 96,
    extS (lg 74), lg 113, lg 105, [.i64Mul], c64 12, [.i64ShrS, .i64Add],
    lg 105, [.i64Mul], c64 12, [.i64ShrS], ls 97,
    lg 51, ls 16, lg 32, ls 17, lg 36, ls 18, lg 48, ls 20,
    lg 94, lg 100, lg 97, [.i64Mul], c64 12, [.i64ShrS, .i64Sub],
    lg 95, lg 101, lg 97, [.i64Mul], c64 12, [.i64ShrS, .i64Sub],
    lg 96, lg 102, lg 97, [.i64Mul], c64 12, [.i64ShrS, .i64Sub],
    [.call fnNorm], ls 19,
    clampI32 (wrap (cat [lg 113, c64 12, [.i64Shl], lg 99, [.i64DivS]])) (c32 0) (c32 4096) 51, ls 21,
    lg 46, c32 4095, [.i32And], ls 22,
    lg 14, [.ifElse .empty blasWriteOut []] ]
  let solveQuad : Ops := cat [
    extU (cat [lg 111, [.call fnIsqrt]]), ls 93,
    lg 108, c64 0, [.i64LtS, .ifElse (.val .i64)
      (cat [c64 0, lg 109, [.i64Sub], lg 93, [.i64Add]])
      (cat [c64 0, lg 109, [.i64Sub], lg 93, [.i64Sub]])],
    c64 12, [.i64Shl], lg 108, [.i64DivS], ls 112,
    wrap (lg 112), ls 51,
    lg 51, lg 12, [.i32GeS], lg 51, lg 16, [.i32LtS, .i32And, .ifElse .empty (cat [
      lg 104, lg 112, lg 103, [.i64Mul], c64 12, [.i64ShrS, .i64Add], ls 113,
      lg 113, c64 0, [.i64GeS], lg 113, lg 99, [.i64LeS, .i32And, .ifElse .empty bodyHit []]]) []] ]
  let frustum : Ops := cat [
    lg 88, [.call fnIsqrt], ls 49,
    lg 49, c32 1, [.i32LtU, .ifElse .empty (cat [c32 1, ls 49]) []],
    extU (lg 49), ls 99,
    lg 79, c64 12, [.i64Shl], lg 99, [.i64DivS], ls 100,
    lg 80, c64 12, [.i64Shl], lg 99, [.i64DivS], ls 101,
    lg 81, c64 12, [.i64Shl], lg 99, [.i64DivS], ls 102,
    extS (lg 9), ls 76, extS (lg 10), ls 77, extS (lg 11), ls 78,
    extS (lg 6), extS (lg 38), [.i64Sub], ls 90,
    extS (lg 7), extS (lg 39), [.i64Sub], ls 91,
    extS (lg 8), extS (lg 40), [.i64Sub], ls 92,
    lg 76, lg 100, [.i64Mul], lg 77, lg 101, [.i64Mul, .i64Add], lg 78, lg 102, [.i64Mul, .i64Add], c64 12, [.i64ShrS], ls 103,
    lg 76, lg 100, lg 103, [.i64Mul], c64 12, [.i64ShrS, .i64Sub], ls 82,
    lg 77, lg 101, lg 103, [.i64Mul], c64 12, [.i64ShrS, .i64Sub], ls 83,
    lg 78, lg 102, lg 103, [.i64Mul], c64 12, [.i64ShrS, .i64Sub], ls 84,
    lg 90, lg 100, [.i64Mul], lg 91, lg 101, [.i64Mul, .i64Add], lg 92, lg 102, [.i64Mul, .i64Add], c64 12, [.i64ShrS], ls 104,
    lg 90, lg 100, lg 104, [.i64Mul], c64 12, [.i64ShrS, .i64Sub], ls 85,
    lg 91, lg 101, lg 104, [.i64Mul], c64 12, [.i64ShrS, .i64Sub], ls 86,
    lg 92, lg 102, lg 104, [.i64Mul], c64 12, [.i64ShrS, .i64Sub], ls 87,
    extS (lg 75), extS (lg 74), [.i64Sub], c64 12, [.i64Shl], lg 99, [.i64DivS], ls 105,
    extS (lg 74), lg 104, lg 105, [.i64Mul], c64 12, [.i64ShrS, .i64Add], ls 106,
    lg 103, lg 105, [.i64Mul], c64 12, [.i64ShrS], ls 107,
    lg 82, lg 82, [.i64Mul], lg 83, lg 83, [.i64Mul, .i64Add], lg 84, lg 84, [.i64Mul, .i64Add],
    lg 107, lg 107, [.i64Mul, .i64Sub], ls 108,
    lg 85, lg 82, [.i64Mul], lg 86, lg 83, [.i64Mul, .i64Add], lg 87, lg 84, [.i64Mul, .i64Add],
    lg 106, lg 107, [.i64Mul, .i64Sub], ls 109,
    lg 85, lg 85, [.i64Mul], lg 86, lg 86, [.i64Mul, .i64Add], lg 87, lg 87, [.i64Mul, .i64Add],
    lg 106, lg 106, [.i64Mul, .i64Sub], ls 110,
    lg 109, lg 109, [.i64Mul], lg 108, lg 110, [.i64Mul, .i64Sub], ls 111,
    lg 108, c64 0, [.i64Ne], lg 111, c64 0, [.i64GeS, .i32And, .ifElse .empty solveQuad []],
    blasCapSphere fnSphere (lg 38) (lg 39) (lg 40) (lg 74) (c32 0),
    blasCapSphere fnSphere (lg 41) (lg 42) (lg 43) (lg 75) (c32 4096) ]
  cat [
    maxI32 (c32 1) (lg 44) 49 50, ls 74,
    maxI32 (c32 1) (lg 45) 49 50, ls 75,
    extS (lg 41), extS (lg 38), [.i64Sub], ls 79,
    extS (lg 42), extS (lg 39), [.i64Sub], ls 80,
    extS (lg 43), extS (lg 40), [.i64Sub], ls 81,
    lg 79, lg 79, [.i64Mul], lg 80, lg 80, [.i64Mul, .i64Add], lg 81, lg 81, [.i64Mul, .i64Add], ls 88,
    lg 88, c64 0, [.i64Ne, .ifElse .empty frustum
      (blasCapSphere fnSphere (lg 38) (lg 39) (lg 40) (maxI32 (lg 74) (lg 75) 49 50) (c32 0))] ]

private def blasBrickBlock (fnSlab fnPack fnNorm : Nat) : Ops :=
  let axisT0 (o d bMin outLoc : Nat) : Ops := cat [
    c32 (-1073741823), ls outLoc,
    lg d, [.ifElse .empty (cat [
      wrap (cat [extS (lg bMin), extS (lg o), [.i64Sub], c64 12, [.i64Shl], extS (lg d), [.i64DivS]]), ls 49,
      wrap (cat [extS (cat [lg bMin, lg 69, [.i32Add]]), extS (lg o), [.i64Sub], c64 12, [.i64Shl], extS (lg d), [.i64DivS]]), ls 50,
      minI32 (lg 49) (lg 50) 51 52, c32 1, [.i32Sub], ls outLoc]) []] ]
  let axisInit (o d bMin vLoc stLoc tmLoc tdLoc : Nat) : Ops := cat [
    lg d, c32 0, [.i32GtS, .ifElse (.val .i32) (c32 1) (cat [lg d, c32 0, [.i32LtS, .ifElse (.val .i32) (c32 (-1)) (c32 0)]])], ls stLoc,
    c32 1073741823, ls tmLoc, c32 1073741823, ls tdLoc,
    lg d, [.ifElse .empty (cat [
      lg bMin, lg vLoc, lg d, c32 0, [.i32GtS, .ifElse (.val .i32) (c32 1) (c32 0), .i32Add], lg 68, [.i32Mul, .i32Add], ls 49,
      wrap (cat [extS (lg 49), extS (lg o), [.i64Sub], c64 12, [.i64Shl], extS (lg d), [.i64DivS]]), ls tmLoc,
      absI32 (wrap (cat [extS (lg 68), c64 12, [.i64Shl], extS (lg d), [.i64DivS]])) 49, ls tdLoc]) []] ]
  let onVoxelHit : Ops := cat [
    lg 57, c32 0, [.i32Eq, .ifElse (.val .i32) (c32 (-511)) (cat [lg 57, c32 1, [.i32Eq, .ifElse (.val .i32) (c32 511) (c32 0)]])], ls 49,
    lg 57, c32 2, [.i32Eq, .ifElse (.val .i32) (c32 (-511)) (cat [lg 57, c32 3, [.i32Eq, .ifElse (.val .i32) (c32 511) (c32 0)]])], ls 50,
    lg 57, c32 4, [.i32Eq, .ifElse (.val .i32) (c32 (-511)) (cat [lg 57, c32 5, [.i32Eq, .ifElse (.val .i32) (c32 511) (c32 0)]])], ls 51,
    lg 45, lg 46, [.i32Or], lg 47, [.i32Or, .ifElse (.val .i32)
      (cat [extS (cat [lg 49, lg 45, [.i32Add]]), extS (cat [lg 50, lg 46, [.i32Add]]), extS (cat [lg 51, lg 47, [.i32Add]]), [.call fnNorm]])
      (cat [lg 49, lg 50, lg 51, [.call fnPack]])], ls 19,
    lg 56, ls 16, lg 32, ls 17, lg 36, ls 18, lg 48, ls 20,
    lg 70, ls 21, lg 57, ls 22,
    lg 14, [.ifElse .empty blasWriteOut []], [.br 2] ]
  let ddaStep : Ops := cat [
    lg 58, lg 59, [.i32LeS], lg 58, lg 60, [.i32LeS, .i32And, .ifElse .empty (cat [
      maxI32 (lg 56) (lg 58) 49 50, ls 56, lg 58, lg 61, [.i32Add], ls 58,
      lg 53, lg 64, [.i32Add], ls 53, lg 64, c32 0, [.i32GtS, .ifElse (.val .i32) (c32 0) (c32 1)], ls 57]) (
      cat [lg 59, lg 60, [.i32LeS, .ifElse .empty (cat [
        maxI32 (lg 56) (lg 59) 49 50, ls 56, lg 59, lg 62, [.i32Add], ls 59,
        lg 54, lg 65, [.i32Add], ls 54, lg 65, c32 0, [.i32GtS, .ifElse (.val .i32) (c32 2) (c32 3)], ls 57]) (cat [
        maxI32 (lg 56) (lg 60) 49 50, ls 56, lg 60, lg 63, [.i32Add], ls 60,
        lg 55, lg 66, [.i32Add], ls 55, lg 66, c32 0, [.i32GtS, .ifElse (.val .i32) (c32 4) (c32 5)], ls 57])]])] ]
  let ddaLoop : Ops := cat [
    lg 67, c32 12, [.i32GeU, .brIf 1],
    lg 53, c32 0, [.i32LtS], lg 53, c32 3, [.i32GtS, .i32Or],
    lg 54, c32 0, [.i32LtS, .i32Or], lg 54, c32 3, [.i32GtS, .i32Or],
    lg 55, c32 0, [.i32LtS, .i32Or], lg 55, c32 3, [.i32GtS, .i32Or],
    lg 56, lg 16, [.i32GeS, .i32Or, .brIf 1],
    lg 53, c32 1, [.i32And],
    lg 54, c32 1, [.i32And], c32 1, [.i32Shl, .i32Or],
    lg 55, c32 1, [.i32And], c32 2, [.i32Shl, .i32Or],
    lg 53, c32 2, [.i32And], c32 2, [.i32Shl, .i32Or],
    lg 54, c32 2, [.i32And], c32 3, [.i32Shl, .i32Or],
    lg 55, c32 2, [.i32And], c32 4, [.i32Shl, .i32Or], ls 70,
    lg 70, c32 32, [.i32LtU, .ifElse (.val .i32)
      (cat [lg 42, lg 70, [.i32ShrU], c32 1, [.i32And]])
      (cat [lg 43, lg 70, c32 32, [.i32Sub, .i32ShrU], c32 1, [.i32And]]),
      .ifElse .empty onVoxelHit []],
    ddaStep, lg 67, c32 1, [.i32Add], ls 67, [.br 0] ]
  let insideSlab : Ops := cat [
    lg 15, [.i32Load 2 0], ls 56,
    clampI32 (wrap (cat [extS (cat [lg 6, wrap (cat [extS (lg 9), extS (lg 56), [.i64Mul], c64 12, [.i64ShrS]]), [.i32Add]]), extS (lg 38), [.i64Sub], extS (lg 68), [.i64DivS]])) (c32 0) (c32 3) 49, ls 53,
    clampI32 (wrap (cat [extS (cat [lg 7, wrap (cat [extS (lg 10), extS (lg 56), [.i64Mul], c64 12, [.i64ShrS]]), [.i32Add]]), extS (lg 39), [.i64Sub], extS (lg 68), [.i64DivS]])) (c32 0) (c32 3) 49, ls 54,
    clampI32 (wrap (cat [extS (cat [lg 8, wrap (cat [extS (lg 11), extS (lg 56), [.i64Mul], c64 12, [.i64ShrS]]), [.i32Add]]), extS (lg 40), [.i64Sub], extS (lg 68), [.i64DivS]])) (c32 0) (c32 3) 49, ls 55,
    axisT0 6 9 38 71, axisT0 7 10 39 72, axisT0 8 11 40 73,
    lg 72, lg 73, [.i32GeS, .ifElse (.val .i32)
      (cat [lg 10, c32 0, [.i32LtS, .ifElse (.val .i32) (c32 3) (c32 2)]])
      (cat [lg 11, c32 0, [.i32LtS, .ifElse (.val .i32) (c32 5) (c32 4)]])], ls 57,
    lg 71, lg 72, [.i32GeS], lg 71, lg 73, [.i32GeS, .i32And, .ifElse .empty (cat [
      lg 9, c32 0, [.i32LtS, .ifElse (.val .i32) (c32 1) (c32 0)], ls 57]) []],
    axisInit 6 9 38 53 64 58 61, axisInit 7 10 39 54 65 59 62, axisInit 8 11 40 55 66 60 63,
    c32 0, ls 67, [.block .empty [.loop .empty ddaLoop]] ]
  cat [
    maxI32 (c32 1) (lg 41) 49 50, ls 68, lg 68, c32 4, [.i32Mul], ls 69,
    lg 6, lg 7, lg 8, lg 9, lg 10, lg 11,
    lg 38, lg 39, lg 40,
    lg 38, lg 69, [.i32Add], lg 39, lg 69, [.i32Add], lg 40, lg 69, [.i32Add],
    lg 12, lg 16, c32 1, [.i32Sub], lg 15, [.call fnSlab, .ifElse .empty insideSlab []] ]

private def fnBvhTraceBlas (fnRd fnSlab fnSphere fnIsqrt fnPack fnNorm : Nat) : FuncDef :=
  let rdWord (off : Ops) : Ops := cat [lg 0, lg 1, off, [.call fnRd]]
  let primLoop : Ops := cat [
    lg 31, lg 30, [.i32GeU, .brIf 1],
    lg 29, lg 31, [.i32Add], ls 32,
    lg 3, lg 32, c32 12, [.i32Mul, .i32Add], ls 33,
    lg 33, c32 12, [.i32Add], lg 1, [.i32GtU, .brIf 1],
    rdWord (lg 33), ls 34,
    lg 34, c32 3, [.i32And], ls 35,
    lg 34, c32 16, [.i32ShrU], c32 65535, [.i32And], ls 37,
    lg 34, c32 2, [.i32ShrU], c32 16383, [.i32And], lg 37, c32 16, [.i32Shl, .i32Or], ls 36,
    rdWord (cat [lg 33, c32 1, [.i32Add]]), ls 38, rdWord (cat [lg 33, c32 2, [.i32Add]]), ls 39,
    rdWord (cat [lg 33, c32 3, [.i32Add]]), ls 40, rdWord (cat [lg 33, c32 4, [.i32Add]]), ls 41,
    rdWord (cat [lg 33, c32 5, [.i32Add]]), ls 42, rdWord (cat [lg 33, c32 6, [.i32Add]]), ls 43,
    rdWord (cat [lg 33, c32 7, [.i32Add]]), ls 44, rdWord (cat [lg 33, c32 8, [.i32Add]]), ls 45,
    rdWord (cat [lg 33, c32 9, [.i32Add]]), ls 46, rdWord (cat [lg 33, c32 10, [.i32Add]]), ls 47,
    rdWord (cat [lg 33, c32 11, [.i32Add]]), ls 48,
    lg 35, [.i32Eqz], lg 35, c32 3, [.i32Eq, .i32Or, .ifElse .empty (blasTriBlock fnRd fnPack fnNorm) [
      .localGet 35, .i32Const 1, .i32Eq, .ifElse .empty (blasCapBlock fnSphere fnIsqrt fnNorm) [
        .localGet 35, .i32Const 2, .i32Eq, .ifElse .empty (blasBrickBlock fnSlab fnPack fnNorm) []]]],
    lg 31, c32 1, [.i32Add], ls 31, [.br 0] ]
  let outerLoop : Ops := cat [
    lg 24, c32 1024, [.i32GeU, .brIf 1],
    lg 23, c32 0, [.i32LtS], lg 23, lg 4, [.i32GeU, .i32Or, .brIf 1],
    lg 2, lg 23, c32 3, [.i32Shl, .i32Add], ls 25,
    rdWord (cat [lg 25, c32 6, [.i32Add]]), ls 26,
    rdWord (cat [lg 25, c32 7, [.i32Add]]), ls 27,
    lg 6, lg 7, lg 8, lg 9, lg 10, lg 11,
    rdWord (lg 25), rdWord (cat [lg 25, c32 1, [.i32Add]]), rdWord (cat [lg 25, c32 2, [.i32Add]]),
    rdWord (cat [lg 25, c32 3, [.i32Add]]), rdWord (cat [lg 25, c32 4, [.i32Add]]), rdWord (cat [lg 25, c32 5, [.i32Add]]),
    lg 12, lg 16, c32 1, [.i32Sub], lg 15, [.call fnSlab, .i32Eqz,
      .ifElse .empty (cat [lg 26, ls 23, lg 24, c32 1, [.i32Add], ls 24, [.br 1]]) []],
    lg 27, c32 0, [.i32GeS,
      .ifElse .empty (cat [lg 23, c32 1, [.i32Add], ls 23, lg 24, c32 1, [.i32Add], ls 24, [.br 1]]) []],
    lg 27, c32 (-1), [.i32Xor], ls 28,
    lg 28, c32 4194303, [.i32And], ls 29,
    lg 28, c32 22, [.i32ShrU], c32 255, [.i32And], c32 1, [.i32Add], ls 30,
    c32 0, ls 31, [.block .empty [.loop .empty primLoop]],
    lg 26, ls 23, lg 24, c32 1, [.i32Add], ls 24, [.br 0] ]
  { sig := { params := List.replicate 16 .i32, results := [.i32] }
    locals := List.replicate 60 .i32 ++ List.replicate 38 .i64 ++ List.replicate 14 .i32
    body := cat [
      c32 0, ls 114, c32 0, ls 115,
      rdWord (c32 0), c32 1463965234, [.i32Eq, .ifElse .empty (cat [
        maxI32 (c32 0) (rdWord (c32 8)) 49 50, ls 114,
        maxI32 (c32 0) (rdWord (c32 9)) 49 50, ls 115]) []],
      lg 13, ls 16, c32 (-1), ls 17, c32 0, ls 18, c32 0, ls 19,
      c32 0, ls 20, c32 0, ls 21, c32 0, ls 22, lg 5, ls 23, c32 0, ls 24,
      [.block .empty [.loop .empty outerLoop]], blasWriteOut, c32 (-1) ] }

/-- Build `bvh_trace_bank(base_bytes, card, ox,oy,oz, dx,dy,dz, t_max, is_shadow, out_ptr) -> i32`
    supporting both direct BLAS (`inst_count == 0`) and 2-level TLAS->BLAS (`inst_count > 0`). -/
private def fnBvhTraceBank (fnRd fnSlab fnBlas fnNorm : Nat) : FuncDef :=
  let rdWord (off : Ops) : Ops := cat [lg 0, lg 1, off, [.call fnRd]]
  let retMiss : Ops := cat [
    lg 10, c32 (-1), [.i32Store 2 0], lg 10, c32 (-1), [.i32Store 2 4],
    lg 10, c32 0, [.i32Store 2 8], lg 10, c32 0, [.i32Store 2 12],
    lg 10, c32 0, [.i32Store 2 16], lg 10, c32 0, [.i32Store 2 20],
    lg 10, c32 0, [.i32Store 2 24], lg 10, c32 0, [.i32Store 2 28], c32 (-1), [.ret] ]
  let flushBest : Ops := cat [
    lg 10, lg 52, [.i32Store 2 0], lg 10, lg 53, [.i32Store 2 4],
    lg 10, lg 54, [.i32Store 2 8], lg 10, lg 55, [.i32Store 2 12],
    lg 10, lg 56, [.i32Store 2 16], lg 10, lg 57, [.i32Store 2 20],
    lg 10, lg 58, [.i32Store 2 24], lg 10, lg 59, [.i32Store 2 28], lg 52, [.ret] ]
  let mulRowShr12 (m0 m1 m2 vx vy vz : Nat) : Ops :=
    wrap (cat [extS (lg m0), extS (lg vx), [.i64Mul],
               extS (lg m1), extS (lg vy), [.i64Mul, .i64Add],
               extS (lg m2), extS (lg vz), [.i64Mul, .i64Add], c64 12, [.i64ShrS]])
  let mulCol64 (m0 m1 m2 vx vy vz : Nat) : Ops := cat [
    extS (lg m0), extS (lg vx), [.i64Mul],
    extS (lg m1), extS (lg vy), [.i64Mul, .i64Add],
    extS (lg m2), extS (lg vz), [.i64Mul, .i64Add] ]
  let instHit : Ops := cat [
    lg 61, ls 17,
    lg 60, [.i32Load 2 16], ls 62,
    lg 62, c32 1023, [.i32And], c32 512, [.i32Sub], ls 63,
    lg 62, c32 10, [.i32ShrU], c32 1023, [.i32And], c32 512, [.i32Sub], ls 64,
    lg 62, c32 20, [.i32ShrU], c32 1023, [.i32And], c32 512, [.i32Sub], ls 65,
    mulCol64 34 37 40 63 64 65, mulCol64 35 38 41 63 64 65, mulCol64 36 39 42 63 64 65,
    [.call fnNorm], ls 56,
    lg 60, [.i32Load 2 12], ls 66,
    lg 30, [.ifElse .empty (cat [lg 66, c32 (-16384), [.i32And], lg 30, [.i32Or], ls 66]) []],
    lg 60, [.i32Load 2 0], ls 52, lg 60, [.i32Load 2 4], ls 53,
    lg 27, ls 54, lg 66, ls 55,
    lg 60, [.i32Load 2 20], ls 57, lg 60, [.i32Load 2 24], ls 58, lg 60, [.i32Load 2 28], ls 59,
    lg 9, [.ifElse .empty flushBest []] ]
  let instLoop : Ops := cat [
    lg 26, lg 25, [.i32GeU, .brIf 1],
    lg 24, lg 26, [.i32Add], ls 27,
    lg 27, lg 15, [.i32GeU, .brIf 1],
    lg 14, lg 27, c32 4, [.i32Shl, .i32Add], ls 28,
    lg 28, c32 16, [.i32Add], lg 1, [.i32GtU, .brIf 1],
    rdWord (lg 28), ls 29,
    rdWord (cat [lg 28, c32 1, [.i32Add]]), c32 16, [.i32ShrU], c32 16383, [.i32And], ls 30,
    rdWord (cat [lg 28, c32 2, [.i32Add]]), ls 31, rdWord (cat [lg 28, c32 3, [.i32Add]]), ls 32,
    rdWord (cat [lg 28, c32 4, [.i32Add]]), ls 33, rdWord (cat [lg 28, c32 5, [.i32Add]]), ls 34,
    rdWord (cat [lg 28, c32 6, [.i32Add]]), ls 35, rdWord (cat [lg 28, c32 7, [.i32Add]]), ls 36,
    rdWord (cat [lg 28, c32 8, [.i32Add]]), ls 37, rdWord (cat [lg 28, c32 9, [.i32Add]]), ls 38,
    rdWord (cat [lg 28, c32 10, [.i32Add]]), ls 39, rdWord (cat [lg 28, c32 11, [.i32Add]]), ls 40,
    rdWord (cat [lg 28, c32 12, [.i32Add]]), ls 41, rdWord (cat [lg 28, c32 13, [.i32Add]]), ls 42,
    lg 2, lg 31, [.i32Sub], ls 43, lg 3, lg 32, [.i32Sub], ls 44, lg 4, lg 33, [.i32Sub], ls 45,
    mulRowShr12 34 35 36 43 44 45, ls 46, mulRowShr12 37 38 39 43 44 45, ls 47, mulRowShr12 40 41 42 43 44 45, ls 48,
    mulRowShr12 34 35 36 5 6 7, ls 49, mulRowShr12 37 38 39 5 6 7, ls 50, mulRowShr12 40 41 42 5 6 7, ls 51,
    lg 0, lg 1, lg 12, lg 13, lg 11, lg 29,
    lg 46, lg 47, lg 48, lg 49, lg 50, lg 51, lg 16, lg 17, lg 9, lg 60, [.call fnBlas], ls 61,
    lg 61, c32 0, [.i32GeS], lg 61, lg 17, [.i32LtS, .i32And, .ifElse .empty instHit []],
    lg 26, c32 1, [.i32Add], ls 26, [.br 0] ]
  let directLeaf : Ops := cat [
    lg 0, lg 1, lg 12, lg 13, lg 11, lg 18,
    lg 2, lg 3, lg 4, lg 5, lg 6, lg 7, lg 16, lg 17, lg 9, lg 60, [.call fnBlas], ls 61,
    lg 61, c32 0, [.i32GeS], lg 61, lg 17, [.i32LtS, .i32And, .ifElse .empty (cat [
      lg 61, ls 17,
      lg 60, [.i32Load 2 0], ls 52, lg 60, [.i32Load 2 4], ls 53,
      lg 60, [.i32Load 2 8], ls 54, lg 60, [.i32Load 2 12], ls 55,
      lg 60, [.i32Load 2 16], ls 56, lg 60, [.i32Load 2 20], ls 57,
      lg 60, [.i32Load 2 24], ls 58, lg 60, [.i32Load 2 28], ls 59,
      lg 9, [.ifElse .empty flushBest []]]) []],
    lg 21, ls 18, lg 19, c32 1, [.i32Add], ls 19, [.br 1] ]
  let tlasLoop : Ops := cat [
    lg 19, c32 1024, [.i32GeU, .brIf 1],
    lg 18, c32 0, [.i32LtS], lg 18, lg 11, [.i32GeU, .i32Or, .brIf 1],
    lg 12, lg 18, c32 3, [.i32Shl, .i32Add], ls 20,
    rdWord (cat [lg 20, c32 6, [.i32Add]]), ls 21,
    rdWord (cat [lg 20, c32 7, [.i32Add]]), ls 22,
    lg 2, lg 3, lg 4, lg 5, lg 6, lg 7,
    rdWord (lg 20), rdWord (cat [lg 20, c32 1, [.i32Add]]), rdWord (cat [lg 20, c32 2, [.i32Add]]),
    rdWord (cat [lg 20, c32 3, [.i32Add]]), rdWord (cat [lg 20, c32 4, [.i32Add]]), rdWord (cat [lg 20, c32 5, [.i32Add]]),
    lg 16, lg 17, c32 1, [.i32Sub], lg 60, [.call fnSlab, .i32Eqz,
      .ifElse .empty (cat [lg 21, ls 18, lg 19, c32 1, [.i32Add], ls 19, [.br 1]]) []],
    lg 22, c32 0, [.i32GeS,
      .ifElse .empty (cat [lg 18, c32 1, [.i32Add], ls 18, lg 19, c32 1, [.i32Add], ls 19, [.br 1]]) []],
    lg 22, c32 (-1), [.i32Xor], ls 23,
    lg 23, c32 4194303, [.i32And], ls 24,
    lg 23, c32 22, [.i32ShrU], c32 255, [.i32And], c32 1, [.i32Add], ls 25,
    lg 23, c32 1073741824, [.i32And, .i32Eqz, .ifElse .empty directLeaf []],
    c32 0, ls 26, [.block .empty [.loop .empty instLoop]],
    lg 21, ls 18, lg 19, c32 1, [.i32Add], ls 19, [.br 0] ]
  { sig := { params := List.replicate 11 .i32, results := [.i32] }
    locals := List.replicate 61 .i32
    body := cat [
      lg 9, c32 1, [.i32ShrU], ls 67,
      lg 9, c32 1, [.i32And], ls 9,
      lg 1, c32 8, [.i32LtU], lg 8, c32 0, [.i32LeS, .i32Or],
      lg 5, lg 6, [.i32Or], lg 7, [.i32Or, .i32Eqz, .i32Or, .ifElse .empty retMiss []],
      rdWord (c32 0), ls 68,
      lg 68, c32 1463965234, [.i32Eq], ls 69,
      lg 68, c32 1463965233, [.i32Ne], lg 69, [.i32Eqz, .i32And, .ifElse .empty retMiss []],
      lg 69, lg 1, c32 12, [.i32LtU, .i32And, .ifElse .empty retMiss []],
      lg 69, [.ifElse (.val .i32) (c32 12) (c32 8)], ls 70,
      maxI32 (c32 0) (rdWord (c32 2)) 61 62, ls 11,
      maxI32 (c32 0) (rdWord (c32 4)) 61 62, ls 12,
      maxI32 (c32 0) (rdWord (c32 5)) 61 62, ls 13,
      maxI32 (c32 0) (rdWord (c32 6)) 61 62, ls 14,
      maxI32 (c32 0) (rdWord (c32 7)) 61 62, ls 15,
      c32 (-1), ls 71,
      lg 69, [.ifElse .empty (cat [
        lg 67, [.i32Eqz, .ifElse .empty (cat [rdWord (c32 10), ls 71]) [
          .localGet 67, .i32Const 1, .i32Eq, .ifElse .empty (cat [rdWord (c32 11), ls 71]) []]]])
        (cat [lg 67, [.i32Eqz, .ifElse .empty (cat [c32 0, ls 71]) []]])],
      lg 11, [.i32Eqz], lg 12, lg 70, [.i32LtU, .i32Or],
      lg 12, lg 11, c32 3, [.i32Shl, .i32Add], lg 1, [.i32GtU, .i32Or],
      lg 71, c32 0, [.i32LtS, .i32Or], lg 71, lg 11, [.i32GeU, .i32Or, .ifElse .empty retMiss []],
      lg 9, [.ifElse (.val .i32) (c32 2) (c32 1)], ls 16,
      lg 8, c32 1, [.i32Add], ls 17,
      lg 15, [.i32Eqz, .ifElse .empty (cat [
        lg 0, lg 1, lg 12, lg 13, lg 11, lg 71,
        lg 2, lg 3, lg 4, lg 5, lg 6, lg 7, lg 16, lg 17, lg 9, lg 10, [.call fnBlas, .ret]]) []],
      lg 10, c32 32, [.i32Add], ls 60,
      c32 (-1), ls 52, c32 (-1), ls 53, c32 0, ls 54, c32 0, ls 55,
      c32 0, ls 56, c32 0, ls 57, c32 0, ls 58, c32 0, ls 59,
      lg 71, ls 18, c32 0, ls 19,
      [.block .empty [.loop .empty tlasLoop]], flushBest ] }

/-- Build `bvh_dispatch(bank, ox,oy,oz, dx,dy,dz, t_max, is_shadow, out_ptr) -> i32`
    routing `bank` across all verified `@world` `WBVH1`/`WBVH2` fields at `stateOffset + wordBase*4`. -/
private def fnBvhDispatch (stateOffset : Nat) (banks : List (Nat × Nat)) (fnBank : Nat) : FuncDef :=
  -- params 0..9: bank, ox,oy,oz, dx,dy,dz, t_max, is_shadow, out_ptr
  let cases := banks.zipIdx.flatMap fun ((baseWord, card), idx) =>
    lg 0 ++ c32 idx ++ [.i32Eq, .ifElse .empty (
      c32 (stateOffset + baseWord * 4) ++ c32 card ++
      lg 1 ++ lg 2 ++ lg 3 ++ lg 4 ++ lg 5 ++ lg 6 ++ lg 7 ++ lg 8 ++ lg 9 ++
      [.call fnBank, .ret]) []]
  let miss : Ops :=
    lg 9 ++ c32 (-1) ++ [.i32Store 2 0] ++ lg 9 ++ c32 (-1) ++ [.i32Store 2 4] ++
    lg 9 ++ c32 0 ++ [.i32Store 2 8] ++ lg 9 ++ c32 0 ++ [.i32Store 2 12] ++
    lg 9 ++ c32 0 ++ [.i32Store 2 16] ++ lg 9 ++ c32 0 ++ [.i32Store 2 20] ++
    lg 9 ++ c32 0 ++ [.i32Store 2 24] ++ lg 9 ++ c32 0 ++ [.i32Store 2 28] ++ c32 (-1)
  { sig := { params := List.replicate 10 .i32, results := [.i32] }
    locals := []
    body := cases ++ miss }

/-- Build `bvh_ext_dispatch(bank, ox,oy,oz, dx,dy,dz, t_max, is_shadow, out_ptr) -> i32`
    reading the external read-only `.wbvh2` buffer at `(global 10, global 11)`. -/
private def fnBvhExtDispatch (fnBank : Nat) : FuncDef :=
  let miss : Ops :=
    lg 9 ++ c32 (-1) ++ [.i32Store 2 0] ++ lg 9 ++ c32 (-1) ++ [.i32Store 2 4] ++
    lg 9 ++ c32 0 ++ [.i32Store 2 8] ++ lg 9 ++ c32 0 ++ [.i32Store 2 12] ++
    lg 9 ++ c32 0 ++ [.i32Store 2 16] ++ lg 9 ++ c32 0 ++ [.i32Store 2 20] ++
    lg 9 ++ c32 0 ++ [.i32Store 2 24] ++ lg 9 ++ c32 0 ++ [.i32Store 2 28] ++ c32 (-1)
  { sig := { params := List.replicate 10 .i32, results := [.i32] }
    locals := []
    body := cat [
      lg 0, c32 1, [.i32LeU, .globalGet 11, .i32Const 8, .i32GeU, .i32And, .ifElse .empty (cat [
        [.globalGet 10, .globalGet 11],
        lg 1, lg 2, lg 3, lg 4, lg 5, lg 6, lg 7,
        lg 8, c32 1, [.i32And], lg 0, c32 1, [.i32Shl, .i32Or],
        lg 9, [.call fnBank, .ret]]) []],
      miss ] }

/-- Build `asset_tex_load(idx: i32) -> i32` reading from `(global 12, global 13)`. -/
private def fnAssetTexLoad : FuncDef :=
  { sig := { params := [.i32], results := [.i32] }
    locals := []
    body := [
      .localGet 0, .globalGet 13, .i32GeU, .ifElse .empty [.i32Const 0, .ret] [],
      .globalGet 12, .localGet 0, .i32Const 2, .i32Shl, .i32Add, .i32Load 2 0 ] }

/-- Build `tex_bilerp_rgba(slot, plane, u_q12, v_q12: i32) -> i32` exact 0-LSB match to WGSL `w_tex_bilerp`. -/
private def fnTexBilerp (fnTexRd : Nat) : FuncDef :=
  -- params 0..3: slot, plane, u_q12, v_q12
  -- locals 4..27 (24 i32):
  --   4:len, 5:slots, 6:dim, 7:planes, 8:data_off, 9:area, 10:slot_base, 11:mask,
  --   12:fx, 13:fy, 14:x0, 15:x1, 16:wx, 17:y0, 18:y1, 19:wy,
  --   20:p00, 21:p10, 22:p01, 23:p11, 24:w00, 25:w10, 26:w01, 27:w11
  let rdTex (idx : Ops) : Ops := cat [idx, [.call fnTexRd]]
  let bilerpChan (shift : Nat) : Ops :=
    let ext (pLoc : Nat) : Ops :=
      if shift == 0 then cat [lg pLoc, c32 255, [.i32And]]
      else cat [lg pLoc, c32 shift, [.i32ShrU], c32 255, [.i32And]]
    cat [
      ext 20, lg 24, [.i32Mul],
      ext 21, lg 25, [.i32Mul, .i32Add],
      ext 22, lg 26, [.i32Mul, .i32Add],
      ext 23, lg 27, [.i32Mul, .i32Add],
      c32 32768, [.i32Add], c32 16, [.i32ShrU], c32 255, [.i32And] ]
  let sampleIdx (yLoc xLoc : Nat) : Ops :=
    cat [lg 10, lg yLoc, lg 6, [.i32Mul], lg xLoc, [.i32Add], lg 7, [.i32Mul, .i32Add], lg 1, [.i32Add]]
  { sig := { params := List.replicate 4 .i32, results := [.i32] }
    locals := List.replicate 24 .i32
    body := cat [
      [.globalGet 13], ls 4,
      lg 4, c32 8, [.i32LtU], rdTex (c32 0), c32 1464877617, [.i32Ne, .i32Or, .ifElse .empty (cat [c32 0, [.ret]]) []],
      rdTex (c32 2), ls 5, rdTex (c32 3), ls 6, rdTex (c32 4), ls 7, rdTex (c32 5), ls 8,
      lg 0, lg 5, [.i32GeU], lg 1, lg 7, [.i32GeU, .i32Or],
      lg 6, [.i32Eqz, .i32Or], lg 6, c32 4096, [.i32GtU, .i32Or],
      lg 7, c32 8, [.i32GtU, .i32Or],
      lg 6, lg 6, c32 1, [.i32Sub, .i32And, .i32Const 0, .i32Ne, .i32Or],
      lg 8, c32 8, [.i32LtU, .i32Or, .ifElse .empty (cat [c32 0, [.ret]]) []],
      lg 6, lg 6, [.i32Mul], ls 9,
      lg 8, lg 0, lg 9, [.i32Mul], lg 7, [.i32Mul, .i32Add], ls 10,
      lg 10, lg 9, lg 7, [.i32Mul, .i32Add], lg 4, [.i32GtU, .ifElse .empty (cat [c32 0, [.ret]]) []],
      lg 6, c32 1, [.i32Sub], ls 11,
      lg 2, c32 4095, [.i32And], lg 6, [.i32Mul], ls 12,
      lg 3, c32 4095, [.i32And], lg 6, [.i32Mul], ls 13,
      lg 12, c32 12, [.i32ShrU], lg 11, [.i32And], ls 14,
      lg 14, c32 1, [.i32Add], lg 11, [.i32And], ls 15,
      lg 12, c32 4, [.i32ShrU], c32 255, [.i32And], ls 16,
      lg 13, c32 12, [.i32ShrU], lg 11, [.i32And], ls 17,
      lg 17, c32 1, [.i32Add], lg 11, [.i32And], ls 18,
      lg 13, c32 4, [.i32ShrU], c32 255, [.i32And], ls 19,
      rdTex (sampleIdx 17 14), ls 20, rdTex (sampleIdx 17 15), ls 21,
      rdTex (sampleIdx 18 14), ls 22, rdTex (sampleIdx 18 15), ls 23,
      c32 256, lg 16, [.i32Sub], c32 256, lg 19, [.i32Sub, .i32Mul], ls 24,
      lg 16, c32 256, lg 19, [.i32Sub, .i32Mul], ls 25,
      c32 256, lg 16, [.i32Sub], lg 19, [.i32Mul], ls 26,
      lg 16, lg 19, [.i32Mul], ls 27,
      bilerpChan 0,
      bilerpChan 8, c32 8, [.i32Shl, .i32Or],
      bilerpChan 16, c32 16, [.i32Shl, .i32Or],
      bilerpChan 24, c32 24, [.i32Shl, .i32Or] ] }

/-- All 12 Wasm `WBVH1`/`WBVH2`/`WPBR1` runtime functions starting at function index `baseIdx`.
    Returns `(funcs, fnDispatchIdx)` where:
    - `baseIdx + 8`: `bvh_dispatch` (state-backed banks)
    - `baseIdx + 9`: `bvh_ext_dispatch` (external `.wbvh2`)
    - `baseIdx + 10`: `asset_tex_load` (external `.wpbr1` raw word)
    - `baseIdx + 11`: `tex_bilerp_rgba` (external `.wpbr1` 4-tap bilinear). -/
def wasmBvhFuncs (baseIdx stateOffset : Nat) (banks : List (Nat × Nat)) : List FuncDef × Nat :=
  let iIsqrt := baseIdx
  let iPack := baseIdx + 1
  let iNorm := baseIdx + 2
  let iRd := baseIdx + 3
  let iSlab := baseIdx + 4
  let iSphere := baseIdx + 5
  let iBlas := baseIdx + 6
  let iBank := baseIdx + 7
  let iDisp := baseIdx + 8
  let iTexRd := baseIdx + 10
  ([ fnIsqrt64,
     fnPackNQ9,
     fnNormalizeQ9 iIsqrt iPack,
     fnBvhRd,
     fnBvhSlab,
     fnBvhTestSphere iIsqrt iNorm,
     fnBvhTraceBlas iRd iSlab iSphere iIsqrt iPack iNorm,
     fnBvhTraceBank iRd iSlab iBlas iNorm,
     fnBvhDispatch stateOffset banks iBank,
     fnBvhExtDispatch iBank,
     fnAssetTexLoad,
     fnTexBilerp iTexRd ], iDisp)

end WrelaBackends.BvhCode
