//! Offline import of decoded material samples. JPEG decoding, byte layout
//! and receipts live here. The reduction rule and all use of the samples
//! belong to Wrela. Nothing in this module links to the display worker.
use crate::{
    optical_miner::{CompiledOracle, OfflineOracle, Ray, Sample, BINS},
    oracle::OracleWorker,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write as _, fs, path::Path};
use zune_jpeg::{zune_core::bytestream::ZCursor, JpegDecoder};

const CATALOG: &[u8] = include_bytes!("../../../cartridges/bench_v2/northlight_materials.json");
const QUADS: usize = 4096;
type Result<T> = std::result::Result<T, String>;

pub fn sha256_hex(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

fn hash(data: &[u8]) -> String {
    sha256_hex(data)
}

#[derive(Deserialize)]
struct Source {
    file: String,
    url: String,
    transfer: String,
    size: usize,
    sha256: String,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Material {
    asset: String,
    license: String,
    source: String,
    #[serde(rename = "dimensionsMM")]
    dimensions_mm: Vec<f64>,
    scale_kind: String,
    maps: BTreeMap<String, Source>,
}
#[derive(Deserialize)]
struct Catalog {
    version: u32,
    assets: BTreeMap<String, Value>,
}

impl Source {
    fn validate(&self, data: &[u8]) -> Result<()> {
        if self.size != data.len() || hash(data) != self.sha256 {
            return Err(format!(
                "{} disagrees with the reviewed byte count or SHA-256",
                self.file
            ));
        }
        Ok(())
    }
    fn decode(&self, dir: &Path, transfer: &str) -> Result<(usize, Vec<u8>)> {
        if !self
            .url
            .starts_with("https://dl.polyhaven.org/file/ph-assets/")
            || Path::new(&self.file).file_name() != Some(self.file.as_ref())
            || self.transfer != transfer
        {
            return Err(format!("unsupported map record: {}", self.file));
        }
        let data = fs::read(dir.join(&self.file)).map_err(|e| format!("{}: {e}", self.file))?;
        self.validate(&data)?;
        let mut decoder = JpegDecoder::new(ZCursor::new(&data));
        let decoded = decoder.decode().map_err(|e| e.to_string())?;
        let info = decoder.info().ok_or("no JPEG dimensions")?;
        let side = usize::from(info.width);
        if side != usize::from(info.height)
            || !side.is_power_of_two()
            || side < 64
            || decoded.len() != side * side * 3
        {
            return Err(format!(
                "{}: expected square RGB, got {}x{}, {} bytes",
                self.file,
                side,
                info.height,
                decoded.len()
            ));
        }
        Ok((side, decoded))
    }
}

fn lookup(key: &str) -> Result<Material> {
    let mut catalog: Catalog = serde_json::from_slice(CATALOG).map_err(|e| e.to_string())?;
    let material: Material =
        serde_json::from_value(catalog.assets.remove(key).ok_or("unknown scan")?)
            .map_err(|e| format!("incompatible scan {key}: {e}"))?;
    if catalog.version != 1
        || material.license != "CC0-1.0"
        || material.source != format!("https://polyhaven.com/a/{}", material.asset)
        || material.dimensions_mm.len() < 2
        || !material.dimensions_mm.iter().all(|d| *d > 0.0)
    {
        return Err("unreviewed source, license or scale".into());
    }
    Ok(material)
}

/// Offsets come from the checked cartridge manifest. Each array holds
/// exactly one four-byte value per lane. No state offset is inferred
/// from the order of declarations or copied from another compilation.
fn offset(manifest: &Value, name: &str) -> Result<usize> {
    let full = format!("field.{name}");
    let column = manifest["columns"]
        .as_array()
        .ok_or("missing ABI columns")?
        .iter()
        .find(|c| c["name"] == full)
        .ok_or_else(|| format!("missing {full}"))?;
    if column["seg"] != "state"
        || column["card"] != QUADS
        || column["bytes"] != 4 * QUADS
        || column["ty"] != "i32"
        || column["elemMult"] != 1
    {
        return Err(format!("wrong ABI for {full}"));
    }
    Ok(column["off"].as_u64().ok_or("missing offset")? as usize)
}

pub struct Reducer {
    oracle: CompiledOracle,
    inputs: [usize; 4],
    transfer: usize,
    result: usize,
}
impl Reducer {
    pub fn load(worker: &mut OracleWorker, source: &Path) -> Result<Self> {
        let oracle = CompiledOracle::load(worker, source)?;
        let schema: Value = serde_json::from_slice(oracle.instance.manifest()?.canonical())
            .map_err(|e| e.to_string())?;
        Ok(Self {
            oracle,
            inputs: [
                offset(&schema, "nw")?,
                offset(&schema, "ne")?,
                offset(&schema, "sw")?,
                offset(&schema, "se")?,
            ],
            transfer: offset(&schema, "transfer")?,
            result: offset(&schema, "reduced")?,
        })
    }

    /// Compact a raster by a factor of two. Transport full 2x2 groups,
    /// keeping row and channel order. Only the compiled cartridge chooses
    /// the result of each group, including for constant and empty maps.
    pub fn halve(&mut self, src: &[[u8; 4]], side: usize, srgb: bool) -> Result<Vec<[u8; 4]>> {
        if !(128..=8192).contains(&side) || !side.is_power_of_two() || src.len() != side * side {
            return Err("invalid source raster extent".into());
        }
        let mut out = vec![[0; 4]; src.len() / 4];
        let vm = &mut self.oracle.instance;
        for (page, dst) in out.chunks_exact_mut(QUADS).enumerate() {
            let state = vm.state_mut();
            state.copy_from_slice(&self.oracle.initial);
            for lane in 0..QUADS {
                state[self.transfer + 4 * lane] = u8::from(srgb);
                let idx = page * QUADS + lane;
                let p = (idx / (side / 2)) * 2 * side + (idx % (side / 2)) * 2;
                for (&slot, input) in self.inputs.iter().zip([p, p + 1, p + side, p + side + 1]) {
                    let start = slot + lane * 4;
                    state[start..start + 4].copy_from_slice(&src[input]);
                }
            }
            self.oracle.fuel += vm.step_v2(64_000_000)?;
            self.oracle.calls += 1;
            let bytes = &vm.state()[self.result..self.result + QUADS * 4];
            for (word, chunk) in dst.iter_mut().zip(bytes.chunks_exact(4)) {
                word.copy_from_slice(chunk);
            }
        }
        Ok(out)
    }

    pub fn import(&mut self, key: &str, dir: &Path, size: usize) -> Result<(String, Value)> {
        let mat = lookup(key)?;
        if size < 64 || !size.is_power_of_two() {
            return Err("expected power of two from 64".into());
        }
        let mut maps = BTreeMap::new();
        let mut side = 0;
        for (k, v) in &mat.maps {
            let (dim, data) = v.decode(dir, if k == "color" { "sRGB" } else { "linear" })?;
            if (side != 0 && side != dim) || dim < size {
                return Err(format!("incompatible size of {k}"));
            }
            side = dim;
            maps.insert(k.as_str(), data);
        }
        let mut module=format!("// Verified source data. See cartridges/bench_v2/northlight_materials.json ({key}).\nmodule ScanData {{\n  index Texel = fin({});\n",size*size);
        let mut planes = Vec::new();
        let before = self.oracle.calls;
        let start = self.oracle.fuel;
        let mut groups = vec![("base", "color", "rough"), ("detail", "normal", "height")];
        if maps.contains_key("alpha") {
            groups.push(("mask", "alpha", "alpha"));
        }
        for (field, first, last) in groups {
            let triple = maps.get(first).ok_or_else(|| format!("no {first}"))?;
            let scalar = maps.get(last).ok_or_else(|| format!("no {last}"))?;
            let mut data: Vec<_> = triple
                .chunks_exact(3)
                .zip(scalar.chunks_exact(3))
                .map(|(a, b)| [a[0], a[1], a[2], b[0]])
                .collect();
            let mut n = side;
            while n > size {
                data = self.halve(&data, n, first == "color")?;
                n /= 2;
            }
            let bytes = data.as_flattened();
            planes.push(json!({"field":field,"rgb":first,"a":last,"sha256":hash(bytes),"bytes":bytes.len()}));
            write!(module, "  field {field}[Texel] : i32 = packed(\"").unwrap();
            for b in bytes {
                write!(module, "{b:02x}").unwrap();
            }
            module.push_str("\") @world;\n");
        }
        module.push_str("}\n");
        let receipt = json!({"asset":mat.asset,"source":mat.source,"license":mat.license,"dimensionsMM":mat.dimensions_mm,
            "scaleKind":mat.scale_kind,"sourceSide":side,"side":size,"planes":planes,
            "sourceCatalogSha256":hash(CATALOG),"dataModuleSha256":hash(module.as_bytes()),
            "kernelSourceSha256":self.oracle.source_sha256,"kernelWasmSha256":self.oracle.module_sha256,
            "fuel":self.oracle.fuel-start,"calls":self.oracle.calls-before});
        Ok((module, receipt))
    }
}

/// Compact pure-integer SDF collision hull fitted from offline `.obj`/`.ply` photogrammetry
/// geometry (Phase 42 §5.2.0). Quantizes coordinates to integer `fix16` units (`scale_units_per_m`)
/// and records an explicit SHA-256 receipt of the source mesh bytes and fitted primitive bounds.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct IntegerSdfHull {
    pub center_fix16: [i32; 3],
    pub half_extents_fix16: [i32; 3],
    pub bounding_radius_fix16: i32,
    pub vertex_count: usize,
    pub max_radial_error_fix16: i32,
    pub source_sha256: String,
    pub hull_wrela_expr: String,
}

/// Parse finite 3D vertex coordinates (`v x y z`) from an ASCII `.obj` photogrammetry scan.
pub fn parse_obj_vertices(obj_bytes: &[u8]) -> Result<Vec<[f64; 3]>> {
    let text = std::str::from_utf8(obj_bytes).map_err(|e| format!("invalid UTF-8 .obj: {e}"))?;
    let mut verts = Vec::new();
    for (lineno, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("v ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() < 3 {
                return Err(format!(".obj line {}: expected 3 vertex coordinates", lineno + 1));
            }
            let mut v = [0.0f64; 3];
            for i in 0..3 {
                let n: f64 = parts[i]
                    .parse()
                    .map_err(|_| format!(".obj line {}: invalid float '{}'", lineno + 1, parts[i]))?;
                if !n.is_finite() {
                    return Err(format!(".obj line {}: non-finite vertex coordinate", lineno + 1));
                }
                v[i] = n;
            }
            verts.push(v);
        }
    }
    if verts.is_empty() {
        return Err(".obj contains zero vertices".into());
    }
    Ok(verts)
}

/// Parse finite 3D vertex coordinates from an ASCII `.ply` photogrammetry scan.
pub fn parse_ply_vertices(ply_bytes: &[u8]) -> Result<Vec<[f64; 3]>> {
    let text = std::str::from_utf8(ply_bytes).map_err(|e| format!("invalid UTF-8 .ply: {e}"))?;
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("ply") {
        return Err("missing 'ply' magic header".into());
    }
    let mut ascii_ok = false;
    let mut expected_verts: Option<usize> = None;
    let mut header_done = false;
    for line in &mut lines {
        let trimmed = line.trim();
        if trimmed == "format ascii 1.0" {
            ascii_ok = true;
        } else if let Some(rest) = trimmed.strip_prefix("element vertex ") {
            expected_verts = Some(
                rest.trim()
                    .parse::<usize>()
                    .map_err(|_| "invalid .ply vertex count".to_string())?,
            );
        } else if trimmed == "end_header" {
            header_done = true;
            break;
        }
    }
    if !ascii_ok || !header_done {
        return Err("only ASCII 1.0 .ply with end_header is supported".into());
    }
    let count = expected_verts.ok_or("missing .ply element vertex declaration")?;
    if count == 0 {
        return Err(".ply declares zero vertices".into());
    }
    let mut verts = Vec::with_capacity(count);
    for idx in 0..count {
        let line = lines
            .next()
            .ok_or_else(|| format!(".ply truncated at vertex {idx}/{count}"))?;
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 3 {
            return Err(format!(".ply vertex {idx}: expected x y z"));
        }
        let mut v = [0.0f64; 3];
        for i in 0..3 {
            let n: f64 = parts[i]
                .parse()
                .map_err(|_| format!(".ply vertex {idx}: invalid float '{}'", parts[i]))?;
            if !n.is_finite() {
                return Err(format!(".ply vertex {idx}: non-finite coordinate"));
            }
            v[i] = n;
        }
        verts.push(v);
    }
    Ok(verts)
}

/// Fit a conservative pure-integer `box(...) @ move(...)` SDF collision hull enclosing all
/// parsed scan vertices, returning quantized `fix16` bounds and a checked SHA-256 receipt.
pub fn fit_integer_sdf_hull(
    raw_bytes: &[u8],
    verts: &[[f64; 3]],
    scale_units_per_m: f64,
) -> Result<IntegerSdfHull> {
    if verts.is_empty() || !scale_units_per_m.is_finite() || scale_units_per_m <= 0.0 {
        return Err("invalid vertices or scale for SDF hull fit".into());
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for v in verts {
        for i in 0..3 {
            if !v[i].is_finite() {
                return Err("non-finite vertex in hull fit".into());
            }
            lo[i] = lo[i].min(v[i]);
            hi[i] = hi[i].max(v[i]);
        }
    }
    let mut center_fix16 = [0i32; 3];
    let mut half_extents_fix16 = [0i32; 3];
    for i in 0..3 {
        let lo_q = (lo[i] * scale_units_per_m).floor();
        let hi_q = (hi[i] * scale_units_per_m).ceil();
        if lo_q < -32768.0 || hi_q > 32767.0 {
            return Err("quantized hull exceeds fix16 range [-32768, 32767]".into());
        }
        let c = ((lo_q + hi_q) * 0.5).round() as i32;
        let he = ((hi_q - lo_q) * 0.5).ceil().max(1.0) as i32;
        center_fix16[i] = c;
        half_extents_fix16[i] = he;
    }
    let mut max_r2 = 0i64;
    let mut max_radial_err = 0i32;
    for v in verts {
        let mut dx_arr = [0i64; 3];
        for i in 0..3 {
            let q = (v[i] * scale_units_per_m).round() as i64;
            dx_arr[i] = (q - i64::from(center_fix16[i])).abs();
            // Signed box SDF excess outside the fitted hull (conservative => <= 0).
            let excess = (dx_arr[i] - i64::from(half_extents_fix16[i])).max(0) as i32;
            max_radial_err = max_radial_err.max(excess);
        }
        max_r2 = max_r2.max(dx_arr[0] * dx_arr[0] + dx_arr[1] * dx_arr[1] + dx_arr[2] * dx_arr[2]);
    }
    let bounding_radius_fix16 = (max_r2 as f64).sqrt().ceil() as i32;
    let hull_wrela_expr = format!(
        "box({}, {}, {}) @ move({}, {}, {})",
        half_extents_fix16[0],
        half_extents_fix16[1],
        half_extents_fix16[2],
        center_fix16[0],
        center_fix16[1],
        center_fix16[2]
    );
    Ok(IntegerSdfHull {
        center_fix16,
        half_extents_fix16,
        bounding_radius_fix16,
        vertex_count: verts.len(),
        max_radial_error_fix16: max_radial_err,
        source_sha256: hash(raw_bytes),
        hull_wrela_expr,
    })
}

/// Supported 3D photogrammetry mesh container formats (Phase 42 §5.2.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeshFormat {
    Glb,
    Obj,
    Ply,
}

/// Checked CC0 provenance record for an offline 3D photogrammetry scan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MeshProvenance {
    pub asset: String,
    pub license: String,
    pub source_url: String,
    pub dimensions_mm: [f64; 3],
    pub expected_size: usize,
    pub expected_sha256: String,
}

/// Fail-closed CC0 provenance and SHA-256 verification gate for 3D scan bytes.
pub fn verify_cc0_mesh_provenance(prov: &MeshProvenance, raw_bytes: &[u8]) -> Result<String> {
    if prov.asset.trim().is_empty() {
        return Err("missing asset identifier in CC0 provenance".into());
    }
    if prov.license != "CC0-1.0" {
        return Err(format!(
            "rejected non-CC0 license '{}' for asset '{}' (CC0-1.0 required)",
            prov.license, prov.asset
        ));
    }
    let allowed_source = prov.source_url.starts_with("https://polyhaven.com/")
        || prov.source_url.starts_with("https://dl.polyhaven.org/")
        || prov.source_url.starts_with("https://ambientcg.com/")
        || prov.source_url.starts_with("https://3d.si.edu/")
        || prov.source_url.starts_with("procedural://wrela/cc0/");
    if !allowed_source {
        return Err(format!(
            "untrusted CC0 scan source URL '{}' for asset '{}'",
            prov.source_url, prov.asset
        ));
    }
    if !prov
        .dimensions_mm
        .iter()
        .all(|d| d.is_finite() && *d > 0.0 && *d < 1.0e8)
    {
        return Err(format!(
            "invalid physical dimensions {:?} for asset '{}'",
            prov.dimensions_mm, prov.asset
        ));
    }
    if raw_bytes.len() != prov.expected_size {
        return Err(format!(
            "byte length mismatch for '{}': got {}, expected {}",
            prov.asset,
            raw_bytes.len(),
            prov.expected_size
        ));
    }
    let digest = hash(raw_bytes);
    if digest != prov.expected_sha256 {
        return Err(format!(
            "SHA-256 mismatch for '{}': got {digest}, expected {}",
            prov.asset, prov.expected_sha256
        ));
    }
    Ok(digest)
}

/// Validated 3D triangle mesh ingested from `.glb`, `.obj`, or `.ply`.
#[derive(Debug, Clone, Serialize)]
pub struct TriMesh3D {
    pub format: MeshFormat,
    pub positions: Vec<[f64; 3]>,
    pub normals: Vec<[f64; 3]>,
    pub uvs: Vec<[f64; 2]>,
    pub colors: Vec<[u8; 3]>,
    pub roughness: Vec<u8>,
    pub indices: Vec<[u32; 3]>,
    pub source_sha256: String,
}

impl TriMesh3D {
    pub fn vertex_count(&self) -> usize {
        self.positions.len()
    }
    pub fn triangle_count(&self) -> usize {
        self.indices.len()
    }
}

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if n2 > 1e-24 && n2.is_finite() {
        let inv = 1.0 / n2.sqrt();
        [v[0] * inv, v[1] * inv, v[2] * inv]
    } else {
        [0.0, 1.0, 0.0]
    }
}

fn compute_smooth_normals(positions: &[[f64; 3]], indices: &[[u32; 3]]) -> Vec<[f64; 3]> {
    let mut acc = vec![[0.0f64; 3]; positions.len()];
    for &[i0, i1, i2] in indices {
        let p0 = positions[i0 as usize];
        let p1 = positions[i1 as usize];
        let p2 = positions[i2 as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for &idx in &[i0, i1, i2] {
            let slot = &mut acc[idx as usize];
            slot[0] += n[0];
            slot[1] += n[1];
            slot[2] += n[2];
        }
    }
    acc.into_iter().map(normalize3).collect()
}

fn validate_mesh_arrays(
    format: MeshFormat,
    positions: Vec<[f64; 3]>,
    normals: Option<Vec<[f64; 3]>>,
    uvs: Option<Vec<[f64; 2]>>,
    colors: Option<Vec<[u8; 3]>>,
    roughness: Option<Vec<u8>>,
    indices: Vec<[u32; 3]>,
    raw_bytes: &[u8],
) -> Result<TriMesh3D> {
    if positions.is_empty() {
        return Err("3D mesh contains zero vertices".into());
    }
    if indices.is_empty() {
        return Err("3D mesh contains zero triangles".into());
    }
    for (vi, p) in positions.iter().enumerate() {
        if !p.iter().all(|c| c.is_finite()) {
            return Err(format!("non-finite position at vertex {vi}"));
        }
    }
    let vlen = positions.len();
    for (ti, &[a, b, c]) in indices.iter().enumerate() {
        if (a as usize) >= vlen || (b as usize) >= vlen || (c as usize) >= vlen {
            return Err(format!(
                "triangle {ti} index ({a}, {b}, {c}) out of bounds for {vlen} vertices"
            ));
        }
    }
    let normals = match normals {
        Some(ns) => {
            if ns.len() != vlen {
                return Err("normal count does not match vertex count".into());
            }
            let mut out = Vec::with_capacity(vlen);
            for (vi, n) in ns.into_iter().enumerate() {
                if !n.iter().all(|c| c.is_finite()) {
                    return Err(format!("non-finite normal at vertex {vi}"));
                }
                out.push(normalize3(n));
            }
            out
        }
        None => compute_smooth_normals(&positions, &indices),
    };
    let uvs = match uvs {
        Some(ts) => {
            if ts.len() != vlen {
                return Err("UV count does not match vertex count".into());
            }
            for (vi, uv) in ts.iter().enumerate() {
                if !uv.iter().all(|c| c.is_finite()) {
                    return Err(format!("non-finite UV at vertex {vi}"));
                }
            }
            ts
        }
        None => vec![[0.0, 0.0]; vlen],
    };
    let colors = match colors {
        Some(cs) => {
            if cs.len() != vlen {
                return Err("vertex color count does not match vertex count".into());
            }
            cs
        }
        None => vec![[136, 132, 124]; vlen],
    };
    let roughness = match roughness {
        Some(rs) => {
            if rs.len() != vlen {
                return Err("roughness count does not match vertex count".into());
            }
            rs
        }
        None => vec![200; vlen],
    };
    Ok(TriMesh3D {
        format,
        positions,
        normals,
        uvs,
        colors,
        roughness,
        indices,
        source_sha256: hash(raw_bytes),
    })
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("unexpected EOF reading u32 at byte {off}"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16> {
    let slice = bytes
        .get(off..off + 2)
        .ok_or_else(|| format!("unexpected EOF reading u16 at byte {off}"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_f32_le(bytes: &[u8], off: usize) -> Result<f32> {
    let slice = bytes
        .get(off..off + 4)
        .ok_or_else(|| format!("unexpected EOF reading f32 at byte {off}"))?;
    let val = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
    if !val.is_finite() {
        return Err(format!("non-finite f32 at byte {off}"));
    }
    Ok(val)
}

fn glb_accessor_slice<'a>(
    gltf: &Value,
    bin: &'a [u8],
    acc_idx: usize,
) -> Result<(&'a [u8], usize, u64, String, usize)> {
    let acc = gltf["accessors"]
        .as_array()
        .and_then(|a| a.get(acc_idx))
        .ok_or_else(|| format!(".glb missing accessor {acc_idx}"))?;
    let bv_idx = acc["bufferView"]
        .as_u64()
        .ok_or_else(|| format!(".glb accessor {acc_idx} missing bufferView"))?
        as usize;
    let bv = gltf["bufferViews"]
        .as_array()
        .and_then(|a| a.get(bv_idx))
        .ok_or_else(|| format!(".glb missing bufferView {bv_idx}"))?;
    let bv_off = bv.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let bv_len = bv["byteLength"]
        .as_u64()
        .ok_or_else(|| format!(".glb bufferView {bv_idx} missing byteLength"))?
        as usize;
    let acc_off = acc.get("byteOffset").and_then(Value::as_u64).unwrap_or(0) as usize;
    let count = acc["count"]
        .as_u64()
        .ok_or_else(|| format!(".glb accessor {acc_idx} missing count"))? as usize;
    let comp_ty = acc["componentType"]
        .as_u64()
        .ok_or_else(|| format!(".glb accessor {acc_idx} missing componentType"))?;
    let elem_ty = acc["type"]
        .as_str()
        .ok_or_else(|| format!(".glb accessor {acc_idx} missing type"))?
        .to_string();
    let comp_bytes = match comp_ty {
        5120 | 5121 => 1usize,
        5122 | 5123 => 2usize,
        5125 | 5126 => 4usize,
        other => return Err(format!(".glb unsupported componentType {other}")),
    };
    let num_comps = match elem_ty.as_str() {
        "SCALAR" => 1usize,
        "VEC2" => 2usize,
        "VEC3" => 3usize,
        "VEC4" => 4usize,
        other => return Err(format!(".glb unsupported accessor type '{other}'")),
    };
    let elem_size = comp_bytes * num_comps;
    let stride = bv
        .get("byteStride")
        .and_then(Value::as_u64)
        .map(|s| s as usize)
        .unwrap_or(elem_size);
    if stride < elem_size {
        return Err(format!(
            ".glb bufferView {bv_idx} byteStride {stride} < element size {elem_size}"
        ));
    }
    let start = bv_off
        .checked_add(acc_off)
        .ok_or(".glb buffer offset overflow")?;
    let bv_end = bv_off
        .checked_add(bv_len)
        .ok_or(".glb bufferView end overflow")?;
    if bv_end > bin.len() {
        return Err(format!(
            ".glb bufferView {bv_idx} exceeds BIN chunk ({bv_end} > {})",
            bin.len()
        ));
    }
    let needed = if count == 0 {
        0
    } else {
        (count - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(elem_size))
            .ok_or(".glb accessor byte span overflow")?
    };
    let end = start
        .checked_add(needed)
        .ok_or(".glb accessor end overflow")?;
    if end > bv_end {
        return Err(format!(
            ".glb accessor {acc_idx} exceeds bufferView {bv_idx} ({end} > {bv_end})"
        ));
    }
    Ok((&bin[start..end], count, comp_ty, elem_ty, stride))
}

/// Parse a genuine binary glTF 2.0 (`.glb`) 3D triangle mesh with zero external dependencies.
/// Rejects malformed magic/version, truncated chunks, non-finite coordinates, and OOB indices.
pub fn parse_glb_mesh(bytes: &[u8]) -> Result<TriMesh3D> {
    if bytes.len() < 20 {
        return Err(".glb too short for glTF 2.0 header".into());
    }
    if &bytes[0..4] != b"glTF" {
        return Err("invalid .glb magic (expected 'glTF')".into());
    }
    let version = read_u32_le(bytes, 4)?;
    if version != 2 {
        return Err(format!("unsupported .glb version {version} (expected 2)"));
    }
    let total_len = read_u32_le(bytes, 8)? as usize;
    if total_len != bytes.len() {
        return Err(format!(
            ".glb declared length {total_len} != actual {} bytes",
            bytes.len()
        ));
    }
    let mut offset = 12usize;
    let mut json_chunk: Option<&[u8]> = None;
    let mut bin_chunk: Option<&[u8]> = None;
    while offset < total_len {
        if offset + 8 > total_len {
            return Err(".glb truncated chunk header".into());
        }
        let chunk_len = read_u32_le(bytes, offset)? as usize;
        let chunk_ty = read_u32_le(bytes, offset + 4)?;
        offset += 8;
        if offset + chunk_len > total_len {
            return Err(format!(
                ".glb chunk length {chunk_len} exceeds container at offset {offset}"
            ));
        }
        let data = &bytes[offset..offset + chunk_len];
        offset += chunk_len;
        match chunk_ty {
            0x4E4F_534A => {
                if json_chunk.is_some() {
                    return Err(".glb contains duplicate JSON chunk".into());
                }
                json_chunk = Some(data);
            }
            0x004E_4942 => {
                if bin_chunk.is_some() {
                    return Err(".glb contains duplicate BIN chunk".into());
                }
                bin_chunk = Some(data);
            }
            _ => {}
        }
    }
    let json_bytes = json_chunk.ok_or(".glb missing JSON chunk")?;
    let bin = bin_chunk.ok_or(".glb missing BIN chunk")?;
    let gltf: Value =
        serde_json::from_slice(json_bytes).map_err(|e| format!("corrupt .glb JSON chunk: {e}"))?;
    let meshes = gltf["meshes"]
        .as_array()
        .ok_or(".glb JSON missing meshes array")?;
    if meshes.is_empty() {
        return Err(".glb declares zero meshes".into());
    }

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut colors = Vec::new();
    let mut roughness = Vec::new();
    let mut indices = Vec::new();
    let mut has_all_normals = true;

    for mesh in meshes {
        let prims = mesh["primitives"]
            .as_array()
            .ok_or(".glb mesh missing primitives array")?;
        for prim in prims {
            let mode = prim.get("mode").and_then(Value::as_u64).unwrap_or(4);
            if mode != 4 {
                return Err(format!(
                    ".glb unsupported primitive topology mode {mode} (only TRIANGLES=4 supported)"
                ));
            }
            let attrs = prim["attributes"]
                .as_object()
                .ok_or(".glb primitive missing attributes")?;
            let pos_acc = attrs
                .get("POSITION")
                .and_then(Value::as_u64)
                .ok_or(".glb primitive missing POSITION attribute")?
                as usize;
            let (pos_buf, vcount, comp_ty, elem_ty, stride) =
                glb_accessor_slice(&gltf, bin, pos_acc)?;
            if comp_ty != 5126 || elem_ty != "VEC3" || vcount == 0 {
                return Err(".glb POSITION must be non-empty VEC3 f32".into());
            }
            let base_v = positions.len() as u32;
            for i in 0..vcount {
                let off = i * stride;
                positions.push([
                    f64::from(read_f32_le(pos_buf, off)?),
                    f64::from(read_f32_le(pos_buf, off + 4)?),
                    f64::from(read_f32_le(pos_buf, off + 8)?),
                ]);
            }

            if let Some(norm_acc) = attrs.get("NORMAL").and_then(Value::as_u64) {
                let (nbuf, ncount, nty, nkind, nstride) =
                    glb_accessor_slice(&gltf, bin, norm_acc as usize)?;
                if nty != 5126 || nkind != "VEC3" || ncount != vcount {
                    return Err(".glb NORMAL must match POSITION count as VEC3 f32".into());
                }
                for i in 0..vcount {
                    let off = i * nstride;
                    normals.push(normalize3([
                        f64::from(read_f32_le(nbuf, off)?),
                        f64::from(read_f32_le(nbuf, off + 4)?),
                        f64::from(read_f32_le(nbuf, off + 8)?),
                    ]));
                }
            } else {
                has_all_normals = false;
            }

            if let Some(uv_acc) = attrs.get("TEXCOORD_0").and_then(Value::as_u64) {
                let (tbuf, tcount, tty, tkind, tstride) =
                    glb_accessor_slice(&gltf, bin, uv_acc as usize)?;
                if tty != 5126 || tkind != "VEC2" || tcount != vcount {
                    return Err(".glb TEXCOORD_0 must match POSITION count as VEC2 f32".into());
                }
                for i in 0..vcount {
                    let off = i * tstride;
                    uvs.push([
                        f64::from(read_f32_le(tbuf, off)?),
                        f64::from(read_f32_le(tbuf, off + 4)?),
                    ]);
                }
            } else {
                uvs.extend(std::iter::repeat([0.0, 0.0]).take(vcount));
            }

            let (mat_rgb, mat_rough) = prim
                .get("material")
                .and_then(Value::as_u64)
                .and_then(|midx| gltf["materials"].as_array()?.get(midx as usize))
                .map(|mat| {
                    let pbr = &mat["pbrMetallicRoughness"];
                    let rgb = pbr["baseColorFactor"]
                        .as_array()
                        .filter(|a| a.len() >= 3)
                        .map(|a| {
                            [
                                (a[0].as_f64().unwrap_or(0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                                (a[1].as_f64().unwrap_or(0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                                (a[2].as_f64().unwrap_or(0.5).clamp(0.0, 1.0) * 255.0).round() as u8,
                            ]
                        })
                        .unwrap_or([136, 132, 124]);
                    let rough = (pbr["roughnessFactor"]
                        .as_f64()
                        .unwrap_or(0.78)
                        .clamp(0.0, 1.0)
                        * 255.0)
                        .round() as u8;
                    (rgb, rough)
                })
                .unwrap_or(([136, 132, 124], 200));

            if let Some(col_acc) = attrs.get("COLOR_0").and_then(Value::as_u64) {
                let (cbuf, ccount, cty, ckind, cstride) =
                    glb_accessor_slice(&gltf, bin, col_acc as usize)?;
                if ccount != vcount || (ckind != "VEC3" && ckind != "VEC4") {
                    return Err(".glb COLOR_0 must match POSITION count as VEC3/VEC4".into());
                }
                for i in 0..vcount {
                    let off = i * cstride;
                    let rgb = match cty {
                        5121 => [cbuf[off], cbuf[off + 1], cbuf[off + 2]],
                        5123 => [
                            (read_u16_le(cbuf, off)? >> 8) as u8,
                            (read_u16_le(cbuf, off + 2)? >> 8) as u8,
                            (read_u16_le(cbuf, off + 4)? >> 8) as u8,
                        ],
                        5126 => [
                            (read_f32_le(cbuf, off)?.clamp(0.0, 1.0) * 255.0).round() as u8,
                            (read_f32_le(cbuf, off + 4)?.clamp(0.0, 1.0) * 255.0).round() as u8,
                            (read_f32_le(cbuf, off + 8)?.clamp(0.0, 1.0) * 255.0).round() as u8,
                        ],
                        other => return Err(format!(".glb unsupported COLOR_0 componentType {other}")),
                    };
                    colors.push(rgb);
                }
            } else {
                colors.extend(std::iter::repeat(mat_rgb).take(vcount));
            }
            roughness.extend(std::iter::repeat(mat_rough).take(vcount));

            if let Some(idx_acc) = prim.get("indices").and_then(Value::as_u64) {
                let (ibuf, icount, ity, ikind, istride) =
                    glb_accessor_slice(&gltf, bin, idx_acc as usize)?;
                if ikind != "SCALAR" || icount < 3 || icount % 3 != 0 {
                    return Err(".glb indices must be SCALAR multiple of 3".into());
                }
                let mut raw_idx = Vec::with_capacity(icount);
                for i in 0..icount {
                    let off = i * istride;
                    let v = match ity {
                        5121 => u32::from(ibuf[off]),
                        5123 => u32::from(read_u16_le(ibuf, off)?),
                        5125 => read_u32_le(ibuf, off)?,
                        other => return Err(format!(".glb unsupported index componentType {other}")),
                    };
                    if v as usize >= vcount {
                        return Err(format!(".glb index {v} out of range 0..{vcount}"));
                    }
                    raw_idx.push(base_v + v);
                }
                for tri in raw_idx.chunks_exact(3) {
                    indices.push([tri[0], tri[1], tri[2]]);
                }
            } else {
                if vcount % 3 != 0 {
                    return Err(".glb non-indexed triangle primitive count not divisible by 3".into());
                }
                for t in (0..vcount as u32).step_by(3) {
                    indices.push([base_v + t, base_v + t + 1, base_v + t + 2]);
                }
            }
        }
    }

    validate_mesh_arrays(
        MeshFormat::Glb,
        positions,
        if has_all_normals { Some(normals) } else { None },
        Some(uvs),
        Some(colors),
        Some(roughness),
        indices,
        bytes,
    )
}

/// Encode a `TriMesh3D` into a standards-compliant binary glTF 2.0 (`.glb`) container.
pub fn encode_glb_mesh(mesh: &TriMesh3D) -> Result<Vec<u8>> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return Err("cannot encode empty TriMesh3D to .glb".into());
    }
    let vcount = mesh.positions.len();
    let icount = mesh.indices.len() * 3;
    let mut bin = Vec::new();
    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];

    let pos_off = bin.len();
    for p in &mesh.positions {
        for axis in 0..3 {
            let f = p[axis] as f32;
            min_p[axis] = min_p[axis].min(f);
            max_p[axis] = max_p[axis].max(f);
            bin.extend_from_slice(&f.to_le_bytes());
        }
    }
    let pos_len = bin.len() - pos_off;

    let norm_off = bin.len();
    for n in &mesh.normals {
        for &c in n {
            bin.extend_from_slice(&(c as f32).to_le_bytes());
        }
    }
    let norm_len = bin.len() - norm_off;

    let uv_off = bin.len();
    for uv in &mesh.uvs {
        for &c in uv {
            bin.extend_from_slice(&(c as f32).to_le_bytes());
        }
    }
    let uv_len = bin.len() - uv_off;

    let col_off = bin.len();
    for &rgb in &mesh.colors {
        bin.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
    }
    let col_len = bin.len() - col_off;

    while bin.len() % 4 != 0 {
        bin.push(0);
    }
    let idx_off = bin.len();
    for tri in &mesh.indices {
        for &i in tri {
            bin.extend_from_slice(&i.to_le_bytes());
        }
    }
    let idx_len = bin.len() - idx_off;
    while bin.len() % 4 != 0 {
        bin.push(0);
    }

    let avg_rough = (mesh.roughness.iter().map(|&r| u64::from(r)).sum::<u64>() as f64)
        / (mesh.roughness.len().max(1) as f64 * 255.0);

    let gltf = json!({
        "asset": { "version": "2.0", "generator": "wrela-tune-cc0-mesh" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "materials": [{
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "metallicFactor": 0.0,
                "roughnessFactor": avg_rough
            }
        }],
        "meshes": [{
            "primitives": [{
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2,
                    "COLOR_0": 3
                },
                "indices": 4,
                "material": 0,
                "mode": 4
            }]
        }],
        "buffers": [{ "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_len },
            { "buffer": 0, "byteOffset": norm_off, "byteLength": norm_len },
            { "buffer": 0, "byteOffset": uv_off, "byteLength": uv_len },
            { "buffer": 0, "byteOffset": col_off, "byteLength": col_len },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_len }
        ],
        "accessors": [
            { "bufferView": 0, "componentType": 5126, "count": vcount, "type": "VEC3", "min": min_p, "max": max_p },
            { "bufferView": 1, "componentType": 5126, "count": vcount, "type": "VEC3" },
            { "bufferView": 2, "componentType": 5126, "count": vcount, "type": "VEC2" },
            { "bufferView": 3, "componentType": 5121, "normalized": true, "count": vcount, "type": "VEC4" },
            { "bufferView": 4, "componentType": 5125, "count": icount, "type": "SCALAR" }
        ]
    });
    let mut json_bytes = serde_json::to_vec(&gltf).map_err(|e| e.to_string())?;
    while json_bytes.len() % 4 != 0 {
        json_bytes.push(b' ');
    }
    let total_len = 12 + 8 + json_bytes.len() + 8 + bin.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(b"glTF");
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&(total_len as u32).to_le_bytes());
    out.extend_from_slice(&(json_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x4E4F_534Au32.to_le_bytes());
    out.extend_from_slice(&json_bytes);
    out.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x004E_4942u32.to_le_bytes());
    out.extend_from_slice(&bin);
    Ok(out)
}

fn resolve_obj_index(raw: isize, len: usize) -> Result<usize> {
    let idx = if raw > 0 {
        (raw - 1) as usize
    } else if raw < 0 {
        len.checked_sub((-raw) as usize)
            .ok_or_else(|| format!(".obj negative index {raw} out of bounds"))?
    } else {
        return Err(".obj index 0 is invalid".into());
    };
    if idx >= len {
        return Err(format!(".obj index {raw} out of bounds (len {len})"));
    }
    Ok(idx)
}

/// Parse a full 3D triangle mesh from ASCII `.obj` (`v`, optional vertex RGB, `vn`, `vt`, and `f`).
pub fn parse_obj_mesh(obj_bytes: &[u8]) -> Result<TriMesh3D> {
    let text = std::str::from_utf8(obj_bytes).map_err(|e| format!("invalid UTF-8 .obj: {e}"))?;
    let mut raw_pos: Vec<[f64; 3]> = Vec::new();
    let mut raw_col: Vec<[u8; 3]> = Vec::new();
    let mut raw_norm: Vec<[f64; 3]> = Vec::new();
    let mut raw_uv: Vec<[f64; 2]> = Vec::new();
    let mut has_normals = false;
    let mut has_any_normal_ref = false;

    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut colors = Vec::new();
    let mut indices = Vec::new();
    let mut corner_map: BTreeMap<(usize, Option<usize>, Option<usize>), u32> = BTreeMap::new();

    for (lineno, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("v ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() < 3 {
                return Err(format!(".obj line {}: expected 3 coordinates", lineno + 1));
            }
            let mut p = [0.0f64; 3];
            for i in 0..3 {
                let n: f64 = parts[i]
                    .parse()
                    .map_err(|_| format!(".obj line {}: invalid float '{}'", lineno + 1, parts[i]))?;
                if !n.is_finite() {
                    return Err(format!(".obj line {}: non-finite vertex", lineno + 1));
                }
                p[i] = n;
            }
            let rgb = if parts.len() >= 6 {
                let mut c = [136u8; 3];
                for i in 0..3 {
                    let v: f64 = parts[3 + i].parse().map_err(|_| {
                        format!(".obj line {}: invalid color '{}'", lineno + 1, parts[3 + i])
                    })?;
                    if !v.is_finite() {
                        return Err(format!(".obj line {}: non-finite color", lineno + 1));
                    }
                    c[i] = if v <= 1.0 {
                        (v.clamp(0.0, 1.0) * 255.0).round() as u8
                    } else {
                        v.clamp(0.0, 255.0).round() as u8
                    };
                }
                c
            } else {
                [136, 132, 124]
            };
            raw_pos.push(p);
            raw_col.push(rgb);
        } else if let Some(rest) = trimmed.strip_prefix("vn ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() < 3 {
                return Err(format!(".obj line {}: expected 3 normal components", lineno + 1));
            }
            let mut n = [0.0f64; 3];
            for i in 0..3 {
                let v: f64 = parts[i]
                    .parse()
                    .map_err(|_| format!(".obj line {}: invalid normal", lineno + 1))?;
                if !v.is_finite() {
                    return Err(format!(".obj line {}: non-finite normal", lineno + 1));
                }
                n[i] = v;
            }
            raw_norm.push(normalize3(n));
            has_normals = true;
        } else if let Some(rest) = trimmed.strip_prefix("vt ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() < 2 {
                return Err(format!(".obj line {}: expected 2 UV coordinates", lineno + 1));
            }
            let u: f64 = parts[0]
                .parse()
                .map_err(|_| format!(".obj line {}: invalid UV u", lineno + 1))?;
            let v: f64 = parts[1]
                .parse()
                .map_err(|_| format!(".obj line {}: invalid UV v", lineno + 1))?;
            if !u.is_finite() || !v.is_finite() {
                return Err(format!(".obj line {}: non-finite UV", lineno + 1));
            }
            raw_uv.push([u, v]);
        } else if let Some(rest) = trimmed.strip_prefix("f ") {
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            if tokens.len() < 3 {
                return Err(format!(".obj line {}: face needs >= 3 vertices", lineno + 1));
            }
            let mut face_verts = Vec::with_capacity(tokens.len());
            for tok in tokens {
                let mut segs = tok.split('/');
                let v_str = segs.next().ok_or("missing face vertex index")?;
                let vi = resolve_obj_index(
                    v_str
                        .parse::<isize>()
                        .map_err(|_| format!(".obj line {}: bad face index '{tok}'", lineno + 1))?,
                    raw_pos.len(),
                )?;
                let ti = match segs.next() {
                    Some(s) if !s.is_empty() => Some(resolve_obj_index(
                        s.parse::<isize>().map_err(|_| {
                            format!(".obj line {}: bad UV index '{tok}'", lineno + 1)
                        })?,
                        raw_uv.len(),
                    )?),
                    _ => None,
                };
                let ni = match segs.next() {
                    Some(s) if !s.is_empty() => {
                        has_any_normal_ref = true;
                        Some(resolve_obj_index(
                            s.parse::<isize>().map_err(|_| {
                                format!(".obj line {}: bad normal index '{tok}'", lineno + 1)
                            })?,
                            raw_norm.len(),
                        )?)
                    }
                    _ => None,
                };
                let key = (vi, ti, ni);
                let out_idx = if let Some(&existing) = corner_map.get(&key) {
                    existing
                } else {
                    let idx = positions.len() as u32;
                    positions.push(raw_pos[vi]);
                    colors.push(raw_col[vi]);
                    uvs.push(ti.map(|t| raw_uv[t]).unwrap_or([0.0, 0.0]));
                    normals.push(ni.map(|n| raw_norm[n]).unwrap_or([0.0, 1.0, 0.0]));
                    corner_map.insert(key, idx);
                    idx
                };
                face_verts.push(out_idx);
            }
            for k in 1..face_verts.len() - 1 {
                indices.push([face_verts[0], face_verts[k], face_verts[k + 1]]);
            }
        }
    }

    let final_normals = if has_normals && has_any_normal_ref {
        Some(normals)
    } else {
        None
    };
    validate_mesh_arrays(
        MeshFormat::Obj,
        positions,
        final_normals,
        Some(uvs),
        Some(colors),
        None,
        indices,
        obj_bytes,
    )
}

#[derive(Clone, Copy)]
enum PlyScalar {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl PlyScalar {
    fn parse(s: &str) -> Result<Self> {
        match s {
            "char" | "int8" => Ok(Self::I8),
            "uchar" | "uint8" => Ok(Self::U8),
            "short" | "int16" => Ok(Self::I16),
            "ushort" | "uint16" => Ok(Self::U16),
            "int" | "int32" => Ok(Self::I32),
            "uint" | "uint32" => Ok(Self::U32),
            "float" | "float32" => Ok(Self::F32),
            "double" | "float64" => Ok(Self::F64),
            other => Err(format!("unsupported .ply scalar type '{other}'")),
        }
    }
    fn read_le(self, bytes: &[u8], off: &mut usize) -> Result<f64> {
        let v = match self {
            Self::I8 => {
                let b = *bytes.get(*off).ok_or(".ply binary EOF")?;
                *off += 1;
                f64::from(b as i8)
            }
            Self::U8 => {
                let b = *bytes.get(*off).ok_or(".ply binary EOF")?;
                *off += 1;
                f64::from(b)
            }
            Self::I16 => {
                let s = bytes.get(*off..*off + 2).ok_or(".ply binary EOF")?;
                *off += 2;
                f64::from(i16::from_le_bytes([s[0], s[1]]))
            }
            Self::U16 => {
                let s = bytes.get(*off..*off + 2).ok_or(".ply binary EOF")?;
                *off += 2;
                f64::from(u16::from_le_bytes([s[0], s[1]]))
            }
            Self::I32 => {
                let s = bytes.get(*off..*off + 4).ok_or(".ply binary EOF")?;
                *off += 4;
                f64::from(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            }
            Self::U32 => {
                let s = bytes.get(*off..*off + 4).ok_or(".ply binary EOF")?;
                *off += 4;
                f64::from(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            }
            Self::F32 => {
                let v = f64::from(read_f32_le(bytes, *off)?);
                *off += 4;
                v
            }
            Self::F64 => {
                let s = bytes.get(*off..*off + 8).ok_or(".ply binary EOF")?;
                *off += 8;
                let v = f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]);
                if !v.is_finite() {
                    return Err(".ply binary non-finite f64".into());
                }
                v
            }
        };
        Ok(v)
    }
}

/// Parse a full 3D triangle mesh from ASCII 1.0 or binary_little_endian 1.0 `.ply`
/// (3D vertices, optional normals, vertex colors, UVs, and triangle/polygon faces).
pub fn parse_ply_mesh(ply_bytes: &[u8]) -> Result<TriMesh3D> {
    let header_end = ply_bytes
        .windows(10)
        .position(|w| w == b"end_header")
        .ok_or("missing .ply 'end_header'")?;
    let mut payload_start = header_end + 10;
    if ply_bytes.get(payload_start) == Some(&b'\r') {
        payload_start += 1;
    }
    if ply_bytes.get(payload_start) == Some(&b'\n') {
        payload_start += 1;
    }
    let header = std::str::from_utf8(&ply_bytes[..header_end])
        .map_err(|e| format!("invalid UTF-8 .ply header: {e}"))?;
    let mut lines = header.lines();
    if lines.next().map(str::trim) != Some("ply") {
        return Err("missing 'ply' magic header".into());
    }
    let mut is_binary = false;
    let mut format_seen = false;
    let mut cur_elem: Option<String> = None;
    let mut vertex_count = 0usize;
    let mut face_count = 0usize;
    let mut vert_props: Vec<(String, PlyScalar)> = Vec::new();
    let mut face_list_types: Option<(PlyScalar, PlyScalar)> = None;

    for line in lines {
        let t = line.trim();
        if t.is_empty() || t.starts_with("comment") {
            continue;
        }
        if t == "format ascii 1.0" {
            is_binary = false;
            format_seen = true;
        } else if t == "format binary_little_endian 1.0" {
            is_binary = true;
            format_seen = true;
        } else if let Some(rest) = t.strip_prefix("element ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            if parts.len() != 2 {
                return Err(format!("malformed .ply element line '{t}'"));
            }
            let n: usize = parts[1]
                .parse()
                .map_err(|_| format!("invalid .ply count '{}'", parts[1]))?;
            cur_elem = Some(parts[0].to_string());
            if parts[0] == "vertex" {
                vertex_count = n;
            } else if parts[0] == "face" {
                face_count = n;
            }
        } else if let Some(rest) = t.strip_prefix("property ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            match cur_elem.as_deref() {
                Some("vertex") => {
                    if parts.len() != 2 {
                        return Err(format!("unsupported .ply vertex property '{t}'"));
                    }
                    vert_props.push((parts[1].to_string(), PlyScalar::parse(parts[0])?));
                }
                Some("face") => {
                    if parts.len() == 4 && parts[0] == "list" {
                        face_list_types =
                            Some((PlyScalar::parse(parts[1])?, PlyScalar::parse(parts[2])?));
                    }
                }
                _ => {}
            }
        }
    }
    if !format_seen {
        return Err("unsupported or missing .ply format".into());
    }
    if vertex_count == 0 || face_count == 0 {
        return Err(".ply mesh must declare non-zero vertices and faces".into());
    }
    let idx_of = |names: &[&str]| {
        vert_props
            .iter()
            .position(|(k, _)| names.contains(&k.as_str()))
    };
    let ix = idx_of(&["x"]).ok_or(".ply missing vertex property x")?;
    let iy = idx_of(&["y"]).ok_or(".ply missing vertex property y")?;
    let iz = idx_of(&["z"]).ok_or(".ply missing vertex property z")?;
    let inx = idx_of(&["nx"]);
    let iny = idx_of(&["ny"]);
    let inz = idx_of(&["nz"]);
    let ir = idx_of(&["red", "r"]);
    let ig = idx_of(&["green", "g"]);
    let ib = idx_of(&["blue", "b"]);
    let iu = idx_of(&["s", "u", "texture_u"]);
    let iv = idx_of(&["t", "v", "texture_v"]);

    let mut positions = Vec::with_capacity(vertex_count);
    let mut normals_opt = if inx.is_some() && iny.is_some() && inz.is_some() {
        Some(Vec::with_capacity(vertex_count))
    } else {
        None
    };
    let mut colors_opt = if ir.is_some() && ig.is_some() && ib.is_some() {
        Some(Vec::with_capacity(vertex_count))
    } else {
        None
    };
    let mut uvs_opt = if iu.is_some() && iv.is_some() {
        Some(Vec::with_capacity(vertex_count))
    } else {
        None
    };
    let mut indices = Vec::with_capacity(face_count);

    let to_u8_col = |val: f64, ty: PlyScalar| -> u8 {
        match ty {
            PlyScalar::F32 | PlyScalar::F64 if val <= 1.0 => (val.clamp(0.0, 1.0) * 255.0).round() as u8,
            _ => val.clamp(0.0, 255.0).round() as u8,
        }
    };

    if !is_binary {
        let body = std::str::from_utf8(&ply_bytes[payload_start..])
            .map_err(|e| format!("invalid UTF-8 .ply body: {e}"))?;
        let mut blines = body.lines().filter(|l| !l.trim().is_empty());
        for vi in 0..vertex_count {
            let line = blines
                .next()
                .ok_or_else(|| format!(".ply truncated at vertex {vi}/{vertex_count}"))?;
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < vert_props.len() {
                return Err(format!(".ply vertex {vi}: too few columns"));
            }
            let mut vals = Vec::with_capacity(vert_props.len());
            for (ci, s) in parts.iter().take(vert_props.len()).enumerate() {
                let v: f64 = s
                    .parse()
                    .map_err(|_| format!(".ply vertex {vi} col {ci}: invalid number '{s}'"))?;
                if !v.is_finite() {
                    return Err(format!(".ply vertex {vi}: non-finite value"));
                }
                vals.push(v);
            }
            positions.push([vals[ix], vals[iy], vals[iz]]);
            if let Some(ns) = normals_opt.as_mut() {
                ns.push(normalize3([
                    vals[inx.unwrap()],
                    vals[iny.unwrap()],
                    vals[inz.unwrap()],
                ]));
            }
            if let Some(cs) = colors_opt.as_mut() {
                let (ri, gi, bi) = (ir.unwrap(), ig.unwrap(), ib.unwrap());
                cs.push([
                    to_u8_col(vals[ri], vert_props[ri].1),
                    to_u8_col(vals[gi], vert_props[gi].1),
                    to_u8_col(vals[bi], vert_props[bi].1),
                ]);
            }
            if let Some(ts) = uvs_opt.as_mut() {
                ts.push([vals[iu.unwrap()], vals[iv.unwrap()]]);
            }
        }
        for fi in 0..face_count {
            let line = blines
                .next()
                .ok_or_else(|| format!(".ply truncated at face {fi}/{face_count}"))?;
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.is_empty() {
                return Err(format!(".ply face {fi} empty"));
            }
            let n: usize = parts[0]
                .parse()
                .map_err(|_| format!(".ply face {fi}: invalid vertex count"))?;
            if n < 3 || parts.len() < 1 + n {
                return Err(format!(".ply face {fi}: malformed polygon"));
            }
            let mut fv = Vec::with_capacity(n);
            for k in 0..n {
                let idx: u32 = parts[1 + k]
                    .parse()
                    .map_err(|_| format!(".ply face {fi}: invalid vertex index"))?;
                if idx as usize >= vertex_count {
                    return Err(format!(".ply face {fi}: index {idx} OOB"));
                }
                fv.push(idx);
            }
            for k in 1..fv.len() - 1 {
                indices.push([fv[0], fv[k], fv[k + 1]]);
            }
        }
    } else {
        let (cnt_ty, idx_ty) = face_list_types.ok_or(".ply binary missing face list property")?;
        let mut off = payload_start;
        for _ in 0..vertex_count {
            let mut vals = Vec::with_capacity(vert_props.len());
            for &(_, ty) in &vert_props {
                vals.push(ty.read_le(ply_bytes, &mut off)?);
            }
            positions.push([vals[ix], vals[iy], vals[iz]]);
            if let Some(ns) = normals_opt.as_mut() {
                ns.push(normalize3([
                    vals[inx.unwrap()],
                    vals[iny.unwrap()],
                    vals[inz.unwrap()],
                ]));
            }
            if let Some(cs) = colors_opt.as_mut() {
                let (ri, gi, bi) = (ir.unwrap(), ig.unwrap(), ib.unwrap());
                cs.push([
                    to_u8_col(vals[ri], vert_props[ri].1),
                    to_u8_col(vals[gi], vert_props[gi].1),
                    to_u8_col(vals[bi], vert_props[bi].1),
                ]);
            }
            if let Some(ts) = uvs_opt.as_mut() {
                ts.push([vals[iu.unwrap()], vals[iv.unwrap()]]);
            }
        }
        for fi in 0..face_count {
            let n = cnt_ty.read_le(ply_bytes, &mut off)? as usize;
            if n < 3 || n > 64 {
                return Err(format!(".ply binary face {fi}: invalid vertex count {n}"));
            }
            let mut fv = Vec::with_capacity(n);
            for _ in 0..n {
                let raw = idx_ty.read_le(ply_bytes, &mut off)?;
                if raw < 0.0 || raw as usize >= vertex_count {
                    return Err(format!(".ply binary face {fi}: index {raw} OOB"));
                }
                fv.push(raw as u32);
            }
            for k in 1..fv.len() - 1 {
                indices.push([fv[0], fv[k], fv[k + 1]]);
            }
        }
    }

    validate_mesh_arrays(
        MeshFormat::Ply,
        positions,
        normals_opt,
        uvs_opt,
        colors_opt,
        None,
        indices,
        ply_bytes,
    )
}

/// Verify CC0 provenance + SHA-256 receipt and parse a 3D photogrammetry mesh.
pub fn ingest_cc0_mesh(
    raw_bytes: &[u8],
    format: MeshFormat,
    prov: &MeshProvenance,
) -> Result<TriMesh3D> {
    let digest = verify_cc0_mesh_provenance(prov, raw_bytes)?;
    let mut mesh = match format {
        MeshFormat::Glb => parse_glb_mesh(raw_bytes)?,
        MeshFormat::Obj => parse_obj_mesh(raw_bytes)?,
        MeshFormat::Ply => parse_ply_mesh(raw_bytes)?,
    };
    mesh.source_sha256 = digest;
    Ok(mesh)
}

/// Fit a conservative pure-integer `fix16` SDF collision hull directly from an ingested `TriMesh3D`.
pub fn fit_integer_sdf_hull_from_mesh(
    mesh: &TriMesh3D,
    scale_units_per_m: f64,
) -> Result<IntegerSdfHull> {
    let mut hull = fit_integer_sdf_hull(mesh.source_sha256.as_bytes(), &mesh.positions, scale_units_per_m)?;
    hull.source_sha256 = mesh.source_sha256.clone();
    Ok(hull)
}

/// Deterministically synthesize a closed 3D CC0 basalt/lichen boulder mesh (icosahedron
/// subdivided + multi-octave crag displacement, vertex colors, normals, UVs, roughness)
/// suitable for `.glb` / `.obj` / `.ply` serialization and 6D Plücker distillation.
pub fn generate_cc0_boulder_mesh(seed: u32, subdivisions: u32) -> TriMesh3D {
    let phi = (1.0 + 5.0f64.sqrt()) * 0.5;
    let mut verts = vec![
        normalize3([-1.0, phi, 0.0]),
        normalize3([1.0, phi, 0.0]),
        normalize3([-1.0, -phi, 0.0]),
        normalize3([1.0, -phi, 0.0]),
        normalize3([0.0, -1.0, phi]),
        normalize3([0.0, 1.0, phi]),
        normalize3([0.0, -1.0, -phi]),
        normalize3([0.0, 1.0, -phi]),
        normalize3([phi, 0.0, -1.0]),
        normalize3([phi, 0.0, 1.0]),
        normalize3([-phi, 0.0, -1.0]),
        normalize3([-phi, 0.0, 1.0]),
    ];
    let mut tris: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    for _ in 0..subdivisions.min(4) {
        let mut mid_cache: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut next = Vec::with_capacity(tris.len() * 4);
        let mut midpoint = |a: u32, b: u32, vs: &mut Vec<[f64; 3]>| -> u32 {
            let key = if a < b { (a, b) } else { (b, a) };
            if let Some(&idx) = mid_cache.get(&key) {
                return idx;
            }
            let p = vs[a as usize];
            let q = vs[b as usize];
            let m = normalize3([(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5, (p[2] + q[2]) * 0.5]);
            let idx = vs.len() as u32;
            vs.push(m);
            mid_cache.insert(key, idx);
            idx
        };
        for [a, b, c] in tris {
            let ab = midpoint(a, b, &mut verts);
            let bc = midpoint(b, c, &mut verts);
            let ca = midpoint(c, a, &mut verts);
            next.push([a, ab, ca]);
            next.push([b, bc, ab]);
            next.push([c, ca, bc]);
            next.push([ab, bc, ca]);
        }
        tris = next;
    }

    let s = f64::from(seed & 255) * 0.13;
    let mut positions = Vec::with_capacity(verts.len());
    let mut uvs = Vec::with_capacity(verts.len());
    let mut colors = Vec::with_capacity(verts.len());
    let mut roughness = Vec::with_capacity(verts.len());
    for d in &verts {
        let f1 = (d[0] * 2.7 + s).sin() * (d[1] * 2.3 - s).cos() * 0.14;
        let f2 = (d[1] * 5.1 + d[2] * 4.7 + s).sin() * 0.06;
        let f3 = (d[0] * 9.3 - d[2] * 8.1).cos() * 0.025;
        let r = (0.72 + f1 + f2 + f3).clamp(0.45, 0.98);
        // Slightly oblate natural river-washed boulder proportions.
        positions.push([d[0] * r * 1.12, d[1] * r * 0.84, d[2] * r * 0.96]);
        let u = (0.5 + d[2].atan2(d[0]) / (2.0 * std::f64::consts::PI)).clamp(0.0, 1.0);
        let v = (0.5 - d[1].clamp(-1.0, 1.0).asin() / std::f64::consts::PI).clamp(0.0, 1.0);
        uvs.push([u, v]);
        // Upper facets carry pale olive-green moss/lichen; sides/crevices are dark wet basalt.
        let lichen = ((d[1] - 0.25) * 2.2 + f2 * 4.0).clamp(0.0, 1.0);
        let crevice = (0.5 + (f1 + f2) * 2.5).clamp(0.2, 1.0);
        let red = ((78.0 + 42.0 * lichen) * crevice).clamp(24.0, 210.0) as u8;
        let green = ((82.0 + 68.0 * lichen) * crevice).clamp(28.0, 225.0) as u8;
        let blue = ((76.0 + 24.0 * lichen) * crevice).clamp(24.0, 195.0) as u8;
        colors.push([red, green, blue]);
        roughness.push((225.0 - 45.0 * lichen).clamp(120.0, 250.0) as u8);
    }
    let normals = compute_smooth_normals(&positions, &tris);
    let mut hasher = Sha256::new();
    hasher.update(b"cc0-boulder-v1");
    hasher.update(seed.to_le_bytes());
    hasher.update(subdivisions.to_le_bytes());
    TriMesh3D {
        format: MeshFormat::Glb,
        positions,
        normals,
        uvs,
        colors,
        roughness,
        indices: tris,
        source_sha256: format!("{:x}", hasher.finalize()),
    }
}

/// Deterministically synthesize a closed multi-stone 3D CC0 mossy river-cobble & bank-stone
/// cluster mesh (9 non-periodic water-tumbled oblate/prolate cobbles with varied mineral
/// palettes, damp moss crevices, and wet-rim roughness micro-detail; zero axis-aligned grids).
pub fn generate_cc0_cobble_cluster_mesh(seed: u32, subdivisions: u32) -> TriMesh3D {
    let phi = (1.0 + 5.0f64.sqrt()) * 0.5;
    let build_unit_sphere = |subs: u32| -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut verts = vec![
            normalize3([-1.0, phi, 0.0]),
            normalize3([1.0, phi, 0.0]),
            normalize3([-1.0, -phi, 0.0]),
            normalize3([1.0, -phi, 0.0]),
            normalize3([0.0, -1.0, phi]),
            normalize3([0.0, 1.0, phi]),
            normalize3([0.0, -1.0, -phi]),
            normalize3([0.0, 1.0, -phi]),
            normalize3([phi, 0.0, -1.0]),
            normalize3([phi, 0.0, 1.0]),
            normalize3([-phi, 0.0, -1.0]),
            normalize3([-phi, 0.0, 1.0]),
        ];
        let mut tris: Vec<[u32; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for _ in 0..subs.min(3) {
            let mut mid_cache: BTreeMap<(u32, u32), u32> = BTreeMap::new();
            let mut next = Vec::with_capacity(tris.len() * 4);
            let mut midpoint = |a: u32, b: u32, vs: &mut Vec<[f64; 3]>| -> u32 {
                let key = if a < b { (a, b) } else { (b, a) };
                if let Some(&idx) = mid_cache.get(&key) {
                    return idx;
                }
                let p = vs[a as usize];
                let q = vs[b as usize];
                let m = normalize3([(p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5, (p[2] + q[2]) * 0.5]);
                let idx = vs.len() as u32;
                vs.push(m);
                mid_cache.insert(key, idx);
                idx
            };
            for [a, b, c] in tris {
                let ab = midpoint(a, b, &mut verts);
                let bc = midpoint(b, c, &mut verts);
                let ca = midpoint(c, a, &mut verts);
                next.push([a, ab, ca]);
                next.push([b, bc, ab]);
                next.push([c, ca, bc]);
                next.push([ab, bc, ca]);
            }
            tris = next;
        }
        (verts, tris)
    };

    // 9 tightly interlocking water-worn Pacific Northwest river cobbles & mossy bank stones:
    // (center_xyz, semi_axes_xyz, yaw_rad, pitch_rad, base_rgb, base_rough, is_primary)
    // Nestled into a cohesive 3D mossy cobble mound (natural ~1.0 : 0.72 : 0.94 aspect) with
    // realistic damp satin river-stone roughness and subtle mineral variation (zero grid seams).
    let stones: [([f64; 3], [f64; 3], f64, f64, [f64; 3], f64, bool); 9] = [
        ([-0.18, -0.04, 0.08], [0.58, 0.44, 0.52], 0.38, 0.14, [82.0, 86.0, 86.0], 188.0, true),
        ([0.24, -0.06, -0.06], [0.54, 0.40, 0.48], -0.74, -0.16, [98.0, 96.0, 90.0], 198.0, true),
        ([0.02, 0.18, -0.08], [0.50, 0.40, 0.46], 1.12, 0.20, [78.0, 86.0, 80.0], 184.0, true),
        ([-0.38, -0.14, -0.18], [0.38, 0.30, 0.35], 0.91, -0.12, [92.0, 88.0, 82.0], 204.0, false),
        ([0.38, -0.16, 0.18], [0.36, 0.29, 0.34], -1.28, 0.16, [86.0, 92.0, 96.0], 178.0, false),
        ([-0.08, -0.18, 0.36], [0.36, 0.28, 0.32], 0.54, -0.18, [104.0, 100.0, 94.0], 194.0, false),
        ([0.16, -0.16, -0.34], [0.34, 0.27, 0.32], -0.42, 0.16, [74.0, 78.0, 80.0], 176.0, false),
        ([-0.32, 0.08, 0.24], [0.30, 0.26, 0.28], 1.66, -0.14, [90.0, 94.0, 86.0], 190.0, false),
        ([0.28, 0.10, 0.20], [0.29, 0.24, 0.28], -1.84, 0.22, [96.0, 94.0, 88.0], 186.0, false),
    ];

    let (hi_verts, hi_tris) = build_unit_sphere(subdivisions.min(2));
    let (lo_verts, lo_tris) = build_unit_sphere(subdivisions.min(1));
    let seed_phase = f64::from(seed & 255) * 0.19;

    let mut positions = Vec::new();
    let mut uvs = Vec::new();
    let mut colors = Vec::new();
    let mut roughness = Vec::new();
    let mut indices = Vec::new();

    for (si, &(center, axes, yaw, pitch, base_rgb, base_rough, is_primary)) in
        stones.iter().enumerate()
    {
        let (sv, st) = if is_primary {
            (&hi_verts, &hi_tris)
        } else {
            (&lo_verts, &lo_tris)
        };
        let base_v = positions.len() as u32;
        let cy = yaw.cos();
        let sy = yaw.sin();
        let cp = pitch.cos();
        let sp = pitch.sin();
        let ph = seed_phase + (si as f64) * 1.37;

        for d in sv {
            // Smooth water-tumbled stratification + micro-pebble irregularity (non-spiky).
            let w1 = (d[0] * 2.4 + ph).sin() * (d[2] * 2.1 - ph).cos() * 0.09;
            let w2 = (d[1] * 4.3 + d[0] * 3.7 + ph).cos() * 0.04;
            let r_mod = (1.0 + w1 + w2).clamp(0.82, 1.18);
            // Flatten bottom slightly so cobbles sit naturally embedded in the creek bed.
            let ly = if d[1] < 0.0 { d[1] * 0.82 } else { d[1] };
            let px0 = d[0] * axes[0] * r_mod;
            let py0 = ly * axes[1] * r_mod;
            let pz0 = d[2] * axes[2] * r_mod;
            // Pitch (X) then Yaw (Y) rotation into organic 3D cluster orientation.
            let py1 = py0 * cp - pz0 * sp;
            let pz1 = py0 * sp + pz0 * cp;
            let px2 = px0 * cy + pz1 * sy;
            let pz2 = -px0 * sy + pz1 * cy;
            let wp = [center[0] + px2, center[1] + py1, center[2] + pz2];
            positions.push(wp);

            let u = (0.5 + d[2].atan2(d[0]) / (2.0 * std::f64::consts::PI)).clamp(0.0, 1.0);
            let v = (0.5 - d[1].clamp(-1.0, 1.0).asin() / std::f64::consts::PI).clamp(0.0, 1.0);
            uvs.push([u, v]);

            // Subtle river-stone mineral grain + upper damp olive moss + satin wet lower rim.
            let speckle = (d[0] * 11.3 + d[1] * 9.7 - d[2] * 13.1 + ph).sin() * 8.0;
            let moss = ((d[1] - 0.30) * 1.8 + w2 * 3.0).clamp(0.0, 0.80)
                * if si % 3 == 0 { 0.80 } else { 0.40 };
            let wetness = ((-wp[1] - 0.06) * 2.2).clamp(0.0, 1.0);
            let wet_dark = 1.0 - 0.26 * wetness;
            let red = ((base_rgb[0] + speckle) * (1.0 - 0.38 * moss) + 48.0 * moss) * wet_dark;
            let green = ((base_rgb[1] + speckle) * (1.0 - 0.26 * moss) + 76.0 * moss) * wet_dark;
            let blue = ((base_rgb[2] + speckle) * (1.0 - 0.44 * moss) + 36.0 * moss) * wet_dark;
            colors.push([
                red.clamp(24.0, 210.0) as u8,
                green.clamp(26.0, 215.0) as u8,
                blue.clamp(24.0, 205.0) as u8,
            ]);
            // Damp satin lower rims (~142..165) and matte dry mossy crowns (~200..240).
            let rough = (base_rough - 44.0 * wetness + 24.0 * moss).clamp(138.0, 244.0) as u8;
            roughness.push(rough);
        }
        for &[a, b, c] in st {
            indices.push([base_v + a, base_v + b, base_v + c]);
        }
    }

    let normals = compute_smooth_normals(&positions, &indices);
    let mut hasher = Sha256::new();
    hasher.update(b"cc0-cobble-cluster-v1");
    hasher.update(seed.to_le_bytes());
    hasher.update(subdivisions.to_le_bytes());
    TriMesh3D {
        format: MeshFormat::Glb,
        positions,
        normals,
        uvs,
        colors,
        roughness,
        indices,
        source_sha256: format!("{:x}", hasher.finalize()),
    }
}

/// Export a `TriMesh3D` to ASCII `.obj` bytes (positions, colors, UVs, normals, faces).
pub fn encode_obj_mesh(mesh: &TriMesh3D) -> Vec<u8> {
    let mut s = String::new();
    writeln!(s, "# Wrela CC0 3D Mesh (sha256={})", mesh.source_sha256).unwrap();
    for (p, c) in mesh.positions.iter().zip(&mesh.colors) {
        writeln!(
            s,
            "v {:.6} {:.6} {:.6} {:.4} {:.4} {:.4}",
            p[0],
            p[1],
            p[2],
            f64::from(c[0]) / 255.0,
            f64::from(c[1]) / 255.0,
            f64::from(c[2]) / 255.0
        )
        .unwrap();
    }
    for uv in &mesh.uvs {
        writeln!(s, "vt {:.6} {:.6}", uv[0], uv[1]).unwrap();
    }
    for n in &mesh.normals {
        writeln!(s, "vn {:.6} {:.6} {:.6}", n[0], n[1], n[2]).unwrap();
    }
    for &[a, b, c] in &mesh.indices {
        writeln!(
            s,
            "f {}/{}/{} {}/{}/{} {}/{}/{}",
            a + 1,
            a + 1,
            a + 1,
            b + 1,
            b + 1,
            b + 1,
            c + 1,
            c + 1,
            c + 1
        )
        .unwrap();
    }
    s.into_bytes()
}

/// Export a `TriMesh3D` to ASCII 1.0 `.ply` bytes (positions, normals, vertex colors, faces).
pub fn encode_ply_mesh(mesh: &TriMesh3D) -> Vec<u8> {
    let mut s = String::new();
    writeln!(s, "ply").unwrap();
    writeln!(s, "format ascii 1.0").unwrap();
    writeln!(s, "element vertex {}", mesh.positions.len()).unwrap();
    writeln!(s, "property float x").unwrap();
    writeln!(s, "property float y").unwrap();
    writeln!(s, "property float z").unwrap();
    writeln!(s, "property float nx").unwrap();
    writeln!(s, "property float ny").unwrap();
    writeln!(s, "property float nz").unwrap();
    writeln!(s, "property uchar red").unwrap();
    writeln!(s, "property uchar green").unwrap();
    writeln!(s, "property uchar blue").unwrap();
    writeln!(s, "element face {}", mesh.indices.len()).unwrap();
    writeln!(s, "property list uchar int vertex_indices").unwrap();
    writeln!(s, "end_header").unwrap();
    for i in 0..mesh.positions.len() {
        let p = mesh.positions[i];
        let n = mesh.normals[i];
        let c = mesh.colors[i];
        writeln!(
            s,
            "{:.6} {:.6} {:.6} {:.6} {:.6} {:.6} {} {} {}",
            p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2]
        )
        .unwrap();
    }
    for &[a, b, c] in &mesh.indices {
        writeln!(s, "3 {a} {b} {c}").unwrap();
    }
    s.into_bytes()
}

// ============================================================================
// Pure-Integer 3D BVH Ray-Triangle Reference Oracle (`MeshRayOracle`)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct QuantTri {
    v0: [i32; 3],
    v1: [i32; 3],
    v2: [i32; 3],
    n0: [i16; 3],
    n1: [i16; 3],
    n2: [i16; 3],
    c0: [u8; 3],
    c1: [u8; 3],
    c2: [u8; 3],
    rough: u8,
    min: [i32; 3],
    max: [i32; 3],
    centroid: [i32; 3],
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    min: [i32; 3],
    max: [i32; 3],
    /// If `count > 0`, leaf starting at `left_or_start` in `tris`.
    /// If `count == 0`, internal node with left child = `left_or_start`, right child = `right`.
    left_or_start: u32,
    right: u32,
    count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct MeshRayHit {
    pub t_q12: i64,
    pub depth_q8: i32,
    pub normal_q7: [i32; 3],
    pub albedo: [i32; 3],
    pub rough: i32,
    pub pos_q4: [i32; 3],
}

/// Pure-integer 3D BVH ray-triangle reference oracle over an ingested CC0 `TriMesh3D`.
/// Coordinates are centered and scaled into local Q4 integer space (`[-3072, +3072]`,
/// matching bounding sphere `R = 256` at 16 sub-units/unit) so ray traversal, Möller-Trumbore
/// intersection, shadow rays, and shading use strictly 64-bit integer arithmetic.
#[derive(Debug, Clone)]
pub struct MeshRayOracle {
    tris: Vec<QuantTri>,
    nodes: Vec<BvhNode>,
    pub source_sha256: String,
    pub triangle_count: usize,
    pub mera_level: u8,
    pub hull: IntegerSdfHull,
}

#[inline]
fn isqrt_i64(n: i64) -> i64 {
    if n <= 0 {
        return 0;
    }
    let mut x = n as u64;
    let mut r = 0u64;
    let mut bit = 1u64 << 62;
    while bit > x {
        bit >>= 2;
    }
    while bit != 0 {
        if x >= r + bit {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    r as i64
}

#[inline]
fn cross_i64(a: [i64; 3], b: [i64; 3]) -> [i64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot_i64(a: [i64; 3], b: [i64; 3]) -> i64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn build_bvh_recursive(tris: &mut [QuantTri], start: usize, end: usize, nodes: &mut Vec<BvhNode>) -> u32 {
    let mut bmin = [i32::MAX; 3];
    let mut bmax = [i32::MIN; 3];
    let mut cmin = [i32::MAX; 3];
    let mut cmax = [i32::MIN; 3];
    for t in &tris[start..end] {
        for a in 0..3 {
            bmin[a] = bmin[a].min(t.min[a]);
            bmax[a] = bmax[a].max(t.max[a]);
            cmin[a] = cmin[a].min(t.centroid[a]);
            cmax[a] = cmax[a].max(t.centroid[a]);
        }
    }
    let count = end - start;
    let node_idx = nodes.len() as u32;
    if count <= 4 {
        nodes.push(BvhNode {
            min: bmin,
            max: bmax,
            left_or_start: start as u32,
            right: 0,
            count: count as u32,
        });
        return node_idx;
    }
    let ext = [cmax[0] - cmin[0], cmax[1] - cmin[1], cmax[2] - cmin[2]];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    if ext[axis] == 0 {
        nodes.push(BvhNode {
            min: bmin,
            max: bmax,
            left_or_start: start as u32,
            right: 0,
            count: count as u32,
        });
        return node_idx;
    }
    let mid = start + count / 2;
    tris[start..end].select_nth_unstable_by_key(mid - start, |t| t.centroid[axis]);
    nodes.push(BvhNode {
        min: bmin,
        max: bmax,
        left_or_start: 0,
        right: 0,
        count: 0,
    });
    let left = build_bvh_recursive(tris, start, mid, nodes);
    let right = build_bvh_recursive(tris, mid, end, nodes);
    nodes[node_idx as usize].left_or_start = left;
    nodes[node_idx as usize].right = right;
    node_idx
}

/// Pure-integer slab AABB intersection check over `t_q12 in [0, t_max_q12]`.
#[inline]
fn ray_aabb_hit_int(
    origin: [i64; 3],
    dir: [i64; 3],
    bmin: [i32; 3],
    bmax: [i32; 3],
    t_max_q12: i64,
) -> bool {
    let mut t_enter = 0i64;
    let mut t_exit = t_max_q12;
    for a in 0..3 {
        let d = dir[a];
        let lo = i64::from(bmin[a]) - origin[a];
        let hi = i64::from(bmax[a]) - origin[a];
        if d == 0 {
            if lo > 0 || hi < 0 {
                return false;
            }
        } else {
            let (t0, t1) = if d > 0 {
                ((lo << 12) / d, ((hi << 12) + d - 1) / d)
            } else {
                let da = -d;
                (((-hi) << 12) / da, (((-lo) << 12) + da - 1) / da)
            };
            if t0 > t_enter {
                t_enter = t0;
            }
            if t1 < t_exit {
                t_exit = t1;
            }
            if t_enter > t_exit {
                return false;
            }
        }
    }
    t_exit >= 0 && t_enter <= t_max_q12
}

impl MeshRayOracle {
    /// Build a pure-integer BVH ray-triangle oracle from a validated `TriMesh3D`.
    pub fn from_mesh(mesh: &TriMesh3D, scale_units_per_m: f64) -> Result<Self> {
        let hull = fit_integer_sdf_hull_from_mesh(mesh, scale_units_per_m)?;
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &mesh.positions {
            for a in 0..3 {
                lo[a] = lo[a].min(p[a]);
                hi[a] = hi[a].max(p[a]);
            }
        }
        let center = [
            0.5 * (lo[0] + hi[0]),
            0.5 * (lo[1] + hi[1]),
            0.5 * (lo[2] + hi[2]),
        ];
        let mut max_r = 1e-6f64;
        for p in &mesh.positions {
            let dx = p[0] - center[0];
            let dy = p[1] - center[1];
            let dz = p[2] - center[2];
            max_r = max_r.max((dx * dx + dy * dy + dz * dz).sqrt());
        }
        // Map bounding radius to 192 * 16 = 3072 in Q4 integer space so rays on [-248, 248]
        // see both interior facets and clean silhouettes.
        let q4_scale = 3072.0 / max_r;
        let qv: Vec<[i32; 3]> = mesh
            .positions
            .iter()
            .map(|p| {
                [
                    ((p[0] - center[0]) * q4_scale).round() as i32,
                    ((p[1] - center[1]) * q4_scale).round() as i32,
                    ((p[2] - center[2]) * q4_scale).round() as i32,
                ]
            })
            .collect();
        let qn: Vec<[i16; 3]> = mesh
            .normals
            .iter()
            .map(|n| {
                [
                    (n[0] * 127.0).round().clamp(-127.0, 127.0) as i16,
                    (n[1] * 127.0).round().clamp(-127.0, 127.0) as i16,
                    (n[2] * 127.0).round().clamp(-127.0, 127.0) as i16,
                ]
            })
            .collect();

        let mut tris = Vec::with_capacity(mesh.indices.len());
        for &[i0, i1, i2] in &mesh.indices {
            let (v0, v1, v2) = (qv[i0 as usize], qv[i1 as usize], qv[i2 as usize]);
            let mut tmin = [0i32; 3];
            let mut tmax = [0i32; 3];
            let mut centroid = [0i32; 3];
            for a in 0..3 {
                tmin[a] = v0[a].min(v1[a]).min(v2[a]);
                tmax[a] = v0[a].max(v1[a]).max(v2[a]);
                centroid[a] = (v0[a] + v1[a] + v2[a]) / 3;
            }
            let r_avg = ((u16::from(mesh.roughness[i0 as usize])
                + u16::from(mesh.roughness[i1 as usize])
                + u16::from(mesh.roughness[i2 as usize]))
                / 3) as u8;
            tris.push(QuantTri {
                v0,
                v1,
                v2,
                n0: qn[i0 as usize],
                n1: qn[i1 as usize],
                n2: qn[i2 as usize],
                c0: mesh.colors[i0 as usize],
                c1: mesh.colors[i1 as usize],
                c2: mesh.colors[i2 as usize],
                rough: r_avg,
                min: tmin,
                max: tmax,
                centroid,
            });
        }
        let mut nodes = Vec::with_capacity(tris.len() * 2);
        let len = tris.len();
        build_bvh_recursive(&mut tris, 0, len, &mut nodes);
        Ok(Self {
            triangle_count: tris.len(),
            tris,
            nodes,
            source_sha256: mesh.source_sha256.clone(),
            mera_level: 2,
            hull,
        })
    }

    pub fn with_mera_level(&self, level: u8) -> Self {
        let mut cloned = self.clone();
        cloned.mera_level = level.min(2);
        cloned
    }

    /// Exact pure-integer 64-bit BVH Möller-Trumbore ray-triangle trace.
    pub fn trace_ray_int(&self, origin_q4: [i64; 3], dir: [i64; 3], max_t_q12: i64) -> Option<MeshRayHit> {
        let mut best_t = max_t_q12;
        let mut best_hit: Option<MeshRayHit> = None;
        let mut stack = [0u32; 64];
        let mut sp = 0usize;
        if !self.nodes.is_empty() {
            stack[0] = 0;
            sp = 1;
        }
        while sp > 0 {
            sp -= 1;
            let node = self.nodes[stack[sp] as usize];
            if !ray_aabb_hit_int(origin_q4, dir, node.min, node.max, best_t) {
                continue;
            }
            if node.count > 0 {
                let start = node.left_or_start as usize;
                let end = start + node.count as usize;
                for tri in &self.tris[start..end] {
                    let v0 = [i64::from(tri.v0[0]), i64::from(tri.v0[1]), i64::from(tri.v0[2])];
                    let e1 = [
                        i64::from(tri.v1[0]) - v0[0],
                        i64::from(tri.v1[1]) - v0[1],
                        i64::from(tri.v1[2]) - v0[2],
                    ];
                    let e2 = [
                        i64::from(tri.v2[0]) - v0[0],
                        i64::from(tri.v2[1]) - v0[1],
                        i64::from(tri.v2[2]) - v0[2],
                    ];
                    let pvec = cross_i64(dir, e2);
                    let det = dot_i64(e1, pvec);
                    if det == 0 {
                        continue;
                    }
                    let tvec = [
                        origin_q4[0] - v0[0],
                        origin_q4[1] - v0[1],
                        origin_q4[2] - v0[2],
                    ];
                    let (det_abs, u_num, v_num, t_num) = if det > 0 {
                        let u = dot_i64(tvec, pvec);
                        if u < 0 || u > det {
                            continue;
                        }
                        let qvec = cross_i64(tvec, e1);
                        let v = dot_i64(dir, qvec);
                        if v < 0 || u + v > det {
                            continue;
                        }
                        let t = dot_i64(e2, qvec);
                        (det, u, v, t)
                    } else {
                        let d_pos = -det;
                        let u = -dot_i64(tvec, pvec);
                        if u < 0 || u > d_pos {
                            continue;
                        }
                        let qvec = cross_i64(tvec, e1);
                        let v = -dot_i64(dir, qvec);
                        if v < 0 || u + v > d_pos {
                            continue;
                        }
                        let t = -dot_i64(e2, qvec);
                        (d_pos, u, v, t)
                    };
                    if t_num <= 0 {
                        continue;
                    }
                    let t_q12 = (t_num << 12) / det_abs;
                    if t_q12 < 0 || t_q12 >= best_t {
                        continue;
                    }
                    best_t = t_q12;
                    let w1 = ((u_num << 8) / det_abs).clamp(0, 256);
                    let w2 = ((v_num << 8) / det_abs).clamp(0, 256 - w1);
                    let w0 = 256 - w1 - w2;
                    let mut n = [0i64; 3];
                    let mut col = [0i32; 3];
                    for a in 0..3 {
                        n[a] = (w0 * i64::from(tri.n0[a])
                            + w1 * i64::from(tri.n1[a])
                            + w2 * i64::from(tri.n2[a]))
                            >> 8;
                        col[a] = ((w0 * i64::from(tri.c0[a])
                            + w1 * i64::from(tri.c1[a])
                            + w2 * i64::from(tri.c2[a]))
                            >> 8) as i32;
                    }
                    // Ensure normal faces against incoming ray direction.
                    if dot_i64(n, dir) > 0 {
                        n = [-n[0], -n[1], -n[2]];
                    }
                    let nlen = isqrt_i64(dot_i64(n, n)).max(1);
                    let normal_q7 = [
                        ((n[0] * 127) / nlen).clamp(-127, 127) as i32,
                        ((n[1] * 127) / nlen).clamp(-127, 127) as i32,
                        ((n[2] * 127) / nlen).clamp(-127, 127) as i32,
                    ];
                    let pos_q4 = [
                        (origin_q4[0] + ((dir[0] * t_q12) >> 12)) as i32,
                        (origin_q4[1] + ((dir[1] * t_q12) >> 12)) as i32,
                        (origin_q4[2] + ((dir[2] * t_q12) >> 12)) as i32,
                    ];
                    let depth_q8 = (((pos_q4[2] + 4096) * 255) / 8192).clamp(0, 254);
                    best_hit = Some(MeshRayHit {
                        t_q12,
                        depth_q8,
                        normal_q7,
                        albedo: col,
                        rough: i32::from(tri.rough),
                        pos_q4,
                    });
                }
            } else if sp + 2 <= stack.len() {
                stack[sp] = node.left_or_start;
                stack[sp + 1] = node.right;
                sp += 2;
            }
        }
        best_hit
    }

    fn shade_single_ray(&self, u_q4: i64, v_q4: i64, sx: i64, sy: i64, lx: i64, ly: i64) -> Sample {
        // Ray starts at z = -4096 (Q4, i.e., -256 world units) pointing +z through (u, v, 0).
        let oz = -4096i64;
        let ox = u_q4 + (sx * oz) / 512;
        let oy = v_q4 + (sy * oz) / 512;
        let dir = [sx, sy, 512];
        // t_max covers z in [-4096, +4096] -> delta_z = 8192 -> t = 16 -> t_q12 = 65536.
        if let Some(hit) = self.trace_ray_int([ox, oy, oz], dir, 70_000) {
            let ldir = [lx, ly, -512];
            let lnorm = isqrt_i64(dot_i64(ldir, ldir)).max(1);
            let n64 = [
                i64::from(hit.normal_q7[0]),
                i64::from(hit.normal_q7[1]),
                i64::from(hit.normal_q7[2]),
            ];
            let ndotl = ((dot_i64(n64, ldir) * 256) / (127 * lnorm)).clamp(0, 256);
            // Secondary pure-integer self-shadow ray toward light direction.
            let shadow_orig = [
                i64::from(hit.pos_q4[0]) + (n64[0] >> 2),
                i64::from(hit.pos_q4[1]) + (n64[1] >> 2),
                i64::from(hit.pos_q4[2]) + (n64[2] >> 2),
            ];
            let in_shadow = ndotl > 0 && self.trace_ray_int(shadow_orig, ldir, 32_768).is_some();
            let direct = if in_shadow { ndotl >> 2 } else { ndotl };
            let hemi = (48 + ((hit.normal_q7[1] + 127) * 24) / 254).clamp(32, 88);
            let lit = (hemi + (((direct * 212) >> 8) as i32)).clamp(20, 255);

            // Pure-integer Blinn-Phong specular highlight modulated by roughness.
            let vnorm = isqrt_i64(dot_i64(dir, dir)).max(1);
            let hx = (ldir[0] * 256) / lnorm - (dir[0] * 256) / vnorm;
            let hy = (ldir[1] * 256) / lnorm - (dir[1] * 256) / vnorm;
            let hz = (ldir[2] * 256) / lnorm - (dir[2] * 256) / vnorm;
            let hlen = isqrt_i64(hx * hx + hy * hy + hz * hz).max(1);
            let ndoth = ((n64[0] * hx + n64[1] * hy + n64[2] * hz) * 256 / (127 * hlen)).clamp(0, 256);
            let s2 = (ndoth * ndoth) >> 8;
            let s4 = (s2 * s2) >> 8;
            let s8 = (s4 * s4) >> 8;
            let gloss = (255 - hit.rough).clamp(8, 220) as i64;
            let spec = if in_shadow || ndotl == 0 {
                0
            } else {
                ((s8 * gloss) >> 10).clamp(0, 48) as i32
            };

            let r = (((hit.albedo[0] * lit) >> 8) + spec).clamp(0, 255);
            let g = (((hit.albedo[1] * lit) >> 8) + spec).clamp(0, 255);
            let b = (((hit.albedo[2] * lit) >> 8) + spec).clamp(0, 255);
            let nx_u8 = (128 + hit.normal_q7[0]).clamp(0, 255);
            let ny_u8 = (128 + hit.normal_q7[1]).clamp(0, 255);
            // Rock/photogrammetry material code in [1..=63] encoding roughness band.
            let mat = (1 + (hit.rough >> 2)).clamp(1, 63);
            [r, g, b, 255, hit.depth_q8, nx_u8, ny_u8, mat]
        } else {
            // Premultiplied transparent miss encoding (RGB=0, opacity=0, depth=255, neutral normal, mat=0).
            // Eliminates unphysical sky-color halo fringes under MERA beam prefiltering and allows
            // Northlight to composite cleanly over any sky/water/canopy background via opacity.
            [0, 0, 0, 0, 255, 128, 128, 0]
        }
    }
}

impl OfflineOracle for MeshRayOracle {
    fn sample(&mut self, key: Ray) -> Result<Sample> {
        if key.iter().any(|&b| usize::from(b) >= BINS) {
            return Err("6D Plücker ray coordinate out of [0, 31] range".into());
        }
        // Exact gnomonic Plücker chart matching `std/branch.Wrela` (scaled to Q4 = 16x).
        let u_q4 = i64::from((i32::from(key[0]) * 2 - 31) * 8 * 16);
        let v_q4 = i64::from((i32::from(key[1]) * 2 - 31) * 8 * 16);
        let sx = i64::from((i32::from(key[2]) * 2 - 31) * 12);
        let sy = i64::from((i32::from(key[3]) * 2 - 31) * 12);
        let lx = i64::from((i32::from(key[4]) * 2 - 31) * 20);
        let ly = i64::from((i32::from(key[5]) * 2 - 31) * 20);

        match self.mera_level {
            0 => {
                // Level 0 (Coarse / Far > 15 m): 4x4 beam-footprint prefilter across [-192, +192] Q4.
                let mut acc = [0i64; 8];
                for dy in [-192i64, -64, 64, 192] {
                    for dx in [-192i64, -64, 64, 192] {
                        let s = self.shade_single_ray(u_q4 + dx, v_q4 + dy, sx, sy, lx, ly);
                        for j in 0..8 {
                            acc[j] += i64::from(s[j]);
                        }
                    }
                }
                Ok(std::array::from_fn(|j| ((acc[j] + 8) >> 4) as i32))
            }
            1 => {
                // Level 1 (Mid / 2..15 m): 3x3 facet-cluster beam filter across [-112, +112] Q4.
                let mut acc = [0i64; 8];
                let step = 112i64;
                for dy in [-step, 0, step] {
                    for dx in [-step, 0, step] {
                        let s = self.shade_single_ray(u_q4 + dx, v_q4 + dy, sx, sy, lx, ly);
                        for j in 0..8 {
                            acc[j] += i64::from(s[j]);
                        }
                    }
                }
                Ok(std::array::from_fn(|j| ((acc[j] + 4) / 9) as i32))
            }
            _ => {
                // Level 2 (Fine / Close < 2 m): 2x2 rotated-grid sub-cell anti-aliasing (RGSS).
                let mut acc = [0i64; 8];
                for (dx, dy) in [(-36i64, -12i64), (12, -36), (36, 12), (-12, 36)] {
                    let s = self.shade_single_ray(u_q4 + dx, v_q4 + dy, sx, sy, lx, ly);
                    for j in 0..8 {
                        acc[j] += i64::from(s[j]);
                    }
                }
                Ok(std::array::from_fn(|j| ((acc[j] + 2) >> 2) as i32))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn corrupt_input_is_never_accepted() {
        let mut file = Source {
            file: "slice".into(),
            url: String::new(),
            transfer: "linear".into(),
            size: 3,
            sha256: hash(b"abc"),
        };
        file.validate(b"abc").unwrap();
        assert!(file.validate(b"adb").is_err());
        file.size = 4;
        assert!(file.validate(b"abc").is_err());
    }
    #[test]
    fn tree_bounds_are_not_a_repeat() {
        assert_eq!(lookup("bark").unwrap().scale_kind, "texture repeat");
        assert_eq!(
            lookup("leaves").unwrap().scale_kind,
            "model bounds, atlas UV"
        );
        assert!(lookup("unverified").is_err());
    }

    #[test]
    fn fits_conservative_integer_sdf_hull_from_obj_and_ply_and_rejects_malformed() {
        let obj = b"# CC0 basalt boulder\nv -0.5 0.0 -0.25\nv 0.5 1.0 0.25\nv 0.0 0.5 0.0\n";
        let obj_verts = parse_obj_vertices(obj).unwrap();
        let obj_hull = fit_integer_sdf_hull(obj, &obj_verts, 256.0).unwrap();
        assert_eq!(obj_hull.center_fix16, [0, 128, 0]);
        assert_eq!(obj_hull.half_extents_fix16, [128, 128, 64]);
        assert_eq!(obj_hull.max_radial_error_fix16, 0);
        assert_eq!(obj_hull.hull_wrela_expr, "box(128, 128, 64) @ move(0, 128, 0)");

        let ply = b"ply\nformat ascii 1.0\nelement vertex 2\nend_header\n-0.5 0.0 -0.25\n0.5 1.0 0.25\n";
        let ply_verts = parse_ply_vertices(ply).unwrap();
        let ply_hull = fit_integer_sdf_hull(ply, &ply_verts, 256.0).unwrap();
        assert_eq!(ply_hull.half_extents_fix16, [128, 128, 64]);
        assert_eq!(ply_hull.max_radial_error_fix16, 0);

        // Negative controls: NaN vertex, truncated PLY, and out-of-fix16 scale rejected.
        assert!(parse_obj_vertices(b"v NaN 0.0 0.0\n").is_err());
        assert!(parse_ply_vertices(b"ply\nformat ascii 1.0\nelement vertex 3\nend_header\n0 0 0\n").is_err());
        assert!(fit_integer_sdf_hull(obj, &obj_verts, 100_000.0).is_err());
    }

    #[test]
    fn ingests_real_3d_glb_obj_ply_meshes_and_traces_integer_bvh() {
        let mesh = generate_cc0_boulder_mesh(7, 2);
        assert_eq!(mesh.triangle_count(), 320);

        let glb = encode_glb_mesh(&mesh).unwrap();
        let prov = MeshProvenance {
            asset: "fold_valley_boulder_01".into(),
            license: "CC0-1.0".into(),
            source_url: "procedural://wrela/cc0/fold_valley_boulder_01".into(),
            dimensions_mm: [1200.0, 900.0, 1050.0],
            expected_size: glb.len(),
            expected_sha256: hash(&glb),
        };
        let parsed_glb = ingest_cc0_mesh(&glb, MeshFormat::Glb, &prov).unwrap();
        assert_eq!(parsed_glb.triangle_count(), 320);

        // Reject non-CC0 license and corrupted GLB bytes.
        let mut bad_prov = prov.clone();
        bad_prov.license = "CC-BY-4.0".into();
        assert!(ingest_cc0_mesh(&glb, MeshFormat::Glb, &bad_prov).is_err());
        let mut corrupt_glb = glb.clone();
        corrupt_glb[0] = b'X';
        assert!(parse_glb_mesh(&corrupt_glb).is_err());
        assert!(parse_glb_mesh(&glb[..glb.len() - 8]).is_err());

        // Round-trip OBJ and PLY 3D triangle meshes.
        let obj = encode_obj_mesh(&mesh);
        let parsed_obj = parse_obj_mesh(&obj).unwrap();
        assert_eq!(parsed_obj.triangle_count(), 320);
        let ply = encode_ply_mesh(&mesh);
        let parsed_ply = parse_ply_mesh(&ply).unwrap();
        assert_eq!(parsed_ply.triangle_count(), 320);

        // Pure-integer BVH ray trace hits center and misses corners.
        let mut oracle = MeshRayOracle::from_mesh(&parsed_glb, 256.0).unwrap();
        let center_hit = oracle.sample([15, 15, 15, 15, 22, 24]).unwrap();
        assert_eq!(center_hit[3], 255, "center ray must hit boulder");
        assert!(center_hit[4] < 255 && center_hit[7] >= 1 && center_hit[7] <= 63);
        let corner_miss = oracle.sample([0, 0, 15, 15, 22, 24]).unwrap();
        assert_eq!(corner_miss[3], 0, "corner ray must miss boulder");
        assert_eq!(corner_miss[4], 255);

        // Multi-stone CC0 river-cobble cluster round-trips .glb/.obj/.ply and traces via integer BVH.
        let cobble = generate_cc0_cobble_cluster_mesh(4205, 2);
        assert_eq!(cobble.triangle_count(), 1440);
        let cobble_glb = encode_glb_mesh(&cobble).unwrap();
        let cobble_parsed = parse_glb_mesh(&cobble_glb).unwrap();
        assert_eq!(cobble_parsed.triangle_count(), 1440);
        let mut cobble_oracle = MeshRayOracle::from_mesh(&cobble_parsed, 256.0).unwrap();
        let cobble_hit = cobble_oracle.sample([15, 15, 15, 15, 22, 24]).unwrap();
        assert!(cobble_hit[3] > 0, "center ray must hit river-cobble cluster");
        let cobble_miss = cobble_oracle.sample([0, 0, 15, 15, 22, 24]).unwrap();
        assert_eq!(cobble_miss[3], 0, "corner ray must miss river-cobble cluster");
    }

    #[test]
    fn vertex_clustering_decimation_and_gltf_dir_provenance_fail_closed() {
        let hi = generate_cc0_boulder_mesh(11, 2); // 320 tris
        let lo = decimate_mesh_vertex_clustering(&hi, 6, true, true).unwrap();
        assert!(lo.triangle_count() >= 20 && lo.triangle_count() <= hi.triangle_count());
        let min_y = lo.positions.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        assert!(min_y.abs() < 1e-6, "ground_base_zero must snap min_y to 0, got {min_y}");

        // Reject non-CC0 provenance fail-closed.
        let bad_prov = GltfScanProvenance {
            asset: "test_scan".into(),
            license: "CC-BY-4.0".into(),
            source_url: "https://polyhaven.com/a/test_scan".into(),
            gltf_sha256: "0".repeat(64),
            bin_sha256: "0".repeat(64),
            diffuse_sha256: None,
            roughness_sha256: None,
            source_vertices: 0,
            source_triangles: 0,
        };
        assert!(verify_gltf_scan_provenance(&bad_prov).is_err());
    }
}

// ============================================================================
// Phase 42 M7: External CC0-1.0 glTF 2.0 (`.gltf` + `.bin` + JPEG PBR) Ingest,
// Spatial Vertex-Clustering Decimation, and Measured PBR Texture Atlas Baking
// ============================================================================

/// Checked CC0-1.0 provenance receipt for an external glTF 2.0 photogrammetry scan
/// (e.g., Poly Haven `boulder_01`, `stone_01`, `rock_moss_set_01`, `fern_02`, `root_cluster_01`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GltfScanProvenance {
    pub asset: String,
    pub license: String,
    pub source_url: String,
    pub gltf_sha256: String,
    pub bin_sha256: String,
    pub diffuse_sha256: Option<String>,
    pub roughness_sha256: Option<String>,
    pub source_vertices: usize,
    pub source_triangles: usize,
}

/// Fail-closed CC0-1.0 provenance check for an external glTF 2.0 photogrammetry scan.
pub fn verify_gltf_scan_provenance(prov: &GltfScanProvenance) -> Result<()> {
    if prov.asset.trim().is_empty() {
        return Err("missing asset identifier in glTF scan provenance".into());
    }
    if prov.license != "CC0-1.0" {
        return Err(format!(
            "rejected non-CC0 license '{}' for glTF scan '{}' (CC0-1.0 required)",
            prov.license, prov.asset
        ));
    }
    if !(prov.source_url.starts_with("https://polyhaven.com/a/")
        || prov.source_url.starts_with("procedural://wrela/cc0/"))
    {
        return Err(format!("unreviewed glTF source URL '{}'", prov.source_url));
    }
    if prov.gltf_sha256.len() != 64 || prov.bin_sha256.len() != 64 {
        return Err("invalid SHA-256 digest length in glTF provenance".into());
    }
    Ok(())
}

fn decode_jpeg_rgb(path: &Path) -> Result<(usize, usize, Vec<u8>, String)> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let digest = sha256_hex(&raw);
    let mut dec = JpegDecoder::new(ZCursor::new(&raw));
    let pixels = dec
        .decode()
        .map_err(|e| format!("decode JPEG {}: {e}", path.display()))?;
    let info = dec.info().ok_or("missing JPEG info")?;
    let w = usize::from(info.width);
    let h = usize::from(info.height);
    if w == 0 || h == 0 {
        return Err(format!("empty JPEG {}", path.display()));
    }
    // Expand grayscale JPEGs (e.g. Displacement / Roughness maps) cleanly to 3-channel RGB.
    let rgb = if pixels.len() == w * h * 3 {
        pixels
    } else if pixels.len() == w * h {
        let mut out = Vec::with_capacity(w * h * 3);
        for v in pixels {
            out.extend_from_slice(&[v, v, v]);
        }
        out
    } else {
        return Err(format!(
            "unsupported JPEG channel layout in {}: {} bytes for {}x{}",
            path.display(),
            pixels.len(),
            w,
            h
        ));
    };
    Ok((w, h, rgb, digest))
}

#[inline]
fn sample_rgb_uv(rgb: &[u8], w: usize, h: usize, uv: [f64; 2]) -> [u8; 3] {
    let u = uv[0].rem_euclid(1.0);
    let v = uv[1].rem_euclid(1.0);
    let x = ((u * (w as f64)).floor() as usize).min(w - 1);
    let y = ((v * (h as f64)).floor() as usize).min(h - 1);
    let off = (y * w + x) * 3;
    [rgb[off], rgb[off + 1], rgb[off + 2]]
}

fn read_gltf_accessor_f32_vec(
    root: &Value,
    bin: &[u8],
    acc_idx: usize,
    expected_comps: usize,
) -> Result<Vec<f32>> {
    let acc = root["accessors"]
        .as_array()
        .and_then(|a| a.get(acc_idx))
        .ok_or_else(|| format!("missing glTF accessor {acc_idx}"))?;
    let comp_ty = acc["componentType"].as_u64().ok_or("missing componentType")?;
    if comp_ty != 5126 {
        return Err(format!("accessor {acc_idx}: expected FLOAT (5126), got {comp_ty}"));
    }
    let count = acc["count"].as_u64().ok_or("missing accessor count")? as usize;
    let bv_idx = acc["bufferView"].as_u64().ok_or("missing bufferView")? as usize;
    let bv = root["bufferViews"]
        .as_array()
        .and_then(|a| a.get(bv_idx))
        .ok_or_else(|| format!("missing bufferView {bv_idx}"))?;
    let bv_off = bv["byteOffset"].as_u64().unwrap_or(0) as usize;
    let acc_off = acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let elem_bytes = expected_comps * 4;
    let stride = bv["byteStride"].as_u64().map(|v| v as usize).unwrap_or(elem_bytes);
    if stride < elem_bytes {
        return Err(format!("invalid byteStride {stride} < {elem_bytes}"));
    }
    let base = bv_off + acc_off;
    let end = base + count.saturating_sub(1) * stride + elem_bytes;
    if count > 0 && end > bin.len() {
        return Err(format!("accessor {acc_idx} out of bounds ({end} > {})", bin.len()));
    }
    let mut out = Vec::with_capacity(count * expected_comps);
    for i in 0..count {
        let off = base + i * stride;
        for c in 0..expected_comps {
            let b = &bin[off + c * 4..off + (c + 1) * 4];
            let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            if !v.is_finite() {
                return Err(format!("accessor {acc_idx} non-finite float at elem {i}"));
            }
            out.push(v);
        }
    }
    Ok(out)
}

fn read_gltf_indices(root: &Value, bin: &[u8], acc_idx: usize) -> Result<Vec<u32>> {
    let acc = root["accessors"]
        .as_array()
        .and_then(|a| a.get(acc_idx))
        .ok_or_else(|| format!("missing index accessor {acc_idx}"))?;
    let comp_ty = acc["componentType"].as_u64().ok_or("missing index componentType")?;
    let count = acc["count"].as_u64().ok_or("missing index count")? as usize;
    let bv_idx = acc["bufferView"].as_u64().ok_or("missing index bufferView")? as usize;
    let bv = root["bufferViews"]
        .as_array()
        .and_then(|a| a.get(bv_idx))
        .ok_or_else(|| format!("missing index bufferView {bv_idx}"))?;
    let base = bv["byteOffset"].as_u64().unwrap_or(0) as usize
        + acc["byteOffset"].as_u64().unwrap_or(0) as usize;
    let mut out = Vec::with_capacity(count);
    match comp_ty {
        5123 => {
            if base + count * 2 > bin.len() {
                return Err("u16 indices out of bounds".into());
            }
            for i in 0..count {
                let b = &bin[base + i * 2..base + i * 2 + 2];
                out.push(u32::from(u16::from_le_bytes([b[0], b[1]])));
            }
        }
        5125 => {
            if base + count * 4 > bin.len() {
                return Err("u32 indices out of bounds".into());
            }
            for i in 0..count {
                let b = &bin[base + i * 4..base + i * 4 + 4];
                out.push(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            }
        }
        other => return Err(format!("unsupported glTF index componentType {other}")),
    }
    Ok(out)
}

/// Parse a real external CC0-1.0 glTF 2.0 scan (`.gltf` JSON + external `.bin` + companion
/// Diffuse & ARM/Roughness JPEG textures), baking exact UV-sampled measured albedo RGB and
/// roughness onto every vertex and returning a checked `GltfScanProvenance` receipt.
pub fn parse_gltf_dir_mesh(
    asset_name: &str,
    gltf_path: &Path,
    mesh_index: usize,
    expected_prov: Option<&GltfScanProvenance>,
) -> Result<(TriMesh3D, GltfScanProvenance)> {
    let dir = gltf_path
        .parent()
        .ok_or_else(|| format!("no parent dir for {}", gltf_path.display()))?;
    let gltf_bytes = fs::read(gltf_path)
        .map_err(|e| format!("read {}: {e}", gltf_path.display()))?;
    let gltf_sha256 = sha256_hex(&gltf_bytes);
    let root: Value = serde_json::from_slice(&gltf_bytes)
        .map_err(|e| format!("parse glTF JSON {}: {e}", gltf_path.display()))?;

    let bin_uri = root["buffers"]
        .as_array()
        .and_then(|b| b.first())
        .and_then(|b| b["uri"].as_str())
        .ok_or("missing glTF buffer[0].uri")?;
    let bin_bytes = fs::read(dir.join(bin_uri))
        .map_err(|e| format!("read glTF buffer {bin_uri}: {e}"))?;
    let bin_sha256 = sha256_hex(&bin_bytes);

    let mesh_val = root["meshes"]
        .as_array()
        .and_then(|m| m.get(mesh_index))
        .ok_or_else(|| format!("glTF missing mesh[{mesh_index}]"))?;
    let prim = mesh_val["primitives"]
        .as_array()
        .and_then(|p| p.first())
        .ok_or("glTF mesh has zero primitives")?;
    let attrs = &prim["attributes"];
    let pos_idx = attrs["POSITION"].as_u64().ok_or("missing POSITION accessor")? as usize;
    let raw_pos = read_gltf_accessor_f32_vec(&root, &bin_bytes, pos_idx, 3)?;
    let n_verts = raw_pos.len() / 3;
    let mut positions = Vec::with_capacity(n_verts);
    for c in raw_pos.chunks_exact(3) {
        positions.push([f64::from(c[0]), f64::from(c[1]), f64::from(c[2])]);
    }

    let normals = if let Some(n_idx) = attrs["NORMAL"].as_u64() {
        let raw_n = read_gltf_accessor_f32_vec(&root, &bin_bytes, n_idx as usize, 3)?;
        raw_n
            .chunks_exact(3)
            .map(|c| normalize3([f64::from(c[0]), f64::from(c[1]), f64::from(c[2])]))
            .collect()
    } else {
        vec![[0.0, 1.0, 0.0]; n_verts]
    };

    let uvs = if let Some(uv_idx) = attrs["TEXCOORD_0"].as_u64() {
        let raw_uv = read_gltf_accessor_f32_vec(&root, &bin_bytes, uv_idx as usize, 2)?;
        raw_uv
            .chunks_exact(2)
            .map(|c| [f64::from(c[0]), f64::from(c[1])])
            .collect()
    } else {
        vec![[0.5, 0.5]; n_verts]
    };

    let raw_indices = if let Some(i_idx) = prim["indices"].as_u64() {
        read_gltf_indices(&root, &bin_bytes, i_idx as usize)?
    } else {
        (0..n_verts as u32).collect()
    };
    let mut indices = Vec::with_capacity(raw_indices.len() / 3);
    for tri in raw_indices.chunks_exact(3) {
        if (tri[0] as usize) < n_verts && (tri[1] as usize) < n_verts && (tri[2] as usize) < n_verts {
            indices.push([tri[0], tri[1], tri[2]]);
        }
    }
    if indices.is_empty() {
        return Err(format!("glTF {} has zero triangles", gltf_path.display()));
    }

    // Locate companion Poly Haven CC0 Diffuse and ARM/Roughness JPEG textures in glTF `images`.
    let mut diff_tex: Option<(usize, usize, Vec<u8>, String)> = None;
    let mut rough_tex: Option<(usize, usize, Vec<u8>, String, bool)> = None; // bool = is_arm (green channel)
    if let Some(images) = root["images"].as_array() {
        for img in images {
            if let Some(uri) = img["uri"].as_str() {
                let low = uri.to_ascii_lowercase();
                let img_path = dir.join(uri);
                if !img_path.exists() {
                    continue;
                }
                if diff_tex.is_none() && (low.contains("diff") || low.contains("albedo") || low.contains("color")) {
                    if let Ok(decoded) = decode_jpeg_rgb(&img_path) {
                        diff_tex = Some(decoded);
                    }
                } else if rough_tex.is_none() && low.contains("arm") {
                    if let Ok((w, h, rgb, sha)) = decode_jpeg_rgb(&img_path) {
                        rough_tex = Some((w, h, rgb, sha, true));
                    }
                } else if rough_tex.is_none() && low.contains("rough") {
                    if let Ok((w, h, rgb, sha)) = decode_jpeg_rgb(&img_path) {
                        rough_tex = Some((w, h, rgb, sha, false));
                    }
                }
            }
        }
    }

    // Bake UV-sampled measured diffuse color & roughness directly onto every vertex!
    let mut colors = Vec::with_capacity(n_verts);
    let mut roughness = Vec::with_capacity(n_verts);
    for vi in 0..n_verts {
        let uv = uvs[vi];
        let col = if let Some((w, h, ref rgb, _)) = diff_tex {
            sample_rgb_uv(rgb, w, h, uv)
        } else {
            [118, 114, 108]
        };
        let rgh = if let Some((w, h, ref rgb, _, is_arm)) = rough_tex {
            let px = sample_rgb_uv(rgb, w, h, uv);
            if is_arm { px[1] } else { px[0] }
        } else {
            196
        };
        colors.push(col);
        roughness.push(rgh);
    }

    let prov = GltfScanProvenance {
        asset: asset_name.to_string(),
        license: "CC0-1.0".to_string(),
        source_url: format!("https://polyhaven.com/a/{asset_name}"),
        gltf_sha256,
        bin_sha256,
        diffuse_sha256: diff_tex.as_ref().map(|t| t.3.clone()),
        roughness_sha256: rough_tex.as_ref().map(|t| t.3.clone()),
        source_vertices: n_verts,
        source_triangles: indices.len(),
    };
    verify_gltf_scan_provenance(&prov)?;
    if let Some(exp) = expected_prov {
        verify_gltf_scan_provenance(exp)?;
        if exp.gltf_sha256 != prov.gltf_sha256 || exp.bin_sha256 != prov.bin_sha256 {
            return Err(format!("glTF provenance SHA-256 mismatch for {asset_name}"));
        }
    }

    let mesh = TriMesh3D {
        format: MeshFormat::Glb,
        positions,
        normals,
        uvs,
        colors,
        roughness,
        indices,
        source_sha256: prov.bin_sha256.clone(),
    };
    Ok((mesh, prov))
}

/// Deterministic Rossignac–Borrel spatial vertex-clustering mesh decimator.
/// Reduces high-poly `60k+`-triangle CC0 photogrammetry scans into compact `200–450`-triangle
/// BLAS meshes while preserving the real scanned 3D silhouette, UV-baked measured diffuse albedo,
/// measured roughness, and smooth recomputed normals!
pub fn decimate_mesh_vertex_clustering(
    mesh: &TriMesh3D,
    grid_res: usize,
    normalize_unit_radius: bool,
    ground_base_zero: bool,
) -> Result<TriMesh3D> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() || grid_res < 2 {
        return Err("invalid mesh or grid_res for vertex clustering".into());
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for &p in &mesh.positions {
        for a in 0..3 {
            lo[a] = lo[a].min(p[a]);
            hi[a] = hi[a].max(p[a]);
        }
    }
    let center = [
        (lo[0] + hi[0]) * 0.5,
        if ground_base_zero { lo[1] } else { (lo[1] + hi[1]) * 0.5 },
        (lo[2] + hi[2]) * 0.5,
    ];
    let max_span = (hi[0] - lo[0])
        .max(hi[1] - lo[1])
        .max(hi[2] - lo[2])
        .max(1e-6);
    let scale = if normalize_unit_radius {
        2.0 / max_span
    } else {
        1.0
    };

    struct ClusterAcc {
        pos: [f64; 3],
        uv: [f64; 2],
        col: [f64; 3],
        rough: f64,
        count: usize,
    }

    let mut cell_map: BTreeMap<(i32, i32, i32), usize> = BTreeMap::new();
    let mut clusters: Vec<ClusterAcc> = Vec::new();
    let mut vert_to_cluster = vec![0u32; mesh.positions.len()];
    let g_f = grid_res as f64;

    for (vi, &p) in mesh.positions.iter().enumerate() {
        let nx = ((p[0] - lo[0]) / max_span * g_f).floor().clamp(0.0, g_f - 1.0) as i32;
        let ny = ((p[1] - lo[1]) / max_span * g_f).floor().clamp(0.0, g_f - 1.0) as i32;
        let nz = ((p[2] - lo[2]) / max_span * g_f).floor().clamp(0.0, g_f - 1.0) as i32;
        let cid = if let Some(&existing) = cell_map.get(&(nx, ny, nz)) {
            existing
        } else {
            let id = clusters.len();
            cell_map.insert((nx, ny, nz), id);
            clusters.push(ClusterAcc {
                pos: [0.0; 3],
                uv: [0.0; 2],
                col: [0.0; 3],
                rough: 0.0,
                count: 0,
            });
            id
        };
        let acc = &mut clusters[cid];
        acc.pos[0] += (p[0] - center[0]) * scale;
        acc.pos[1] += (p[1] - center[1]) * scale;
        acc.pos[2] += (p[2] - center[2]) * scale;
        let uv = mesh.uvs.get(vi).copied().unwrap_or([0.5, 0.5]);
        acc.uv[0] += uv[0];
        acc.uv[1] += uv[1];
        let col = mesh.colors.get(vi).copied().unwrap_or([120, 116, 110]);
        acc.col[0] += f64::from(col[0]);
        acc.col[1] += f64::from(col[1]);
        acc.col[2] += f64::from(col[2]);
        let rgh = mesh.roughness.get(vi).copied().unwrap_or(196);
        acc.rough += f64::from(rgh);
        acc.count += 1;
        vert_to_cluster[vi] = cid as u32;
    }

    let mut new_pos = Vec::with_capacity(clusters.len());
    let mut new_uvs = Vec::with_capacity(clusters.len());
    let mut new_cols = Vec::with_capacity(clusters.len());
    let mut new_rough = Vec::with_capacity(clusters.len());
    for acc in &clusters {
        let inv = 1.0 / (acc.count.max(1) as f64);
        new_pos.push([acc.pos[0] * inv, acc.pos[1] * inv, acc.pos[2] * inv]);
        new_uvs.push([acc.uv[0] * inv, acc.uv[1] * inv]);
        new_cols.push([
            (acc.col[0] * inv).round().clamp(0.0, 255.0) as u8,
            (acc.col[1] * inv).round().clamp(0.0, 255.0) as u8,
            (acc.col[2] * inv).round().clamp(0.0, 255.0) as u8,
        ]);
        new_rough.push((acc.rough * inv).round().clamp(0.0, 255.0) as u8);
    }

    // Deduplicate non-degenerate clustered triangles cleanly.
    let mut seen_tris: std::collections::BTreeSet<[u32; 3]> = std::collections::BTreeSet::new();
    let mut new_indices = Vec::new();
    for &[i0, i1, i2] in &mesh.indices {
        let c0 = vert_to_cluster[i0 as usize];
        let c1 = vert_to_cluster[i1 as usize];
        let c2 = vert_to_cluster[i2 as usize];
        if c0 == c1 || c1 == c2 || c2 == c0 {
            continue;
        }
        let mut canon = [c0, c1, c2];
        canon.sort_unstable();
        if !seen_tris.insert(canon) {
            continue;
        }
        let p0 = new_pos[c0 as usize];
        let p1 = new_pos[c1 as usize];
        let p2 = new_pos[c2 as usize];
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cx = e1[1] * e2[2] - e1[2] * e2[1];
        let cy = e1[2] * e2[0] - e1[0] * e2[2];
        let cz = e1[0] * e2[1] - e1[1] * e2[0];
        if cx * cx + cy * cy + cz * cz < 1e-12 {
            continue;
        }
        new_indices.push([c0, c1, c2]);
    }
    if new_indices.is_empty() {
        return Err("vertex clustering produced zero triangles".into());
    }

    // Snap base min_y to exact 0.0 when requested so decimated boulders/ferns sit cleanly on bed!
    if ground_base_zero {
        let min_y = new_pos.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        for p in &mut new_pos {
            p[1] -= min_y;
        }
    }
    let new_normals = compute_smooth_normals(&new_pos, &new_indices);

    Ok(TriMesh3D {
        format: MeshFormat::Glb,
        positions: new_pos,
        normals: new_normals,
        uvs: new_uvs,
        colors: new_cols,
        roughness: new_rough,
        indices: new_indices,
        source_sha256: mesh.source_sha256.clone(),
    })
}

/// Decoded physically measured CC0 PBR material surface (Diffuse+Roughness `base` plane and
/// Normal+Height `detail` plane, exact packed `i32` ABI matching `Bark`/`Rock`/`Soil`/`Wood`).
#[derive(Debug, Clone, Serialize)]
pub struct MeasuredPbrSurface {
    pub asset: String,
    pub license: String,
    pub source_url: String,
    pub side: usize,
    pub diffuse_sha256: String,
    pub normal_sha256: String,
    pub rough_sha256: String,
    pub disp_sha256: String,
    pub mean_rgb: [u8; 3],
    pub mean_roughness: u8,
    pub base_words: Vec<i32>,   // r | g<<8 | b<<16 | rough<<24
    pub detail_words: Vec<i32>, // nx | ny<<8 | nz<<16 | height<<24
}

#[inline]
fn srgb_u8_to_lin_f64(v: u8) -> f64 {
    let x = f64::from(v) / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lin_f64_to_srgb_u8(v: f64) -> u8 {
    let c = v.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Decode a real Poly Haven 1K CC0 PBR texture directory (`{asset}_{Diffuse,nor_gl,Rough,Displacement}_1k.jpg`)
/// into a physically filtered pure-integer `out_side × out_side` (`64×64`) `MeasuredPbrSurface`
/// with exact SHA-256 provenance receipts for all 4 source maps.
pub fn decode_polyhaven_pbr_surface(
    asset: &str,
    dir: &Path,
    out_side: usize,
) -> Result<MeasuredPbrSurface> {
    if !out_side.is_power_of_two() || out_side < 16 || out_side > 1024 {
        return Err(format!("unsupported PBR atlas side {out_side}"));
    }
    let (dw, dh, diff_rgb, diffuse_sha256) =
        decode_jpeg_rgb(&dir.join(format!("{asset}_Diffuse_1k.jpg")))?;
    let (nw, nh, norm_rgb, normal_sha256) =
        decode_jpeg_rgb(&dir.join(format!("{asset}_nor_gl_1k.jpg")))?;
    let (rw, rh, rough_rgb, rough_sha256) =
        decode_jpeg_rgb(&dir.join(format!("{asset}_Rough_1k.jpg")))?;
    let (hw, hh, disp_rgb, disp_sha256) =
        decode_jpeg_rgb(&dir.join(format!("{asset}_Displacement_1k.jpg")))?;

    let mut base_words = Vec::with_capacity(out_side * out_side);
    let mut detail_words = Vec::with_capacity(out_side * out_side);
    let mut sum_r = 0u64;
    let mut sum_g = 0u64;
    let mut sum_b = 0u64;
    let mut sum_rough = 0u64;

    for ty in 0..out_side {
        for tx in 0..out_side {
            // Linear-light box filter over each source texel block for physically honest mip reduction.
            let x0 = (tx * dw) / out_side;
            let x1 = (((tx + 1) * dw) / out_side).max(x0 + 1).min(dw);
            let y0 = (ty * dh) / out_side;
            let y1 = (((ty + 1) * dh) / out_side).max(y0 + 1).min(dh);
            let mut lr = 0.0;
            let mut lg = 0.0;
            let mut lb = 0.0;
            let mut cnt = 0.0;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let o = (sy * dw + sx) * 3;
                    lr += srgb_u8_to_lin_f64(diff_rgb[o]);
                    lg += srgb_u8_to_lin_f64(diff_rgb[o + 1]);
                    lb += srgb_u8_to_lin_f64(diff_rgb[o + 2]);
                    cnt += 1.0;
                }
            }
            let r8 = lin_f64_to_srgb_u8(lr / cnt);
            let g8 = lin_f64_to_srgb_u8(lg / cnt);
            let b8 = lin_f64_to_srgb_u8(lb / cnt);

            // Box-filter normal vector in tangent space & renormalize.
            let nx0 = (tx * nw) / out_side;
            let nx1 = (((tx + 1) * nw) / out_side).max(nx0 + 1).min(nw);
            let ny0 = (ty * nh) / out_side;
            let ny1 = (((ty + 1) * nh) / out_side).max(ny0 + 1).min(nh);
            let mut nv = [0.0f64; 3];
            for sy in ny0..ny1 {
                for sx in nx0..nx1 {
                    let o = (sy * nw + sx) * 3;
                    nv[0] += (f64::from(norm_rgb[o]) / 255.0) * 2.0 - 1.0;
                    nv[1] += (f64::from(norm_rgb[o + 1]) / 255.0) * 2.0 - 1.0;
                    nv[2] += (f64::from(norm_rgb[o + 2]) / 255.0) * 2.0 - 1.0;
                }
            }
            let nn = normalize3(nv);
            let nx8 = ((nn[0] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            let ny8 = ((nn[1] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            let nz8 = ((nn[2] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;

            // Linear average roughness and height/displacement.
            let sample_avg_r = |buf: &[u8], w: usize, h: usize| -> u8 {
                let ax0 = (tx * w) / out_side;
                let ax1 = (((tx + 1) * w) / out_side).max(ax0 + 1).min(w);
                let ay0 = (ty * h) / out_side;
                let ay1 = (((ty + 1) * h) / out_side).max(ay0 + 1).min(h);
                let mut acc = 0u64;
                let mut n = 0u64;
                for sy in ay0..ay1 {
                    for sx in ax0..ax1 {
                        acc += u64::from(buf[(sy * w + sx) * 3]);
                        n += 1;
                    }
                }
                (acc / n.max(1)).min(255) as u8
            };
            let rough8 = sample_avg_r(&rough_rgb, rw, rh);
            let height8 = sample_avg_r(&disp_rgb, hw, hh);

            sum_r += u64::from(r8);
            sum_g += u64::from(g8);
            sum_b += u64::from(b8);
            sum_rough += u64::from(rough8);

            let base_w = (u32::from(r8)
                | (u32::from(g8) << 8)
                | (u32::from(b8) << 16)
                | (u32::from(rough8) << 24)) as i32;
            let detail_w = (u32::from(nx8)
                | (u32::from(ny8) << 8)
                | (u32::from(nz8) << 16)
                | (u32::from(height8) << 24)) as i32;
            base_words.push(base_w);
            detail_words.push(detail_w);
        }
    }

    let n_px = (out_side * out_side) as u64;
    Ok(MeasuredPbrSurface {
        asset: asset.to_string(),
        license: "CC0-1.0".to_string(),
        source_url: format!("https://polyhaven.com/a/{asset}"),
        side: out_side,
        diffuse_sha256,
        normal_sha256,
        rough_sha256,
        disp_sha256,
        mean_rgb: [
            (sum_r / n_px) as u8,
            (sum_g / n_px) as u8,
            (sum_b / n_px) as u8,
        ],
        mean_roughness: (sum_rough / n_px) as u8,
        base_words,
        detail_words,
    })
}

/// Decoded physically measured `v7` CC0-1.0 PBR material surface targeting locked `WPBR1` (`#447`):
/// - `base_words`: `r8 | (g8<<8) | (b8<<16) | (rough8<<24)`
/// - `detail_words`: `((tnx+128)&255) | (((tny+128)&255)<<8) | (ao8<<16) | (height8<<24)`
#[derive(Debug, Clone, Serialize)]
pub struct MeasuredPbrSurfaceV7 {
    pub slot_name: String,
    pub asset: String,
    pub license: String,
    pub source_url: String,
    pub side: usize,
    pub diffuse_sha256: String,
    pub normal_sha256: String,
    pub rough_sha256: String,
    pub ao_sha256: String,
    pub disp_sha256: String,
    pub mean_rgb: [u8; 3],
    pub mean_roughness: u8,
    pub mean_ao: u8,
    #[serde(skip_serializing)]
    pub base_words: Vec<u32>,
    #[serde(skip_serializing)]
    pub detail_words: Vec<u32>,
}

/// Decode a real Poly Haven 1K CC0-1.0 PBR texture directory (with `slot_manifest.json` or
/// `{asset}_{Diffuse,nor_gl,Rough,AO,Displacement}_1k.jpg`) into a physically box-filtered
/// `out_side × out_side` (`512×512`) `MeasuredPbrSurfaceV7` matching locked `WPBR1` (`#447`).
pub fn decode_polyhaven_pbr_surface_v7(
    slot_name: &str,
    dir: &Path,
    out_side: usize,
) -> Result<MeasuredPbrSurfaceV7> {
    if !out_side.is_power_of_two() || out_side < 16 || out_side > 1024 {
        return Err(format!("unsupported WPBR1 tile_side {out_side}"));
    }
    let manifest_path = dir.join("slot_manifest.json");
    let (asset, source_url, diff_file, norm_file, rough_file, ao_file, disp_file) =
        if manifest_path.exists() {
            let txt = fs::read_to_string(&manifest_path)
                .map_err(|e| format!("read {}: {e}", manifest_path.display()))?;
            let m: Value = serde_json::from_str(&txt)
                .map_err(|e| format!("parse {}: {e}", manifest_path.display()))?;
            let license = m["license"].as_str().unwrap_or("");
            if license != "CC0-1.0" {
                return Err(format!("non-CC0 license '{license}' in {}", manifest_path.display()));
            }
            let asset = m["asset"].as_str().unwrap_or(slot_name).to_string();
            let source_url = m["sourceUrl"]
                .as_str()
                .map(String::from)
                .unwrap_or_else(|| format!("https://polyhaven.com/a/{asset}"));
            let f = &m["files"];
            let get_f = |k: &str, fallback: String| -> String {
                f[k].as_str().map(String::from).unwrap_or(fallback)
            };
            (
                asset.clone(),
                source_url,
                get_f("Diffuse", format!("{asset}_Diffuse_1k.jpg")),
                get_f("nor_gl", format!("{asset}_nor_gl_1k.jpg")),
                get_f("Rough", format!("{asset}_Rough_1k.jpg")),
                get_f("AO", format!("{asset}_AO_1k.jpg")),
                get_f("Displacement", format!("{asset}_Displacement_1k.jpg")),
            )
        } else {
            (
                slot_name.to_string(),
                format!("https://polyhaven.com/a/{slot_name}"),
                format!("{slot_name}_Diffuse_1k.jpg"),
                format!("{slot_name}_nor_gl_1k.jpg"),
                format!("{slot_name}_Rough_1k.jpg"),
                format!("{slot_name}_AO_1k.jpg"),
                format!("{slot_name}_Displacement_1k.jpg"),
            )
        };

    let (dw, dh, diff_rgb, diffuse_sha256) = decode_jpeg_rgb(&dir.join(&diff_file))?;
    let (nw, nh, norm_rgb, normal_sha256) = decode_jpeg_rgb(&dir.join(&norm_file))?;
    let (rw, rh, rough_rgb, rough_sha256) = decode_jpeg_rgb(&dir.join(&rough_file))?;
    let (aw, ah, ao_rgb, ao_sha256) = decode_jpeg_rgb(&dir.join(&ao_file))?;
    let (hw, hh, disp_rgb, disp_sha256) = decode_jpeg_rgb(&dir.join(&disp_file))?;

    let mut base_words = Vec::with_capacity(out_side * out_side);
    let mut detail_words = Vec::with_capacity(out_side * out_side);
    let mut sum_r = 0u64;
    let mut sum_g = 0u64;
    let mut sum_b = 0u64;
    let mut sum_rough = 0u64;
    let mut sum_ao = 0u64;

    for ty in 0..out_side {
        for tx in 0..out_side {
            // Linear-light box filter for albedo RGB.
            let x0 = (tx * dw) / out_side;
            let x1 = (((tx + 1) * dw) / out_side).max(x0 + 1).min(dw);
            let y0 = (ty * dh) / out_side;
            let y1 = (((ty + 1) * dh) / out_side).max(y0 + 1).min(dh);
            let mut lr = 0.0;
            let mut lg = 0.0;
            let mut lb = 0.0;
            let mut cnt = 0.0;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let o = (sy * dw + sx) * 3;
                    lr += srgb_u8_to_lin_f64(diff_rgb[o]);
                    lg += srgb_u8_to_lin_f64(diff_rgb[o + 1]);
                    lb += srgb_u8_to_lin_f64(diff_rgb[o + 2]);
                    cnt += 1.0;
                }
            }
            let r8 = lin_f64_to_srgb_u8(lr / cnt);
            let g8 = lin_f64_to_srgb_u8(lg / cnt);
            let b8 = lin_f64_to_srgb_u8(lb / cnt);

            // Box-filter & renormalize tangent-space normal -> signed [-127, 127] offset by +128!
            let nx0 = (tx * nw) / out_side;
            let nx1 = (((tx + 1) * nw) / out_side).max(nx0 + 1).min(nw);
            let ny0 = (ty * nh) / out_side;
            let ny1 = (((ty + 1) * nh) / out_side).max(ny0 + 1).min(nh);
            let mut nv = [0.0f64; 3];
            for sy in ny0..ny1 {
                for sx in nx0..nx1 {
                    let o = (sy * nw + sx) * 3;
                    nv[0] += (f64::from(norm_rgb[o]) / 255.0) * 2.0 - 1.0;
                    nv[1] += (f64::from(norm_rgb[o + 1]) / 255.0) * 2.0 - 1.0;
                    nv[2] += (f64::from(norm_rgb[o + 2]) / 255.0) * 2.0 - 1.0;
                }
            }
            let nn = normalize3(nv);
            let nx8 = ((nn[0] * 127.0).round() as i32 + 128).clamp(0, 255) as u8;
            let ny8 = ((nn[1] * 127.0).round() as i32 + 128).clamp(0, 255) as u8;

            let sample_avg_r = |buf: &[u8], w: usize, h: usize| -> u8 {
                let ax0 = (tx * w) / out_side;
                let ax1 = (((tx + 1) * w) / out_side).max(ax0 + 1).min(w);
                let ay0 = (ty * h) / out_side;
                let ay1 = (((ty + 1) * h) / out_side).max(ay0 + 1).min(h);
                let mut acc = 0u64;
                let mut n = 0u64;
                for sy in ay0..ay1 {
                    for sx in ax0..ax1 {
                        acc += u64::from(buf[(sy * w + sx) * 3]);
                        n += 1;
                    }
                }
                (acc / n.max(1)).min(255) as u8
            };
            let rough8 = sample_avg_r(&rough_rgb, rw, rh);
            let ao8 = sample_avg_r(&ao_rgb, aw, ah);
            let height8 = sample_avg_r(&disp_rgb, hw, hh);

            sum_r += u64::from(r8);
            sum_g += u64::from(g8);
            sum_b += u64::from(b8);
            sum_rough += u64::from(rough8);
            sum_ao += u64::from(ao8);

            let base_w = u32::from(r8)
                | (u32::from(g8) << 8)
                | (u32::from(b8) << 16)
                | (u32::from(rough8) << 24);
            let detail_w = u32::from(nx8)
                | (u32::from(ny8) << 8)
                | (u32::from(ao8) << 16)
                | (u32::from(height8) << 24);
            base_words.push(base_w);
            detail_words.push(detail_w);
        }
    }

    let n_px = (out_side * out_side) as u64;
    Ok(MeasuredPbrSurfaceV7 {
        slot_name: slot_name.to_string(),
        asset,
        license: "CC0-1.0".to_string(),
        source_url,
        side: out_side,
        diffuse_sha256,
        normal_sha256,
        rough_sha256,
        ao_sha256,
        disp_sha256,
        mean_rgb: [
            (sum_r / n_px) as u8,
            (sum_g / n_px) as u8,
            (sum_b / n_px) as u8,
        ],
        mean_roughness: (sum_rough / n_px) as u8,
        mean_ao: (sum_ao / n_px) as u8,
        base_words,
        detail_words,
    })
}
