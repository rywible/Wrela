//! Offline import of decoded material samples. JPEG decoding, byte layout
//! and receipts live here. The reduction rule and all use of the samples
//! belong to Wrela. Nothing in this module links to the display worker.
use crate::{optical_miner::CompiledOracle, oracle::OracleWorker};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fmt::Write as _, fs, path::Path};
use zune_jpeg::{zune_core::bytestream::ZCursor, JpegDecoder};

const CATALOG: &[u8] = include_bytes!("../../../cartridges/bench_v2/northlight_materials.json");
const QUADS: usize = 4096;
type Result<T> = std::result::Result<T, String>;

fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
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
}
