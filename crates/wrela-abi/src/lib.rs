//! Named, segment-relative access to the Lean-generated V2 SoA manifest.
//! The oracle metadata is the trusted link between a particular artifact and ABI.
use serde::Deserialize;
use serde_json::Value;
use std::ops::Range;

/// Evaluate a named probe over a snapshot without advancing the running world.
pub trait ProbeEvaluator {
    fn evaluate_probe(
        &mut self,
        manifest: &CartridgeManifest,
        name: &str,
        state: &[u8],
        input: &[u8],
        output: &[u8],
    ) -> Result<Value, String>;
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Layout {
    pub state_bytes: usize,
    pub input_bytes: usize,
    pub table_bytes: usize,
    pub output_bytes: usize,
    pub eval_bytes: usize,
    pub scratch_bytes: usize,
    pub max_ast_nodes: usize,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Column {
    name: String,
    seg: String,
    ty: String,
    off: usize,
    elem_bytes: usize,
    elem_mult: usize,
    card: usize,
    bytes: usize,
}

impl Column {
    fn range(&self, index: usize) -> Result<Range<usize>, String> {
        let width = self.elem_bytes * self.elem_mult;
        if index >= self.card / self.elem_mult {
            return Err(format!("{} index {index} out of range", self.name));
        }
        let start = self.off + index * width;
        Ok(start..start + width)
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Channel {
    name: String,
    dir: String,
    cap: u32,
    tail_off: usize,
    count_off: usize,
    ring_cols: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Probe {
    name: String,
    ty: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Schema {
    version: u32,
    abi_hash: u64,
    layout: Layout,
    columns: Vec<Column>,
    channels: Vec<Channel>,
    probes: Vec<Probe>,
}

#[derive(Debug)]
pub struct CartridgeManifest {
    schema: Schema,
    fingerprint: u64,
}

pub fn fingerprint(data: &[u8]) -> u64 {
    data.iter().fold(14695981039346656037u64, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(1099511628211)
    })
}

impl CartridgeManifest {
    pub fn parse(value: &Value) -> Result<Self, String> {
        let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
        let schema: Schema = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        if schema.version != 2 {
            return Err("expected V2 manifest".into());
        }
        let l = schema.layout;
        let mut total = 0u64;
        for n in [
            l.state_bytes,
            l.input_bytes,
            l.table_bytes,
            l.output_bytes,
            l.eval_bytes,
            l.scratch_bytes,
        ] {
            total = total.checked_add(n as u64).ok_or("segment overflow")?;
            if n == 0 || n % 64 != 0 || total > u32::MAX as u64 {
                return Err("invalid segment size".into());
            }
        }
        let mut names = std::collections::HashSet::new();
        let mut spans = Vec::new();
        for c in &schema.columns {
            let cap = match c.seg.as_str() {
                "state" if c.off >= 64 => l.state_bytes,
                "input" => l.input_bytes,
                "output" => l.output_bytes,
                "table" => l.table_bytes,
                _ => return Err(format!("invalid segment for {}", c.name)),
            };
            if c.elem_bytes == 0
                || c.elem_mult == 0
                || c.card % c.elem_mult != 0
                || c.elem_bytes.checked_mul(c.card) != Some(c.bytes)
                || c.elem_bytes.checked_mul(c.elem_mult).is_none()
                || c.off % 64 != 0
                || c.off > cap
                || c.bytes > cap - c.off
                || !names.insert(&c.name)
            {
                return Err(format!("invalid column {}", c.name));
            }
            if c.bytes > 0 {
                spans.push((&c.seg, c.off, c.off + c.bytes));
            }
        }
        spans.sort_unstable();
        if spans
            .windows(2)
            .any(|w| w[0].0 == w[1].0 && w[0].2 > w[1].1)
        {
            return Err("overlapping columns".into());
        }
        let m = Self {
            schema,
            fingerprint: fingerprint(&bytes),
        };
        for ch in &m.schema.channels {
            if ch.cap == 0 || ch.ring_cols.is_empty() {
                return Err("invalid channel".into());
            }
            for (suffix, off) in [("tail", ch.tail_off), ("count", ch.count_off)] {
                let c = m.column(&format!("channel.{}.{suffix}", ch.name))?;
                if c.off != off || c.seg != ch.dir || c.bytes != 4 || c.ty != "u32" {
                    return Err("invalid ring cursor".into());
                }
            }
            for name in &ch.ring_cols {
                let c = m.column(name)?;
                if c.seg != ch.dir
                    || c.card / c.elem_mult != ch.cap as usize
                    || !(name == &format!("channel.{}.ring", ch.name)
                        || name.starts_with(&format!("channel.{}.ring.", ch.name)))
                {
                    return Err("invalid ring column".into());
                }
            }
        }
        Ok(m)
    }
    pub fn layout(&self) -> Layout {
        self.schema.layout
    }
    pub fn same_manifest(&self, other: &Self) -> bool {
        self.fingerprint == other.fingerprint
    }
    pub fn abi_hash(&self) -> u64 {
        self.schema.abi_hash
    }
    pub fn verify(&self, artifact: &[u8], metadata: &Value) -> Result<(), String> {
        if metadata["abiHash"].as_u64() != Some(self.abi_hash())
            || metadata["manifestHash"].as_u64() != Some(self.fingerprint)
            || metadata["artifactHash"].as_u64() != Some(fingerprint(artifact))
        {
            return Err("artifact and manifest disagree with oracle metadata".into());
        }
        Ok(())
    }
    fn column(&self, name: &str) -> Result<&Column, String> {
        self.schema
            .columns
            .iter()
            .find(|c| c.name == name)
            .ok_or_else(|| format!("unknown column {name}"))
    }
    pub fn read_field<T: Field>(
        &self,
        state: &[u8],
        name: &str,
        index: usize,
    ) -> Result<T, String> {
        if state.len() != self.layout().state_bytes {
            return Err("wrong state size".into());
        }
        let mut raw = Vec::new();
        for suffix in T::COMPONENTS {
            let key = format!("{name}{suffix}");
            let c = self
                .column(&key)
                .or_else(|_| self.column(&format!("field.{key}")))
                .or_else(|_| self.column(&format!("entity.{key}")))?;
            if c.seg != "state" || !T::matches_type(&c.ty) {
                return Err(format!("wrong field type for {name}"));
            }
            raw.extend_from_slice(&state[c.range(index)?]);
        }
        T::decode(&raw).ok_or_else(|| format!("wrong width for {name}"))
    }
    pub fn probe_type(&self, name: &str) -> Result<&str, String> {
        self.schema
            .probes
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.ty.as_str())
            .ok_or_else(|| format!("unknown probe {name}"))
    }
    /// Message bytes concatenate the ring columns in manifest order. A full ring drops the message.
    pub fn push_channel(&self, input: &mut [u8], name: &str, msg: &[u8]) -> Result<bool, String> {
        let ch = self
            .schema
            .channels
            .iter()
            .find(|c| c.name == name && c.dir == "input")
            .ok_or("unknown input channel")?;
        if input.len() != self.layout().input_bytes {
            return Err("wrong input size".into());
        }
        let read = |off: usize| u32::from_le_bytes(input[off..off + 4].try_into().unwrap());
        let count = read(ch.count_off);
        if count >= ch.cap {
            return Ok(false);
        }
        let tail = read(ch.tail_off) % ch.cap;
        let ranges = ch
            .ring_cols
            .iter()
            .map(|n| self.column(n)?.range(tail as usize))
            .collect::<Result<Vec<_>, _>>()?;
        let width = ranges
            .iter()
            .try_fold(0usize, |n, r| n.checked_add(r.len()));
        if width != Some(msg.len()) {
            return Err("invalid message width".into());
        }
        let mut remaining = msg;
        for r in ranges {
            let (chunk, rest) = remaining.split_at(r.len());
            input[r].copy_from_slice(chunk);
            remaining = rest;
        }
        input[ch.tail_off..ch.tail_off + 4].copy_from_slice(&((tail + 1) % ch.cap).to_le_bytes());
        input[ch.count_off..ch.count_off + 4].copy_from_slice(&(count + 1).to_le_bytes());
        Ok(true)
    }
}

pub trait Field: Sized {
    const TYPE: &'static str;
    const COMPONENTS: &'static [&'static str] = &[""];
    fn matches_type(tag: &str) -> bool {
        tag == Self::TYPE
    }
    fn decode(bytes: &[u8]) -> Option<Self>;
}

fn lanes<T: Field, const N: usize>(bytes: &[u8]) -> Option<[T; N]> {
    if bytes.is_empty() || bytes.len() % N != 0 {
        return None;
    }
    bytes
        .chunks_exact(bytes.len() / N)
        .map(T::decode)
        .collect::<Option<Vec<_>>>()?
        .try_into()
        .ok()
}

macro_rules! scalar {
    ($t:ty, $tag:literal, $raw:ty, $convert:expr) => {
        impl Field for $t {
            const TYPE: &'static str = $tag;
            fn decode(bytes: &[u8]) -> Option<Self> {
                Some(($convert)(<$raw>::from_le_bytes(bytes.try_into().ok()?)))
            }
        }
        impl Field for [$t; 3] {
            const TYPE: &'static str = $tag;
            const COMPONENTS: &'static [&'static str] = &[".x", ".y", ".z"];
            fn decode(bytes: &[u8]) -> Option<Self> {
                lanes(bytes)
            }
        }
        impl Field for [$t; 8] {
            const TYPE: &'static str = concat!("fiber8<", $tag, ">");
            fn decode(bytes: &[u8]) -> Option<Self> {
                lanes(bytes)
            }
        }
    };
    ($t:ty, $tag:literal) => {
        scalar!($t, $tag, $t, std::convert::identity);
    };
    (new $name:ident, $tag:literal, $raw:ty) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub struct $name(pub $raw);
        scalar!($name, $tag, $raw, $name);
    };
}
scalar!(i8, "i8");
scalar!(i16, "i16");
scalar!(i32, "i32");
scalar!(i64, "i64");
scalar!(u8, "u8");
scalar!(u16, "u16");
scalar!(u32, "u32");
scalar!(u64, "u64");
scalar!(new Sat8, "sat8", i8);
scalar!(new Sat16, "sat16", i16);
scalar!(new Sat32, "sat32", i32);
scalar!(new Sat64, "sat64", i64);
scalar!(new Fix16, "fix16", i16);
scalar!(new Q15, "q15", i16);
scalar!(new Q12, "q12", i16);
scalar!(new Bam16, "bam16", u16);

impl Field for bool {
    const TYPE: &'static str = "bool";
    fn decode(bytes: &[u8]) -> Option<Self> {
        let [v] = bytes else {
            return None;
        };
        Some(*v != 0)
    }
}

impl Field for [u32; 128] {
    const TYPE: &'static str = "hv4k";
    fn decode(bytes: &[u8]) -> Option<Self> {
        lanes(bytes)
    }
}
impl Field for [i16; 24] {
    const TYPE: &'static str = "leech24";
    fn decode(bytes: &[u8]) -> Option<Self> {
        lanes(bytes)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Index(pub u32);
impl Field for Index {
    const TYPE: &'static str = "idx";
    fn matches_type(tag: &str) -> bool {
        tag.starts_with("idx<") && tag.ends_with('>') && tag.len() > 5
    }
    fn decode(bytes: &[u8]) -> Option<Self> {
        u32::decode(bytes).map(Index)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct Vec3Fix16(pub [i16; 3]);
impl Field for Vec3Fix16 {
    const TYPE: &'static str = "fix16";
    const COMPONENTS: &'static [&'static str] = &[".x", ".y", ".z"];
    fn decode(bytes: &[u8]) -> Option<Self> {
        lanes(bytes).map(Self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_fields_preserve_width_and_signedness() {
        assert_eq!(i64::decode(&i64::MIN.to_le_bytes()), Some(i64::MIN));
        assert_eq!(Sat8::decode(&[255]), Some(Sat8(-1)));
        assert_eq!(Bam16::decode(&[0x80, 0xff]), Some(Bam16(0xff80)));
        assert_eq!(bool::decode(&[1]), Some(true));
        assert_eq!(bool::decode(&[1, 0]), None);
        assert!(Index::matches_type("idx<Column>"));
        assert!(!Index::matches_type("u32"));
        assert!(!Index::matches_type("idx<>"));
    }

    #[test]
    fn multiword_fields_preserve_lane_order() {
        let words = [1i16, -2, 3, -4, 5, -6, 7, -8];
        let bytes: Vec<_> = words.into_iter().flat_map(i16::to_le_bytes).collect();
        assert_eq!(<[Q15; 8]>::decode(&bytes), Some(words.map(Q15)));
        assert_eq!(<[Q15; 8]>::decode(&bytes[..8]), None);
        assert_eq!(Vec3Fix16::decode(&bytes[..6]), Some(Vec3Fix16([1, -2, 3])));
        assert_eq!(<[i16; 24]>::decode(&[255; 48]), Some([-1; 24]));
        let mut hv = [0; 512];
        hv[511] = 0x80;
        assert_eq!(<[u32; 128]>::decode(&hv).unwrap()[127], 0x8000_0000);
    }
}
