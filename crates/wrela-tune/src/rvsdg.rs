//! Lossless Rust representation of Lean's exported RVSDG JSON (`CompileProd.exportRvsdgJson`)
//! and certified rewrite rule catalog (`CompileProd.exportRewriteCatalogJson`).
//!
//! Rust remains 100% syntax-blind and semantics-blind: no `.Wrela` lexer, parser,
//! surface AST, or typechecker exists here.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// One certified Tier 1 or Tier 2 rule signature exported by `wrela-oracle export-rules`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CertifiedRuleEntry {
    pub tier: u8,
    pub name: String,
    pub lhs: String,
    pub rhs: String,
    pub guard: String,
}

/// Complete certified rule catalog exported by `wrela-oracle export-rules`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuleCatalog {
    pub tier1_count: usize,
    pub tier2_count: usize,
    pub rules: Vec<CertifiedRuleEntry>,
}

impl RuleCatalog {
    pub fn tier1_rules(&self) -> impl Iterator<Item = &CertifiedRuleEntry> {
        self.rules.iter().filter(|r| r.tier == 1)
    }

    pub fn tier2_rules(&self) -> impl Iterator<Item = &CertifiedRuleEntry> {
        self.rules.iter().filter(|r| r.tier == 2)
    }

    pub fn has_tier1(&self, name: &str) -> bool {
        self.rules.iter().any(|r| r.tier == 1 && r.name == name)
    }

    pub fn has_tier2(&self, name: &str) -> bool {
        self.rules.iter().any(|r| r.tier == 2 && r.name == name)
    }
}

/// Synthesized `MemoryLayout` exported by Lean's `DeclLower` / `DeclPipeline`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclLayoutJson {
    #[serde(rename = "stateBytes")]
    pub state_bytes: usize,
    #[serde(rename = "inputBytes")]
    pub input_bytes: usize,
    #[serde(rename = "tableBytes")]
    pub table_bytes: usize,
    #[serde(rename = "outputBytes")]
    pub output_bytes: usize,
    #[serde(rename = "evalBytes")]
    pub eval_bytes: usize,
    #[serde(rename = "scratchBytes")]
    pub scratch_bytes: usize,
}

impl DeclLayoutJson {
    pub fn to_host_layout(self) -> wrela_host::MemoryLayout {
        wrela_host::MemoryLayout {
            state_bytes: self.state_bytes,
            input_bytes: self.input_bytes,
            table_bytes: self.table_bytes,
            output_bytes: self.output_bytes,
            eval_bytes: self.eval_bytes,
            scratch_bytes: self.scratch_bytes,
            max_ast_nodes: wrela_host::MemoryLayout::default_micro().max_ast_nodes,
        }
    }
}

/// Declarative lowering tags emitted by Lean (`WrelaSpec.LowerTags`) for
/// syntax-blind automatic frontier pass dispatch in `crates/wrela-tune`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LowerTagsJson {
    #[serde(rename = "worldName")]
    pub world_name: String,
    #[serde(default)]
    pub shapes: Vec<String>,
    #[serde(default)]
    pub cortices: Vec<String>,
    #[serde(default)]
    pub dynamics: Vec<String>,
    #[serde(default)]
    pub laws: Vec<String>,
    #[serde(default)]
    pub probes: Vec<String>,
    #[serde(default)]
    pub steps: Vec<String>,
    #[serde(rename = "localityRadius", default)]
    pub locality_radius: u32,
    #[serde(rename = "landauerRewind", default)]
    pub landauer_rewind: bool,
    #[serde(rename = "parallelCommutative", default)]
    pub parallel_commutative: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TunePassJson {
    pub name: String,
    #[serde(default)]
    pub arg: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneEntryJson {
    pub target: String,
    #[serde(default)]
    pub passes: Vec<TunePassJson>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TuneDeclJson {
    pub name: String,
    #[serde(default)]
    pub entries: Vec<TuneEntryJson>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeclMetaJson {
    pub world: String,
    pub layout: DeclLayoutJson,
    pub tags: LowerTagsJson,
    #[serde(default)]
    pub tunes: Vec<TuneDeclJson>,
}

/// Exported top-level RVSDG program (`exportRvsdgJson`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RvsdgProgJson {
    #[serde(rename = "tableBytesHex")]
    pub table_bytes_hex: String,
    pub fns: Vec<RvsdgFnJson>,
    #[serde(default, rename = "declMeta")]
    pub decl_meta: Option<DeclMetaJson>,
}

impl RvsdgProgJson {
    // A replayed trace that touches any law is ineligible for a live swap.
    pub(crate) fn protects_law(&self, f: &RvsdgFnJson) -> bool {
        self.decl_meta.as_ref().is_some_and(|meta| {
            f.name.strip_prefix("law_").is_some_and(|name| meta.tags.laws.iter().any(|law| law == name))
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BindingJson {
    pub name: String,
    pub ty: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SliceRefJson {
    pub seg: String,
    pub off: u64,
    pub len: u64,
    #[serde(rename = "isMut")]
    pub is_mut: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RvsdgFnJson {
    pub name: String,
    pub export: String,
    pub kind: String,
    #[serde(rename = "isComptime")]
    pub is_comptime: bool,
    pub params: Vec<BindingJson>,
    pub locals: Vec<BindingJson>,
    pub slices: Vec<SliceRefJson>,
    #[serde(rename = "retTy")]
    pub ret_ty: String,
    pub body: RvsdgRegionJson,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchArmJson {
    pub tag: u64,
    pub b: RvsdgRegionJson,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "k")]
pub enum RvsdgExprJson {
    #[serde(rename = "lit")]
    Lit { ty: String, v: String },
    #[serde(rename = "var")]
    Var { n: String },
    #[serde(rename = "binop")]
    Binop {
        ty: String,
        op: String,
        a: Box<RvsdgExprJson>,
        b: Box<RvsdgExprJson>,
    },
    #[serde(rename = "unop")]
    Unop {
        ty: String,
        op: String,
        a: Box<RvsdgExprJson>,
    },
    #[serde(rename = "load")]
    Load {
        seg: String,
        ty: String,
        idx: Box<RvsdgExprJson>,
    },
    #[serde(rename = "sizeOf")]
    SizeOf { ty: String },
    #[serde(rename = "alignOf")]
    AlignOf { ty: String },
    #[serde(rename = "offsetOf")]
    OffsetOf { fields: Vec<String>, i: u64 },
    #[serde(rename = "lane")]
    Lane {
        op: String,
        a: Box<RvsdgExprJson>,
        b: Box<RvsdgExprJson>,
    },
    #[serde(rename = "cast")]
    Cast {
        ty: String,
        a: Box<RvsdgExprJson>,
    },
    #[serde(rename = "enumMk")]
    EnumMk {
        ty: String,
        tag: u64,
        p: Box<RvsdgExprJson>,
    },
    #[serde(rename = "structMk")]
    StructMk {
        ty: String,
        fs: Vec<RvsdgExprJson>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "k")]
pub enum RvsdgRegionJson {
    #[serde(rename = "noop")]
    Noop,
    #[serde(rename = "seq")]
    Seq {
        a: Box<RvsdgRegionJson>,
        b: Box<RvsdgRegionJson>,
    },
    #[serde(rename = "assign")]
    Assign { n: String, e: RvsdgExprJson },
    #[serde(rename = "store")]
    Store {
        slice: SliceRefJson,
        ty: String,
        idx: RvsdgExprJson,
        e: RvsdgExprJson,
    },
    #[serde(rename = "call")]
    Call {
        #[serde(rename = "fn")]
        fn_name: String,
        res: String,
        args: Vec<RvsdgExprJson>,
    },
    #[serde(rename = "assignComptime")]
    AssignComptime {
        n: String,
        #[serde(rename = "fn")]
        fn_name: String,
        args: Vec<RvsdgExprJson>,
    },
    #[serde(rename = "comptimeFor")]
    ComptimeFor {
        v: String,
        lo: u64,
        hi: u64,
        b: Box<RvsdgRegionJson>,
    },
    #[serde(rename = "bakeLut")]
    BakeLut {
        off: u64,
        vs: Vec<RvsdgExprJson>,
    },
    #[serde(rename = "gamma")]
    Gamma {
        c: RvsdgExprJson,
        t: Box<RvsdgRegionJson>,
        e: Box<RvsdgRegionJson>,
    },
    #[serde(rename = "theta")]
    Theta {
        c: RvsdgExprJson,
        b: Box<RvsdgRegionJson>,
    },
    #[serde(rename = "brk")]
    Brk,
    #[serde(rename = "switch")]
    Switch {
        sc: RvsdgExprJson,
        arms: Vec<SwitchArmJson>,
        d: Box<RvsdgRegionJson>,
    },
    #[serde(rename = "catchBreak")]
    CatchBreak {
        b: Box<RvsdgRegionJson>,
        ob: Box<RvsdgRegionJson>,
    },
    #[serde(rename = "ret")]
    Ret { e: RvsdgExprJson },
}

/// Scalar type check matching `RewriteRules.isScalarTy`.
pub fn is_scalar_ty(ty: &str) -> bool {
    matches!(
        ty,
        "i8" | "u8" | "i16" | "u16" | "i32" | "i64" | "fix16" | "q15" | "q12" | "bam16" | "v128"
    )
}

/// Scalar bit width matching `Types.Ty.scalarWidth`.
pub fn scalar_width(ty: &str) -> u32 {
    match ty {
        "i8" | "u8" => 8,
        "i16" | "u16" | "fix16" | "q15" | "q12" | "bam16" => 16,
        "i32" => 32,
        "i64" => 64,
        "v128" => 128,
        _ => 0,
    }
}

/// Bitmask to scalar width matching `Val.maskToWidth`.
pub fn mask_to_width(width: u32, v: u128) -> u128 {
    match width {
        0 => 0,
        128 => v,
        w => v & ((1u128 << w) - 1),
    }
}

/// Read/write footprint of an expression or region, mirroring `Rvsdg.regionsIndependent`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Footprint {
    pub read_vars: BTreeSet<String>,
    pub write_vars: BTreeSet<String>,
    pub read_segs: BTreeSet<String>,
    pub write_segs: BTreeSet<String>,
}

impl Footprint {
    pub fn union_with(&mut self, other: &Footprint) {
        self.read_vars.extend(other.read_vars.iter().cloned());
        self.write_vars.extend(other.write_vars.iter().cloned());
        self.read_segs.extend(other.read_segs.iter().cloned());
        self.write_segs.extend(other.write_segs.iter().cloned());
    }

    pub fn independent(&self, other: &Footprint) -> bool {
        self.write_vars.is_disjoint(&other.write_vars)
            && self.write_vars.is_disjoint(&other.read_vars)
            && self.read_vars.is_disjoint(&other.write_vars)
            && self.write_segs.is_disjoint(&other.write_segs)
            && self.write_segs.is_disjoint(&other.read_segs)
            && self.read_segs.is_disjoint(&other.write_segs)
    }
}

pub fn expr_footprint(e: &RvsdgExprJson, fp: &mut Footprint) {
    match e {
        RvsdgExprJson::Lit { .. }
        | RvsdgExprJson::SizeOf { .. }
        | RvsdgExprJson::AlignOf { .. }
        | RvsdgExprJson::OffsetOf { .. } => {}
        RvsdgExprJson::Var { n } => {
            fp.read_vars.insert(n.clone());
        }
        RvsdgExprJson::Binop { a, b, .. } | RvsdgExprJson::Lane { a, b, .. } => {
            expr_footprint(a, fp);
            expr_footprint(b, fp);
        }
        RvsdgExprJson::Unop { a, .. }
        | RvsdgExprJson::Cast { a, .. }
        | RvsdgExprJson::EnumMk { p: a, .. } => {
            expr_footprint(a, fp);
        }
        RvsdgExprJson::Load { seg, idx, .. } => {
            fp.read_segs.insert(seg.clone());
            expr_footprint(idx, fp);
        }
        RvsdgExprJson::StructMk { fs, .. } => {
            for f in fs {
                expr_footprint(f, fp);
            }
        }
    }
}

pub fn region_footprint(r: &RvsdgRegionJson) -> Footprint {
    let mut fp = Footprint::default();
    collect_region_footprint(r, &mut fp);
    fp
}

fn collect_region_footprint(r: &RvsdgRegionJson, fp: &mut Footprint) {
    match r {
        RvsdgRegionJson::Noop | RvsdgRegionJson::Brk => {}
        RvsdgRegionJson::Seq { a, b } => {
            collect_region_footprint(a, fp);
            collect_region_footprint(b, fp);
        }
        RvsdgRegionJson::Assign { n, e } => {
            fp.write_vars.insert(n.clone());
            expr_footprint(e, fp);
        }
        RvsdgRegionJson::Store { slice, idx, e, .. } => {
            fp.write_segs.insert(slice.seg.clone());
            expr_footprint(idx, fp);
            expr_footprint(e, fp);
        }
        RvsdgRegionJson::Call { res, args, .. } => {
            if !res.is_empty() {
                fp.write_vars.insert(res.clone());
            }
            for a in args {
                expr_footprint(a, fp);
            }
        }
        RvsdgRegionJson::AssignComptime { n, args, .. } => {
            fp.write_vars.insert(n.clone());
            for a in args {
                expr_footprint(a, fp);
            }
        }
        RvsdgRegionJson::ComptimeFor { v, b, .. } => {
            fp.write_vars.insert(v.clone());
            collect_region_footprint(b, fp);
        }
        RvsdgRegionJson::BakeLut { vs, .. } => {
            fp.write_segs.insert("table".to_string());
            for v in vs {
                expr_footprint(v, fp);
            }
        }
        RvsdgRegionJson::Gamma { c, t, e } => {
            expr_footprint(c, fp);
            collect_region_footprint(t, fp);
            collect_region_footprint(e, fp);
        }
        RvsdgRegionJson::Theta { c, b } => {
            expr_footprint(c, fp);
            collect_region_footprint(b, fp);
        }
        RvsdgRegionJson::Switch { sc, arms, d } => {
            expr_footprint(sc, fp);
            for arm in arms {
                collect_region_footprint(&arm.b, fp);
            }
            collect_region_footprint(d, fp);
        }
        RvsdgRegionJson::CatchBreak { b, ob } => {
            collect_region_footprint(b, fp);
            collect_region_footprint(ob, fp);
        }
        RvsdgRegionJson::Ret { e } => {
            expr_footprint(e, fp);
        }
    }
}

/// A single Lean-compatible `RewriteStep` wire token.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum LeanRewriteStep {
    Tier1 {
        fn_idx: usize,
        r_path: Vec<&'static str>,
        slot: usize,
        e_path: Vec<&'static str>,
        rule: String,
    },
    Tier2 {
        fn_idx: usize,
        r_path: Vec<&'static str>,
        rule: String,
    },
}

impl LeanRewriteStep {
    pub fn render(&self) -> String {
        match self {
            Self::Tier1 {
                fn_idx,
                r_path,
                slot,
                e_path,
                rule,
            } => {
                let rp = if r_path.is_empty() {
                    "-".to_string()
                } else {
                    r_path.join("/")
                };
                let ep = if e_path.is_empty() {
                    "-".to_string()
                } else {
                    e_path.join("/")
                };
                format!("t1:{fn_idx}:{rp}:{slot}:{ep}:{rule}")
            }
            Self::Tier2 {
                fn_idx,
                r_path,
                rule,
            } => {
                let rp = if r_path.is_empty() {
                    "-".to_string()
                } else {
                    r_path.join("/")
                };
                format!("t2:{fn_idx}:{rp}:{rule}")
            }
        }
    }
}

pub fn render_trace(steps: &[LeanRewriteStep]) -> String {
    steps
        .iter()
        .map(LeanRewriteStep::render)
        .collect::<Vec<_>>()
        .join(";")
}
