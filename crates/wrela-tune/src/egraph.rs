//! Stratified `egg` e-graph saturation and Top-K diverse candidate extraction.
//!
//! Strictly separates:
//! - **Stratum 1 (Tier 2)**: Macro-structural RVSDG saturation (`RegionLang`)
//!   handling dead control flow, `seq` associativity/noops, `switch` folding,
//!   and independent slice/assign commutation (`regionsIndependent`).
//! - **Stratum 2 (Tier 1)**: Local SIMD128 & `BitVec` peephole saturation
//!   (`ExprLang`) with AC canonicalization and `BackoffScheduler` to prevent
//!   factorial e-graph explosion.
//! - **Stratum 3 (Tier 2 cleanup)**: Post-peephole structural saturation that
//!   folds branches/loops whose conditions became constants during Stratum 2.
//!
//! Every candidate's `RewriteTrace` is derived directly from `egg`'s
//! `FlatExplanation` proof steps and verified by Lean `CompileProd.lean`.

use crate::bench::CpuTarget;
use crate::cost::{
    analyze_expr_metrics, diverse_cost_profiles_for_target, ershov_combine, AnalyticalMetrics,
    CostProfile,
};
use crate::rvsdg::{
    expr_footprint, is_scalar_ty, mask_to_width, render_trace, scalar_width, Footprint,
    LeanRewriteStep, RuleCatalog, RvsdgExprJson, RvsdgProgJson, RvsdgRegionJson, SliceRefJson,
    SwitchArmJson,
};
use egg::{
    define_language, Analysis, Applier, BackoffScheduler, Condition, CostFunction, DidMerge,
    EGraph, Extractor, FlatTerm, Id, Language, Pattern, RecExpr, Rewrite, Runner, Subst, Symbol,
    Var,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::str::FromStr;

/// Identity swizzle vector (`bytes [0, 1, ..., 15]` little-endian), matching
/// `idSwizzleVec` in `spec/WrelaSpec/RewriteRules.lean`.
use crate::generated_rules::GENERATED_ID_SWIZZLE_V128 as ID_SWIZZLE_VEC;

/// Aggregate saturation telemetry across Tier 1 and Tier 2 e-graphs.
#[derive(Clone, Debug, Default)]
pub struct SaturationStats {
    pub tier2_egraphs_run: usize,
    pub tier1_egraphs_run: usize,
    pub total_tier2_nodes: usize,
    pub total_tier1_nodes: usize,
    pub profiles_evaluated: usize,
    pub raw_candidates: usize,
    pub unique_candidates: usize,
}

/// One extracted candidate optimization trace ready for Lean certification and
/// in-process `wrela-host` benchmarking.
#[derive(Clone, Debug)]
pub struct CandidateKernel {
    pub id: usize,
    pub profile_name: String,
    pub stage_tag: String,
    pub steps: Vec<LeanRewriteStep>,
    pub trace: String,
    pub analytical_cost: u64,
    pub metrics: AnalyticalMetrics,
}

// ============================================================================
// Stratum 2 (Tier 1): Expression E-Graph (`ExprLang`)
// ============================================================================

define_language! {
    pub enum ExprLang {
        "bxor" = Bxor([Id; 3]),
        "band" = Band([Id; 3]),
        "bor" = Bor([Id; 3]),
        "add" = Add([Id; 3]),
        "sub" = Sub([Id; 3]),
        "mul" = Mul([Id; 3]),
        "div" = Div([Id; 3]),
        "rem" = Rem([Id; 3]),
        "shl" = Shl([Id; 3]),
        "shr" = Shr([Id; 3]),
        "eq" = Eq([Id; 3]),
        "ne" = Ne([Id; 3]),
        "lt" = Lt([Id; 3]),
        "gt" = Gt([Id; 3]),
        "le" = Le([Id; 3]),
        "ge" = Ge([Id; 3]),
        "bnot" = Bnot([Id; 2]),
        "neg" = Neg([Id; 2]),
        "lnot" = Lnot([Id; 2]),
        "lane" = Lane([Id; 3]),
        "lit" = Lit([Id; 2]),
        "var" = Var(Id),
        "load" = Load([Id; 3]),
        "cast" = Cast([Id; 2]),
        "enumMk" = EnumMk([Id; 3]),
        "structMk" = StructMk(Box<[Id]>),
        "sizeOf" = SizeOf(Id),
        "alignOf" = AlignOf(Id),
        "offsetOf" = OffsetOf(Box<[Id]>),
        Symbol(Symbol),
    }
}

#[derive(Clone, Debug, Default)]
pub struct ExprData {
    pub sym: Option<Symbol>,
    pub lit: Option<(String, u128)>,
    pub canonical_rank: u64,
    pub is_masked_i32: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ExprAnalysis;

impl Analysis<ExprLang> for ExprAnalysis {
    type Data = ExprData;

    fn make(egraph: &EGraph<ExprLang, Self>, enode: &ExprLang) -> Self::Data {
        match enode {
            ExprLang::Symbol(s) => ExprData {
                sym: Some(*s),
                lit: None,
                canonical_rank: fnv_sym(s.as_str()),
                is_masked_i32: false,
            },
            ExprLang::Lit([ty_id, val_id]) => {
                let ty = egraph[*ty_id].data.sym.map(|s| s.as_str().to_string());
                let val = egraph[*val_id]
                    .data
                    .sym
                    .and_then(|s| parse_u128_dec_or_hex(s.as_str()));
                let lit = match (ty, val) {
                    (Some(t), Some(v)) => Some((t, v)),
                    _ => None,
                };
                let is_masked_i32 = matches!(&lit, Some((t, v)) if t == "i32" && mask_to_width(32, *v) == *v);
                let rank = lit
                    .as_ref()
                    .map(|(_, v)| (*v as u64).wrapping_mul(31))
                    .unwrap_or(1);
                ExprData {
                    sym: None,
                    lit,
                    canonical_rank: rank,
                    is_masked_i32,
                }
            }
            other => {
                let mut h = fnv_sym(&other.to_string());
                for &c in other.children() {
                    h = h.wrapping_mul(1_099_511_628_211) ^ egraph[c].data.canonical_rank;
                }
                let is_masked_i32 = match other {
                    ExprLang::Cast([ty_id, _])
                    | ExprLang::Band([ty_id, _, _])
                    | ExprLang::Bor([ty_id, _, _])
                    | ExprLang::Bxor([ty_id, _, _])
                    | ExprLang::Shl([ty_id, _, _])
                    | ExprLang::Add([ty_id, _, _])
                    | ExprLang::Sub([ty_id, _, _])
                    | ExprLang::Mul([ty_id, _, _]) => egraph[*ty_id]
                        .data
                        .sym
                        .map(|s| s.as_str() == "i32")
                        .unwrap_or(false),
                    _ => false,
                };
                ExprData {
                    sym: None,
                    lit: None,
                    canonical_rank: h,
                    is_masked_i32,
                }
            }
        }
    }

    fn merge(&mut self, a: &mut Self::Data, b: Self::Data) -> DidMerge {
        let mut changed = false;
        if a.sym.is_none() && b.sym.is_some() {
            a.sym = b.sym;
            changed = true;
        }
        if a.lit.is_none() && b.lit.is_some() {
            a.lit = b.lit;
            changed = true;
        }
        if b.canonical_rank < a.canonical_rank {
            a.canonical_rank = b.canonical_rank;
            changed = true;
        }
        let prev_masked = a.is_masked_i32;
        a.is_masked_i32 &= b.is_masked_i32;
        if a.is_masked_i32 != prev_masked {
            changed = true;
        }
        DidMerge(changed, false)
    }
}

fn fnv_sym(s: &str) -> u64 {
    let mut h: u64 = 14_695_981_039_346_656_037;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(1_099_511_628_211);
    }
    h
}

fn parse_u128_dec_or_hex(s: &str) -> Option<u128> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u128::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u128>().ok()
    }
}

/// Normalize hex literals (e.g., `0x09249249`) in Lean's exported S-expression
/// patterns into decimal strings matching `RvsdgExprJson::Lit`.
fn normalize_sexp_hex_literals(pat: &str) -> String {
    let mut out = String::with_capacity(pat.len());
    let bytes = pat.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 2 < bytes.len()
            && bytes[i] == b'0'
            && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X')
        {
            let start = i + 2;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
                end += 1;
            }
            if end > start {
                if let Ok(v) = u128::from_str_radix(&pat[start..end], 16) {
                    out.push_str(&v.to_string());
                    i = end;
                    continue;
                }
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Condition checking `isScalarTy ?var`.
struct IsScalarTyCond {
    var: Var,
}

impl Condition<ExprLang, ExprAnalysis> for IsScalarTyCond {
    fn check(&self, egraph: &mut EGraph<ExprLang, ExprAnalysis>, _eclass: Id, subst: &Subst) -> bool {
        egraph[subst[self.var]]
            .data
            .sym
            .map(|s| is_scalar_ty(s.as_str()))
            .unwrap_or(false)
    }
}

/// Condition checking that `?idx` is the exact `idSwizzleVec` constant.
struct IsIdSwizzleCond {
    idx_var: Var,
}

impl Condition<ExprLang, ExprAnalysis> for IsIdSwizzleCond {
    fn check(&self, egraph: &mut EGraph<ExprLang, ExprAnalysis>, _eclass: Id, subst: &Subst) -> bool {
        egraph[subst[self.idx_var]]
            .data
            .sym
            .and_then(|s| parse_u128_dec_or_hex(s.as_str()))
            .map(|v| v == ID_SWIZZLE_VEC)
            .unwrap_or(false)
    }
}

/// Condition checking every byte of `?idx` is `>= 16` (`swizzle_out_of_range`).
struct IsOobSwizzleCond {
    idx_var: Var,
}

impl Condition<ExprLang, ExprAnalysis> for IsOobSwizzleCond {
    fn check(&self, egraph: &mut EGraph<ExprLang, ExprAnalysis>, _eclass: Id, subst: &Subst) -> bool {
        egraph[subst[self.idx_var]]
            .data
            .sym
            .and_then(|s| parse_u128_dec_or_hex(s.as_str()))
            .map(|v| (0..16).all(|k| ((v >> (k * 8)) & 0xff) >= 16))
            .unwrap_or(false)
    }
}

/// Untrusted constant-folding applier for `const_fold_binop` on pure bitwise/integer
/// scalar literals. Lean `CompileProd.replayRewrites` always re-evaluates and certifies
/// the exact constant via Lean's trusted `evalBinop`.
struct ConstFoldBinopApplier {
    op: &'static str,
    ty_var: Var,
    a_var: Var,
    b_var: Var,
}

impl Applier<ExprLang, ExprAnalysis> for ConstFoldBinopApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<ExprLang, ExprAnalysis>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&egg::PatternAst<ExprLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(ty_sym) = egraph[subst[self.ty_var]].data.sym else {
            return vec![];
        };
        let ty = ty_sym.as_str();
        if !is_scalar_ty(ty) {
            return vec![];
        }
        // Only fold pure bitwise & modular integer ops whose width-masked results
        // are exact; fixed-point `mul` / signed `shr` are deferred to Lean or exact rules.
        let is_plain_int = matches!(ty, "i8" | "u8" | "i16" | "u16" | "i32" | "i64" | "v128");
        if !is_plain_int && !matches!(self.op, "band" | "bor" | "bxor" | "eq" | "ne") {
            return vec![];
        }
        let Some(a_raw) = egraph[subst[self.a_var]]
            .data
            .sym
            .and_then(|s| parse_u128_dec_or_hex(s.as_str()))
        else {
            return vec![];
        };
        let Some(b_raw) = egraph[subst[self.b_var]]
            .data
            .sym
            .and_then(|s| parse_u128_dec_or_hex(s.as_str()))
        else {
            return vec![];
        };
        let w = scalar_width(ty);
        let a = mask_to_width(w, a_raw);
        let b = mask_to_width(w, b_raw);
        let r = match self.op {
            "add" => mask_to_width(w, a.wrapping_add(b)),
            "sub" => mask_to_width(w, a.wrapping_sub(b)),
            "mul" => mask_to_width(w, a.wrapping_mul(b)),
            "band" => a & b,
            "bor" => a | b,
            "bxor" => a ^ b,
            "eq" => u128::from(a == b),
            "ne" => u128::from(a != b),
            _ => return vec![],
        };
        if mask_to_width(w, r) != r {
            return vec![];
        }
        let rhs_str = format!("(lit {ty} {r})");
        let Ok(rhs_pat) = Pattern::<ExprLang>::from_str(&rhs_str) else {
            return vec![];
        };
        rhs_pat.apply_one(egraph, eclass, subst, searcher_ast, rule_name)
    }
}

/// Condition checking `isMaskedI32Expr ?var` conservatively across all e-class members.
struct IsMaskedI32Cond {
    var: Var,
}

impl Condition<ExprLang, ExprAnalysis> for IsMaskedI32Cond {
    fn check(&self, egraph: &mut EGraph<ExprLang, ExprAnalysis>, _eclass: Id, subst: &Subst) -> bool {
        egraph[subst[self.var]].data.is_masked_i32
    }
}

/// Untrusted constant-folding applier for `const_fold_cast` on scalar literals.
struct ConstFoldCastApplier {
    ty_var: Var,
    src_ty_var: Var,
    val_var: Var,
}

impl Applier<ExprLang, ExprAnalysis> for ConstFoldCastApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<ExprLang, ExprAnalysis>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&egg::PatternAst<ExprLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(ty_sym) = egraph[subst[self.ty_var]].data.sym else {
            return vec![];
        };
        let Some(src_sym) = egraph[subst[self.src_ty_var]].data.sym else {
            return vec![];
        };
        let ty = ty_sym.as_str();
        let src_ty = src_sym.as_str();
        if !is_scalar_ty(ty) || !is_scalar_ty(src_ty) {
            return vec![];
        }
        let Some(raw) = egraph[subst[self.val_var]]
            .data
            .sym
            .and_then(|s| parse_u128_dec_or_hex(s.as_str()))
        else {
            return vec![];
        };
        let vs = mask_to_width(scalar_width(src_ty), raw);
        let r = mask_to_width(scalar_width(ty), vs);
        let rhs_str = format!("(lit {ty} {r})");
        let Ok(rhs_pat) = Pattern::<ExprLang>::from_str(&rhs_str) else {
            return vec![];
        };
        rhs_pat.apply_one(egraph, eclass, subst, searcher_ast, rule_name)
    }
}

/// Untrusted applier for `and_mask_fold`: `((a & m1) & m2) -> (a & (m1 & m2))`.
struct AndMaskFoldApplier {
    ty_var: Var,
    a_var: Var,
    m1_var: Var,
    m2_var: Var,
}

impl Applier<ExprLang, ExprAnalysis> for AndMaskFoldApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<ExprLang, ExprAnalysis>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&egg::PatternAst<ExprLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(ty_sym) = egraph[subst[self.ty_var]].data.sym else {
            return vec![];
        };
        let ty = ty_sym.as_str();
        if !is_scalar_ty(ty) {
            return vec![];
        }
        let Some(m1) = egraph[subst[self.m1_var]]
            .data
            .sym
            .and_then(|s| parse_u128_dec_or_hex(s.as_str()))
        else {
            return vec![];
        };
        let Some(m2) = egraph[subst[self.m2_var]]
            .data
            .sym
            .and_then(|s| parse_u128_dec_or_hex(s.as_str()))
        else {
            return vec![];
        };
        let w = scalar_width(ty);
        let combined = mask_to_width(w, m1 & m2);
        let rhs_str = format!("(band {ty} ?a (lit {ty} {combined}))");
        let Ok(rhs_pat) = Pattern::<ExprLang>::from_str(&rhs_str) else {
            return vec![];
        };
        let _ = self.a_var;
        rhs_pat.apply_one(egraph, eclass, subst, searcher_ast, rule_name)
    }
}

/// Untrusted Granlund–Montgomery magic division applier for `magic_div_const`:
/// `(div i32 (band i32 ?x (lit i32 ?mask)) (lit i32 ?d)) -> (shr i32 (mul i32 (band i32 ?x (lit i32 ?mask)) (lit i32 m)) (lit i32 s))`.
struct MagicDivConstApplier {
    mask_var: Var,
    d_var: Var,
}

impl Applier<ExprLang, ExprAnalysis> for MagicDivConstApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<ExprLang, ExprAnalysis>,
        eclass: Id,
        subst: &Subst,
        searcher_ast: Option<&egg::PatternAst<ExprLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some(mask_raw) = egraph[subst[self.mask_var]]
            .data
            .sym
            .and_then(|s| parse_u128_dec_or_hex(s.as_str()))
        else {
            return vec![];
        };
        let Some(d_raw) = egraph[subst[self.d_var]]
            .data
            .sym
            .and_then(|s| parse_u128_dec_or_hex(s.as_str()))
        else {
            return vec![];
        };
        let mask = (mask_raw & 0xffff_ffff) as u64;
        let d = (d_raw & 0xffff_ffff) as u64;
        let Some((m, s)) = crate::frontier_alg::synth_magic_div_i32(mask, d) else {
            return vec![];
        };
        let rhs_str = format!("(shr i32 (mul i32 (band i32 ?x (lit i32 ?mask)) (lit i32 {m})) (lit i32 {s}))");
        let Ok(rhs_pat) = Pattern::<ExprLang>::from_str(&rhs_str) else {
            return vec![];
        };
        rhs_pat.apply_one(egraph, eclass, subst, searcher_ast, rule_name)
    }
}

/// Build the Tier 1 `egg::Rewrite` ruleset directly from Lean's exported `RuleCatalog`.
pub fn build_tier1_rewrites(catalog: &RuleCatalog) -> Vec<Rewrite<ExprLang, ExprAnalysis>> {
    let mut rules = Vec::new();
    for entry in catalog.tier1_rules() {
        match entry.name.as_str() {
            "swizzle_id" => {
                let lhs: Pattern<ExprLang> = "(lane swizzle ?a (lit v128 ?idx))".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?a".parse().unwrap();
                let cond = IsIdSwizzleCond {
                    idx_var: "?idx".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "swizzle_out_of_range" => {
                let lhs: Pattern<ExprLang> = "(lane swizzle ?a (lit v128 ?idx))".parse().unwrap();
                let rhs: Pattern<ExprLang> = "(lit v128 0)".parse().unwrap();
                let cond = IsOobSwizzleCond {
                    idx_var: "?idx".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "add_i32_zero_r" => {
                let lhs: Pattern<ExprLang> = "(add i32 ?a (lit i32 0))".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?a".parse().unwrap();
                let cond = IsMaskedI32Cond {
                    var: "?a".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "add_i32_zero_l" => {
                let lhs: Pattern<ExprLang> = "(add i32 (lit i32 0) ?b)".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?b".parse().unwrap();
                let cond = IsMaskedI32Cond {
                    var: "?b".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "sub_i32_zero_r" => {
                let lhs: Pattern<ExprLang> = "(sub i32 ?a (lit i32 0))".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?a".parse().unwrap();
                let cond = IsMaskedI32Cond {
                    var: "?a".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "mul_i32_one_r" => {
                let lhs: Pattern<ExprLang> = "(mul i32 ?a (lit i32 1))".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?a".parse().unwrap();
                let cond = IsMaskedI32Cond {
                    var: "?a".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "mul_i32_one_l" => {
                let lhs: Pattern<ExprLang> = "(mul i32 (lit i32 1) ?b)".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?b".parse().unwrap();
                let cond = IsMaskedI32Cond {
                    var: "?b".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "xor_i32_zero_r" => {
                let lhs: Pattern<ExprLang> = "(bxor i32 ?a (lit i32 0))".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?a".parse().unwrap();
                let cond = IsMaskedI32Cond {
                    var: "?a".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "or_i32_zero_r" => {
                let lhs: Pattern<ExprLang> = "(bor i32 ?a (lit i32 0))".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?a".parse().unwrap();
                let cond = IsMaskedI32Cond {
                    var: "?a".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "shl_i32_zero" => {
                let lhs: Pattern<ExprLang> = "(shl i32 ?a (lit i32 0))".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?a".parse().unwrap();
                let cond = IsMaskedI32Cond {
                    var: "?a".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "xor_i32_cancel_r" => {
                let lhs: Pattern<ExprLang> = "(bxor i32 (bxor i32 ?a ?b) ?b)".parse().unwrap();
                let rhs: Pattern<ExprLang> = "?a".parse().unwrap();
                let cond = IsMaskedI32Cond {
                    var: "?a".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(
                    entry.name.as_str(),
                    lhs,
                    egg::ConditionalApplier {
                        condition: cond,
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "const_fold_cast" => {
                let lhs: Pattern<ExprLang> = "(cast ?t (lit ?s ?a))".parse().unwrap();
                let applier = ConstFoldCastApplier {
                    ty_var: "?t".parse().unwrap(),
                    src_ty_var: "?s".parse().unwrap(),
                    val_var: "?a".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(entry.name.as_str(), lhs, applier) {
                    rules.push(rw);
                }
            }
            "and_mask_fold" => {
                let lhs: Pattern<ExprLang> =
                    "(band ?t (band ?t ?a (lit ?t ?m1)) (lit ?t ?m2))".parse().unwrap();
                let applier = AndMaskFoldApplier {
                    ty_var: "?t".parse().unwrap(),
                    a_var: "?a".parse().unwrap(),
                    m1_var: "?m1".parse().unwrap(),
                    m2_var: "?m2".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(entry.name.as_str(), lhs, applier) {
                    rules.push(rw);
                }
            }
            "magic_div_const" => {
                let lhs: Pattern<ExprLang> =
                    "(div i32 (band i32 ?x (lit i32 ?mask)) (lit i32 ?d))".parse().unwrap();
                let applier = MagicDivConstApplier {
                    mask_var: "?mask".parse().unwrap(),
                    d_var: "?d".parse().unwrap(),
                };
                if let Ok(rw) = Rewrite::new(entry.name.as_str(), lhs, applier) {
                    rules.push(rw);
                }
            }
            "const_fold_binop" => {
                for op in ["add", "sub", "mul", "band", "bor", "bxor", "eq", "ne"] {
                    let pat_str = format!("({op} ?t (lit ?t ?a) (lit ?t ?b))");
                    let lhs: Pattern<ExprLang> = pat_str.parse().unwrap();
                    let applier = ConstFoldBinopApplier {
                        op,
                        ty_var: "?t".parse().unwrap(),
                        a_var: "?a".parse().unwrap(),
                        b_var: "?b".parse().unwrap(),
                    };
                    if let Ok(rw) = Rewrite::new(format!("const_fold_binop__{op}"), lhs, applier) {
                        rules.push(rw);
                    }
                }
            }
            "const_fold_lane" => {
                // Constant lane folding is kept strictly inside Lean so Rust never
                // re-implements SIMD lane arithmetic semantics.
            }
            _ => {
                let lhs_s = normalize_sexp_hex_literals(&entry.lhs);
                let rhs_s = normalize_sexp_hex_literals(&entry.rhs);
                let Ok(lhs) = lhs_s.parse::<Pattern<ExprLang>>() else {
                    continue;
                };
                let Ok(rhs) = rhs_s.parse::<Pattern<ExprLang>>() else {
                    continue;
                };
                if entry.guard.contains("isScalarTy ?t") {
                    let cond = IsScalarTyCond {
                        var: "?t".parse().unwrap(),
                    };
                    if let Ok(rw) = Rewrite::new(
                        entry.name.as_str(),
                        lhs,
                        egg::ConditionalApplier {
                            condition: cond,
                            applier: rhs,
                        },
                    ) {
                        rules.push(rw);
                    }
                } else if let Ok(rw) = Rewrite::new(entry.name.as_str(), lhs, rhs) {
                    rules.push(rw);
                }
            }
        }
    }
    rules
}

/// Convert an `RvsdgExprJson` losslessly into an `egg::RecExpr<ExprLang>`.
/// Returns `None` if an unrecognized `binop` or `unop` tag is encountered
/// (never silently maps unknown operators).
pub fn expr_json_to_recexpr(e: &RvsdgExprJson) -> Option<RecExpr<ExprLang>> {
    let mut rec = RecExpr::default();
    push_expr_json(e, &mut rec)?;
    Some(rec)
}

fn push_sym(rec: &mut RecExpr<ExprLang>, s: &str) -> Id {
    rec.add(ExprLang::Symbol(Symbol::from(s)))
}

fn push_expr_json(e: &RvsdgExprJson, rec: &mut RecExpr<ExprLang>) -> Option<Id> {
    match e {
        RvsdgExprJson::Lit { ty, v } => {
            let t = push_sym(rec, ty);
            let canonical_v = parse_u128_dec_or_hex(v)
                .map(|n| n.to_string())
                .unwrap_or_else(|| v.clone());
            let val = push_sym(rec, &canonical_v);
            Some(rec.add(ExprLang::Lit([t, val])))
        }
        RvsdgExprJson::Var { n } => {
            let s = push_sym(rec, n);
            Some(rec.add(ExprLang::Var(s)))
        }
        RvsdgExprJson::Binop { ty, op, a, b } => {
            let t = push_sym(rec, ty);
            let ia = push_expr_json(a, rec)?;
            let ib = push_expr_json(b, rec)?;
            let node = match op.as_str() {
                "bxor" => ExprLang::Bxor([t, ia, ib]),
                "band" => ExprLang::Band([t, ia, ib]),
                "bor" => ExprLang::Bor([t, ia, ib]),
                "add" => ExprLang::Add([t, ia, ib]),
                "sub" => ExprLang::Sub([t, ia, ib]),
                "mul" => ExprLang::Mul([t, ia, ib]),
                "div" => ExprLang::Div([t, ia, ib]),
                "rem" => ExprLang::Rem([t, ia, ib]),
                "shl" => ExprLang::Shl([t, ia, ib]),
                "shr" => ExprLang::Shr([t, ia, ib]),
                "eq" => ExprLang::Eq([t, ia, ib]),
                "ne" => ExprLang::Ne([t, ia, ib]),
                "lt" => ExprLang::Lt([t, ia, ib]),
                "gt" => ExprLang::Gt([t, ia, ib]),
                "le" => ExprLang::Le([t, ia, ib]),
                "ge" => ExprLang::Ge([t, ia, ib]),
                _ => return None,
            };
            Some(rec.add(node))
        }
        RvsdgExprJson::Unop { ty, op, a } => {
            let t = push_sym(rec, ty);
            let ia = push_expr_json(a, rec)?;
            let node = match op.as_str() {
                "bnot" => ExprLang::Bnot([t, ia]),
                "neg" => ExprLang::Neg([t, ia]),
                "lnot" => ExprLang::Lnot([t, ia]),
                _ => return None,
            };
            Some(rec.add(node))
        }
        RvsdgExprJson::Load { seg, ty, idx } => {
            let s = push_sym(rec, seg);
            let t = push_sym(rec, ty);
            let ii = push_expr_json(idx, rec)?;
            Some(rec.add(ExprLang::Load([s, t, ii])))
        }
        RvsdgExprJson::SizeOf { ty } => {
            let t = push_sym(rec, ty);
            Some(rec.add(ExprLang::SizeOf(t)))
        }
        RvsdgExprJson::AlignOf { ty } => {
            let t = push_sym(rec, ty);
            Some(rec.add(ExprLang::AlignOf(t)))
        }
        RvsdgExprJson::OffsetOf { fields, i } => {
            let mut ids = Vec::with_capacity(fields.len() + 1);
            ids.push(push_sym(rec, &i.to_string()));
            for f in fields {
                ids.push(push_sym(rec, f));
            }
            Some(rec.add(ExprLang::OffsetOf(ids.into_boxed_slice())))
        }
        RvsdgExprJson::Lane { op, a, b } => {
            let o = push_sym(rec, op);
            let ia = push_expr_json(a, rec)?;
            let ib = push_expr_json(b, rec)?;
            Some(rec.add(ExprLang::Lane([o, ia, ib])))
        }
        RvsdgExprJson::Cast { ty, a } => {
            let t = push_sym(rec, ty);
            let ia = push_expr_json(a, rec)?;
            Some(rec.add(ExprLang::Cast([t, ia])))
        }
        RvsdgExprJson::EnumMk { ty, tag, p } => {
            let t = push_sym(rec, ty);
            let tg = push_sym(rec, &tag.to_string());
            let ip = push_expr_json(p, rec)?;
            Some(rec.add(ExprLang::EnumMk([t, tg, ip])))
        }
        RvsdgExprJson::StructMk { ty, fs } => {
            let mut ids = Vec::with_capacity(fs.len() + 1);
            ids.push(push_sym(rec, ty));
            for f in fs {
                ids.push(push_expr_json(f, rec)?);
            }
            Some(rec.add(ExprLang::StructMk(ids.into_boxed_slice())))
        }
    }
}

/// Convert an `egg::RecExpr<ExprLang>` back into an `RvsdgExprJson`.
pub fn recexpr_to_expr_json(rec: &RecExpr<ExprLang>) -> Option<RvsdgExprJson> {
    let root = Id::from(rec.as_ref().len().checked_sub(1)?);
    recexpr_node_to_json(rec, root)
}

fn sym_at(rec: &RecExpr<ExprLang>, id: Id) -> Option<String> {
    match &rec[id] {
        ExprLang::Symbol(s) => Some(s.as_str().to_string()),
        _ => None,
    }
}

fn recexpr_node_to_json(rec: &RecExpr<ExprLang>, id: Id) -> Option<RvsdgExprJson> {
    let mk_bin = |op: &str, [t, a, b]: [Id; 3]| -> Option<RvsdgExprJson> {
        Some(RvsdgExprJson::Binop {
            ty: sym_at(rec, t)?,
            op: op.to_string(),
            a: Box::new(recexpr_node_to_json(rec, a)?),
            b: Box::new(recexpr_node_to_json(rec, b)?),
        })
    };
    match &rec[id] {
        ExprLang::Lit([t, v]) => Some(RvsdgExprJson::Lit {
            ty: sym_at(rec, *t)?,
            v: sym_at(rec, *v)?,
        }),
        ExprLang::Var(n) => Some(RvsdgExprJson::Var { n: sym_at(rec, *n)? }),
        ExprLang::Bxor(xs) => mk_bin("bxor", *xs),
        ExprLang::Band(xs) => mk_bin("band", *xs),
        ExprLang::Bor(xs) => mk_bin("bor", *xs),
        ExprLang::Add(xs) => mk_bin("add", *xs),
        ExprLang::Sub(xs) => mk_bin("sub", *xs),
        ExprLang::Mul(xs) => mk_bin("mul", *xs),
        ExprLang::Div(xs) => mk_bin("div", *xs),
        ExprLang::Rem(xs) => mk_bin("rem", *xs),
        ExprLang::Shl(xs) => mk_bin("shl", *xs),
        ExprLang::Shr(xs) => mk_bin("shr", *xs),
        ExprLang::Eq(xs) => mk_bin("eq", *xs),
        ExprLang::Ne(xs) => mk_bin("ne", *xs),
        ExprLang::Lt(xs) => mk_bin("lt", *xs),
        ExprLang::Gt(xs) => mk_bin("gt", *xs),
        ExprLang::Le(xs) => mk_bin("le", *xs),
        ExprLang::Ge(xs) => mk_bin("ge", *xs),
        ExprLang::Bnot([t, a]) => Some(RvsdgExprJson::Unop {
            ty: sym_at(rec, *t)?,
            op: "bnot".to_string(),
            a: Box::new(recexpr_node_to_json(rec, *a)?),
        }),
        ExprLang::Neg([t, a]) => Some(RvsdgExprJson::Unop {
            ty: sym_at(rec, *t)?,
            op: "neg".to_string(),
            a: Box::new(recexpr_node_to_json(rec, *a)?),
        }),
        ExprLang::Lnot([t, a]) => Some(RvsdgExprJson::Unop {
            ty: sym_at(rec, *t)?,
            op: "lnot".to_string(),
            a: Box::new(recexpr_node_to_json(rec, *a)?),
        }),
        ExprLang::Load([s, t, idx]) => Some(RvsdgExprJson::Load {
            seg: sym_at(rec, *s)?,
            ty: sym_at(rec, *t)?,
            idx: Box::new(recexpr_node_to_json(rec, *idx)?),
        }),
        ExprLang::SizeOf(t) => Some(RvsdgExprJson::SizeOf { ty: sym_at(rec, *t)? }),
        ExprLang::AlignOf(t) => Some(RvsdgExprJson::AlignOf { ty: sym_at(rec, *t)? }),
        ExprLang::OffsetOf(xs) => {
            let idx = sym_at(rec, *xs.first()?)?.parse::<u64>().ok()?;
            let mut fields = Vec::with_capacity(xs.len().saturating_sub(1));
            for &id in xs.iter().skip(1) {
                fields.push(sym_at(rec, id)?);
            }
            Some(RvsdgExprJson::OffsetOf { fields, i: idx })
        }
        ExprLang::Lane([op, a, b]) => Some(RvsdgExprJson::Lane {
            op: sym_at(rec, *op)?,
            a: Box::new(recexpr_node_to_json(rec, *a)?),
            b: Box::new(recexpr_node_to_json(rec, *b)?),
        }),
        ExprLang::Cast([t, a]) => Some(RvsdgExprJson::Cast {
            ty: sym_at(rec, *t)?,
            a: Box::new(recexpr_node_to_json(rec, *a)?),
        }),
        ExprLang::EnumMk([t, tg, p]) => Some(RvsdgExprJson::EnumMk {
            ty: sym_at(rec, *t)?,
            tag: sym_at(rec, *tg)?.parse::<u64>().ok()?,
            p: Box::new(recexpr_node_to_json(rec, *p)?),
        }),
        ExprLang::StructMk(xs) => {
            let ty = sym_at(rec, *xs.first()?)?;
            let mut fs = Vec::with_capacity(xs.len().saturating_sub(1));
            for &id in xs.iter().skip(1) {
                fs.push(recexpr_node_to_json(rec, id)?);
            }
            Some(RvsdgExprJson::StructMk { ty, fs })
        }
        ExprLang::Symbol(_) => None,
    }
}

/// Analytical `egg::CostFunction<ExprLang>` combining instruction count,
/// memory loads, Ershov live `v128` register pressure, and AC canonicalization.
struct ExprCostFn<'a> {
    profile: &'a CostProfile,
    egraph: &'a EGraph<ExprLang, ExprAnalysis>,
}

/// `(weighted_total_score, est_v128_regs, canonical_order_key)`
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct ExprCost {
    score: u64,
    v128_regs: u64,
    tie_key: u64,
}

impl<'a> CostFunction<ExprLang> for ExprCostFn<'a> {
    type Cost = ExprCost;

    fn cost<C>(&mut self, enode: &ExprLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        let p = self.profile;
        match enode {
            ExprLang::Symbol(s) => ExprCost {
                score: 0,
                v128_regs: 0,
                tie_key: if p.orientation_bias == 0 {
                    0
                } else {
                    fnv_sym(s.as_str()) ^ p.diversity_salt
                },
            },
            ExprLang::Lit([ty_id, _]) => {
                let is_v128 = self.egraph[*ty_id]
                    .data
                    .sym
                    .map(|s| s.as_str() == "v128")
                    .unwrap_or(false);
                let regs = u64::from(is_v128);
                ExprCost {
                    score: p.w_inst + regs * p.w_v128_reg,
                    v128_regs: regs,
                    tie_key: 1,
                }
            }
            ExprLang::Var(_) | ExprLang::SizeOf(_) | ExprLang::AlignOf(_) | ExprLang::OffsetOf(_) => {
                ExprCost {
                    score: p.w_inst,
                    v128_regs: 0,
                    tie_key: 2,
                }
            }
            ExprLang::Load([_, ty_id, idx_id]) => {
                let ci = costs(*idx_id);
                let is_v128 = self.egraph[*ty_id]
                    .data
                    .sym
                    .map(|s| s.as_str() == "v128")
                    .unwrap_or(false);
                let regs = if is_v128 { ci.v128_regs.max(1) } else { ci.v128_regs };
                ExprCost {
                    score: ci
                        .score
                        .saturating_add(p.w_inst * 2)
                        .saturating_add(p.w_mem)
                        .saturating_add(regs.saturating_sub(ci.v128_regs) * p.w_v128_reg),
                    v128_regs: regs,
                    tie_key: ci.tie_key.wrapping_add(17),
                }
            }
            ExprLang::Bxor([ty_id, a, b])
            | ExprLang::Band([ty_id, a, b])
            | ExprLang::Bor([ty_id, a, b])
            | ExprLang::Add([ty_id, a, b])
            | ExprLang::Sub([ty_id, a, b])
            | ExprLang::Mul([ty_id, a, b])
            | ExprLang::Div([ty_id, a, b])
            | ExprLang::Rem([ty_id, a, b])
            | ExprLang::Shl([ty_id, a, b])
            | ExprLang::Shr([ty_id, a, b])
            | ExprLang::Eq([ty_id, a, b])
            | ExprLang::Ne([ty_id, a, b])
            | ExprLang::Lt([ty_id, a, b])
            | ExprLang::Gt([ty_id, a, b])
            | ExprLang::Le([ty_id, a, b])
            | ExprLang::Ge([ty_id, a, b]) => {
                let ca = costs(*a);
                let cb = costs(*b);
                let is_v128 = self.egraph[*ty_id]
                    .data
                    .sym
                    .map(|s| s.as_str() == "v128")
                    .unwrap_or(false);
                let op_mult = match enode {
                    ExprLang::Mul(_) => 2,
                    ExprLang::Div(_) | ExprLang::Rem(_) => 14,
                    _ => 1,
                };
                let regs = ershov_combine(ca.v128_regs, cb.v128_regs, is_v128);
                let extra_reg_pen = regs.saturating_sub(ca.v128_regs.max(cb.v128_regs)) * p.w_v128_reg;

                // AC orientation / canonicalization tie-breaker (small compared to instruction savings).
                // Orientations 0 and 4 (Tier-2 store-first) keep minimal expression order when
                // costs tie; orientations 1..3 explore diverse AC operand orderings.
                let ra = self.egraph[*a].data.canonical_rank;
                let rb = self.egraph[*b].data.canonical_rank;
                let orient_pen: u64 = match p.orientation_bias {
                    0 | 4 => 0,
                    2 => u64::from(ra > rb), // canonical ascending order / right-assoc
                    1 => u64::from(ra < rb), // left-assoc / inverted order
                    _ => u64::from(ra <= rb), // commuted operands
                };
                let tk = if p.orientation_bias == 0 || p.orientation_bias == 4 {
                    0
                } else {
                    (ca.tie_key.wrapping_mul(31) ^ cb.tie_key).wrapping_add(orient_pen)
                };
                ExprCost {
                    score: ca
                        .score
                        .saturating_add(cb.score)
                        .saturating_add(p.w_inst * op_mult)
                        .saturating_add(extra_reg_pen)
                        .saturating_add(orient_pen),
                    v128_regs: regs,
                    tie_key: tk,
                }
            }
            ExprLang::Lane([op_id, a, b]) => {
                let ca = costs(*a);
                let cb = costs(*b);
                let op_mult = match self.egraph[*op_id].data.sym.map(|s| s.as_str()) {
                    Some("dotI16" | "swizzle" | "popcnt8") => 3,
                    _ => 2,
                };
                let regs = ershov_combine(ca.v128_regs.max(1), cb.v128_regs.max(1), true);
                let extra_reg_pen = regs.saturating_sub(ca.v128_regs.max(cb.v128_regs)) * p.w_v128_reg;
                let ra = self.egraph[*a].data.canonical_rank;
                let rb = self.egraph[*b].data.canonical_rank;
                let orient_pen = match p.orientation_bias {
                    0 | 4 => 0,
                    3 => u64::from(ra <= rb),
                    _ => u64::from(ra > rb),
                };
                ExprCost {
                    score: ca
                        .score
                        .saturating_add(cb.score)
                        .saturating_add(p.w_inst * op_mult)
                        .saturating_add(extra_reg_pen)
                        .saturating_add(orient_pen),
                    v128_regs: regs,
                    tie_key: if p.orientation_bias == 0 || p.orientation_bias == 4 {
                        0
                    } else {
                        ca.tie_key.wrapping_mul(37) ^ cb.tie_key
                    },
                }
            }
            ExprLang::Bnot([ty_id, a])
            | ExprLang::Neg([ty_id, a])
            | ExprLang::Lnot([ty_id, a])
            | ExprLang::Cast([ty_id, a]) => {
                let ca = costs(*a);
                let is_v128 = self.egraph[*ty_id]
                    .data
                    .sym
                    .map(|s| s.as_str() == "v128")
                    .unwrap_or(false);
                let regs = if is_v128 { ca.v128_regs.max(1) } else { ca.v128_regs };
                ExprCost {
                    score: ca.score.saturating_add(p.w_inst),
                    v128_regs: regs,
                    tie_key: ca.tie_key.wrapping_add(7),
                }
            }
            ExprLang::EnumMk([_, _, a]) => {
                let ca = costs(*a);
                ExprCost {
                    score: ca.score.saturating_add(p.w_inst),
                    v128_regs: ca.v128_regs,
                    tie_key: ca.tie_key.wrapping_add(11),
                }
            }
            ExprLang::StructMk(xs) => {
                let mut total = p.w_inst;
                let mut regs = 0u64;
                let mut tk = 13u64;
                for &id in xs.iter().skip(1) {
                    let c = costs(id);
                    total = total.saturating_add(c.score);
                    regs = regs.max(c.v128_regs);
                    tk = tk.wrapping_mul(17) ^ c.tie_key;
                }
                ExprCost {
                    score: total,
                    v128_regs: regs,
                    tie_key: tk,
                }
            }
        }
    }
}

/// Normalize internal `const_fold_binop__<op>` rule names back to Lean's
/// canonical `const_fold_binop`, and invert reversible Tier 1 rules when `egg`
/// traverses a bidirectional union backwards.
fn normalize_tier1_rule(raw: &str, is_backward: bool) -> Option<String> {
    let base = if raw.starts_with("const_fold_binop__") {
        "const_fold_binop"
    } else {
        raw
    };
    if !is_backward {
        return Some(base.to_string());
    }
    match base {
        "xor_comm" | "and_comm" | "or_comm" | "add_comm" | "fix16_mul_comm"
        | "sat_add16_comm" | "sat_add8_comm" | "sat_uadd8_comm" | "sat_uadd16_comm"
        | "dot_i16_comm" | "popcnt8_xor_comm" => Some(base.to_string()),
        "xor_assoc_r" => Some("xor_assoc_l".to_string()),
        "xor_assoc_l" => Some("xor_assoc_r".to_string()),
        _ => None,
    }
}

/// Find the single annotated rewrite `(expr_path, rule_name, is_backward)` in a
/// `FlatTerm<ExprLang>`.
fn find_expr_flat_rewrite(
    ft: &FlatTerm<ExprLang>,
    path: &mut Vec<&'static str>,
) -> Option<(Vec<&'static str>, String, bool)> {
    if let Some(sym) = ft.forward_rule {
        return Some((path.clone(), sym.as_str().to_string(), false));
    }
    if let Some(sym) = ft.backward_rule {
        return Some((path.clone(), sym.as_str().to_string(), true));
    }
    for (idx, child) in ft.children.iter().enumerate() {
        let step_opt = match (&ft.node, idx) {
            (
                ExprLang::Bxor(_)
                | ExprLang::Band(_)
                | ExprLang::Bor(_)
                | ExprLang::Add(_)
                | ExprLang::Sub(_)
                | ExprLang::Mul(_)
                | ExprLang::Div(_)
                | ExprLang::Rem(_)
                | ExprLang::Shl(_)
                | ExprLang::Shr(_)
                | ExprLang::Eq(_)
                | ExprLang::Ne(_)
                | ExprLang::Lt(_)
                | ExprLang::Gt(_)
                | ExprLang::Le(_)
                | ExprLang::Ge(_),
                1,
            ) => Some("binL"),
            (
                ExprLang::Bxor(_)
                | ExprLang::Band(_)
                | ExprLang::Bor(_)
                | ExprLang::Add(_)
                | ExprLang::Sub(_)
                | ExprLang::Mul(_)
                | ExprLang::Div(_)
                | ExprLang::Rem(_)
                | ExprLang::Shl(_)
                | ExprLang::Shr(_)
                | ExprLang::Eq(_)
                | ExprLang::Ne(_)
                | ExprLang::Lt(_)
                | ExprLang::Gt(_)
                | ExprLang::Le(_)
                | ExprLang::Ge(_),
                2,
            ) => Some("binR"),
            (ExprLang::Bnot(_) | ExprLang::Neg(_) | ExprLang::Lnot(_), 1) => Some("unA"),
            (ExprLang::Load(_), 2) => Some("loadIdx"),
            (ExprLang::Lane(_), 1) => Some("laneL"),
            (ExprLang::Lane(_), 2) => Some("laneR"),
            (ExprLang::Cast(_), 1) => Some("castA"),
            (ExprLang::EnumMk(_), 2) => Some("enumP"),
            _ => None,
        };
        if let Some(step) = step_opt {
            path.push(step);
            if let Some(found) = find_expr_flat_rewrite(child, path) {
                return Some(found);
            }
            path.pop();
        }
    }
    None
}

/// Saturate one `RvsdgExprJson` in Tier 1 `egg`, extract for every `CostProfile`,
/// and convert each `FlatExplanation` into exact Lean `Tier1` steps.
fn saturate_expr_slot(
    expr: &RvsdgExprJson,
    tier1_rules: &[Rewrite<ExprLang, ExprAnalysis>],
    profiles: &[CostProfile],
    fn_idx: usize,
    r_path: &[&'static str],
    slot: usize,
    stats: &mut SaturationStats,
) -> Vec<(RvsdgExprJson, Vec<LeanRewriteStep>)> {
    let Some(init_rec) = expr_json_to_recexpr(expr) else {
        return vec![(expr.clone(), Vec::new()); profiles.len()];
    };
    let scheduler = BackoffScheduler::default()
        .with_initial_match_limit(12)
        .with_ban_length(6);
    // Purely deterministic limits (no wall-clock time limit) so saturation is
    // 100% reproducible across machines and load conditions.
    let mut runner = Runner::default()
        .with_explanations_enabled()
        .with_scheduler(scheduler)
        .with_iter_limit(10)
        .with_node_limit(1_500)
        .with_expr(&init_rec)
        .run(tier1_rules);
    stats.tier1_egraphs_run += 1;
    stats.total_tier1_nodes += runner.egraph.total_number_of_nodes();

    let root = runner.roots[0];
    let mut results = Vec::with_capacity(profiles.len());
    let mut expl_cache: HashMap<String, (RvsdgExprJson, Vec<LeanRewriteStep>)> = HashMap::new();
    for profile in profiles {
        let cost_fn = ExprCostFn {
            profile,
            egraph: &runner.egraph,
        };
        let extractor = Extractor::new(&runner.egraph, cost_fn);
        let (_cost, best_rec) = extractor.find_best(root);
        if best_rec == init_rec {
            results.push((expr.clone(), Vec::new()));
            continue;
        }
        let key = best_rec.to_string();
        if let Some(cached) = expl_cache.get(&key) {
            results.push(cached.clone());
            continue;
        }
        let mut expl = runner.explain_equivalence(&init_rec, &best_rec);
        let flat = expl.make_flat_explanation();
        let mut steps = Vec::new();
        let mut last_valid_idx = 0usize;
        for (i, ft) in flat.iter().enumerate().skip(1) {
            let mut ep = Vec::new();
            let Some((e_path, raw_rule, is_back)) = find_expr_flat_rewrite(ft, &mut ep) else {
                break;
            };
            let Some(rule) = normalize_tier1_rule(&raw_rule, is_back) else {
                break;
            };
            steps.push(LeanRewriteStep::Tier1 {
                fn_idx,
                r_path: r_path.to_vec(),
                slot,
                e_path,
                rule,
            });
            last_valid_idx = i;
        }
        let res = if steps.is_empty() {
            (expr.clone(), Vec::new())
        } else {
            let final_rec = flat[last_valid_idx].get_recexpr();
            let final_json = recexpr_to_expr_json(&final_rec).unwrap_or_else(|| expr.clone());
            (final_json, steps)
        };
        expl_cache.insert(key, res.clone());
        results.push(res);
    }
    results
}

// ============================================================================
// Stratum 1 & 3 (Tier 2): Macro-Structural RVSDG E-Graph (`RegionLang`)
// ============================================================================

define_language! {
    pub enum RegionLang {
        "noop" = Noop,
        "brk" = Brk,
        "seq" = Seq([Id; 2]),
        "assign" = Assign([Id; 2]),
        "store" = Store([Id; 4]),
        "gamma" = Gamma([Id; 3]),
        "theta" = Theta([Id; 2]),
        "switch" = Switch([Id; 3]),
        "catchBreak" = CatchBreak([Id; 2]),
        "ret" = Ret(Id),
        "armsNil" = ArmsNil,
        "armsCons" = ArmsCons([Id; 3]),
        "opaque" = Opaque(Id),
        Symbol(Symbol),
    }
}

/// Side table mapping opaque `RegionLang` handles back to lossless JSON values
/// and exact variable/segment read-write footprints.
#[derive(Clone, Debug, Default)]
struct RegionStore {
    exprs: Vec<RvsdgExprJson>,
    slices: Vec<SliceRefJson>,
    opaques: Vec<RvsdgRegionJson>,
}

impl RegionStore {
    fn intern_expr(&mut self, e: RvsdgExprJson) -> String {
        let idx = self.exprs.len();
        self.exprs.push(e);
        format!("__e{idx}")
    }

    fn intern_slice(&mut self, s: SliceRefJson) -> String {
        let idx = self.slices.len();
        self.slices.push(s);
        format!("__s{idx}")
    }

    fn intern_opaque(&mut self, r: RvsdgRegionJson) -> String {
        let idx = self.opaques.len();
        self.opaques.push(r);
        format!("__o{idx}")
    }

    fn get_expr(&self, sym: &str) -> Option<&RvsdgExprJson> {
        let idx: usize = sym.strip_prefix("__e")?.parse().ok()?;
        self.exprs.get(idx)
    }

    fn get_slice(&self, sym: &str) -> Option<&SliceRefJson> {
        let idx: usize = sym.strip_prefix("__s")?.parse().ok()?;
        self.slices.get(idx)
    }

    fn get_opaque(&self, sym: &str) -> Option<&RvsdgRegionJson> {
        let idx: usize = sym.strip_prefix("__o")?.parse().ok()?;
        self.opaques.get(idx)
    }
}

#[derive(Clone, Debug, Default)]
struct RegionData {
    sym: Option<Symbol>,
    footprint: Option<Footprint>,
    const_scalar: Option<(String, u128)>,
    arms: Option<Vec<(u64, Id)>>,
    is_store: bool,
    is_assign: bool,
    first_is_store: bool,
    first_is_assign: bool,
    has_outer_break: bool,
}

fn region_contains_outer_break(r: &RvsdgRegionJson) -> bool {
    match r {
        RvsdgRegionJson::Brk => true,
        RvsdgRegionJson::Seq { a, b } => {
            region_contains_outer_break(a) || region_contains_outer_break(b)
        }
        RvsdgRegionJson::Gamma { t, e, .. } => {
            region_contains_outer_break(t) || region_contains_outer_break(e)
        }
        RvsdgRegionJson::Switch { arms, d, .. } => {
            arms.iter().any(|arm| region_contains_outer_break(&arm.b))
                || region_contains_outer_break(d)
        }
        RvsdgRegionJson::CatchBreak { ob, .. } => region_contains_outer_break(ob),
        RvsdgRegionJson::ComptimeFor { b, .. } => region_contains_outer_break(b),
        RvsdgRegionJson::Noop
        | RvsdgRegionJson::Assign { .. }
        | RvsdgRegionJson::Store { .. }
        | RvsdgRegionJson::Theta { .. }
        | RvsdgRegionJson::Call { .. }
        | RvsdgRegionJson::AssignComptime { .. }
        | RvsdgRegionJson::BakeLut { .. }
        | RvsdgRegionJson::Ret { .. } => false,
    }
}

#[derive(Clone, Debug, Default)]
struct RegionAnalysis {
    store: RegionStore,
}

impl Analysis<RegionLang> for RegionAnalysis {
    type Data = RegionData;

    fn make(egraph: &EGraph<RegionLang, Self>, enode: &RegionLang) -> Self::Data {
        let st = &egraph.analysis.store;
        match enode {
            RegionLang::Symbol(s) => {
                let s_str = s.as_str();
                let mut const_scalar = None;
                let mut fp = None;
                let mut has_outer_break = false;
                if let Some(e) = st.get_expr(s_str) {
                    let mut efp = Footprint::default();
                    expr_footprint(e, &mut efp);
                    fp = Some(efp);
                    if let RvsdgExprJson::Lit { ty, v } = e {
                        if is_scalar_ty(ty) {
                            if let Some(raw) = parse_u128_dec_or_hex(v) {
                                const_scalar =
                                    Some((ty.clone(), mask_to_width(scalar_width(ty), raw)));
                            }
                        }
                    }
                } else if let Some(r) = st.get_opaque(s_str) {
                    fp = Some(crate::rvsdg::region_footprint(r));
                    has_outer_break = region_contains_outer_break(r);
                }
                RegionData {
                    sym: Some(*s),
                    footprint: fp,
                    const_scalar,
                    arms: None,
                    is_store: false,
                    is_assign: false,
                    first_is_store: false,
                    first_is_assign: false,
                    has_outer_break,
                }
            }
            RegionLang::Noop => RegionData {
                sym: None,
                footprint: Some(Footprint::default()),
                const_scalar: None,
                arms: None,
                is_store: false,
                is_assign: false,
                first_is_store: false,
                first_is_assign: false,
                has_outer_break: false,
            },
            RegionLang::Brk => RegionData {
                sym: None,
                footprint: Some(Footprint::default()),
                const_scalar: None,
                arms: None,
                is_store: false,
                is_assign: false,
                first_is_store: false,
                first_is_assign: false,
                has_outer_break: true,
            },
            RegionLang::Assign([nm_id, e_id]) => {
                let mut fp = egraph[*e_id].data.footprint.clone().unwrap_or_default();
                if let Some(nm) = egraph[*nm_id].data.sym {
                    fp.write_vars.insert(nm.as_str().to_string());
                }
                RegionData {
                    sym: None,
                    footprint: Some(fp),
                    const_scalar: None,
                    arms: None,
                    is_store: false,
                    is_assign: true,
                    first_is_store: false,
                    first_is_assign: true,
                    has_outer_break: false,
                }
            }
            RegionLang::Store([sl_id, idx_id, _, val_id]) => {
                let mut fp = egraph[*idx_id].data.footprint.clone().unwrap_or_default();
                if let Some(vfp) = &egraph[*val_id].data.footprint {
                    fp.union_with(vfp);
                }
                if let Some(sl_sym) = egraph[*sl_id].data.sym {
                    if let Some(sl) = st.get_slice(sl_sym.as_str()) {
                        fp.write_segs.insert(sl.seg.clone());
                    }
                }
                RegionData {
                    sym: None,
                    footprint: Some(fp),
                    const_scalar: None,
                    arms: None,
                    is_store: true,
                    is_assign: false,
                    first_is_store: true,
                    first_is_assign: false,
                    has_outer_break: false,
                }
            }
            RegionLang::Seq([a, b]) => {
                let mut fp = egraph[*a].data.footprint.clone().unwrap_or_default();
                if let Some(bfp) = &egraph[*b].data.footprint {
                    fp.union_with(bfp);
                }
                RegionData {
                    sym: None,
                    footprint: Some(fp),
                    const_scalar: None,
                    arms: None,
                    is_store: false,
                    is_assign: false,
                    first_is_store: egraph[*a].data.first_is_store,
                    first_is_assign: egraph[*a].data.first_is_assign,
                    has_outer_break: egraph[*a].data.has_outer_break
                        || egraph[*b].data.has_outer_break,
                }
            }
            RegionLang::CatchBreak([a, b]) => {
                let mut fp = egraph[*a].data.footprint.clone().unwrap_or_default();
                if let Some(bfp) = &egraph[*b].data.footprint {
                    fp.union_with(bfp);
                }
                RegionData {
                    sym: None,
                    footprint: Some(fp),
                    const_scalar: None,
                    arms: None,
                    is_store: false,
                    is_assign: false,
                    first_is_store: egraph[*a].data.first_is_store,
                    first_is_assign: egraph[*a].data.first_is_assign,
                    has_outer_break: egraph[*b].data.has_outer_break,
                }
            }
            RegionLang::Gamma([c, t, e]) => {
                let mut fp = egraph[*c].data.footprint.clone().unwrap_or_default();
                if let Some(tfp) = &egraph[*t].data.footprint {
                    fp.union_with(tfp);
                }
                if let Some(efp) = &egraph[*e].data.footprint {
                    fp.union_with(efp);
                }
                RegionData {
                    sym: None,
                    footprint: Some(fp),
                    const_scalar: None,
                    arms: None,
                    is_store: false,
                    is_assign: false,
                    first_is_store: false,
                    first_is_assign: false,
                    has_outer_break: egraph[*t].data.has_outer_break
                        || egraph[*e].data.has_outer_break,
                }
            }
            RegionLang::Theta([c, b]) => {
                let mut fp = egraph[*c].data.footprint.clone().unwrap_or_default();
                if let Some(bfp) = &egraph[*b].data.footprint {
                    fp.union_with(bfp);
                }
                RegionData {
                    sym: None,
                    footprint: Some(fp),
                    const_scalar: None,
                    arms: None,
                    is_store: false,
                    is_assign: false,
                    first_is_store: false,
                    first_is_assign: false,
                    has_outer_break: false,
                }
            }
            RegionLang::Switch([sc, arms_id, d]) => {
                let mut fp = egraph[*sc].data.footprint.clone().unwrap_or_default();
                if let Some(afp) = &egraph[*arms_id].data.footprint {
                    fp.union_with(afp);
                }
                if let Some(dfp) = &egraph[*d].data.footprint {
                    fp.union_with(dfp);
                }
                RegionData {
                    sym: None,
                    footprint: Some(fp),
                    const_scalar: None,
                    arms: None,
                    is_store: false,
                    is_assign: false,
                    first_is_store: false,
                    first_is_assign: false,
                    has_outer_break: egraph[*arms_id].data.has_outer_break
                        || egraph[*d].data.has_outer_break,
                }
            }
            RegionLang::ArmsNil => RegionData {
                sym: None,
                footprint: Some(Footprint::default()),
                const_scalar: None,
                arms: Some(Vec::new()),
                is_store: false,
                is_assign: false,
                first_is_store: false,
                first_is_assign: false,
                has_outer_break: false,
            },
            RegionLang::ArmsCons([tag_id, body_id, rest_id]) => {
                let mut fp = egraph[*body_id].data.footprint.clone().unwrap_or_default();
                if let Some(rfp) = &egraph[*rest_id].data.footprint {
                    fp.union_with(rfp);
                }
                let mut arms = Vec::new();
                if let Some(tag_sym) = egraph[*tag_id].data.sym {
                    if let Ok(tag) = tag_sym.as_str().parse::<u64>() {
                        arms.push((tag, *body_id));
                    }
                }
                if let Some(rest) = &egraph[*rest_id].data.arms {
                    arms.extend(rest.iter().copied());
                }
                RegionData {
                    sym: None,
                    footprint: Some(fp),
                    const_scalar: None,
                    arms: Some(arms),
                    is_store: false,
                    is_assign: false,
                    first_is_store: false,
                    first_is_assign: false,
                    has_outer_break: egraph[*body_id].data.has_outer_break
                        || egraph[*rest_id].data.has_outer_break,
                }
            }
            RegionLang::Ret(e_id) => RegionData {
                sym: None,
                footprint: egraph[*e_id].data.footprint.clone(),
                const_scalar: None,
                arms: None,
                is_store: false,
                is_assign: false,
                first_is_store: false,
                first_is_assign: false,
                has_outer_break: false,
            },
            RegionLang::Opaque(o_id) => RegionData {
                sym: None,
                footprint: egraph[*o_id].data.footprint.clone(),
                const_scalar: None,
                arms: None,
                is_store: false,
                is_assign: false,
                first_is_store: false,
                first_is_assign: false,
                has_outer_break: egraph[*o_id].data.has_outer_break,
            },
        }
    }

    fn merge(&mut self, a: &mut Self::Data, b: Self::Data) -> DidMerge {
        let mut changed_a = false;
        let mut changed_b = false;
        if a.sym.is_none() && b.sym.is_some() {
            a.sym = b.sym;
            changed_a = true;
        } else if a.sym.is_some() && b.sym.is_none() {
            changed_b = true;
        }
        // Commutative, conservative footprint union so `regionsIndependent` holds
        // soundly regardless of merge order across equivalent representatives.
        match (&mut a.footprint, b.footprint) {
            (Some(fa), Some(fb)) => {
                let before_a = fa.clone();
                fa.union_with(&fb);
                if *fa != before_a {
                    changed_a = true;
                }
                if *fa != fb {
                    changed_b = true;
                }
            }
            (None, Some(fb)) => {
                a.footprint = Some(fb);
                changed_a = true;
            }
            (Some(_), None) => {
                changed_b = true;
            }
            (None, None) => {}
        }
        if a.const_scalar.is_none() && b.const_scalar.is_some() {
            a.const_scalar = b.const_scalar;
            changed_a = true;
        } else if a.const_scalar.is_some() && b.const_scalar.is_none() {
            changed_b = true;
        }
        if a.arms.is_none() && b.arms.is_some() {
            a.arms = b.arms;
            changed_a = true;
        } else if a.arms.is_some() && b.arms.is_none() {
            changed_b = true;
        }
        let prev_store = a.is_store;
        let prev_assign = a.is_assign;
        let prev_fstore = a.first_is_store;
        let prev_fassign = a.first_is_assign;
        let prev_brk = a.has_outer_break;
        a.is_store |= b.is_store;
        a.is_assign |= b.is_assign;
        a.first_is_store |= b.first_is_store;
        a.first_is_assign |= b.first_is_assign;
        a.has_outer_break |= b.has_outer_break;
        if a.is_store != prev_store
            || a.is_assign != prev_assign
            || a.first_is_store != prev_fstore
            || a.first_is_assign != prev_fassign
            || a.has_outer_break != prev_brk
        {
            changed_a = true;
        }
        if a.is_store != b.is_store
            || a.is_assign != b.is_assign
            || a.first_is_store != b.first_is_store
            || a.first_is_assign != b.first_is_assign
            || a.has_outer_break != b.has_outer_break
        {
            changed_b = true;
        }
        DidMerge(changed_a, changed_b)
    }
}

struct NoOuterBreakCond {
    b_var: Var,
}

impl Condition<RegionLang, RegionAnalysis> for NoOuterBreakCond {
    fn check(
        &self,
        egraph: &mut EGraph<RegionLang, RegionAnalysis>,
        _eclass: Id,
        subst: &Subst,
    ) -> bool {
        !egraph[subst[self.b_var]].data.has_outer_break
    }
}

struct ConstCondCheck {
    cond_var: Var,
    expect_nonzero: bool,
}

impl Condition<RegionLang, RegionAnalysis> for ConstCondCheck {
    fn check(
        &self,
        egraph: &mut EGraph<RegionLang, RegionAnalysis>,
        _eclass: Id,
        subst: &Subst,
    ) -> bool {
        match &egraph[subst[self.cond_var]].data.const_scalar {
            Some((_, v)) => {
                if self.expect_nonzero {
                    *v != 0
                } else {
                    *v == 0
                }
            }
            None => false,
        }
    }
}

struct SwitchFoldApplier {
    sc_var: Var,
    arms_var: Var,
    def_var: Var,
}

impl Applier<RegionLang, RegionAnalysis> for SwitchFoldApplier {
    fn apply_one(
        &self,
        egraph: &mut EGraph<RegionLang, RegionAnalysis>,
        eclass: Id,
        subst: &Subst,
        _searcher_ast: Option<&egg::PatternAst<RegionLang>>,
        rule_name: Symbol,
    ) -> Vec<Id> {
        let Some((_, tag_u128)) = &egraph[subst[self.sc_var]].data.const_scalar else {
            return vec![];
        };
        let tag = *tag_u128 as u64;
        let target_id = egraph[subst[self.arms_var]]
            .data
            .arms
            .as_ref()
            .and_then(|arms| arms.iter().find(|(t, _)| *t == tag).map(|(_, id)| *id))
            .unwrap_or(subst[self.def_var]);
        if egraph.union_trusted(eclass, target_id, rule_name) {
            vec![target_id]
        } else {
            vec![]
        }
    }
}

/// Build the Tier 2 `egg::Rewrite` ruleset directly from Lean's exported `RuleCatalog`.
fn build_tier2_rewrites(catalog: &RuleCatalog) -> Vec<Rewrite<RegionLang, RegionAnalysis>> {
    let mut rules = Vec::new();
    for entry in catalog.tier2_rules() {
        match entry.name.as_str() {
            "gamma_const_true" => {
                let lhs: Pattern<RegionLang> = "(gamma ?c ?t ?e)".parse().unwrap();
                let rhs: Pattern<RegionLang> = "?t".parse().unwrap();
                if let Ok(rw) = Rewrite::new(
                    "gamma_const_true",
                    lhs,
                    egg::ConditionalApplier {
                        condition: ConstCondCheck {
                            cond_var: "?c".parse().unwrap(),
                            expect_nonzero: true,
                        },
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "gamma_const_false" => {
                let lhs: Pattern<RegionLang> = "(gamma ?c ?t ?e)".parse().unwrap();
                let rhs: Pattern<RegionLang> = "?e".parse().unwrap();
                if let Ok(rw) = Rewrite::new(
                    "gamma_const_false",
                    lhs,
                    egg::ConditionalApplier {
                        condition: ConstCondCheck {
                            cond_var: "?c".parse().unwrap(),
                            expect_nonzero: false,
                        },
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "theta_const_false" => {
                let lhs: Pattern<RegionLang> = "(theta ?c ?b)".parse().unwrap();
                let rhs: Pattern<RegionLang> = "noop".parse().unwrap();
                if let Ok(rw) = Rewrite::new(
                    "theta_const_false",
                    lhs,
                    egg::ConditionalApplier {
                        condition: ConstCondCheck {
                            cond_var: "?c".parse().unwrap(),
                            expect_nonzero: false,
                        },
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "catch_break_no_break" => {
                let lhs: Pattern<RegionLang> = "(catchBreak ?b ?ob)".parse().unwrap();
                let rhs: Pattern<RegionLang> = "?b".parse().unwrap();
                if let Ok(rw) = Rewrite::new(
                    "catch_break_no_break",
                    lhs,
                    egg::ConditionalApplier {
                        condition: NoOuterBreakCond {
                            b_var: "?b".parse().unwrap(),
                        },
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "unrolled_flag_elim" => {
                // Applied deterministically in linear time by `apply_unrolled_flag_elim_pass`.
            }
            "speculative_fast_path" => {
                // Proposed and CEGIS-certified by `crate::speculative::extract_speculative_candidates`.
            }
            "switch_const_fold" => {
                let lhs: Pattern<RegionLang> = "(switch ?sc ?arms ?d)".parse().unwrap();
                if let Ok(rw) = Rewrite::new(
                    "switch_const_fold",
                    lhs,
                    SwitchFoldApplier {
                        sc_var: "?sc".parse().unwrap(),
                        arms_var: "?arms".parse().unwrap(),
                        def_var: "?d".parse().unwrap(),
                    },
                ) {
                    rules.push(rw);
                }
            }
            "commute_indep_assign_store" => {
                struct AssignStoreIndep {
                    x: Var,
                    e: Var,
                    sl: Var,
                    i: Var,
                    v: Var,
                }
                impl Condition<RegionLang, RegionAnalysis> for AssignStoreIndep {
                    fn check(
                        &self,
                        egraph: &mut EGraph<RegionLang, RegionAnalysis>,
                        _eclass: Id,
                        subst: &Subst,
                    ) -> bool {
                        let Some(x_sym) = egraph[subst[self.x]].data.sym else {
                            return false;
                        };
                        let mut fp_a = egraph[subst[self.e]].data.footprint.clone().unwrap_or_default();
                        fp_a.write_vars.insert(x_sym.as_str().to_string());
                        let mut fp_s = egraph[subst[self.i]].data.footprint.clone().unwrap_or_default();
                        if let Some(vfp) = &egraph[subst[self.v]].data.footprint {
                            fp_s.union_with(vfp);
                        }
                        if let Some(sl_sym) = egraph[subst[self.sl]].data.sym {
                            if let Some(sl) = egraph.analysis.store.get_slice(sl_sym.as_str()) {
                                fp_s.write_segs.insert(sl.seg.clone());
                            }
                        }
                        fp_a.independent(&fp_s)
                    }
                }
                let lhs: Pattern<RegionLang> =
                    "(seq (assign ?x ?e) (store ?sl ?i ?t ?v))".parse().unwrap();
                let rhs: Pattern<RegionLang> =
                    "(seq (store ?sl ?i ?t ?v) (assign ?x ?e))".parse().unwrap();
                if let Ok(rw) = Rewrite::new(
                    "commute_indep_assign_store",
                    lhs,
                    egg::ConditionalApplier {
                        condition: AssignStoreIndep {
                            x: "?x".parse().unwrap(),
                            e: "?e".parse().unwrap(),
                            sl: "?sl".parse().unwrap(),
                            i: "?i".parse().unwrap(),
                            v: "?v".parse().unwrap(),
                        },
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "commute_indep_store_assign" => {
                struct StoreAssignIndep {
                    x: Var,
                    e: Var,
                    sl: Var,
                    i: Var,
                    v: Var,
                }
                impl Condition<RegionLang, RegionAnalysis> for StoreAssignIndep {
                    fn check(
                        &self,
                        egraph: &mut EGraph<RegionLang, RegionAnalysis>,
                        _eclass: Id,
                        subst: &Subst,
                    ) -> bool {
                        let Some(x_sym) = egraph[subst[self.x]].data.sym else {
                            return false;
                        };
                        let mut fp_a = egraph[subst[self.e]].data.footprint.clone().unwrap_or_default();
                        fp_a.write_vars.insert(x_sym.as_str().to_string());
                        let mut fp_s = egraph[subst[self.i]].data.footprint.clone().unwrap_or_default();
                        if let Some(vfp) = &egraph[subst[self.v]].data.footprint {
                            fp_s.union_with(vfp);
                        }
                        if let Some(sl_sym) = egraph[subst[self.sl]].data.sym {
                            if let Some(sl) = egraph.analysis.store.get_slice(sl_sym.as_str()) {
                                fp_s.write_segs.insert(sl.seg.clone());
                            }
                        }
                        fp_s.independent(&fp_a)
                    }
                }
                let lhs: Pattern<RegionLang> =
                    "(seq (store ?sl ?i ?t ?v) (assign ?x ?e))".parse().unwrap();
                let rhs: Pattern<RegionLang> =
                    "(seq (assign ?x ?e) (store ?sl ?i ?t ?v))".parse().unwrap();
                if let Ok(rw) = Rewrite::new(
                    "commute_indep_store_assign",
                    lhs,
                    egg::ConditionalApplier {
                        condition: StoreAssignIndep {
                            x: "?x".parse().unwrap(),
                            e: "?e".parse().unwrap(),
                            sl: "?sl".parse().unwrap(),
                            i: "?i".parse().unwrap(),
                            v: "?v".parse().unwrap(),
                        },
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            "commute_indep_stores" => {
                struct StoresIndep {
                    s1: Var,
                    i1: Var,
                    v1: Var,
                    s2: Var,
                    i2: Var,
                    v2: Var,
                }
                impl Condition<RegionLang, RegionAnalysis> for StoresIndep {
                    fn check(
                        &self,
                        egraph: &mut EGraph<RegionLang, RegionAnalysis>,
                        _eclass: Id,
                        subst: &Subst,
                    ) -> bool {
                        let mk_fp = |s_var: Var, i_var: Var, v_var: Var| -> Footprint {
                            let mut fp = egraph[subst[i_var]].data.footprint.clone().unwrap_or_default();
                            if let Some(vfp) = &egraph[subst[v_var]].data.footprint {
                                fp.union_with(vfp);
                            }
                            if let Some(sl_sym) = egraph[subst[s_var]].data.sym {
                                if let Some(sl) = egraph.analysis.store.get_slice(sl_sym.as_str()) {
                                    fp.write_segs.insert(sl.seg.clone());
                                }
                            }
                            fp
                        };
                        let fp1 = mk_fp(self.s1, self.i1, self.v1);
                        let fp2 = mk_fp(self.s2, self.i2, self.v2);
                        fp1.independent(&fp2)
                    }
                }
                let lhs: Pattern<RegionLang> =
                    "(seq (store ?s1 ?i1 ?t1 ?v1) (store ?s2 ?i2 ?t2 ?v2))"
                        .parse()
                        .unwrap();
                let rhs: Pattern<RegionLang> =
                    "(seq (store ?s2 ?i2 ?t2 ?v2) (store ?s1 ?i1 ?t1 ?v1))"
                        .parse()
                        .unwrap();
                if let Ok(rw) = Rewrite::new(
                    "commute_indep_stores",
                    lhs,
                    egg::ConditionalApplier {
                        condition: StoresIndep {
                            s1: "?s1".parse().unwrap(),
                            i1: "?i1".parse().unwrap(),
                            v1: "?v1".parse().unwrap(),
                            s2: "?s2".parse().unwrap(),
                            i2: "?i2".parse().unwrap(),
                            v2: "?v2".parse().unwrap(),
                        },
                        applier: rhs,
                    },
                ) {
                    rules.push(rw);
                }
            }
            _ => {
                let Ok(lhs) = entry.lhs.parse::<Pattern<RegionLang>>() else {
                    continue;
                };
                let Ok(rhs) = entry.rhs.parse::<Pattern<RegionLang>>() else {
                    continue;
                };
                if let Ok(rw) = Rewrite::new(entry.name.as_str(), lhs, rhs) {
                    rules.push(rw);
                }
            }
        }
    }
    rules
}

fn push_rsym(rec: &mut RecExpr<RegionLang>, s: &str) -> Id {
    rec.add(RegionLang::Symbol(Symbol::from(s)))
}

fn region_json_to_recexpr(r: &RvsdgRegionJson, store: &mut RegionStore) -> RecExpr<RegionLang> {
    let mut rec = RecExpr::default();
    push_region_json(r, store, &mut rec);
    rec
}

fn push_region_json(
    r: &RvsdgRegionJson,
    store: &mut RegionStore,
    rec: &mut RecExpr<RegionLang>,
) -> Id {
    match r {
        RvsdgRegionJson::Noop => rec.add(RegionLang::Noop),
        RvsdgRegionJson::Brk => rec.add(RegionLang::Brk),
        RvsdgRegionJson::Seq { a, b } => {
            let ia = push_region_json(a, store, rec);
            let ib = push_region_json(b, store, rec);
            rec.add(RegionLang::Seq([ia, ib]))
        }
        RvsdgRegionJson::Assign { n, e } => {
            let nm = push_rsym(rec, n);
            let eh = store.intern_expr(e.clone());
            let ie = push_rsym(rec, &eh);
            rec.add(RegionLang::Assign([nm, ie]))
        }
        RvsdgRegionJson::Store { slice, ty, idx, e } => {
            let sh = store.intern_slice(slice.clone());
            let isl = push_rsym(rec, &sh);
            let ih = store.intern_expr(idx.clone());
            let ii = push_rsym(rec, &ih);
            let it = push_rsym(rec, ty);
            let eh = store.intern_expr(e.clone());
            let ie = push_rsym(rec, &eh);
            rec.add(RegionLang::Store([isl, ii, it, ie]))
        }
        RvsdgRegionJson::Gamma { c, t, e } => {
            let ch = store.intern_expr(c.clone());
            let ic = push_rsym(rec, &ch);
            let it = push_region_json(t, store, rec);
            let ie = push_region_json(e, store, rec);
            rec.add(RegionLang::Gamma([ic, it, ie]))
        }
        RvsdgRegionJson::Theta { c, b } => {
            let ch = store.intern_expr(c.clone());
            let ic = push_rsym(rec, &ch);
            let ib = push_region_json(b, store, rec);
            rec.add(RegionLang::Theta([ic, ib]))
        }
        RvsdgRegionJson::Switch { sc, arms, d } => {
            let sch = store.intern_expr(sc.clone());
            let isc = push_rsym(rec, &sch);
            let mut arms_id = rec.add(RegionLang::ArmsNil);
            for arm in arms.iter().rev() {
                let itag = push_rsym(rec, &arm.tag.to_string());
                let ib = push_region_json(&arm.b, store, rec);
                arms_id = rec.add(RegionLang::ArmsCons([itag, ib, arms_id]));
            }
            let id = push_region_json(d, store, rec);
            rec.add(RegionLang::Switch([isc, arms_id, id]))
        }
        RvsdgRegionJson::CatchBreak { b, ob } => {
            let ib = push_region_json(b, store, rec);
            let iob = push_region_json(ob, store, rec);
            rec.add(RegionLang::CatchBreak([ib, iob]))
        }
        RvsdgRegionJson::Ret { e } => {
            let eh = store.intern_expr(e.clone());
            let ie = push_rsym(rec, &eh);
            rec.add(RegionLang::Ret(ie))
        }
        other => {
            let oh = store.intern_opaque(other.clone());
            let io = push_rsym(rec, &oh);
            rec.add(RegionLang::Opaque(io))
        }
    }
}

fn rsym_at(rec: &RecExpr<RegionLang>, id: Id) -> Option<&str> {
    match &rec[id] {
        RegionLang::Symbol(s) => Some(s.as_str()),
        _ => None,
    }
}

fn recexpr_to_region_json(rec: &RecExpr<RegionLang>, store: &RegionStore) -> Option<RvsdgRegionJson> {
    let root = Id::from(rec.as_ref().len().checked_sub(1)?);
    recexpr_region_node(rec, root, store)
}

fn recexpr_region_node(
    rec: &RecExpr<RegionLang>,
    id: Id,
    store: &RegionStore,
) -> Option<RvsdgRegionJson> {
    match &rec[id] {
        RegionLang::Noop => Some(RvsdgRegionJson::Noop),
        RegionLang::Brk => Some(RvsdgRegionJson::Brk),
        RegionLang::Seq([a, b]) => Some(RvsdgRegionJson::Seq {
            a: Box::new(recexpr_region_node(rec, *a, store)?),
            b: Box::new(recexpr_region_node(rec, *b, store)?),
        }),
        RegionLang::Assign([n, e]) => Some(RvsdgRegionJson::Assign {
            n: rsym_at(rec, *n)?.to_string(),
            e: store.get_expr(rsym_at(rec, *e)?)?.clone(),
        }),
        RegionLang::Store([sl, idx, ty, e]) => Some(RvsdgRegionJson::Store {
            slice: store.get_slice(rsym_at(rec, *sl)?)?.clone(),
            ty: rsym_at(rec, *ty)?.to_string(),
            idx: store.get_expr(rsym_at(rec, *idx)?)?.clone(),
            e: store.get_expr(rsym_at(rec, *e)?)?.clone(),
        }),
        RegionLang::Gamma([c, t, e]) => Some(RvsdgRegionJson::Gamma {
            c: store.get_expr(rsym_at(rec, *c)?)?.clone(),
            t: Box::new(recexpr_region_node(rec, *t, store)?),
            e: Box::new(recexpr_region_node(rec, *e, store)?),
        }),
        RegionLang::Theta([c, b]) => Some(RvsdgRegionJson::Theta {
            c: store.get_expr(rsym_at(rec, *c)?)?.clone(),
            b: Box::new(recexpr_region_node(rec, *b, store)?),
        }),
        RegionLang::Switch([sc, arms_id, d]) => {
            let mut arms = Vec::new();
            let mut cur = *arms_id;
            loop {
                match &rec[cur] {
                    RegionLang::ArmsNil => break,
                    RegionLang::ArmsCons([tag_id, b_id, rest_id]) => {
                        let tag = rsym_at(rec, *tag_id)?.parse::<u64>().ok()?;
                        let b = recexpr_region_node(rec, *b_id, store)?;
                        arms.push(SwitchArmJson { tag, b });
                        cur = *rest_id;
                    }
                    _ => return None,
                }
            }
            Some(RvsdgRegionJson::Switch {
                sc: store.get_expr(rsym_at(rec, *sc)?)?.clone(),
                arms,
                d: Box::new(recexpr_region_node(rec, *d, store)?),
            })
        }
        RegionLang::CatchBreak([b, ob]) => Some(RvsdgRegionJson::CatchBreak {
            b: Box::new(recexpr_region_node(rec, *b, store)?),
            ob: Box::new(recexpr_region_node(rec, *ob, store)?),
        }),
        RegionLang::Ret(e) => Some(RvsdgRegionJson::Ret {
            e: store.get_expr(rsym_at(rec, *e)?)?.clone(),
        }),
        RegionLang::Opaque(o) => Some(store.get_opaque(rsym_at(rec, *o)?)?.clone()),
        RegionLang::ArmsNil | RegionLang::ArmsCons(_) | RegionLang::Symbol(_) => None,
    }
}

struct RegionCostFn<'a> {
    profile: &'a CostProfile,
    egraph: &'a EGraph<RegionLang, RegionAnalysis>,
}

impl<'a> CostFunction<RegionLang> for RegionCostFn<'a> {
    type Cost = u64;

    fn cost<C>(&mut self, enode: &RegionLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        let p = self.profile;
        let expr_score = |id: Id| -> u64 {
            self.egraph[id]
                .data
                .sym
                .and_then(|s| self.egraph.analysis.store.get_expr(s.as_str()))
                .map(|e| analyze_expr_metrics(e).score(p))
                .unwrap_or(0)
        };
        match enode {
            RegionLang::Symbol(_) | RegionLang::ArmsNil => 0,
            RegionLang::Noop => 1,
            RegionLang::Brk => p.w_ctrl,
            RegionLang::Seq([a, b]) => {
                let ca = costs(*a);
                let cb = costs(*b);
                // Scheduling bias for independent store/assign ordering diversity using
                // leaf `is_store`/`is_assign` flags (never polluted by `Seq` e-class merges):
                // - `orientation_bias == 4` (Apple M4 store-first): rewards `(seq store assign)` (cost 1)
                //   over neutral `seq` (cost 6) and penalizes `(seq assign store)` (cost 12).
                // - `orientation_bias == 0` (RPi5 / x86_64 assign-first): rewards `(seq assign store)` (cost 1)
                //   over neutral `seq` (cost 6) and penalizes `(seq store assign)` (cost 12).
                let a_store = self.egraph[*a].data.is_store;
                let a_assign = self.egraph[*a].data.is_assign;
                let b_store = self.egraph[*b].data.is_store;
                let b_assign = self.egraph[*b].data.is_assign;
                let pen: u64 = if p.orientation_bias == 4 {
                    if a_store && b_assign {
                        1
                    } else if a_assign && b_store {
                        12
                    } else {
                        6
                    }
                } else if p.orientation_bias == 0 {
                    if a_assign && b_store {
                        1
                    } else if a_store && b_assign {
                        12
                    } else {
                        6
                    }
                } else if p.orientation_bias == 3 && a_store && b_store {
                    if usize::from(*a) < usize::from(*b) {
                        10
                    } else {
                        2
                    }
                } else {
                    6
                };
                ca.saturating_add(cb).saturating_add(pen)
            }
            RegionLang::Assign([_, e]) => p.w_inst.saturating_add(expr_score(*e)),
            RegionLang::Store([_, idx, _, val]) => p
                .w_mem
                .saturating_mul(2)
                .saturating_add(expr_score(*idx))
                .saturating_add(expr_score(*val)),
            RegionLang::Gamma([c, t, e]) => p
                .w_ctrl
                .saturating_mul(3)
                .saturating_add(expr_score(*c))
                .saturating_add(costs(*t))
                .saturating_add(costs(*e)),
            RegionLang::Theta([c, b]) => p
                .w_ctrl
                .saturating_mul(5)
                .saturating_add(expr_score(*c))
                .saturating_add(costs(*b).saturating_mul(2)),
            RegionLang::Switch([sc, arms, d]) => p
                .w_ctrl
                .saturating_mul(4)
                .saturating_add(expr_score(*sc))
                .saturating_add(costs(*arms))
                .saturating_add(costs(*d)),
            RegionLang::ArmsCons([_, b, rest]) => costs(*b).saturating_add(costs(*rest)),
            RegionLang::CatchBreak([b, ob]) => p
                .w_ctrl
                .saturating_mul(2)
                .saturating_add(costs(*b))
                .saturating_add(costs(*ob)),
            RegionLang::Ret(e) => p.w_inst.saturating_add(expr_score(*e)),
            RegionLang::Opaque(_) => p.w_inst.saturating_mul(4),
        }
    }
}

fn normalize_tier2_rule(raw: &str, is_backward: bool) -> Option<String> {
    if !is_backward {
        return Some(raw.to_string());
    }
    match raw {
        "seq_assoc_r" => Some("seq_assoc_l".to_string()),
        "seq_assoc_l" => Some("seq_assoc_r".to_string()),
        "commute_indep_assign_store" => Some("commute_indep_store_assign".to_string()),
        "commute_indep_store_assign" => Some("commute_indep_assign_store".to_string()),
        "commute_indep_stores" => Some("commute_indep_stores".to_string()),
        _ => None,
    }
}

fn find_region_flat_rewrite(
    ft: &FlatTerm<RegionLang>,
    path: &mut Vec<&'static str>,
) -> Option<(Vec<&'static str>, String, bool)> {
    if let Some(sym) = ft.forward_rule {
        return Some((path.clone(), sym.as_str().to_string(), false));
    }
    if let Some(sym) = ft.backward_rule {
        return Some((path.clone(), sym.as_str().to_string(), true));
    }
    for (idx, child) in ft.children.iter().enumerate() {
        let step_opt = match (&ft.node, idx) {
            (RegionLang::Seq(_), 0) => Some("seqL"),
            (RegionLang::Seq(_), 1) => Some("seqR"),
            (RegionLang::Gamma(_), 1) => Some("gammaT"),
            (RegionLang::Gamma(_), 2) => Some("gammaE"),
            (RegionLang::Theta(_), 1) => Some("thetaB"),
            (RegionLang::Switch(_), 2) => Some("switchDef"),
            (RegionLang::CatchBreak(_), 0) => Some("catchB"),
            (RegionLang::CatchBreak(_), 1) => Some("catchO"),
            _ => None,
        };
        if let Some(step) = step_opt {
            path.push(step);
            if let Some(found) = find_region_flat_rewrite(child, path) {
                return Some(found);
            }
            path.pop();
        }
    }
    None
}

/// Mirror of Lean's `elimUnrolledFlag` over `RvsdgRegionJson`.
fn elim_unrolled_flag_json(flag: &str, v: u128, r: &RvsdgRegionJson) -> (RvsdgRegionJson, bool) {
    match r {
        RvsdgRegionJson::Seq { a, b } => {
            let (a2, ca) = elim_unrolled_flag_json(flag, v, a);
            let writes_flag = crate::rvsdg::region_footprint(a).write_vars.contains(flag);
            let (b2, cb) = if !writes_flag {
                elim_unrolled_flag_json(flag, v, b)
            } else {
                ((**b).clone(), false)
            };
            (
                RvsdgRegionJson::Seq {
                    a: Box::new(a2),
                    b: Box::new(b2),
                },
                ca || cb,
            )
        }
        RvsdgRegionJson::Gamma {
            c:
                RvsdgExprJson::Binop {
                    ty,
                    op,
                    a,
                    b,
                },
            t,
            e,
        } if ty == "i64" && op == "eq" && matches!(**e, RvsdgRegionJson::Noop) => {
            if let (
                RvsdgExprJson::Var { n: y },
                RvsdgExprJson::Lit { ty: wty, v: wv },
            ) = (a.as_ref(), b.as_ref())
            {
                if y == flag && wty == "i64" {
                    if let Some(w_raw) = parse_u128_dec_or_hex(wv) {
                        if mask_to_width(64, v) == mask_to_width(64, w_raw) {
                            return ((**t).clone(), true);
                        }
                    }
                }
            }
            (r.clone(), false)
        }
        _ => (r.clone(), false),
    }
}

/// Deterministic post-pass mirroring Lean's `applyTier2 .unrolledFlagElim`, emitting
/// exact `Tier2` `unrolled_flag_elim` steps at every matching `seq (assign flag (lit i64 v)) rest`.
fn apply_unrolled_flag_elim_pass(
    region: &RvsdgRegionJson,
    fn_idx: usize,
    r_path: &mut Vec<&'static str>,
    steps: &mut Vec<LeanRewriteStep>,
) -> RvsdgRegionJson {
    match region {
        RvsdgRegionJson::Seq { a, b } => {
            r_path.push("seqL");
            let a2 = apply_unrolled_flag_elim_pass(a, fn_idx, r_path, steps);
            r_path.pop();
            r_path.push("seqR");
            let b2 = apply_unrolled_flag_elim_pass(b, fn_idx, r_path, steps);
            r_path.pop();
            if let RvsdgRegionJson::Assign {
                n: flag,
                e: RvsdgExprJson::Lit { ty, v },
            } = &a2
            {
                if ty == "i64" {
                    if let Some(v_raw) = parse_u128_dec_or_hex(v) {
                        let (b3, changed) = elim_unrolled_flag_json(flag, v_raw, &b2);
                        if changed {
                            steps.push(LeanRewriteStep::Tier2 {
                                fn_idx,
                                r_path: r_path.clone(),
                                rule: "unrolled_flag_elim".to_string(),
                            });
                            return RvsdgRegionJson::Seq {
                                a: Box::new(a2),
                                b: Box::new(b3),
                            };
                        }
                    }
                }
            }
            RvsdgRegionJson::Seq {
                a: Box::new(a2),
                b: Box::new(b2),
            }
        }
        RvsdgRegionJson::Gamma { c, t, e } => {
            r_path.push("gammaT");
            let t2 = apply_unrolled_flag_elim_pass(t, fn_idx, r_path, steps);
            r_path.pop();
            r_path.push("gammaE");
            let e2 = apply_unrolled_flag_elim_pass(e, fn_idx, r_path, steps);
            r_path.pop();
            RvsdgRegionJson::Gamma {
                c: c.clone(),
                t: Box::new(t2),
                e: Box::new(e2),
            }
        }
        RvsdgRegionJson::Theta { c, b } => {
            r_path.push("thetaB");
            let b2 = apply_unrolled_flag_elim_pass(b, fn_idx, r_path, steps);
            r_path.pop();
            RvsdgRegionJson::Theta {
                c: c.clone(),
                b: Box::new(b2),
            }
        }
        RvsdgRegionJson::Switch { sc, arms, d } => {
            r_path.push("switchDef");
            let d2 = apply_unrolled_flag_elim_pass(d, fn_idx, r_path, steps);
            r_path.pop();
            RvsdgRegionJson::Switch {
                sc: sc.clone(),
                arms: arms.clone(),
                d: Box::new(d2),
            }
        }
        RvsdgRegionJson::CatchBreak { b, ob } => {
            r_path.push("catchB");
            let b2 = apply_unrolled_flag_elim_pass(b, fn_idx, r_path, steps);
            r_path.pop();
            r_path.push("catchO");
            let ob2 = apply_unrolled_flag_elim_pass(ob, fn_idx, r_path, steps);
            r_path.pop();
            RvsdgRegionJson::CatchBreak {
                b: Box::new(b2),
                ob: Box::new(ob2),
            }
        }
        other => other.clone(),
    }
}

fn saturate_region_tier2(
    region: &RvsdgRegionJson,
    tier2_rules: &[Rewrite<RegionLang, RegionAnalysis>],
    enable_unrolled_flag_elim: bool,
    profiles: &[CostProfile],
    fn_idx: usize,
    stats: &mut SaturationStats,
) -> Vec<(RvsdgRegionJson, Vec<LeanRewriteStep>)> {
    let mut store = RegionStore::default();
    let init_rec = region_json_to_recexpr(region, &mut store);
    let analysis = RegionAnalysis {
        store: store.clone(),
    };
    let mut egraph = EGraph::new(analysis).with_explanations_enabled();
    let root = egraph.add_expr(&init_rec);
    let scheduler = BackoffScheduler::default()
        .with_initial_match_limit(24)
        .with_ban_length(5);
    // Purely deterministic limits (no wall-clock time limit) for cross-run reproducibility.
    let mut runner = Runner::default()
        .with_explanations_enabled()
        .with_egraph(egraph)
        .with_scheduler(scheduler)
        .with_iter_limit(12)
        .with_node_limit(2_000)
        .run(tier2_rules);
    stats.tier2_egraphs_run += 1;
    stats.total_tier2_nodes += runner.egraph.total_number_of_nodes();

    let mut out = Vec::with_capacity(profiles.len());
    let mut expl_cache: HashMap<String, (RvsdgRegionJson, Vec<LeanRewriteStep>)> = HashMap::new();
    for profile in profiles {
        let cost_fn = RegionCostFn {
            profile,
            egraph: &runner.egraph,
        };
        let extractor = Extractor::new(&runner.egraph, cost_fn);
        let (_cost, best_rec) = extractor.find_best(root);
        let key = best_rec.to_string();
        if let Some(cached) = expl_cache.get(&key) {
            out.push(cached.clone());
            continue;
        }
        let (mut final_r, mut steps) = if best_rec == init_rec {
            (region.clone(), Vec::new())
        } else {
            let mut expl = runner.explain_equivalence(&init_rec, &best_rec);
            let flat = expl.make_flat_explanation();
            let mut steps = Vec::new();
            let mut last_valid = 0usize;
            for (i, ft) in flat.iter().enumerate().skip(1) {
                let mut rp = Vec::new();
                let Some((r_path, raw_rule, is_back)) = find_region_flat_rewrite(ft, &mut rp) else {
                    break;
                };
                let Some(rule) = normalize_tier2_rule(&raw_rule, is_back) else {
                    break;
                };
                steps.push(LeanRewriteStep::Tier2 {
                    fn_idx,
                    r_path,
                    rule,
                });
                last_valid = i;
            }
            if steps.is_empty() {
                (region.clone(), Vec::new())
            } else {
                let final_rec = flat[last_valid].get_recexpr();
                let final_r = recexpr_to_region_json(&final_rec, &store)
                    .unwrap_or_else(|| region.clone());
                (final_r, steps)
            }
        };
        if enable_unrolled_flag_elim {
            let mut rp = Vec::new();
            final_r = apply_unrolled_flag_elim_pass(&final_r, fn_idx, &mut rp, &mut steps);
        }
        let res = (final_r, steps);
        expl_cache.insert(key, res.clone());
        out.push(res);
    }
    out
}

/// Apply Tier 1 saturation to all expression slots inside a region for a set of
/// cost profiles, returning one `(rewritten_region, tier1_steps)` per profile.
fn saturate_all_expr_slots(
    region: &RvsdgRegionJson,
    tier1_rules: &[Rewrite<ExprLang, ExprAnalysis>],
    profiles: &[CostProfile],
    fn_idx: usize,
    r_path: &mut Vec<&'static str>,
    stats: &mut SaturationStats,
) -> Vec<(RvsdgRegionJson, Vec<LeanRewriteStep>)> {
    let n = profiles.len();
    match region {
        RvsdgRegionJson::Noop | RvsdgRegionJson::Brk => {
            vec![(region.clone(), Vec::new()); n]
        }
        RvsdgRegionJson::Assign { n: name, e } => {
            saturate_expr_slot(e, tier1_rules, profiles, fn_idx, r_path, 0, stats)
                .into_iter()
                .map(|(e2, st)| {
                    (
                        RvsdgRegionJson::Assign {
                            n: name.clone(),
                            e: e2,
                        },
                        st,
                    )
                })
                .collect()
        }
        RvsdgRegionJson::Store { slice, ty, idx, e } => {
            let idxs = saturate_expr_slot(idx, tier1_rules, profiles, fn_idx, r_path, 0, stats);
            let vals = saturate_expr_slot(e, tier1_rules, profiles, fn_idx, r_path, 1, stats);
            idxs.into_iter()
                .zip(vals)
                .map(|((i2, mut s1), (v2, s2))| {
                    s1.extend(s2);
                    (
                        RvsdgRegionJson::Store {
                            slice: slice.clone(),
                            ty: ty.clone(),
                            idx: i2,
                            e: v2,
                        },
                        s1,
                    )
                })
                .collect()
        }
        RvsdgRegionJson::Ret { e } => {
            saturate_expr_slot(e, tier1_rules, profiles, fn_idx, r_path, 0, stats)
                .into_iter()
                .map(|(e2, st)| (RvsdgRegionJson::Ret { e: e2 }, st))
                .collect()
        }
        RvsdgRegionJson::Seq { a, b } => {
            r_path.push("seqL");
            let ra = saturate_all_expr_slots(a, tier1_rules, profiles, fn_idx, r_path, stats);
            r_path.pop();
            r_path.push("seqR");
            let rb = saturate_all_expr_slots(b, tier1_rules, profiles, fn_idx, r_path, stats);
            r_path.pop();
            ra.into_iter()
                .zip(rb)
                .map(|((a2, mut sa), (b2, sb))| {
                    sa.extend(sb);
                    (
                        RvsdgRegionJson::Seq {
                            a: Box::new(a2),
                            b: Box::new(b2),
                        },
                        sa,
                    )
                })
                .collect()
        }
        RvsdgRegionJson::Gamma { c, t, e } => {
            let cs = saturate_expr_slot(c, tier1_rules, profiles, fn_idx, r_path, 0, stats);
            r_path.push("gammaT");
            let ts = saturate_all_expr_slots(t, tier1_rules, profiles, fn_idx, r_path, stats);
            r_path.pop();
            r_path.push("gammaE");
            let es = saturate_all_expr_slots(e, tier1_rules, profiles, fn_idx, r_path, stats);
            r_path.pop();
            cs.into_iter()
                .zip(ts)
                .zip(es)
                .map(|(((c2, mut sc), (t2, st)), (e2, se))| {
                    sc.extend(st);
                    sc.extend(se);
                    (
                        RvsdgRegionJson::Gamma {
                            c: c2,
                            t: Box::new(t2),
                            e: Box::new(e2),
                        },
                        sc,
                    )
                })
                .collect()
        }
        RvsdgRegionJson::Theta { c, b } => {
            let cs = saturate_expr_slot(c, tier1_rules, profiles, fn_idx, r_path, 0, stats);
            r_path.push("thetaB");
            let bs = saturate_all_expr_slots(b, tier1_rules, profiles, fn_idx, r_path, stats);
            r_path.pop();
            cs.into_iter()
                .zip(bs)
                .map(|((c2, mut sc), (b2, sb))| {
                    sc.extend(sb);
                    (
                        RvsdgRegionJson::Theta {
                            c: c2,
                            b: Box::new(b2),
                        },
                        sc,
                    )
                })
                .collect()
        }
        RvsdgRegionJson::Switch { sc, arms, d } => {
            let scs = saturate_expr_slot(sc, tier1_rules, profiles, fn_idx, r_path, 0, stats);
            r_path.push("switchDef");
            let ds = saturate_all_expr_slots(d, tier1_rules, profiles, fn_idx, r_path, stats);
            r_path.pop();
            scs.into_iter()
                .zip(ds)
                .map(|((sc2, mut ssc), (d2, sd))| {
                    ssc.extend(sd);
                    (
                        RvsdgRegionJson::Switch {
                            sc: sc2,
                            arms: arms.clone(),
                            d: Box::new(d2),
                        },
                        ssc,
                    )
                })
                .collect()
        }
        RvsdgRegionJson::CatchBreak { b, ob } => {
            r_path.push("catchB");
            let bs = saturate_all_expr_slots(b, tier1_rules, profiles, fn_idx, r_path, stats);
            r_path.pop();
            r_path.push("catchO");
            let obs = saturate_all_expr_slots(ob, tier1_rules, profiles, fn_idx, r_path, stats);
            r_path.pop();
            bs.into_iter()
                .zip(obs)
                .map(|((b2, mut sb), (ob2, sob))| {
                    sb.extend(sob);
                    (
                        RvsdgRegionJson::CatchBreak {
                            b: Box::new(b2),
                            ob: Box::new(ob2),
                        },
                        sb,
                    )
                })
                .collect()
        }
        other => vec![(other.clone(), Vec::new()); n],
    }
}

/// Analyze aggregate analytical metrics over an entire `RvsdgRegionJson`.
pub fn analyze_region_metrics(r: &RvsdgRegionJson) -> AnalyticalMetrics {
    let mut m = AnalyticalMetrics::default();
    collect_region_metrics(r, &mut m);
    m
}

fn collect_region_metrics(r: &RvsdgRegionJson, acc: &mut AnalyticalMetrics) {
    let add_expr = |e: &RvsdgExprJson, acc: &mut AnalyticalMetrics| {
        let em = analyze_expr_metrics(e);
        acc.inst_count += em.inst_count;
        acc.mem_ops += em.mem_ops;
        acc.est_v128_regs = acc.est_v128_regs.max(em.est_v128_regs);
    };
    match r {
        RvsdgRegionJson::Noop => {}
        RvsdgRegionJson::Brk => {
            acc.ctrl_nodes += 1;
        }
        RvsdgRegionJson::Seq { a, b } => {
            fn count_kinds(r: &RvsdgRegionJson) -> (u64, u64) {
                match r {
                    RvsdgRegionJson::Assign { .. } => (1, 0),
                    RvsdgRegionJson::Store { .. } => (0, 1),
                    RvsdgRegionJson::Seq { a, b } => {
                        let (aa, sa) = count_kinds(a);
                        let (ab, sb) = count_kinds(b);
                        (aa + ab, sa + sb)
                    }
                    _ => (0, 0),
                }
            }
            let (assigns_a, stores_a) = count_kinds(a);
            let (assigns_b, stores_b) = count_kinds(b);
            // Exact inversion counts across every `(stmt_in_a, stmt_in_b)` pair:
            // invariant under `seq_assoc_l/r`, strictly reduced by hoisting an
            // independent `store` ahead of an `assign` (`commute_indep_assign_store`).
            acc.assign_before_store_pairs += assigns_a.saturating_mul(stores_b);
            acc.store_before_assign_pairs += stores_a.saturating_mul(assigns_b);
            collect_region_metrics(a, acc);
            collect_region_metrics(b, acc);
        }
        RvsdgRegionJson::Assign { e, .. } | RvsdgRegionJson::Ret { e } => {
            acc.inst_count += 1;
            add_expr(e, acc);
        }
        RvsdgRegionJson::Store { idx, e, .. } => {
            acc.mem_ops += 1;
            acc.inst_count += 1;
            add_expr(idx, acc);
            add_expr(e, acc);
        }
        RvsdgRegionJson::Gamma { c, t, e } => {
            acc.ctrl_nodes += 1;
            add_expr(c, acc);
            collect_region_metrics(t, acc);
            collect_region_metrics(e, acc);
        }
        RvsdgRegionJson::Theta { c, b } => {
            acc.ctrl_nodes += 2;
            add_expr(c, acc);
            collect_region_metrics(b, acc);
        }
        RvsdgRegionJson::Switch { sc, arms, d } => {
            acc.ctrl_nodes += 1;
            add_expr(sc, acc);
            for arm in arms {
                collect_region_metrics(&arm.b, acc);
            }
            collect_region_metrics(d, acc);
        }
        RvsdgRegionJson::CatchBreak { b, ob } => {
            acc.ctrl_nodes += 1;
            collect_region_metrics(b, acc);
            collect_region_metrics(ob, acc);
        }
        RvsdgRegionJson::Call { args, .. } | RvsdgRegionJson::AssignComptime { args, .. } => {
            acc.inst_count += 4;
            for a in args {
                add_expr(a, acc);
            }
        }
        RvsdgRegionJson::ComptimeFor { b, .. } => {
            collect_region_metrics(b, acc);
        }
        RvsdgRegionJson::BakeLut { vs, .. } => {
            for v in vs {
                add_expr(v, acc);
            }
        }
    }
}

/// Run the full stratified 3-stage `egg` saturation pipeline over an exported
/// `RvsdgProgJson` for a specific [`CpuTarget`] and extract up to `top_k`
/// structurally diverse certified candidate traces scored commensurably on the
/// target's analytical cost model.
pub fn extract_top_k_candidates_for_target(
    prog: &RvsdgProgJson,
    catalog: &RuleCatalog,
    target: CpuTarget,
    top_k: usize,
) -> (Vec<CandidateKernel>, SaturationStats) {
    let top_k = top_k.clamp(1, 100);
    let profiles = diverse_cost_profiles_for_target(target, top_k);
    let tier1_rules = build_tier1_rewrites(catalog);
    let tier2_rules = build_tier2_rewrites(catalog);
    let enable_unrolled_flag_elim = catalog
        .tier2_rules()
        .any(|r| r.name == "unrolled_flag_elim");

    let mut stats = SaturationStats {
        profiles_evaluated: profiles.len(),
        ..Default::default()
    };

    // Per-function stratified extraction across all target-anchored profiles.
    // For each profile `p_idx`, collect:
    //  - `stage_a`: Tier 2 macro-structural only
    //  - `stage_b`: Tier 1 peepholes on original (without Stage A)
    //  - `stage_ab`: Tier 2 -> Tier 1
    //  - `stage_abc`: Tier 2 -> Tier 1 -> Tier 2 cleanup
    let num_p = profiles.len();
    let mut trace_a: Vec<Vec<LeanRewriteStep>> = vec![Vec::new(); num_p];
    let mut trace_b: Vec<Vec<LeanRewriteStep>> = vec![Vec::new(); num_p];
    let mut trace_ab: Vec<Vec<LeanRewriteStep>> = vec![Vec::new(); num_p];
    let mut trace_abc: Vec<Vec<LeanRewriteStep>> = vec![Vec::new(); num_p];

    let mut metrics_a: Vec<AnalyticalMetrics> = vec![AnalyticalMetrics::default(); num_p];
    let mut metrics_b: Vec<AnalyticalMetrics> = vec![AnalyticalMetrics::default(); num_p];
    let mut metrics_ab: Vec<AnalyticalMetrics> = vec![AnalyticalMetrics::default(); num_p];
    let mut metrics_abc: Vec<AnalyticalMetrics> = vec![AnalyticalMetrics::default(); num_p];

    let merge_metrics = |dst: &mut AnalyticalMetrics, src: AnalyticalMetrics| {
        dst.inst_count += src.inst_count;
        dst.mem_ops += src.mem_ops;
        dst.est_v128_regs = dst.est_v128_regs.max(src.est_v128_regs);
        dst.ctrl_nodes += src.ctrl_nodes;
        dst.store_before_assign_pairs += src.store_before_assign_pairs;
        dst.assign_before_store_pairs += src.assign_before_store_pairs;
    };

    for (fn_idx, f) in prog.fns.iter().enumerate() {
        if prog.protects_law(f) {
            continue;
        }
        // Stage A: Tier 2 macro-structural
        let stage_a = saturate_region_tier2(
            &f.body,
            &tier2_rules,
            enable_unrolled_flag_elim,
            &profiles,
            fn_idx,
            &mut stats,
        );

        // Standalone Tier 1 directly on original (only when Stage A actually transformed the body,
        // otherwise Stage B below already runs on the unchanged original body).
        let any_stage_a_change = stage_a.iter().any(|(_, st)| !st.is_empty());
        if any_stage_a_change {
            let mut rp0 = Vec::new();
            let stage_b_only = saturate_all_expr_slots(
                &f.body,
                &tier1_rules,
                &profiles,
                fn_idx,
                &mut rp0,
                &mut stats,
            );
            for (p_idx, (reg_b, steps_b)) in stage_b_only.into_iter().enumerate() {
                trace_b[p_idx].extend(steps_b);
                merge_metrics(&mut metrics_b[p_idx], analyze_region_metrics(&reg_b));
            }
        }

        // Group identical Stage A output regions so we don't re-saturate identical trees
        let mut stage_a_groups: BTreeMap<String, (RvsdgRegionJson, Vec<usize>)> = BTreeMap::new();
        for (p_idx, (reg_a, steps_a)) in stage_a.iter().enumerate() {
            trace_a[p_idx].extend(steps_a.iter().cloned());
            merge_metrics(&mut metrics_a[p_idx], analyze_region_metrics(reg_a));
            let key = serde_json::to_string(reg_a).unwrap_or_default();
            stage_a_groups
                .entry(key)
                .or_insert_with(|| (reg_a.clone(), Vec::new()))
                .1
                .push(p_idx);
        }

        for (_key, (reg_a, group_indices)) in stage_a_groups {
            let group_profiles: Vec<CostProfile> =
                group_indices.iter().map(|&i| profiles[i].clone()).collect();
            let mut rp = Vec::new();
            let stage_b = saturate_all_expr_slots(
                &reg_a,
                &tier1_rules,
                &group_profiles,
                fn_idx,
                &mut rp,
                &mut stats,
            );

            // Group Stage B outputs before Stage C cleanup
            let mut stage_b_groups: BTreeMap<String, (RvsdgRegionJson, Vec<(usize, Vec<LeanRewriteStep>)>)> =
                BTreeMap::new();
            for (&p_idx, (reg_ab, steps_b)) in group_indices.iter().zip(stage_b.into_iter()) {
                let mut combined = stage_a[p_idx].1.clone();
                combined.extend(steps_b.iter().cloned());
                trace_ab[p_idx].extend(combined.iter().cloned());
                merge_metrics(&mut metrics_ab[p_idx], analyze_region_metrics(&reg_ab));

                let bkey = serde_json::to_string(&reg_ab).unwrap_or_default();
                stage_b_groups
                    .entry(bkey)
                    .or_insert_with(|| (reg_ab, Vec::new()))
                    .1
                    .push((p_idx, combined));
            }

            // Stage C: Post-peephole Tier 2 cleanup (e.g. folding gamma/theta whose condition
            // simplified to a constant literal in Stage B!)
            for (_bkey, (reg_ab, items)) in stage_b_groups {
                let c_profiles: Vec<CostProfile> =
                    items.iter().map(|(i, _)| profiles[*i].clone()).collect();
                let stage_c = saturate_region_tier2(
                    &reg_ab,
                    &tier2_rules,
                    enable_unrolled_flag_elim,
                    &c_profiles,
                    fn_idx,
                    &mut stats,
                );
                for ((p_idx, mut combined), (reg_abc, steps_c)) in
                    items.into_iter().zip(stage_c.into_iter())
                {
                    combined.extend(steps_c);
                    trace_abc[p_idx].extend(combined);
                    merge_metrics(&mut metrics_abc[p_idx], analyze_region_metrics(&reg_abc));
                }
            }
        }
    }

    // Collect deduplicated candidate traces across all stages & profiles, scoring
    // EVERY candidate on the SAME commensurable `target_score(target)` scale.
    let mut seen_traces: BTreeSet<String> = BTreeSet::new();
    let mut pool: Vec<CandidateKernel> = Vec::new();

    let mut push_cand = |profile: &CostProfile,
                         stage_tag: &str,
                         steps: Vec<LeanRewriteStep>,
                         metrics: AnalyticalMetrics| {
        if steps.is_empty() {
            return;
        }
        stats.raw_candidates += 1;
        let trace = render_trace(&steps);
        if seen_traces.insert(trace.clone()) {
            let analytical_cost = metrics.target_score(target);
            pool.push(CandidateKernel {
                id: 0,
                profile_name: profile.name.clone(),
                stage_tag: stage_tag.to_string(),
                steps,
                trace,
                analytical_cost,
                metrics,
            });
        }
    };

    for i in 0..num_p {
        let p = &profiles[i];
        push_cand(p, "t2_t1_t2", trace_abc[i].clone(), metrics_abc[i]);
        push_cand(p, "t2_t1", trace_ab[i].clone(), metrics_ab[i]);
        push_cand(p, "t1_only", trace_b[i].clone(), metrics_b[i]);
        push_cand(p, "t2_only", trace_a[i].clone(), metrics_a[i]);
    }

    // Phase 14: append CEGIS-certified speculative fast-path candidates (`speculative_fast_path`).
    for spec_cand in crate::speculative::extract_speculative_candidates(prog, catalog, target, 0) {
        stats.raw_candidates += 1;
        if seen_traces.insert(spec_cand.trace.clone()) {
            pool.push(spec_cand);
        }
    }

    // Enforce structural diversity in Top-K selection: bucket candidates by
    // `(stage_tag, sorted_unique_rule_names)`, sort each bucket by commensurable
    // `target_score`, and draw round-robin across buckets so Top-K covers
    // distinct structural transformation families before filling remaining slots.
    let mut buckets: BTreeMap<(String, Vec<String>), Vec<CandidateKernel>> = BTreeMap::new();
    for c in pool {
        let mut rule_set: BTreeSet<String> = BTreeSet::new();
        for st in &c.steps {
            match st {
                LeanRewriteStep::Tier1 { rule, .. } | LeanRewriteStep::Tier2 { rule, .. } => {
                    rule_set.insert(rule.clone());
                }
            }
        }
        let sig: Vec<String> = rule_set.into_iter().collect();
        buckets.entry((c.stage_tag.clone(), sig)).or_default().push(c);
    }
    for list in buckets.values_mut() {
        list.sort_by(|a, b| {
            a.analytical_cost
                .cmp(&b.analytical_cost)
                .then_with(|| a.steps.len().cmp(&b.steps.len()))
                .then_with(|| a.trace.cmp(&b.trace))
        });
    }
    // Order buckets by their best candidate's commensurable analytical cost.
    let mut ordered_buckets: Vec<Vec<CandidateKernel>> = buckets.into_values().collect();
    ordered_buckets.sort_by(|a, b| {
        a[0].analytical_cost
            .cmp(&b[0].analytical_cost)
            .then_with(|| a[0].trace.cmp(&b[0].trace))
    });

    let mut selected: Vec<CandidateKernel> = Vec::with_capacity(top_k);
    let mut depth = 0usize;
    while selected.len() < top_k {
        let mut added_any = false;
        for bucket in &ordered_buckets {
            if depth < bucket.len() {
                selected.push(bucket[depth].clone());
                added_any = true;
                if selected.len() >= top_k {
                    break;
                }
            }
        }
        if !added_any {
            break;
        }
        depth += 1;
    }

    for (idx, c) in selected.iter_mut().enumerate() {
        c.id = idx;
    }
    stats.unique_candidates = selected.len();
    (selected, stats)
}

/// Convenience wrapper running [`extract_top_k_candidates_for_target`] for [`CpuTarget::AppleM4`].
pub fn extract_top_k_candidates(
    prog: &RvsdgProgJson,
    catalog: &RuleCatalog,
    top_k: usize,
) -> (Vec<CandidateKernel>, SaturationStats) {
    extract_top_k_candidates_for_target(prog, catalog, CpuTarget::AppleM4, top_k)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_binop_and_unop_rejected_cleanly() {
        let bad_bin = RvsdgExprJson::Binop {
            ty: "i32".to_string(),
            op: "bogus_op".to_string(),
            a: Box::new(RvsdgExprJson::Lit {
                ty: "i32".to_string(),
                v: "1".to_string(),
            }),
            b: Box::new(RvsdgExprJson::Lit {
                ty: "i32".to_string(),
                v: "2".to_string(),
            }),
        };
        assert!(expr_json_to_recexpr(&bad_bin).is_none());

        let bad_un = RvsdgExprJson::Unop {
            ty: "i32".to_string(),
            op: "bogus_unop".to_string(),
            a: Box::new(RvsdgExprJson::Lit {
                ty: "i32".to_string(),
                v: "1".to_string(),
            }),
        };
        assert!(expr_json_to_recexpr(&bad_un).is_none());
    }

    #[test]
    fn region_analysis_merge_footprint_is_commutative() {
        let mut a = RegionData::default();
        let mut fp_a = Footprint::default();
        fp_a.write_vars.insert("x".to_string());
        fp_a.read_segs.insert("input".to_string());
        a.footprint = Some(fp_a);

        let mut b = RegionData::default();
        let mut fp_b = Footprint::default();
        fp_b.write_segs.insert("state".to_string());
        b.footprint = Some(fp_b);

        let mut analysis = RegionAnalysis::default();
        let mut ab = a.clone();
        analysis.merge(&mut ab, b.clone());
        let mut ba = b.clone();
        analysis.merge(&mut ba, a.clone());
        assert_eq!(ab.footprint, ba.footprint);
        let merged = ab.footprint.unwrap();
        assert!(merged.write_vars.contains("x"));
        assert!(merged.read_segs.contains("input"));
        assert!(merged.write_segs.contains("state"));
    }

    #[test]
    fn apple_m4_and_rpi5_diverge_on_independent_assign_store() {
        let catalog = crate::oracle::OracleClient::discover(None)
            .expect("oracle")
            .export_rules()
            .expect("rules");
        let prog = RvsdgProgJson {
            table_bytes_hex: String::new(),
            decl_meta: None,
            fns: vec![crate::rvsdg::RvsdgFnJson {
                name: "sched_pair".to_string(),
                export: "sched_pair".to_string(),
                kind: "step".to_string(),
                is_comptime: false,
                params: vec![],
                locals: vec![],
                slices: vec![],
                ret_ty: "i32".to_string(),
                body: RvsdgRegionJson::Seq {
                    a: Box::new(RvsdgRegionJson::Assign {
                        n: "a".to_string(),
                        e: RvsdgExprJson::Lit {
                            ty: "i32".to_string(),
                            v: "7".to_string(),
                        },
                    }),
                    b: Box::new(RvsdgRegionJson::Store {
                        slice: SliceRefJson {
                            seg: "output".to_string(),
                            off: 0,
                            len: 1024,
                            is_mut: true,
                        },
                        ty: "i32".to_string(),
                        idx: RvsdgExprJson::Lit {
                            ty: "i32".to_string(),
                            v: "0".to_string(),
                        },
                        e: RvsdgExprJson::Lit {
                            ty: "i32".to_string(),
                            v: "42".to_string(),
                        },
                    }),
                },
            }],
        };
        let (m4_cands, _) = extract_top_k_candidates_for_target(&prog, &catalog, CpuTarget::AppleM4, 12);
        let (pi_cands, _) = extract_top_k_candidates_for_target(&prog, &catalog, CpuTarget::Rpi5, 12);
        assert!(
            m4_cands.iter().any(|c| c.trace.contains("commute_indep_assign_store")),
            "expected AppleM4 to explore commute_indep_assign_store: {m4_cands:?}"
        );
        // AppleM4 (prefer_store_first=true) ranks commuted store-first lower than Rpi5
        let m4_best = m4_cands
            .iter()
            .find(|c| c.trace.contains("commute_indep_assign_store"))
            .unwrap();
        let pi_same = pi_cands
            .iter()
            .find(|c| c.trace.contains("commute_indep_assign_store"))
            .unwrap();
        assert_ne!(m4_best.analytical_cost, pi_same.analytical_cost);
    }
}
