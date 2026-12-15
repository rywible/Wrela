/- Semantic locations for lowering failures. Build the description only on
   the error path, keeping the original diagnostic span and reason. -/
import WrelaIR.ParLower
import WrelaLang.CartridgeManifest
import WrelaLang.DeclRender

namespace WrelaIR.Site
open WrelaLang WrelaCore

private def spelling (tok : DeclToken) : String :=
  String.ofList ((declTokenBytes tok).map (Char.ofNat ·.toNat))

def arithmetic (ty : DeclTy) : String :=
  match ty with
  | .bool => "boolean"
  | .idx _ => "index"
  | .hv4k => "bit vector"
  | .vec3 .. | .fiber8 .. | .leech24 | .htable8 | .named .. => "aggregate"
  | _ =>
    match ty.arithMode with
    | .wrap n => s!"wrap{n}"
    | .sat n signed => if signed then s!"sat{n}" else s!"usat{n}"
    | .fix n frac => s!"fix{n}.{frac}"

def expression (e : TypedExpr) (path : String) : LoweringSite :=
  let (node,op) := match e with
    | .lit .. => ("lit","integer")
    | .boolLit .. => ("boolLit","boolean")
    | .strLit .. => ("strLit","string")
    | .var _ _ _ _ x => ("var",x)
    | .vec3Lit .. => ("vec3Lit","vec3")
    | .binop _ _ _ _ op .. => ("binop",spelling (renderBinOpTok op))
    | .unop _ _ _ _ op .. => ("unop",spelling (renderUnOpTok op))
    | .call _ _ _ _ fn _ => ("call",fn)
    | .indexGet _ _ _ _ nm .. => ("indexGet",nm)
    | .indexGet2 _ _ _ _ nm .. => ("indexGet2",nm)
    | .entityField _ _ _ _ nm _ _ f => ("entityField",nm ++ "." ++ f)
    | .entityField2 _ _ _ _ nm _ _ _ _ f => ("entityField2",nm ++ "." ++ f)
    | .fieldGet _ _ _ _ _ f => ("fieldGet",f)
    | .sliceAll _ _ _ _ nm _ f => ("sliceAll",nm ++ "." ++ f)
    | .letE _ _ _ _ nm .. => ("letE",nm)
    | .ifE .. => ("ifE","if")
    | .matchE .. => ("matchE","match")
    | .repeatE .. => ("repeatE","repeat")
    | .foldE .. => ("foldE","fold")
    | .forExpr .. => ("forExpr","for")
    | .soacMap .. => ("soacMap","map")
    | .soacReduce _ _ _ _ op .. => ("soacReduce",spelling (renderSoacOpTok op))
    | .soacScan _ _ _ _ op .. => ("soacScan",spelling (renderSoacOpTok op))
    | .soacScatter _ _ _ _ op .. => ("soacScatter",spelling (renderSoacOpTok op))
  let mode := match e with
    | .binop _ _ _ _ _ left _ => arithmetic left.ty
    | _ => arithmetic e.ty
  { node, operation := op, typeName := declTyTag e.ty, mode, path }

def statement (s : TypedDynStmt) : Span × LoweringSite :=
  let typed := fun sp name operation ty =>
    (sp, {node := name, operation, typeName := declTyTag ty, mode := arithmetic ty : LoweringSite})
  let event := fun sp name operation ty mode =>
    (sp, {node := name, operation, typeName := ty, mode : LoweringSite})
  match s with
  | .letS sp _ _ x e => typed sp "letS" x e.ty
  | .store sp _ _ nm _ ty _ => typed sp "store" nm ty
  | .shear sp _ _ _ ty op _ => typed sp "shear" (spelling (renderShearOpTok op)) ty
  | .flux sp _ _ fld _ _ _ ty _ => typed sp "flux" fld ty
  | .forEach sp _ _ _ dom _ => event sp "forEach" dom (declTyTag (.idx dom)) "lane"
  | .forEdge sp _ _ _ _ dom .. => event sp "forEdge" dom (declTyTag (.idx dom)) "edge"
  | .spawn sp _ _ pool e => typed sp "spawn" pool e.ty
  | .retire sp _ _ pool _ => event sp "retire" pool (declTyTag (.idx pool)) "pool"
  | .pushChan sp _ _ ch e => typed sp "pushChan" ch e.ty
  | .popChan sp _ _ _ ch ty => typed sp "popChan" ch ty

def kernelName : ParStmt → String
  | .parMap .. => "parMap"
  | .parShear .. => "parShear"
  | .parEdgeFlux .. => "parEdgeFlux"
  | .parStencil .. => "parStencil"
  | .parReduce .. => "parReduce"
  | .parScan .. => "parScan"
  | .parScatter .. => "parScatter"
  | .parTopK .. => "parTopK"
  | .parLinearOp .. => "parLinearOp"
  | .coldSlabRead .. => "coldSlabRead"
  | .parSpeculate .. => "parSpeculate"
  | .snapshot .. => "snapshot"
  | .clockGate .. => "clockGate"
  | .seqKernel .. => "seqKernel"

private def contains (outer inner : Span) : Bool :=
  outer.byteStart ≤ inner.byteStart && inner.byteEnd ≤ outer.byteEnd

private def locate (span : Span) (s : TypedDynStmt) : Option LoweringSite := do
  let (here,site) := statement s
  guard (contains here span)
  let nested := match s with
    | .forEach _ _ _ _ _ ss | .forEdge _ _ _ _ _ _ _ _ ss =>
      List.findSome? (fun (t : {x // x ∈ ss}) => locate span t.val) ss.attach
    | _ => none
  return nested.getD site
termination_by sizeOf s
decreasing_by all_goals have := List.sizeOf_lt_of_mem t.property; simp_wf; omega

def enrich (tp : TypedDeclProg) (lay : SoaLayout) (err : Diag) : Diag := Id.run do
  for (d,i) in tp.dynamics.zipIdx do
    let path := "dyn:" ++ d.name ++ "#" ++ toString i
    if contains d.span err.span || err.site.any (fun s => s.path.startsWith (path ++ "/")) then
      let kernel := kernelName (lowerDynBodyToParStmt tp lay d i)
      let info := err.site <|> d.body.findSome? (locate err.span)
      let site := info.getD {node := "dynamics",operation := d.name,typeName := "unit",mode := "schedule"}
      return {err with site := some {site with kernel, dynamics := d.name}}
  if let some site := err.site then
    return {err with site := some {site with kernel := "expression"}}
  return {err with site := some {node := "world", operation := tp.name, typeName := "unit", mode := "schedule", kernel := "program"}}

end WrelaIR.Site
