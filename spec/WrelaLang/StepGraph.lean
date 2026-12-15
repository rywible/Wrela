import WrelaLang.DeclAST

/- Collect calls once for recursive cycle checks and scene access.
   Keep the use site so a rejected helper points at the blanket call. -/
namespace WrelaLang
open WrelaCore

mutual
def collectExprSites : DeclExpr → List (Span × String)
  | .lit _ _ | .boolLit _ _ | .strLit _ _ | .var _ _ | .sliceAll _ _ _ => []
  | .vec3Lit _ x y z => collectExprSites x ++ collectExprSites y ++ collectExprSites z
  | .binop _ _ a b => collectExprSites a ++ collectExprSites b
  | .unop _ _ a => collectExprSites a
  | .call sp fn args => (sp,fn) :: collectExprListSites args
  | .indexGet _ _ i => collectExprSites i
  | .indexGet2 _ _ i1 i2 => collectExprSites i1 ++ collectExprSites i2
  | .entityField _ _ i _ => collectExprSites i
  | .entityField2 _ _ i1 i2 _ => collectExprSites i1 ++ collectExprSites i2
  | .fieldGet _ b _ => collectExprSites b
  | .letE _ _ v b => collectExprSites v ++ collectExprSites b
  | .ifE _ c t e => collectExprSites c ++ collectExprSites t ++ collectExprSites e
  | .matchE _ s arms => collectExprSites s ++ collectArmListSites arms
  | .repeatE _ _ _ i b => collectExprSites i ++ collectExprSites b
  | .foldE _ _ _ _ i b => collectExprSites i ++ collectExprSites b
  | .forExpr _ _ _ b => collectExprSites b
  | .soacMap _ _ _ b => collectExprSites b
  | .soacReduce _ _ i s => collectExprSites i ++ collectExprSites s
  | .soacScan _ _ i s => collectExprSites i ++ collectExprSites s
  | .soacScatter _ _ _ i s => collectExprSites i ++ collectExprSites s

def collectExprListSites : List DeclExpr → List (Span × String)
  | [] => []
  | e :: es => collectExprSites e ++ collectExprListSites es

def collectArmListSites : List (DeclPat × DeclExpr) → List (Span × String)
  | [] => []
  | (_, e) :: rest => collectExprSites e ++ collectArmListSites rest
end

def collectExprCalls (e : DeclExpr) := (collectExprSites e).map Prod.snd

def stepGraphFromItems (items : List WorldItem) : List (String × Span × List String) :=
  items.filterMap fun it =>
    match it with
    | .stepDecl d => some (d.name, d.span, collectExprCalls d.body)
    | _ => none

def stepDirectCalls (graph : List (String × Span × List String)) (u v : String) : Prop :=
  ∃ sp callees, graph.find? (fun e => e.1 == u) = some (u, sp, callees) ∧ v ∈ callees

inductive StepCallPath (graph : List (String × Span × List String)) : String → String → Prop where
  | single {u v} : stepDirectCalls graph u v → StepCallPath graph u v
  | step {u v w} : stepDirectCalls graph u v → StepCallPath graph v w → StepCallPath graph u w

end WrelaLang
