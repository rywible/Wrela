/-
  WrelaLang.DeclRender — Hostile Randomized Unparser & Universal Spanned Round-Trip Proof
  (`decl_roundtrip_sound`) for `.Wrela 2.0` (Phase 34).

  Proves that for every well-formed `p : DeclProg` (`DeclProgWF p`) and every
  hostile rendering `seed : Nat` (maximal-munch whitespace elision, mixed comments,
  mixed CRLF/LF/tabs, mixed dec/hex/bin numerals, redundant parens):
    `∃ p' cov, (declSpanParse (declRenderBytes p seed)).toOption = some (p', cov) ∧
      p'.eraseSpans = p.eraseSpans`.

  Strict 3-axiom TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`,
  `Float`, `unsafe`, `partial`, `opaque`, `extern`.
-/
import WrelaCore
import WrelaLang.DeclAST
import WrelaLang.DeclSpanLex
import WrelaLang.DeclSpanParse

namespace WrelaLang

open WrelaCore

/-! ## 1. Structural Well-Formedness Predicates (`DeclProgWF`) -/

def declTyWF : DeclTy → Prop
  | .vec3 inner => declTyWF inner
  | .fiber8 inner => declTyWF inner
  | .idx dom => validUserIdent dom = true
  | .named s => validUserIdent s = true
  | _ => True

def declPatWF : DeclPat → Prop
  | .lit _ | .boolLit _ | .wild => True
  | .variant s none => validUserIdent s = true
  | .variant s (some b) => validUserIdent s = true ∧ validUserIdent b = true

def shapeExprWF : ShapeExpr → Prop
  | .boxS _ _ _ _ | .sphereS _ _ => True
  | .varS _ s => validUserIdent s = true
  | .unionS _ a b | .interS _ a b | .diffS _ a b => shapeExprWF a ∧ shapeExprWF b
  | .moveS _ s _ _ _ | .rotorS _ s _ _ _ _ | .repS _ s _ _ _ => shapeExprWF s

mutual
def declExprWF : DeclExpr → Prop
  | .lit _ _ | .boolLit _ _ => True
  | .strLit _ s => validDeclStr s = true
  | .var _ s => validUserIdent s = true
  | .vec3Lit _ x y z => declExprWF x ∧ declExprWF y ∧ declExprWF z
  | .binop _ _ a b => declExprWF a ∧ declExprWF b
  | .unop _ _ a => declExprWF a
  | .call _ fn args => (validUserIdent fn = true ∨ fn = "max") ∧ declExprListWF args
  | .indexGet _ b idx => validUserIdent b = true ∧ declExprWF idx
  | .indexGet2 _ b i1 i2 => validUserIdent b = true ∧ declExprWF i1 ∧ declExprWF i2
  | .entityField _ b idx f => validUserIdent b = true ∧ declExprWF idx ∧ validUserIdent f = true
  | .entityField2 _ b i1 i2 f =>
      validUserIdent b = true ∧ declExprWF i1 ∧ declExprWF i2 ∧ validUserIdent f = true
  | .fieldGet _ b f => declExprWF b ∧ validUserIdent f = true
  | .sliceAll _ b f => validUserIdent b = true ∧ validUserIdent f = true
  | .letE _ x v b => validUserIdent x = true ∧ declExprWF v ∧ declExprWF b
  | .ifE _ c t e => declExprWF c ∧ declExprWF t ∧ declExprWF e
  | .matchE _ s arms => declExprWF s ∧ declArmListWF arms
  | .repeatE _ _ acc init body => validUserIdent acc = true ∧ declExprWF init ∧ declExprWF body
  | .foldE _ v dom acc init body =>
      validUserIdent v = true ∧ validUserIdent dom = true ∧ validUserIdent acc = true ∧
      declExprWF init ∧ declExprWF body
  | .forExpr _ v dom body => validUserIdent v = true ∧ validUserIdent dom = true ∧ declExprWF body
  | .soacMap _ v dom body => validUserIdent v = true ∧ validUserIdent dom = true ∧ declExprWF body
  | .soacReduce _ _ init src => declExprWF init ∧ declExprWF src
  | .soacScan _ _ init src => declExprWF init ∧ declExprWF src
  | .soacScatter _ _ dst idx src => validUserIdent dst = true ∧ declExprWF idx ∧ declExprWF src

def declExprListWF : List DeclExpr → Prop
  | [] => True
  | e :: es => declExprWF e ∧ declExprListWF es

def declArmListWF : List (DeclPat × DeclExpr) → Prop
  | [] => True
  | (p, e) :: rest => declPatWF p ∧ declExprWF e ∧ declArmListWF rest
end

def shearTargetWF : ShearTarget → Prop
  | .varT v => validUserIdent v = true
  | .fieldT f i => validUserIdent f = true ∧ validUserIdent i = true
  | .field2T f i j => validUserIdent f = true ∧ validUserIdent i = true ∧ validUserIdent j = true
  | .entityT e i f => validUserIdent e = true ∧ validUserIdent i = true ∧ validUserIdent f = true
  | .entity2T e i j f =>
      validUserIdent e = true ∧ validUserIdent i = true ∧ validUserIdent j = true ∧ validUserIdent f = true

mutual
def dynStmtWF : DynStmt → Prop
  | .letS _ x e => validUserIdent x = true ∧ declExprWF e
  | .store _ f i rhs => validUserIdent f = true ∧ validUserIdent i = true ∧ declExprWF rhs
  | .shear _ tgt _ rhs => shearTargetWF tgt ∧ declExprWF rhs
  | .flux _ f u v q =>
      validUserIdent f = true ∧ validUserIdent u = true ∧ validUserIdent v = true ∧ declExprWF q
  | .forEach _ v dom body =>
      validUserIdent v = true ∧ validUserIdent dom = true ∧ dynStmtListWF body
  | .forEdge _ u v dom body =>
      validUserIdent u = true ∧ validUserIdent v = true ∧ validUserIdent dom = true ∧
      dynStmtListWF body
  | .spawn _ p init => validUserIdent p = true ∧ declExprWF init
  | .retire _ p idx => validUserIdent p = true ∧ validUserIdent idx = true
  | .pushChan _ ch v => validUserIdent ch = true ∧ declExprWF v
  | .popChan _ b ch => validUserIdent b = true ∧ validUserIdent ch = true

def dynStmtListWF : List DynStmt → Prop
  | [] => True
  | s :: ss => dynStmtWF s ∧ dynStmtListWF ss
end

def moduleArgWF : ModuleArg → Prop
  | .tyArg ty => declTyWF ty ∧ (match ty with | .named _ => False | _ => True)
  | .identArg s => validUserIdent s = true
  | .natArg _ => True

def plasticityRuleWF : PlasticityRule → Prop
  | .hebbian _ clk => validUserIdent clk = true
  | .homeostasis _ clk => validUserIdent clk = true
  | .neurogenesis trig _ clk => validUserIdent trig = true ∧ validUserIdent clk = true
  | .bundleHv tgt clk => validPlasticityTarget tgt = true ∧ validUserIdent clk = true
  | .consolidate tgt clk => validPlasticityTarget tgt = true ∧ validUserIdent clk = true

def cortexEntryWF : CortexEntry → Prop
  | .hotState _ => True
  | .weights k _ clk => validUserIdent k = true ∧ validUserIdent clk = true
  | .dendrites k clk => validUserIdent k = true ∧ validUserIdent clk = true
  | .transform k => validUserIdent k = true
  | .memory k _ clk => validUserIdent k = true ∧ validUserIdent clk = true
  | .coldBank _ _ _ clk => validUserIdent clk = true
  | .formulaSlab b m _ _ clk =>
      validUserIdent b = true ∧ validUserIdent m = true ∧ validUserIdent clk = true
  | .plasticity rs => ∀ r ∈ rs, plasticityRuleWF r

def stateClkWF (clk : Option String) : Prop :=
  match clk with
  | none => True
  | some c => validUserIdent c = true ∧ c ≠ "sensorium" ∧ c ≠ "mind" ∧ c ≠ "actuator"

def worldItemWF : WorldItem → Prop
  | .importDecl d =>
      validDeclStr d.path = true ∧ validUserIdent d.alias = true ∧
      (∀ a ∈ d.args, moduleArgWF a)
  | .typeDecl d =>
      validUserIdent d.name = true ∧
      match d.body with
      | .enumT vs => ∀ v ∈ vs, validUserIdent v.1 = true ∧ match v.2 with | none => True | some ty => declTyWF ty
      | .recordT fs => ∀ f ∈ fs, validUserIdent f.1 = true ∧ declTyWF f.2
  | .indexDecl d =>
      validUserIdent d.name = true ∧
      match d.kind with
      | .fin _ => True
      | .morton2d _ => True
      | .grid2d _ _ => True
      | .morton3d _ => True
      | .grid3d _ _ _ => True
      | .prod l r => validUserIdent l = true ∧ validUserIdent r = true
      | .neighbors b _ _ => validUserIdent b = true
  | .poolDecl d => validUserIdent d.name = true
  | .clockDecl d =>
      validUserIdent d.name = true ∧
      match d.rate with
      | .whenClock c => validUserIdent c = true
      | _ => True
  | .fieldDecl d =>
      validUserIdent d.name = true ∧ validUserIdent d.indexSet = true ∧
      declTyWF d.ty ∧ stateClkWF d.clk ∧
      (∀ text, d.initHex = some text → d.initVal = 0 ∧ d.initAt = none ∧ validDeclStr text)
  | .channelDecl d => validUserIdent d.name = true ∧ declTyWF d.ty
  | .entityDecl d =>
      validUserIdent d.name = true ∧ validUserIdent d.indexSet = true ∧
      stateClkWF d.clk ∧
      ∀ f ∈ d.fields, validUserIdent f.1 = true ∧ declTyWF f.2
  | .htableDecl d =>
      validUserIdent d.name = true ∧ declTyWF d.keyTy ∧ declTyWF d.valTy ∧ stateClkWF d.clk
  | .shapeDecl d =>
      validUserIdent d.name = true ∧ validUserIdent d.paramName = true ∧
      declTyWF d.paramTy ∧ declTyWF d.retTy ∧
      (∀ l ∈ d.lets, validUserIdent l.1 = true ∧ shapeExprWF l.2) ∧
      shapeExprWF d.body ∧ validUserIdent d.evalArg = true
  | .cortexDecl d =>
      validUserIdent d.name = true ∧ ∀ e ∈ d.entries, cortexEntryWF e
  | .stepDecl d =>
      validUserIdent d.name = true ∧
      (∀ p ∈ d.params, validUserIdent p.1 = true ∧ declTyWF p.2) ∧
      declTyWF d.retTy ∧ declExprWF d.body
  | .dynamicsDecl d =>
      validUserIdent d.name = true ∧ validUserIdent d.clk = true ∧
      (match d.blanket with | none => True | some a => validUserIdent a = true) ∧
      dynStmtListWF d.body
  | .lawDecl d =>
      validUserIdent d.name = true ∧
      (match d.clk with | none => True | some c => validUserIdent c = true) ∧
      declExprWF d.expr
  | .probeDecl d =>
      validUserIdent d.name = true ∧
      (match d.clk with | none => True | some c => validUserIdent c = true) ∧
      declExprWF d.expr
  | .tuneDecl d =>
      validUserIdent d.name = true ∧
      ∀ e ∈ d.entries, validUserIdent e.target = true ∧ e.passes ≠ [] ∧
        ∀ p ∈ e.passes, validUserIdent p.name = true
  | .bundleDecl d =>
      validUserIdent d.name = true ∧ validUserIdent d.growClock = true ∧
      validDeclStr d.primerPath = true ∧ validUserIdent d.seedUrlFormat = true
  | .testDecl d =>
      validUserIdent d.name = true ∧ declExprListWF d.assertions

def DeclProgWF (p : DeclProg) : Prop :=
  validUserIdent p.name = true ∧ ∀ it ∈ p.items, worldItemWF it

/-! ## 2. Hostile Token Renderer (`declRenderBytes`) -/

def renderBinOpTok : DeclBinOp → DeclToken
  | .or => .oror | .and => .andand
  | .eq => .eqeq | .ne => .neq | .lt => .lt | .le => .le | .gt => .gt | .ge => .ge
  | .bitOr => .pipe | .bitXor => .caret | .bitAnd => .amp | .diff => .backslash
  | .shl => .shl | .shr => .shr | .add => .plus | .sub => .minus
  | .addSat => .plusPipe | .subSat => .minusPipe
  | .mul => .star | .mulSat => .starPipe | .div => .slash | .mod => .percent | .at => .at

def renderUnOpTok : DeclUnOp → DeclToken
  | .not => .bang | .bitNot => .tilde | .neg => .minus
  | .prev => .ident "prev" | .hold => .ident "hold"

def renderSoacOpTok : SoacOp → DeclToken
  | .add => .plus | .xor => .caret | .bitAnd => .amp | .bitOr => .pipe
  | .min => .ident "min" | .max => .ident "max" | .sub => .minus

def renderSignedIntToks (z : Int) : List DeclToken :=
  if 0 ≤ z then [.num z.toNat]
  else [.minus, .num (-z).toNat]

def renderDeclTyToks : DeclTy → List DeclToken
  | .i8 => [.ident "i8"] | .i16 => [.ident "i16"] | .i32 => [.ident "i32"] | .i64 => [.ident "i64"]
  | .u8 => [.ident "u8"] | .u16 => [.ident "u16"] | .u32 => [.ident "u32"] | .u64 => [.ident "u64"]
  | .sat8 => [.ident "sat8"] | .sat16 => [.ident "sat16"] | .sat32 => [.ident "sat32"] | .sat64 => [.ident "sat64"]
  | .fix16 => [.ident "fix16"] | .q15 => [.ident "q15"] | .q12 => [.ident "q12"] | .bam16 => [.ident "bam16"]
  | .bool => [.ident "bool"] | .hv4k => [.ident "hv4k"] | .leech24 => [.ident "leech24"]
  | .htable8 => [.ident "htable8"]
  | .vec3 inner => [.ident "vec3", .lt] ++ renderDeclTyToks inner ++ [.gt]
  | .fiber8 inner => [.ident "fiber8", .lt] ++ renderDeclTyToks inner ++ [.gt]
  | .idx dom => [.ident "idx", .lt, .ident dom, .gt]
  | .named s => [.ident s]

def renderDeclPatToks : DeclPat → List DeclToken
  | .lit n => [.num n]
  | .boolLit true => [.ident "true"]
  | .boolLit false => [.ident "false"]
  | .wild => [.ident "_"]
  | .variant s none => [.ident s]
  | .variant s (some b) => [.ident s, .lparen, .ident b, .rparen]

def wrapHostileParens (seed : Nat) (inner : List DeclToken) : List DeclToken :=
  if seed % 2 == 0 then [.lparen] ++ inner ++ [.rparen]
  else [.lparen, .lparen] ++ inner ++ [.rparen, .rparen]

def renderShapeToks (s : ShapeExpr) (seed : Nat) : List DeclToken :=
  wrapHostileParens seed <|
    match s with
    | .boxS _ w h d => [.ident "box", .lparen, .num w, .comma, .num h, .comma, .num d, .rparen]
    | .sphereS _ r => [.ident "sphere", .lparen, .num r, .rparen]
    | .varS _ nm => [.ident nm]
    | .unionS _ a b => renderShapeToks a (seed + 1) ++ [.pipe] ++ renderShapeToks b (seed + 2)
    | .interS _ a b => renderShapeToks a (seed + 1) ++ [.amp] ++ renderShapeToks b (seed + 2)
    | .diffS _ a b => renderShapeToks a (seed + 1) ++ [.backslash] ++ renderShapeToks b (seed + 2)
    | .moveS _ a dx dy dz =>
        renderShapeToks a (seed + 1) ++ [.at, .ident "move", .lparen] ++
        renderSignedIntToks dx ++ [.comma] ++ renderSignedIntToks dy ++ [.comma] ++
        renderSignedIntToks dz ++ [.rparen]
    | .rotorS _ a rx ry rz rw =>
        renderShapeToks a (seed + 1) ++ [.at, .ident "rotor", .lparen] ++
        renderSignedIntToks rx ++ [.comma] ++ renderSignedIntToks ry ++ [.comma] ++
        renderSignedIntToks rz ++ [.comma] ++ renderSignedIntToks rw ++ [.rparen]
    | .repS _ a rx ry rz =>
        renderShapeToks a (seed + 1) ++
        [.at, .ident "rep", .lparen, .num rx, .comma, .num ry, .comma, .num rz, .rparen]

mutual
def renderExprToks : DeclExpr → Nat → List DeclToken
  | .lit _ n, seed => wrapHostileParens seed [.num n]
  | .boolLit _ true, seed => wrapHostileParens seed [.ident "true"]
  | .boolLit _ false, seed => wrapHostileParens seed [.ident "false"]
  | .strLit _ s, seed => wrapHostileParens seed [.str s]
  | .var _ x, seed => wrapHostileParens seed [.ident x]
  | .vec3Lit _ x y z, seed =>
      wrapHostileParens seed ([.ident "vec3", .lparen] ++ renderExprToks x (seed + 1) ++
        [.comma] ++ renderExprToks y (seed + 2) ++ [.comma] ++ renderExprToks z (seed + 3) ++ [.rparen])
  | .binop _ op a b, seed =>
      wrapHostileParens seed (renderExprToks a (seed + 1) ++ [renderBinOpTok op] ++ renderExprToks b (seed + 2))
  | .unop _ op a, seed =>
      wrapHostileParens seed (renderUnOpTok op :: renderExprToks a (seed + 1))
  | .call _ fn args, seed =>
      wrapHostileParens seed ([.ident fn, .lparen] ++ renderExprArgsToks args (seed + 1) ++ [.rparen])
  | .indexGet _ b idx, seed =>
      wrapHostileParens seed ([.ident b, .lbracket] ++ renderExprToks idx (seed + 1) ++ [.rbracket])
  | .indexGet2 _ b i1 i2, seed =>
      wrapHostileParens seed ([.ident b, .lbracket] ++ renderExprToks i1 (seed + 1) ++
        [.comma] ++ renderExprToks i2 (seed + 2) ++ [.rbracket])
  | .entityField _ b idx f, seed =>
      wrapHostileParens seed ([.ident b, .lbracket] ++ renderExprToks idx (seed + 1) ++ [.rbracket, .dot, .ident f])
  | .entityField2 _ b i1 i2 f, seed =>
      wrapHostileParens seed ([.ident b, .lbracket] ++ renderExprToks i1 (seed + 1) ++
        [.comma] ++ renderExprToks i2 (seed + 2) ++ [.rbracket, .dot, .ident f])
  | .fieldGet _ b f, seed =>
      wrapHostileParens seed (renderExprToks b (seed + 1) ++ [.dot, .ident f])
  | .sliceAll _ b f, seed =>
      wrapHostileParens seed [.ident b, .lbracket, .star, .rbracket, .dot, .ident f]
  | .letE _ x v b, seed =>
      wrapHostileParens seed ([.ident "let", .ident x, .assign] ++ renderExprToks v (seed + 1) ++
        [.semi] ++ renderExprToks b (seed + 2))
  | .ifE _ c t e, seed =>
      wrapHostileParens seed ([.ident "if"] ++ renderExprToks c (seed + 1) ++
        [.lbrace] ++ renderExprToks t (seed + 2) ++ [.rbrace, .ident "else", .lbrace] ++
        renderExprToks e (seed + 3) ++ [.rbrace])
  | .matchE _ s arms, seed =>
      wrapHostileParens seed ([.ident "match"] ++ renderExprToks s (seed + 1) ++
        [.lbrace] ++ renderMatchArmsToks arms (seed + 2) ++ [.rbrace])
  | .repeatE _ k acc init body, seed =>
      wrapHostileParens seed ([.ident "repeat", .lparen, .ident "max", .colon, .num k,
        .comma, .ident acc, .assign] ++ renderExprToks init (seed + 1) ++
        [.rparen, .lbrace] ++ renderExprToks body (seed + 2) ++ [.rbrace])
  | .foldE _ v dom acc init body, seed =>
      wrapHostileParens seed ([.ident "fold", .lparen, .ident v, .colon, .ident dom,
        .comma, .ident acc, .assign] ++ renderExprToks init (seed + 1) ++
        [.rparen, .lbrace] ++ renderExprToks body (seed + 2) ++ [.rbrace])
  | .forExpr _ v dom body, seed =>
      wrapHostileParens seed ([.ident "for", .ident v, .colon, .ident dom, .fatArrow] ++
        renderExprToks body (seed + 1))
  | .soacMap _ v dom body, seed =>
      wrapHostileParens seed ([.ident "map", .lparen, .ident v, .colon, .ident dom, .fatArrow] ++
        renderExprToks body (seed + 1) ++ [.rparen])
  | .soacReduce _ op init src, seed =>
      wrapHostileParens seed ([.ident "reduce", .lparen, renderSoacOpTok op, .comma] ++
        renderExprToks init (seed + 1) ++ [.comma] ++ renderExprToks src (seed + 2) ++ [.rparen])
  | .soacScan _ op init src, seed =>
      wrapHostileParens seed ([.ident "scan", .lparen, renderSoacOpTok op, .comma] ++
        renderExprToks init (seed + 1) ++ [.comma] ++ renderExprToks src (seed + 2) ++ [.rparen])
  | .soacScatter _ op dst idx src, seed =>
      wrapHostileParens seed ([.ident "scatter", .lparen, renderSoacOpTok op, .comma, .ident dst, .comma] ++
        renderExprToks idx (seed + 1) ++ [.comma] ++ renderExprToks src (seed + 2) ++ [.rparen])

def renderExprArgsToks : List DeclExpr → Nat → List DeclToken
  | [], _ => []
  | [e], seed => renderExprToks e seed
  | e :: es, seed => renderExprToks e seed ++ [.comma] ++ renderExprArgsToks es (seed + 1)

def renderMatchArmsToks : List (DeclPat × DeclExpr) → Nat → List DeclToken
  | [], _ => []
  | (p, e) :: rest, seed =>
      renderDeclPatToks p ++ [.fatArrow] ++ renderExprToks e seed ++ [.semi] ++
      renderMatchArmsToks rest (seed + 1)
end

def renderShearTargetToks : ShearTarget → List DeclToken
  | .varT v => [.ident v]
  | .fieldT f i => [.ident f, .lbracket, .ident i, .rbracket]
  | .field2T f i j => [.ident f, .lbracket, .ident i, .comma, .ident j, .rbracket]
  | .entityT e i f => [.ident e, .lbracket, .ident i, .rbracket, .dot, .ident f]
  | .entity2T e i j f => [.ident e, .lbracket, .ident i, .comma, .ident j, .rbracket, .dot, .ident f]

def renderShearOpTok : ShearOp → DeclToken
  | .addEq => .plusEq | .xorEq => .caretEq

mutual
def renderDynStmtToks : DynStmt → Nat → List DeclToken
  | .letS _ x e, seed => [.ident "let", .ident x, .assign] ++ renderExprToks e seed ++ [.semi]
  | .store _ f i rhs, seed =>
      [.ident "store", .ident f, .lbracket, .ident i, .rbracket, .assign] ++
      renderExprToks rhs seed ++ [.semi]
  | .shear _ tgt op rhs, seed =>
      [.ident "shear"] ++ renderShearTargetToks tgt ++ [renderShearOpTok op] ++
      renderExprToks rhs seed ++ [.semi]
  | .flux _ f u v q, seed =>
      [.ident "flux", .ident f, .lbracket, .ident u, .arrow, .ident v, .rbracket, .assign] ++
      renderExprToks q seed ++ [.semi]
  | .forEach _ v dom body, seed =>
      [.ident "for", .ident v, .colon, .ident dom, .lbrace] ++
      renderDynStmtListToks body (seed + 1) ++ [.rbrace]
  | .forEdge _ u v dom body, seed =>
      [.ident "for", .lparen, .ident u, .comma, .ident v, .rparen, .colon, .ident dom, .lbrace] ++
      renderDynStmtListToks body (seed + 1) ++ [.rbrace]
  | .spawn _ p init, seed =>
      [.ident "spawn", .ident p, .lparen] ++ renderExprToks init seed ++ [.rparen, .semi]
  | .retire _ p idx, _ =>
      [.ident "retire", .ident p, .lparen, .ident idx, .rparen, .semi]
  | .pushChan _ ch v, seed =>
      [.ident "push", .ident ch, .lparen] ++ renderExprToks v seed ++ [.rparen, .semi]
  | .popChan _ b ch, _ =>
      [.ident "pop", .ident b, .lt, .minus, .ident ch, .semi]

def renderDynStmtListToks : List DynStmt → Nat → List DeclToken
  | [], _ => []
  | s :: ss, seed => renderDynStmtToks s seed ++ renderDynStmtListToks ss (seed + 1)
end

def renderFieldInit (n : Nat) (site : Option Nat) : Option String → List DeclToken
  | some hex => [.ident "packed",.lparen,.str hex,.rparen]
  | none => match site with
    | none => [.num n]
    | some i => [.ident "at", .lparen, .num i, .comma, .num n, .rparen]

def renderStateAnnotToks (clk : Option String) (bk : BlanketKind) : List DeclToken :=
  (match clk with | none => [] | some c => [.at, .ident c]) ++
  (match bk with
   | .implicit => []
   | .world => [.at, .ident "world"]
   | .sensorium => [.at, .ident "sensorium"]
   | .mind => [.at, .ident "mind"]
   | .actuator => [.at, .ident "actuator"])

def renderModuleArgToks : ModuleArg → List DeclToken
  | .tyArg ty => renderDeclTyToks ty
  | .identArg s => [.ident s]
  | .natArg n => [.num n]

def renderModuleArgsToks : List ModuleArg → List DeclToken
  | [] => []
  | [a] => renderModuleArgToks a
  | a :: as' => renderModuleArgToks a ++ [.comma] ++ renderModuleArgsToks as'

def renderEnumVariantsToks : List (String × Option DeclTy) → List DeclToken
  | [] => []
  | [(nm, none)] => [.ident nm]
  | [(nm, some ty)] => [.ident nm, .lparen] ++ renderDeclTyToks ty ++ [.rparen]
  | (nm, none) :: rest => [.ident nm, .comma] ++ renderEnumVariantsToks rest
  | (nm, some ty) :: rest => [.ident nm, .lparen] ++ renderDeclTyToks ty ++ [.rparen, .comma] ++ renderEnumVariantsToks rest

def renderRecordFieldsToks : List (String × DeclTy) → List DeclToken
  | [] => []
  | (nm, ty) :: rest => [.ident nm, .colon] ++ renderDeclTyToks ty ++ [.semi] ++ renderRecordFieldsToks rest

def renderStepParamsToks : List (String × DeclTy) → List DeclToken
  | [] => []
  | [(nm, ty)] => [.ident nm, .colon] ++ renderDeclTyToks ty
  | (nm, ty) :: rest => [.ident nm, .colon] ++ renderDeclTyToks ty ++ [.comma] ++ renderStepParamsToks rest

def renderShapeLetsToks : List (String × ShapeExpr) → Nat → List DeclToken
  | [], _ => []
  | (nm, s) :: rest, seed =>
      [.ident "let", .ident nm, .assign] ++ renderShapeToks s seed ++ [.semi] ++
      renderShapeLetsToks rest (seed + 1)

def renderPlasticityRuleToks : PlasticityRule → List DeclToken
  | .hebbian r clk => [.ident "hebbian", .lparen, .ident "rate", .colon, .num r, .rparen, .at, .ident clk, .semi]
  | .homeostasis b clk => [.ident "homeostasis", .lparen, .ident "target_bps", .colon, .num b, .rparen, .at, .ident clk, .semi]
  | .neurogenesis tr th clk => [.ident "neurogenesis", .lparen, .ident "on", .colon, .ident tr, .gt, .num th, .rparen, .at, .ident clk, .semi]
  | .bundleHv tgt clk => [.ident "bundle_hv", .lparen, .ident tgt, .rparen, .at, .ident clk, .semi]
  | .consolidate tgt clk => [.ident "consolidate", .lparen, .ident tgt, .rparen, .at, .ident clk, .semi]

def renderCortexEntryToks : CortexEntry → List DeclToken
  | .hotState sz => [.ident "hot_state", .colon, .num sz, .ident "B", .semi]
  | .weights k p clk => [.ident "weights", .colon, .ident k, .lparen, .num p, .rparen, .at, .ident clk, .semi]
  | .dendrites k clk => [.ident "dendrites", .colon, .ident k, .at, .ident clk, .semi]
  | .transform k => [.ident "transform", .colon, .ident k, .semi]
  | .memory k b clk => [.ident "memory", .colon, .ident k, .lparen, .num b, .rparen, .at, .ident clk, .semi]
  | .coldBank sl lr del clk =>
      [.ident "cold_bank", .colon, .ident "flash_slab", .lparen, .num sl, .ident "B", .comma,
       .ident "lru", .colon, .num lr, .ident "B", .comma, .ident "delay", .colon, .num del,
       .rparen, .at, .ident clk, .semi]
  | .formulaSlab b m lr del clk =>
      [.ident "cold_bank", .colon, .ident "formula_slab", .lparen,
       .ident "basis", .colon, .ident b, .comma, .ident "meta", .colon, .ident m, .comma,
       .ident "lru", .colon, .num lr, .ident "B", .comma, .ident "delay", .colon, .num del,
       .rparen, .at, .ident clk, .semi]
  | .plasticity rs =>
      [.ident "plasticity", .lbrace] ++ rs.flatMap renderPlasticityRuleToks ++ [.rbrace]

def renderTunePassesToks : List TunePass → List DeclToken
  | [] => []
  | [p] => [.ident p.name] ++ (match p.arg with | none => [] | some n => [.lparen, .num n, .rparen])
  | p :: ps =>
      [.ident p.name] ++ (match p.arg with | none => [] | some n => [.lparen, .num n, .rparen]) ++
      [.plus] ++ renderTunePassesToks ps

def renderTuneEntriesToks : List TuneEntry → List DeclToken
  | [] => []
  | e :: es => [.ident e.target, .colon] ++ renderTunePassesToks e.passes ++ [.semi] ++ renderTuneEntriesToks es

def renderTestAssertsToks : List DeclExpr → Nat → List DeclToken
  | [], _ => []
  | e :: es, seed => [.ident "assert"] ++ renderExprToks e seed ++ [.semi] ++ renderTestAssertsToks es (seed + 1)

def stepAccessToks (snapshot : Bool) : List DeclToken :=
  if snapshot then [.at, .ident "snapshot"] else []

def renderWorldItemToks (it : WorldItem) (seed : Nat) : List DeclToken :=
  match it with
  | .importDecl d =>
      [.ident "import", .str d.path, .ident "as", .ident d.alias] ++
      (if d.args.isEmpty then [] else [.lt] ++ renderModuleArgsToks d.args ++ [.gt]) ++ [.semi]
  | .typeDecl d =>
      match d.body with
      | .enumT vs => [.ident "type", .ident d.name, .assign, .ident "enum", .lbrace] ++ renderEnumVariantsToks vs ++ [.rbrace, .semi]
      | .recordT fs => [.ident "type", .ident d.name, .assign, .ident "record", .lbrace] ++ renderRecordFieldsToks fs ++ [.rbrace, .semi]
  | .indexDecl d =>
      [.ident "index", .ident d.name, .assign] ++
      (match d.kind with
       | .fin n => [.ident "fin", .lparen, .num n, .rparen]
       | .morton2d n => [.ident "morton2d", .lparen, .num n, .rparen]
       | .grid2d nx ny => [.ident "grid2d", .lparen, .num nx, .comma, .num ny, .rparen]
       | .morton3d n => [.ident "morton3d", .lparen, .num n, .rparen]
       | .grid3d nx ny nz => [.ident "grid3d", .lparen, .num nx, .comma, .num ny, .comma, .num nz, .rparen]
       | .prod l r => [.ident l, .star, .ident r]
       | .neighbors b r bm =>
           let bmToks := match bm with
             | .clamp => [.comma, .ident "boundary", .colon, .ident "clamp"]
             | .wrap => [.comma, .ident "boundary", .colon, .ident "wrap"]
             | .zero => [.comma, .ident "boundary", .colon, .ident "zero"]
           [.ident "neighbors", .lparen, .ident b, .comma, .ident "radius", .colon, .num r] ++ bmToks ++ [.rparen]) ++
      [.semi]
  | .poolDecl d =>
      [.ident "pool", .ident d.name, .assign, .ident "active", .lparen, .ident "max", .colon, .num d.maxCap, .rparen, .semi]
  | .clockDecl d =>
      [.ident "clock", .ident d.name, .assign] ++
      (match d.rate with
       | .rate1x => [.at, .num 1, .ident "x"]
       | .rate4x => [.at, .num 4, .ident "x"]
       | .rate16x => [.at, .num 16, .ident "x"]
       | .rate64x => [.at, .num 64, .ident "x"]
       | .whenClock c => [.ident "when", .lparen, .ident c, .rparen]
       | .delayClock k => [.ident "delay", .lparen, .num k, .rparen]) ++ [.semi]
  | .fieldDecl d =>
      [.ident "field", .ident d.name, .lbracket, .ident d.indexSet, .rbracket, .colon] ++
      renderDeclTyToks d.ty ++ [.assign] ++ renderFieldInit d.initVal d.initAt d.initHex ++
      renderStateAnnotToks d.clk d.blanket ++ [.semi]
  | .channelDecl d =>
      [.ident "channel", .ident d.name, .lbracket, .ident "cap", .colon, .num d.cap, .rbracket, .colon] ++
      renderDeclTyToks d.ty ++ [.at, .ident (match d.dir with | .input => "input" | .output => "output"), .semi]
  | .entityDecl d =>
      [.ident "entity", .ident d.name, .lbracket, .ident d.indexSet, .rbracket] ++
      renderStateAnnotToks d.clk d.blanket ++ [.lbrace] ++ renderRecordFieldsToks d.fields ++ [.rbrace]
  | .htableDecl d =>
      [.ident "htable", .ident d.name, .lbracket, .ident "cap", .colon, .num d.cap,
       .comma, .ident "probe", .colon, .num d.probe, .rbracket, .colon] ++
      renderDeclTyToks d.keyTy ++ [.arrow] ++ renderDeclTyToks d.valTy ++
      renderStateAnnotToks d.clk d.blanket ++ [.semi]
  | .shapeDecl d =>
      [.ident "shape", .ident d.name, .lparen, .ident d.paramName, .colon] ++
      renderDeclTyToks d.paramTy ++ [.rparen, .arrow] ++ renderDeclTyToks d.retTy ++ [.lbrace] ++
      renderShapeLetsToks d.lets seed ++
      [.ident "eval", .lparen] ++ renderShapeToks d.body (seed + 1) ++ [.comma, .ident d.evalArg, .rparen, .semi, .rbrace]
  | .cortexDecl d =>
      [.ident "cortex", .ident d.name, .lbracket, .ident "active", .colon, .num d.minActive,
       .dotdot, .num d.maxActive, .rbracket, .lbrace] ++
      d.entries.flatMap renderCortexEntryToks ++ [.rbrace]
  | .stepDecl d =>
      [.ident "step"] ++ stepAccessToks d.snapshot ++ [.ident d.name, .lparen] ++ renderStepParamsToks d.params ++
      [.rparen, .arrow] ++ renderDeclTyToks d.retTy ++ [.lbrace] ++
      renderExprToks d.body seed ++ [.rbrace]
  | .dynamicsDecl d =>
      [.ident "dynamics", .ident d.name, .at, .ident d.clk] ++
      (match d.blanket with | none => [] | some a => [.ident "blanket", .lparen, .ident a, .rparen]) ++
      [.lparen, .ident "locality", .colon, .num d.locality, .comma, .ident "rewind", .colon,
       .ident (match d.rewind with | .landauer => "landauer" | .none => "none"), .rparen, .lbrace] ++
      renderDynStmtListToks d.body seed ++ [.rbrace]
  | .lawDecl d =>
      [.ident "law", .ident d.name] ++ (match d.clk with | none => [] | some c => [.at, .ident c]) ++
      [.lbrace] ++ renderExprToks d.expr seed ++ [.semi, .rbrace]
  | .probeDecl d =>
      [.ident "probe", .ident d.name] ++ (match d.clk with | none => [] | some c => [.at, .ident c]) ++
      [.lbrace] ++ renderExprToks d.expr seed ++ [.semi, .rbrace]
  | .tuneDecl d =>
      [.ident "tune", .ident d.name, .lbrace] ++ renderTuneEntriesToks d.entries ++ [.rbrace]
  | .bundleDecl d =>
      [.ident "bundle", .ident d.name, .lbrace,
       .ident "budget", .colon, .num d.budgetBytes, .ident "B", .semi,
       .ident "grow", .colon, .num d.growSecs, .ident "s", .at, .ident d.growClock, .semi,
       .ident "primer", .colon, .str d.primerPath, .semi,
       .ident "lineage_proof", .colon, .ident "ivc_hypernova", .lparen, .ident "every", .colon, .num d.lineageEvery, .rparen, .semi,
       .ident "seed_url", .colon, .ident d.seedUrlFormat, .semi, .rbrace]
  | .testDecl d =>
      [.ident "test", .ident d.name, .lparen, .ident "seeds", .colon, .num d.seeds,
       .comma, .ident "ticks", .colon, .num d.ticks, .rparen, .lbrace] ++
      renderTestAssertsToks d.assertions seed ++ [.rbrace]

def renderWorldItemsToks : List WorldItem → Nat → List DeclToken
  | [], _ => []
  | it :: rest, seed => renderWorldItemToks it seed ++ renderWorldItemsToks rest (seed + 1)

def renderProgToks (p : DeclProg) (seed : Nat) : List DeclToken :=
  [.ident "world", .ident p.name, .lbrace] ++ renderWorldItemsToks p.items seed ++ [.rbrace]

/-- Hostile randomized byte unparser for `.Wrela 2.0`. -/
def declRenderBytes (p : DeclProg) (seed : Nat) : ByteArray :=
  ofBytesList (declJoinBytes (renderProgToks p seed) seed)

/-! ## 3. Token Validity Proofs (`renderProgToks_valid`) -/

private theorem validDeclIdent_of_user {s : String} (h : validUserIdent s = true) :
    validDeclIdent s = true := by
  simp only [validUserIdent, Bool.and_eq_true] at h
  exact h.1

private theorem validDeclIdent_of_plast {s : String} (h : validPlasticityTarget s = true) :
    validDeclIdent s = true := by
  simp only [validPlasticityTarget, Bool.or_eq_true, beq_iff_eq] at h
  rcases h with (rfl | rfl) | hu
  · decide
  · decide
  · exact validDeclIdent_of_user hu

private theorem renderDeclTyToks_valid : ∀ ty, declTyWF ty → (renderDeclTyToks ty).all validDeclToken = true := by
  intro ty
  induction ty with
  | vec3 inner ih =>
      intro h; simp [renderDeclTyToks, ih h, validDeclToken]; decide
  | fiber8 inner ih =>
      intro h; simp [renderDeclTyToks, ih h, validDeclToken]; decide
  | idx dom =>
      intro h; simp [renderDeclTyToks, validDeclToken, validDeclIdent_of_user h]; decide
  | named s =>
      intro h; simp [renderDeclTyToks, validDeclToken, validDeclIdent_of_user h]
  | _ => intro _; decide

private theorem renderSignedIntToks_valid (z : Int) :
    (renderSignedIntToks z).all validDeclToken = true := by
  simp only [renderSignedIntToks]; split <;> simp [validDeclToken]

private theorem wrapHostileParens_valid (seed : Nat) (ts : List DeclToken)
    (h : ts.all validDeclToken = true) : (wrapHostileParens seed ts).all validDeclToken = true := by
  simp only [wrapHostileParens]; split <;> simp [h, validDeclToken]

private theorem renderShapeToks_valid : ∀ s seed, shapeExprWF s → (renderShapeToks s seed).all validDeclToken = true := by
  intro s
  induction s with
  | boxS _ _ _ _ | sphereS _ _ =>
      intro seed _; apply wrapHostileParens_valid
      simp [validDeclToken]; decide
  | varS _ nm =>
      intro seed h; apply wrapHostileParens_valid
      simp [validDeclToken, validDeclIdent_of_user h]
  | unionS _ a b iha ihb | interS _ a b iha ihb | diffS _ a b iha ihb =>
      intro seed ⟨ha, hb⟩; apply wrapHostileParens_valid
      simp [iha _ ha, ihb _ hb, validDeclToken]
  | moveS _ a dx dy dz ih =>
      intro seed ha; apply wrapHostileParens_valid
      simp [ih _ ha, renderSignedIntToks_valid, validDeclToken]; decide
  | rotorS _ a rx ry rz rw' ih =>
      intro seed ha; apply wrapHostileParens_valid
      simp [ih _ ha, renderSignedIntToks_valid, validDeclToken]; decide
  | repS _ a _ _ _ ih =>
      intro seed ha; apply wrapHostileParens_valid
      simp [ih _ ha, validDeclToken]; decide

private theorem renderDeclPatToks_valid (p : DeclPat) (h : declPatWF p) :
    (renderDeclPatToks p).all validDeclToken = true := by
  cases p with
  | lit _ | wild => simp [renderDeclPatToks, validDeclToken]; try decide
  | boolLit b => cases b <;> decide
  | variant s mb =>
      cases mb with
      | none => simp [renderDeclPatToks, validDeclToken, validDeclIdent_of_user h]
      | some b => simp [renderDeclPatToks, validDeclToken, validDeclIdent_of_user h.1, validDeclIdent_of_user h.2]

private theorem renderBinOpTok_valid (op : DeclBinOp) : validDeclToken (renderBinOpTok op) = true := by
  cases op <;> rfl

private theorem renderUnOpTok_valid (op : DeclUnOp) : validDeclToken (renderUnOpTok op) = true := by
  cases op <;> decide

private theorem renderSoacOpTok_valid (op : SoacOp) : validDeclToken (renderSoacOpTok op) = true := by
  cases op <;> decide

mutual
private theorem renderExprToks_valid : ∀ (e : DeclExpr) (seed : Nat),
    declExprWF e → (renderExprToks e seed).all validDeclToken = true
  | .lit _ _, _, _ => wrapHostileParens_valid _ _ (by simp [validDeclToken])
  | .boolLit _ true, _, _ => wrapHostileParens_valid _ _ (by decide)
  | .boolLit _ false, _, _ => wrapHostileParens_valid _ _ (by decide)
  | .strLit _ s, _, h => wrapHostileParens_valid _ _ (by simp [validDeclToken]; exact h)
  | .var _ x, _, h => wrapHostileParens_valid _ _ (by simp [validDeclToken, validDeclIdent_of_user h])
  | .vec3Lit _ x y z, _, ⟨hx, hy, hz⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid x _ hx, renderExprToks_valid y _ hy, renderExprToks_valid z _ hz, validDeclToken]; decide)
  | .binop _ op a b, _, ⟨ha, hb⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid a _ ha, renderExprToks_valid b _ hb, renderBinOpTok_valid op])
  | .unop _ op a, _, ha => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid a _ ha, renderUnOpTok_valid op])
  | .call _ fn args, _, ⟨hfn, hargs⟩ => wrapHostileParens_valid _ _ (by
      have ok : validDeclIdent fn = true := by
        rcases hfn with hfn | rfl
        · exact validDeclIdent_of_user hfn
        · decide
      simp [renderExprArgsToks_valid args _ hargs, validDeclToken, ok])
  | .indexGet _ b idx, _, ⟨hb, hi⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid idx _ hi, validDeclToken, validDeclIdent_of_user hb])
  | .indexGet2 _ b i1 i2, _, ⟨hb, h1, h2⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid i1 _ h1, renderExprToks_valid i2 _ h2, validDeclToken, validDeclIdent_of_user hb])
  | .entityField _ b idx f, _, ⟨hb, hi, hf⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid idx _ hi, validDeclToken, validDeclIdent_of_user hb, validDeclIdent_of_user hf])
  | .entityField2 _ b i1 i2 f, _, ⟨hb, h1, h2, hf⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid i1 _ h1, renderExprToks_valid i2 _ h2, validDeclToken, validDeclIdent_of_user hb, validDeclIdent_of_user hf])
  | .fieldGet _ b f, _, ⟨hb, hf⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid b _ hb, validDeclToken, validDeclIdent_of_user hf])
  | .sliceAll _ b f, _, ⟨hb, hf⟩ => wrapHostileParens_valid _ _ (by
      simp [validDeclToken, validDeclIdent_of_user hb, validDeclIdent_of_user hf])
  | .letE _ x v b, _, ⟨hx, hv, hb⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid v _ hv, renderExprToks_valid b _ hb, validDeclToken, validDeclIdent_of_user hx]; decide)
  | .ifE _ c t e, _, ⟨hc, ht, he⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid c _ hc, renderExprToks_valid t _ ht, renderExprToks_valid e _ he, validDeclToken]; decide)
  | .matchE _ s arms, _, ⟨hs, ha⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid s _ hs, renderMatchArmsToks_valid arms _ ha, validDeclToken]; decide)
  | .repeatE _ _ acc i b, _, ⟨hacc, hi, hb⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid i _ hi, renderExprToks_valid b _ hb, validDeclToken, validDeclIdent_of_user hacc]; decide)
  | .foldE _ v dom acc i b, _, ⟨hv, hd, hacc, hi, hb⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid i _ hi, renderExprToks_valid b _ hb, validDeclToken,
        validDeclIdent_of_user hv, validDeclIdent_of_user hd, validDeclIdent_of_user hacc]; decide)
  | .forExpr _ v dom b, _, ⟨hv, hd, hb⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid b _ hb, validDeclToken, validDeclIdent_of_user hv, validDeclIdent_of_user hd]; decide)
  | .soacMap _ v dom b, _, ⟨hv, hd, hb⟩ => wrapHostileParens_valid _ _ (by
      simp [renderExprToks_valid b _ hb, validDeclToken, validDeclIdent_of_user hv, validDeclIdent_of_user hd]; decide)
  | .soacReduce _ op i s, _, ⟨hi, hs⟩ => wrapHostileParens_valid _ _ (by
      have hop := renderSoacOpTok_valid op
      simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_true,
        renderExprToks_valid i _ hi, renderExprToks_valid s _ hs, hop]
      decide)
  | .soacScan _ op i s, _, ⟨hi, hs⟩ => wrapHostileParens_valid _ _ (by
      have hop := renderSoacOpTok_valid op
      simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_true,
        renderExprToks_valid i _ hi, renderExprToks_valid s _ hs, hop]
      decide)
  | .soacScatter _ op dst idx src, _, ⟨hdst, hi, hs⟩ => wrapHostileParens_valid _ _ (by
      have hop := renderSoacOpTok_valid op
      have hd : validDeclToken (.ident dst) = true := validDeclIdent_of_user hdst
      simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_true,
        renderExprToks_valid idx _ hi, renderExprToks_valid src _ hs, hop, hd]
      decide)

private theorem renderExprArgsToks_valid : ∀ (es : List DeclExpr) (seed : Nat),
    declExprListWF es → (renderExprArgsToks es seed).all validDeclToken = true
  | [], _, _ => rfl
  | [e], seed, ⟨he, _⟩ => renderExprToks_valid e seed he
  | e :: e2 :: es, seed, ⟨he, hrest⟩ => by
      simp [renderExprArgsToks, renderExprToks_valid e seed he,
        renderExprArgsToks_valid (e2 :: es) (seed + 1) hrest, validDeclToken]

private theorem renderMatchArmsToks_valid : ∀ (arms : List (DeclPat × DeclExpr)) (seed : Nat),
    declArmListWF arms → (renderMatchArmsToks arms seed).all validDeclToken = true
  | [], _, _ => rfl
  | (p, e) :: rest, seed, ⟨hp, he, hrest⟩ => by
      simp [renderMatchArmsToks, renderDeclPatToks_valid p hp,
        renderExprToks_valid e seed he, renderMatchArmsToks_valid rest (seed + 1) hrest, validDeclToken]
end

private theorem renderShearTargetToks_valid (t : ShearTarget) (h : shearTargetWF t) :
    (renderShearTargetToks t).all validDeclToken = true := by
  cases t with
  | varT v => simp [renderShearTargetToks, validDeclToken, validDeclIdent_of_user h]
  | fieldT f i =>
      simp [renderShearTargetToks, validDeclToken, validDeclIdent_of_user h.1, validDeclIdent_of_user h.2]
  | field2T f i j =>
      simp [renderShearTargetToks, validDeclToken, validDeclIdent_of_user h.1,
        validDeclIdent_of_user h.2.1, validDeclIdent_of_user h.2.2]
  | entityT e i f =>
      simp [renderShearTargetToks, validDeclToken, validDeclIdent_of_user h.1,
        validDeclIdent_of_user h.2.1, validDeclIdent_of_user h.2.2]
  | entity2T e i j f =>
      simp [renderShearTargetToks, validDeclToken, validDeclIdent_of_user h.1,
        validDeclIdent_of_user h.2.1, validDeclIdent_of_user h.2.2.1,
        validDeclIdent_of_user h.2.2.2]

mutual
private theorem renderDynStmtToks_valid : ∀ (s : DynStmt) (seed : Nat),
    dynStmtWF s → (renderDynStmtToks s seed).all validDeclToken = true
  | .letS _ x e, seed, ⟨hx, he⟩ => by
      simp [renderDynStmtToks, renderExprToks_valid e seed he, validDeclToken, validDeclIdent_of_user hx]; decide
  | .store _ f i rhs, seed, ⟨hf, hi, hr⟩ => by
      simp [renderDynStmtToks, renderExprToks_valid rhs seed hr, validDeclToken,
        validDeclIdent_of_user hf, validDeclIdent_of_user hi]; decide
  | .shear _ tgt op rhs, seed, ⟨ht, hr⟩ => by
      have hop : validDeclToken (renderShearOpTok op) = true := by cases op <;> rfl
      simp only [renderDynStmtToks, List.all_append, List.all_cons, List.all_nil, Bool.and_true,
        renderShearTargetToks_valid tgt ht, hop, renderExprToks_valid rhs seed hr]
      decide
  | .flux _ f u v q, seed, ⟨hf, hu, hv, hq⟩ => by
      simp [renderDynStmtToks, renderExprToks_valid q seed hq, validDeclToken,
        validDeclIdent_of_user hf, validDeclIdent_of_user hu, validDeclIdent_of_user hv]; decide
  | .forEach _ v dom body, seed, ⟨hv, hd, hb⟩ => by
      simp [renderDynStmtToks, renderDynStmtListToks_valid body _ hb, validDeclToken,
        validDeclIdent_of_user hv, validDeclIdent_of_user hd]; decide
  | .forEdge _ u v dom body, seed, ⟨hu, hv, hd, hb⟩ => by
      simp [renderDynStmtToks, renderDynStmtListToks_valid body _ hb, validDeclToken,
        validDeclIdent_of_user hu, validDeclIdent_of_user hv, validDeclIdent_of_user hd]; decide
  | .spawn _ p init, seed, ⟨hp, hi⟩ => by
      simp [renderDynStmtToks, renderExprToks_valid init seed hi, validDeclToken, validDeclIdent_of_user hp]; decide
  | .retire _ p idx, _, ⟨hp, hi⟩ => by
      simp [renderDynStmtToks, validDeclToken, validDeclIdent_of_user hp, validDeclIdent_of_user hi]; decide
  | .pushChan _ ch v, seed, ⟨hc, hv⟩ => by
      simp [renderDynStmtToks, renderExprToks_valid v seed hv, validDeclToken, validDeclIdent_of_user hc]; decide
  | .popChan _ b ch, _, ⟨hb, hc⟩ => by
      simp [renderDynStmtToks, validDeclToken, validDeclIdent_of_user hb, validDeclIdent_of_user hc]; decide

private theorem renderDynStmtListToks_valid : ∀ (ss : List DynStmt) (seed : Nat),
    dynStmtListWF ss → (renderDynStmtListToks ss seed).all validDeclToken = true
  | [], _, _ => rfl
  | s :: ss, seed, ⟨hs, hss⟩ => by
      simp [renderDynStmtListToks, renderDynStmtToks_valid s seed hs, renderDynStmtListToks_valid ss (seed + 1) hss]
end

private theorem renderStateAnnotToks_valid (clk : Option String) (bk : BlanketKind) (hc : stateClkWF clk) :
    (renderStateAnnotToks clk bk).all validDeclToken = true := by
  simp only [renderStateAnnotToks, List.all_append, Bool.and_eq_true]
  refine ⟨?_, ?_⟩
  · cases clk with
    | none => rfl
    | some c => simp [validDeclToken, validDeclIdent_of_user hc.1]
  · cases bk <;> decide

private theorem renderRecordFieldsToks_valid : ∀ l,
    (∀ f ∈ l, validUserIdent f.1 = true ∧ declTyWF f.2) →
    (renderRecordFieldsToks l).all validDeclToken = true := by
  intro l; induction l with
  | nil => intro _; rfl
  | cons f rest ih =>
      intro hall; have hf0 := hall f (by simp)
      simp [renderRecordFieldsToks, renderDeclTyToks_valid f.2 hf0.2,
        ih (fun x hx => hall x (by simp [hx])), validDeclToken, validDeclIdent_of_user hf0.1]

private theorem renderWorldItemToks_valid (it : WorldItem) (seed : Nat) (h : worldItemWF it) :
    (renderWorldItemToks it seed).all validDeclToken = true := by
  cases it with
  | importDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      have hma : ∀ as', (∀ a ∈ as', moduleArgWF a) → (renderModuleArgsToks as').all validDeclToken = true := by
        intro as'; induction as' with
        | nil => intro _; rfl
        | cons a rest ih =>
            intro hall; have ha : (renderModuleArgToks a).all validDeclToken = true := by
              have hwa := hall a (by simp)
              cases a with
              | tyArg ty => exact renderDeclTyToks_valid ty hwa.1
              | identArg s => simp [renderModuleArgToks, validDeclToken, validDeclIdent_of_user hwa]
              | natArg _ => simp [renderModuleArgToks, validDeclToken]
            cases rest with
            | nil => exact ha
            | cons a2 rest2 => simp [renderModuleArgsToks, ha, ih (fun x hx => hall x (by simp [hx])), validDeclToken]
      have hmid : (if d.args.isEmpty then [] else [DeclToken.lt] ++ renderModuleArgsToks d.args ++ [DeclToken.gt]).all validDeclToken = true := by
        split
        · rfl
        · simp [hma d.args h.2.2, validDeclToken]
      have hpath : validDeclToken (.str d.path) = true := h.1
      have hal : validDeclToken (.ident d.alias) = true := validDeclIdent_of_user h.2.1
      simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_true, hpath, hal, hmid]
      decide
  | typeDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      cases hb : d.body with
      | enumT vs =>
          rw [hb] at h
          have hv : ∀ l, (∀ v ∈ l, validUserIdent v.1 = true ∧ match v.2 with | none => True | some ty => declTyWF ty) →
              (renderEnumVariantsToks l).all validDeclToken = true := by
            intro l; induction l with
            | nil => intro _; rfl
            | cons v rest ih =>
                rcases v with ⟨vnm, mv⟩
                intro hall; have hv0 := hall (vnm, mv) (by simp)
                cases rest with
                | nil =>
                    cases mv with
                    | none =>
                        simp [renderEnumVariantsToks, validDeclToken, validDeclIdent_of_user hv0.1]
                    | some ty =>
                        simp [renderEnumVariantsToks, renderDeclTyToks_valid ty hv0.2,
                          validDeclToken, validDeclIdent_of_user hv0.1]
                | cons v2 rest2 =>
                    have htail := ih (fun x hx => hall x (by simp [hx]))
                    cases mv with
                    | none =>
                        simp [renderEnumVariantsToks, htail, validDeclToken, validDeclIdent_of_user hv0.1]
                    | some ty =>
                        simp [renderEnumVariantsToks, renderDeclTyToks_valid ty hv0.2, htail,
                          validDeclToken, validDeclIdent_of_user hv0.1]
          simp [hv vs h.2, validDeclToken, validDeclIdent_of_user h.1]; decide
      | recordT fs =>
          rw [hb] at h
          simp [renderRecordFieldsToks_valid fs h.2, validDeclToken, validDeclIdent_of_user h.1]; decide
  | indexDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      cases hk : d.kind with
      | fin _ | morton2d _ | grid2d _ _ | morton3d _ | grid3d _ _ _ =>
          simp [validDeclToken, validDeclIdent_of_user h.1]; decide
      | prod l r =>
          rw [hk] at h
          simp [validDeclToken, validDeclIdent_of_user h.1, validDeclIdent_of_user h.2.1, validDeclIdent_of_user h.2.2]; decide
      | neighbors b r bm =>
          rw [hk] at h
          cases bm <;> (simp [validDeclToken, validDeclIdent_of_user h.1, validDeclIdent_of_user h.2]; decide)
  | poolDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      simp [validDeclToken, validDeclIdent_of_user h]; decide
  | clockDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      cases hr : d.rate with
      | whenClock c =>
          rw [hr] at h
          simp [validDeclToken, validDeclIdent_of_user h.1, validDeclIdent_of_user h.2]; decide
      | _ =>
          simp [validDeclToken, validDeclIdent_of_user h.1]; decide
  | fieldDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      have ann := renderStateAnnotToks_valid d.clk d.blanket h.2.2.2.1
      cases he : d.initHex with
      | none =>
        cases d.initAt <;> (simp [renderFieldInit, renderDeclTyToks_valid d.ty h.2.2.1, ann,
          validDeclToken, validDeclIdent_of_user h.1, validDeclIdent_of_user h.2.1]; decide)
      | some hex =>
        have valid : validDeclStr hex = true := (h.2.2.2.2 hex he).2.2
        simp [renderFieldInit,renderDeclTyToks_valid d.ty h.2.2.1,ann,validDeclToken,
          valid,validDeclIdent_of_user h.1,validDeclIdent_of_user h.2.1]
        decide
  | channelDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      cases d.dir <;> (simp [renderDeclTyToks_valid d.ty h.2, validDeclToken, validDeclIdent_of_user h.1]; decide)
  | entityDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      simp [renderStateAnnotToks_valid d.clk d.blanket h.2.2.1, renderRecordFieldsToks_valid d.fields h.2.2.2,
        validDeclToken, validDeclIdent_of_user h.1, validDeclIdent_of_user h.2.1]; decide
  | htableDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      simp [renderDeclTyToks_valid d.keyTy h.2.1, renderDeclTyToks_valid d.valTy h.2.2.1,
        renderStateAnnotToks_valid d.clk d.blanket h.2.2.2, validDeclToken, validDeclIdent_of_user h.1]; decide
  | shapeDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      obtain ⟨hn, hp, hpt, hrt, hlets, hbody, hev⟩ := h
      have hl : ∀ l sd, (∀ x ∈ l, validUserIdent x.1 = true ∧ shapeExprWF x.2) →
          (renderShapeLetsToks l sd).all validDeclToken = true := by
        intro l; induction l with
        | nil => intro _ _; rfl
        | cons x rest ih =>
            intro sd hall; have hx0 := hall x (by simp)
            simp [renderShapeLetsToks, renderShapeToks_valid x.2 sd hx0.2,
              ih (sd + 1) (fun y hy => hall y (by simp [hy])), validDeclToken, validDeclIdent_of_user hx0.1]; decide
      simp [renderDeclTyToks_valid d.paramTy hpt, renderDeclTyToks_valid d.retTy hrt,
        hl d.lets seed hlets, renderShapeToks_valid d.body (seed + 1) hbody,
        validDeclToken, validDeclIdent_of_user hn, validDeclIdent_of_user hp, validDeclIdent_of_user hev]; decide
  | cortexDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      have hce_all : (d.entries.flatMap renderCortexEntryToks).all validDeclToken = true := by
        rw [List.all_eq_true]
        intro tok htok
        simp only [List.mem_flatMap] at htok
        obtain ⟨ce, hce, hmem⟩ := htok
        have hce_wf := h.2 ce hce
        have hce_v : (renderCortexEntryToks ce).all validDeclToken = true := by
          cases ce with
          | hotState _ => simp [renderCortexEntryToks, validDeclToken]; decide
          | weights k _ clk | memory k _ clk =>
              simp [renderCortexEntryToks, validDeclToken, validDeclIdent_of_user hce_wf.1, validDeclIdent_of_user hce_wf.2]; decide
          | dendrites k clk =>
              simp [renderCortexEntryToks, validDeclToken, validDeclIdent_of_user hce_wf.1, validDeclIdent_of_user hce_wf.2]; decide
          | transform k =>
              simp [renderCortexEntryToks, validDeclToken, validDeclIdent_of_user hce_wf]; decide
          | coldBank _ _ _ clk =>
              simp [renderCortexEntryToks, validDeclToken, validDeclIdent_of_user hce_wf]; decide
          | formulaSlab b m _ _ clk =>
              simp [renderCortexEntryToks, validDeclToken, validDeclIdent_of_user hce_wf.1,
                validDeclIdent_of_user hce_wf.2.1, validDeclIdent_of_user hce_wf.2.2]; decide
          | plasticity rs =>
              have hpr_all : (rs.flatMap renderPlasticityRuleToks).all validDeclToken = true := by
                rw [List.all_eq_true]
                intro t2 ht2
                simp only [List.mem_flatMap] at ht2
                obtain ⟨pr, hpr, hm2⟩ := ht2
                have hpr_wf := hce_wf pr hpr
                have hpr_v : (renderPlasticityRuleToks pr).all validDeclToken = true := by
                  cases pr with
                  | hebbian _ clk | homeostasis _ clk =>
                      simp [renderPlasticityRuleToks, validDeclToken, validDeclIdent_of_user hpr_wf]; decide
                  | neurogenesis tr _ clk =>
                      simp [renderPlasticityRuleToks, validDeclToken, validDeclIdent_of_user hpr_wf.1, validDeclIdent_of_user hpr_wf.2]; decide
                  | bundleHv tgt clk | consolidate tgt clk =>
                      simp [renderPlasticityRuleToks, validDeclToken, validDeclIdent_of_plast hpr_wf.1, validDeclIdent_of_user hpr_wf.2]; decide
                exact List.all_eq_true.mp hpr_v t2 hm2
              simp [renderCortexEntryToks, hpr_all, validDeclToken]; decide
        exact List.all_eq_true.mp hce_v tok hmem
      simp [hce_all, validDeclToken, validDeclIdent_of_user h.1]; decide
  | stepDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      obtain ⟨hn, hps, hrt, hb⟩ := h
      have hpv : ∀ l, (∀ p ∈ l, validUserIdent p.1 = true ∧ declTyWF p.2) → (renderStepParamsToks l).all validDeclToken = true := by
        intro l; induction l with
        | nil => intro _; rfl
        | cons p rest ih =>
            intro hall; have hp0 := hall p (by simp)
            cases rest with
            | nil => simp [renderStepParamsToks, renderDeclTyToks_valid p.2 hp0.2, validDeclToken, validDeclIdent_of_user hp0.1]
            | cons p2 rest2 =>
                simp [renderStepParamsToks, renderDeclTyToks_valid p.2 hp0.2,
                  ih (fun x hx => hall x (by simp [hx])), validDeclToken, validDeclIdent_of_user hp0.1]
      have attrOk : (stepAccessToks d.snapshot).all validDeclToken = true := by
        cases d.snapshot <;> decide
      simp [attrOk, hpv d.params hps, renderDeclTyToks_valid d.retTy hrt,
        renderExprToks_valid d.body seed hb, validDeclToken, validDeclIdent_of_user hn]; decide
  | dynamicsDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      obtain ⟨hn, hc, hbl, hb⟩ := h
      have hbo : (match d.blanket with | none => ([] : List DeclToken) | some a => [.ident "blanket", .lparen, .ident a, .rparen]).all validDeclToken = true := by
        cases hbo' : d.blanket with
        | none => rfl
        | some a =>
            rw [hbo'] at hbl
            simp [validDeclToken, validDeclIdent_of_user hbl]; decide
      cases d.rewind <;> (simp [hbo, renderDynStmtListToks_valid d.body seed hb,
        validDeclToken, validDeclIdent_of_user hn, validDeclIdent_of_user hc]; decide)
  | lawDecl d | probeDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      obtain ⟨hn, hc, he⟩ := h
      have hco : (match d.clk with | none => ([] : List DeclToken) | some c => [.at, .ident c]).all validDeclToken = true := by
        cases hco' : d.clk with
        | none => rfl
        | some c => rw [hco'] at hc; simp [validDeclToken, validDeclIdent_of_user hc]
      simp [hco, renderExprToks_valid d.expr seed he, validDeclToken, validDeclIdent_of_user hn]; decide
  | tuneDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      have hte : ∀ es, (∀ e ∈ es, validUserIdent e.target = true ∧ e.passes ≠ [] ∧ ∀ p ∈ e.passes, validUserIdent p.name = true) →
          (renderTuneEntriesToks es).all validDeclToken = true := by
        intro es; induction es with
        | nil => intro _; rfl
        | cons e rest ih =>
            intro hall; have he0 := hall e (by simp)
            have htp : ∀ ps, (∀ p ∈ ps, validUserIdent p.name = true) → (renderTunePassesToks ps).all validDeclToken = true := by
              intro ps; induction ps with
              | nil => intro _; rfl
              | cons p prs ihp =>
                  intro hpall; have hp0 := hpall p (by simp)
                  have hpa : (match p.arg with | none => ([] : List DeclToken) | some n => [.lparen, .num n, .rparen]).all validDeclToken = true := by
                    cases p.arg <;> simp [validDeclToken]
                  cases prs with
                  | nil => simp [renderTunePassesToks, hpa, validDeclToken, validDeclIdent_of_user hp0]
                  | cons p2 prs2 => simp [renderTunePassesToks, hpa, ihp (fun x hx => hpall x (by simp [hx])), validDeclToken, validDeclIdent_of_user hp0]
            simp [renderTuneEntriesToks, htp e.passes he0.2.2,
              ih (fun x hx => hall x (by simp [hx])), validDeclToken, validDeclIdent_of_user he0.1]
      simp [hte d.entries h.2, validDeclToken, validDeclIdent_of_user h.1]; decide
  | bundleDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      obtain ⟨hn, hg, hp, hs⟩ := h
      simp [validDeclToken, validDeclIdent_of_user hn, validDeclIdent_of_user hg, hp,
        validDeclIdent_of_user hs]; decide
  | testDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at h ⊢
      have hta : ∀ es sd, declExprListWF es → (renderTestAssertsToks es sd).all validDeclToken = true := by
        intro es; induction es with
        | nil => intro _ _; rfl
        | cons e rest ih =>
            intro sd ⟨he, hr⟩
            simp [renderTestAssertsToks, renderExprToks_valid e sd he, ih (sd + 1) hr, validDeclToken]; decide
      simp [hta d.assertions seed h.2, validDeclToken, validDeclIdent_of_user h.1]; decide

private theorem renderProgToks_valid (p : DeclProg) (seed : Nat) (h : DeclProgWF p) :
    (renderProgToks p seed).all validDeclToken = true := by
  have go : ∀ its sd, (∀ it ∈ its, worldItemWF it) → (renderWorldItemsToks its sd).all validDeclToken = true := by
    intro its; induction its with
    | nil => intro _ _; rfl
    | cons it rest ih =>
        intro sd hall
        simp [renderWorldItemsToks, renderWorldItemToks_valid it sd (hall it (by simp)),
          ih (sd + 1) (fun x hx => hall x (by simp [hx]))]
  simp [renderProgToks, go p.items seed h.2, validDeclToken, validDeclIdent_of_user h.1]; decide

/-! ## 4. Token-Stream Splitting & Parser Round-Trip Lemmas -/

private theorem stripTokenSpans_eq_append : ∀ (ts : List (Spanned DeclToken)) (a b : List DeclToken),
    stripTokenSpans ts = a ++ b →
    ∃ ta tb, ts = ta ++ tb ∧ stripTokenSpans ta = a ∧ stripTokenSpans tb = b := by
  intro ts a
  induction a generalizing ts with
  | nil => intro b h; exact ⟨[], ts, rfl, rfl, h⟩
  | cons x xs ih =>
      intro b h
      cases ts with
      | nil => simp [stripTokenSpans] at h
      | cons t rest =>
          cases t with | mk tv tsp =>
            simp only [stripTokenSpans, List.map_cons, List.cons_append, List.cons.injEq] at h
            obtain ⟨rfl, hrest⟩ := h
            obtain ⟨ta, tb, rfl, hta, htb⟩ := ih rest b hrest
            exact ⟨⟨tv, tsp⟩ :: ta, tb, rfl, by
              change tv :: stripTokenSpans ta = tv :: xs
              rw [hta], htb⟩

private theorem stripTokenSpans_eq_cons {ts : List (Spanned DeclToken)} {t : DeclToken} {rest : List DeclToken}
    (h : stripTokenSpans ts = t :: rest) :
    ∃ sp tail, ts = ⟨t, sp⟩ :: tail ∧ stripTokenSpans tail = rest := by
  cases ts with
  | nil => simp [stripTokenSpans] at h
  | cons x xs =>
      cases x with | mk v sp =>
        simp only [stripTokenSpans, List.map_cons, List.cons.injEq] at h
        obtain ⟨rfl, hr⟩ := h
        exact ⟨sp, xs, rfl, hr⟩

private theorem stripTokenSpans_eq_nil {ts : List (Spanned DeclToken)}
    (h : stripTokenSpans ts = []) : ts = [] := by
  cases ts with
  | nil => rfl
  | cons _ _ => simp [stripTokenSpans] at h

private theorem stripTokenSpans_length (ts : List (Spanned DeclToken)) :
    (stripTokenSpans ts).length = ts.length := by
  simp [stripTokenSpans]

/-- Guard: next token is not `.dot`. -/
def notDotHead : List (Spanned DeclToken) → Prop
  | ⟨.dot, _⟩ :: _ => False
  | _ => True

/-- Guard: next token cannot continue a `DeclExpr` via `.dot` or a binary operator. -/
def notExprCont : List (Spanned DeclToken) → Prop
  | [] => True
  | t :: _ => t.val ≠ .dot ∧ tokToBinOp t.val = none

/-- Guard: next token cannot continue a `ShapeExpr` via `|`, `&`, `\`, or `@`. -/
def notShapeCont : List (Spanned DeclToken) → Prop
  | [] => True
  | t :: _ => t.val ≠ .pipe ∧ t.val ≠ .amp ∧ t.val ≠ .backslash ∧ t.val ≠ .at

private theorem notShapeCont_rparen (sp : Span) (rs : List (Spanned DeclToken)) :
    notShapeCont (⟨.rparen, sp⟩ :: rs) :=
  ⟨DeclToken.noConfusion, DeclToken.noConfusion, DeclToken.noConfusion, DeclToken.noConfusion⟩

private theorem notExprCont_rparen (sp : Span) (rs : List (Spanned DeclToken)) :
    notExprCont (⟨.rparen, sp⟩ :: rs) :=
  ⟨DeclToken.noConfusion, rfl⟩

private theorem declToken_beq_refl (t : DeclToken) : (t == t) = true := by
  cases t <;> simp [BEq.beq]

private theorem expectClose_self (openSp sp : Span) (tok : DeclToken) (delim : String)
    (rest : List (Spanned DeclToken)) :
    expectClose openSp tok delim (⟨tok, sp⟩ :: rest) = .ok (sp, rest) := by
  simp only [expectClose, declToken_beq_refl, ↓reduceIte]

private theorem expectCloseGt_self (openSp sp : Span) (rest : List (Spanned DeclToken)) :
    expectCloseGt openSp (⟨.gt, sp⟩ :: rest) = .ok (sp, rest) := rfl

private theorem expectTok_self (tok : DeclToken) (sp : Span) (expected : String)
    (rest : List (Spanned DeclToken)) :
    expectTok tok expected (⟨tok, sp⟩ :: rest) = .ok (sp, rest) := by
  simp only [expectTok, declToken_beq_refl, ↓reduceIte]

private theorem expectKw_self (kw : String) (sp : Span) (rest : List (Spanned DeclToken)) :
    expectKw kw (⟨.ident kw, sp⟩ :: rest) = .ok (sp, rest) :=
  expectTok_self (.ident kw) sp s!"keyword `{kw}`" rest

/-- Helper: valid user identifier is never equal to a reserved keyword. -/
private theorem validUserIdent_ne_kw {s kw : String} (hs : validUserIdent s = true)
    (hkw : declKeywords.contains kw = true) : s ≠ kw := by
  intro heq; subst heq
  simp only [validUserIdent, Bool.and_eq_true, Bool.not_eq_true'] at hs
  rw [hkw] at hs; exact Bool.false_ne_true hs.2.symm

private theorem parseDeclTy_render : ∀ (ty : DeclTy) (fuel : Nat)
    (pre rem : List (Spanned DeclToken)) (cov : BitVec 64),
    declTyWF ty →
    notDotHead rem →
    (renderDeclTyToks ty).length + 1 ≤ fuel →
    stripTokenSpans pre = renderDeclTyToks ty →
    ∃ cov', parseDeclTy fuel (pre ++ rem) cov = .ok (ty, rem, cov') := by
  intro ty
  induction ty with
  | vec3 inner ih =>
      intro fuel pre rem cov hwf _ hfl hst
      simp only [renderDeclTyToks, List.cons_append, List.nil_append] at hfl hst
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pIn, pGt, rfl, hpIn, hpGt⟩ := stripTokenSpans_eq_append p2 (renderDeclTyToks inner) [.gt] h2
      obtain ⟨sp3, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons hpGt
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      simp only [List.cons_append, List.append_assoc, List.nil_append]
      have hflIn : (renderDeclTyToks inner).length + 1 ≤ f := by simp [List.length_append] at hfl; omega
      have hnd : notDotHead (⟨.gt, sp3⟩ :: rem) := trivial
      obtain ⟨cov1, hrec⟩ := ih f pIn (⟨.gt, sp3⟩ :: rem) cov hwf hnd hflIn hpIn
      refine ⟨cov1, ?_⟩
      simp only [parseDeclTy, hrec, Bind.bind, Except.bind, expectCloseGt_self]
  | fiber8 inner ih =>
      intro fuel pre rem cov hwf _ hfl hst
      simp only [renderDeclTyToks, List.cons_append, List.nil_append] at hfl hst
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pIn, pGt, rfl, hpIn, hpGt⟩ := stripTokenSpans_eq_append p2 (renderDeclTyToks inner) [.gt] h2
      obtain ⟨sp3, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons hpGt
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      simp only [List.cons_append, List.append_assoc, List.nil_append]
      have hflIn : (renderDeclTyToks inner).length + 1 ≤ f := by simp [List.length_append] at hfl; omega
      have hnd : notDotHead (⟨.gt, sp3⟩ :: rem) := trivial
      obtain ⟨cov1, hrec⟩ := ih f pIn (⟨.gt, sp3⟩ :: rem) cov hwf hnd hflIn hpIn
      refine ⟨cov1, ?_⟩
      simp only [parseDeclTy, hrec, Bind.bind, Except.bind, expectCloseGt_self]
  | idx dom =>
      intro fuel pre rem cov hwf _ hfl hst
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by simp [renderDeclTyToks] at hfl; omega⟩
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      have hpNil := stripTokenSpans_eq_nil h4; subst hpNil
      simp only [declTyWF] at hwf
      refine ⟨cov, ?_⟩
      simp only [List.cons_append, List.nil_append, parseDeclTy, hwf, ↓reduceIte,
        Bind.bind, Except.bind, expectCloseGt_self]
  | named s =>
      intro fuel pre rem cov hwf hnd hfl hst
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by simp [renderDeclTyToks] at hfl; omega⟩
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
      have hne_i8 : s ≠ "i8" := validUserIdent_ne_kw hwf (by decide)
      have hne_i16 : s ≠ "i16" := validUserIdent_ne_kw hwf (by decide)
      have hne_i32 : s ≠ "i32" := validUserIdent_ne_kw hwf (by decide)
      have hne_i64 : s ≠ "i64" := validUserIdent_ne_kw hwf (by decide)
      have hne_u8 : s ≠ "u8" := validUserIdent_ne_kw hwf (by decide)
      have hne_u16 : s ≠ "u16" := validUserIdent_ne_kw hwf (by decide)
      have hne_u32 : s ≠ "u32" := validUserIdent_ne_kw hwf (by decide)
      have hne_u64 : s ≠ "u64" := validUserIdent_ne_kw hwf (by decide)
      have hne_sat8 : s ≠ "sat8" := validUserIdent_ne_kw hwf (by decide)
      have hne_sat16 : s ≠ "sat16" := validUserIdent_ne_kw hwf (by decide)
      have hne_sat32 : s ≠ "sat32" := validUserIdent_ne_kw hwf (by decide)
      have hne_sat64 : s ≠ "sat64" := validUserIdent_ne_kw hwf (by decide)
      have hne_fix16 : s ≠ "fix16" := validUserIdent_ne_kw hwf (by decide)
      have hne_q15 : s ≠ "q15" := validUserIdent_ne_kw hwf (by decide)
      have hne_q12 : s ≠ "q12" := validUserIdent_ne_kw hwf (by decide)
      have hne_bam16 : s ≠ "bam16" := validUserIdent_ne_kw hwf (by decide)
      have hne_bool : s ≠ "bool" := validUserIdent_ne_kw hwf (by decide)
      have hne_hv4k : s ≠ "hv4k" := validUserIdent_ne_kw hwf (by decide)
      have hne_leech24 : s ≠ "leech24" := validUserIdent_ne_kw hwf (by decide)
      have hne_htable8 : s ≠ "htable8" := validUserIdent_ne_kw hwf (by decide)
      have hne_vec3 : s ≠ "vec3" := validUserIdent_ne_kw hwf (by decide)
      have hne_fiber8 : s ≠ "fiber8" := validUserIdent_ne_kw hwf (by decide)
      have hne_idx : s ≠ "idx" := validUserIdent_ne_kw hwf (by decide)
      refine ⟨cov, ?_⟩
      simp only [List.cons_append, List.nil_append, parseDeclTy]
      simp only [declTyWF] at hwf
      cases rem with
      | nil =>
          simp only [hne_i8, hne_i16, hne_i32, hne_i64, hne_u8, hne_u16, hne_u32, hne_u64,
            hne_sat8, hne_sat16, hne_sat32, hne_sat64, hne_fix16, hne_q15, hne_q12, hne_bam16,
            hne_bool, hne_hv4k, hne_leech24, hne_htable8, hne_vec3, hne_fiber8, hne_idx, hwf, ↓reduceIte]
      | cons r0 rs =>
          cases r0 with | mk rv rsp =>
            cases rv with
            | dot => exact False.elim hnd
            | _ =>
                simp only [hne_i8, hne_i16, hne_i32, hne_i64, hne_u8, hne_u16, hne_u32, hne_u64,
                  hne_sat8, hne_sat16, hne_sat32, hne_sat64, hne_fix16, hne_q15, hne_q12, hne_bam16,
                  hne_bool, hne_hv4k, hne_leech24, hne_htable8, hne_vec3, hne_fiber8, hne_idx, hwf, ↓reduceIte]
  | _ =>
      intro fuel pre rem cov _ _ hfl hst
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by simp [renderDeclTyToks] at hfl; omega⟩
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
      exact ⟨cov, rfl⟩

private theorem parseSignedInt_render (z : Int) (pre rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hst : stripTokenSpans pre = renderSignedIntToks z) :
    parseSignedInt (pre ++ rem) cov = .ok (z, rem, cov) := by
  simp only [renderSignedIntToks] at hst
  split at hst
  · obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
    have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
    simp only [List.cons_append, List.nil_append, parseSignedInt]
    have hEq : Int.ofNat z.toNat = z := Int.toNat_of_nonneg ‹0 ≤ z›
    rw [hEq]
  · obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
    obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
    have hpNil := stripTokenSpans_eq_nil h2; subst hpNil
    simp only [List.cons_append, List.nil_append, parseSignedInt]
    have hnn : 0 ≤ -z := by omega
    have hEq : -Int.ofNat (-z).toNat = z := by simp only [Int.ofNat_eq_natCast]; omega
    rw [hEq]

private theorem parseDeclPat_render (p : DeclPat) (pre rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hwf : declPatWF p)
    (hrem : match rem with | ⟨.lparen, _⟩ :: _ => False | _ => True)
    (hst : stripTokenSpans pre = renderDeclPatToks p) :
    parseDeclPat (pre ++ rem) cov = .ok (p, rem, cov) := by
  cases p with
  | lit n =>
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      have hpNil := stripTokenSpans_eq_nil h1; subst hpNil; rfl
  | boolLit b =>
      cases b
      · obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
        have hpNil := stripTokenSpans_eq_nil h1; subst hpNil; rfl
      · obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
        have hpNil := stripTokenSpans_eq_nil h1; subst hpNil; rfl
  | wild =>
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      have hpNil := stripTokenSpans_eq_nil h1; subst hpNil; rfl
  | variant s mb =>
      cases mb with
      | none =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
          have h1 := validUserIdent_ne_kw hwf (by decide : declKeywords.contains "true" = true)
          have h2 := validUserIdent_ne_kw hwf (by decide : declKeywords.contains "false" = true)
          have h3 := validUserIdent_ne_kw hwf (by decide : declKeywords.contains "_" = true)
          simp only [declPatWF] at hwf
          simp only [List.cons_append, List.nil_append, parseDeclPat]
          cases rem with
          | nil =>
              simp only [h1, h2, h3, hwf, ↓reduceIte]
          | cons r0 rs =>
              cases r0 with | mk rv rsp =>
                cases rv with
                | lparen => exact False.elim hrem
                | _ => simp only [h1, h2, h3, hwf, ↓reduceIte]
      | some b =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
          obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
          have hpNil := stripTokenSpans_eq_nil h4; subst hpNil
          simp only [declPatWF] at hwf
          have ht := validUserIdent_ne_kw hwf.1 (by decide : declKeywords.contains "true" = true)
          have hf := validUserIdent_ne_kw hwf.1 (by decide : declKeywords.contains "false" = true)
          have hw := validUserIdent_ne_kw hwf.1 (by decide : declKeywords.contains "_" = true)
          simp only [List.cons_append, List.nil_append, parseDeclPat, ht, hf, hw,
            hwf.1, hwf.2, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]

private theorem parseShapeLoop_stop (fuel minPrec : Nat) (s : ShapeExpr)
    (rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hfl : 1 ≤ fuel) (hrem : notShapeCont rem) :
    parseShapeLoopF fuel minPrec s rem cov = .ok (s, rem, cov) := by
  obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
  cases rem with
  | nil => rfl
  | cons r0 rs =>
      cases r0 with | mk rv rsp =>
        obtain ⟨h1, h2, h3, h4⟩ := hrem
        unfold parseShapeLoopF
        dsimp only
        split <;> first
          | rfl
          | (rename_i heq; injection heq with hhd _; cases hhd;
             first | exact absurd rfl h1 | exact absurd rfl h2 | exact absurd rfl h3 | exact absurd rfl h4)

private theorem wrapHostileParens_len_ge (seed : Nat) (inner : List DeclToken) :
    inner.length + 2 ≤ (wrapHostileParens seed inner).length := by
  simp only [wrapHostileParens]; split <;> simp <;> omega

private theorem parseShapeAtom_wrap (fuel seed : Nat) (s : ShapeExpr)
    (inner : List DeclToken) (pre rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hfl : inner.length * 6 + 12 ≤ fuel)
    (hst : stripTokenSpans pre = wrapHostileParens seed inner)
    (hinner : ∀ f pIn spR rem' c, inner.length * 6 + 6 ≤ f → stripTokenSpans pIn = inner →
      ∃ s' c', parseShapeExprF f 0 (pIn ++ ⟨.rparen, spR⟩ :: rem') c = .ok (s', ⟨.rparen, spR⟩ :: rem', c') ∧
        s'.eraseSpans = s.eraseSpans) :
    ∃ s' c', parseShapeAtomF fuel (pre ++ rem) cov = .ok (s', rem, c') ∧
      s'.eraseSpans = s.eraseSpans := by
  simp only [wrapHostileParens] at hst
  split at hst
  · obtain ⟨spL, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
    obtain ⟨pIn, pR, rfl, hpIn, hpR⟩ := stripTokenSpans_eq_append p1 inner [.rparen] h1
    obtain ⟨spR, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons hpR
    have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 2 := ⟨fuel - 2, by omega⟩
    obtain ⟨s', c', hs', her⟩ := hinner (f + 1) pIn spR rem cov (by omega) hpIn
    refine ⟨s', c', ?_, her⟩
    simp only [List.cons_append, List.append_assoc, List.nil_append]
    rw [parseShapeAtomF]
    simp only [hs', Bind.bind, Except.bind, expectClose, beq_self_eq_true, ↓reduceIte]
  · obtain ⟨spL1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
    obtain ⟨spL2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
    obtain ⟨pIn, pR, rfl, hpIn, hpR⟩ := stripTokenSpans_eq_append p2 inner [.rparen, .rparen] h2
    obtain ⟨spR1, pR2, rfl, hpR2⟩ := stripTokenSpans_eq_cons hpR
    obtain ⟨spR2, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons hpR2
    have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 4 := ⟨fuel - 4, by omega⟩
    obtain ⟨s', c', hs', her⟩ := hinner (f + 1) pIn spR1 (⟨.rparen, spR2⟩ :: rem) cov (by omega) hpIn
    refine ⟨s', c', ?_, her⟩
    simp only [List.cons_append, List.append_assoc, List.nil_append]
    rw [parseShapeAtomF]; simp only []
    rw [parseShapeExprF]; simp only []
    rw [parseShapeAtomF]
    simp only [hs', Bind.bind, Except.bind, expectClose, beq_self_eq_true, ↓reduceIte]
    rw [parseShapeLoop_stop (f + 2) 0 s' (⟨.rparen, spR2⟩ :: rem) c' (by omega) (notShapeCont_rparen _ _)]
    simp only [Bind.bind, Except.bind, expectClose, beq_self_eq_true, ↓reduceIte]

private theorem parseShapeAtomF_render : ∀ (s : ShapeExpr) (seed fuel : Nat)
    (pre rem : List (Spanned DeclToken)) (cov : BitVec 64),
    shapeExprWF s →
    (renderShapeToks s seed).length * 6 + 6 ≤ fuel →
    stripTokenSpans pre = renderShapeToks s seed →
    ∃ s' c', parseShapeAtomF fuel (pre ++ rem) cov = .ok (s', rem, c') ∧
      s'.eraseSpans = s.eraseSpans := by
  intro s
  induction s with
  | boxS _ w h d =>
      intro seed fuel pre rem cov _ hfl hst
      have hlen := wrapHostileParens_len_ge seed [.ident "box", .lparen, .num w, .comma, .num h, .comma, .num d, .rparen]
      apply parseShapeAtom_wrap fuel seed (.boxS Span.empty w h d) _ pre rem cov (by simp only [renderShapeToks] at hfl; omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨sp5, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨sp6, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨sp7, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨sp8, p8, rfl, h8⟩ := stripTokenSpans_eq_cons h7
      have hpNil := stripTokenSpans_eq_nil h8; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 2 := ⟨f - 2, by simp at hf; omega⟩
      refine ⟨.boxS (spanJoin sp1 sp8) w h d, c ||| covBit 24, ?_, rfl⟩
      simp only [List.cons_append, List.nil_append]
      rw [parseShapeExprF]; simp only [parseShapeAtomF, Bind.bind, Except.bind, expectClose, beq_self_eq_true, ↓reduceIte]
      exact parseShapeLoop_stop (f' + 1) 0 _ _ _ (by omega) (notShapeCont_rparen _ _)
  | sphereS _ r =>
      intro seed fuel pre rem cov _ hfl hst
      have hlen := wrapHostileParens_len_ge seed [.ident "sphere", .lparen, .num r, .rparen]
      apply parseShapeAtom_wrap fuel seed (.sphereS Span.empty r) _ pre rem cov (by simp only [renderShapeToks] at hfl; omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      have hpNil := stripTokenSpans_eq_nil h4; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 2 := ⟨f - 2, by simp at hf; omega⟩
      refine ⟨.sphereS (spanJoin sp1 sp4) r, c ||| covBit 25, ?_, rfl⟩
      simp only [List.cons_append, List.nil_append]
      rw [parseShapeExprF]; simp only [parseShapeAtomF, Bind.bind, Except.bind, expectClose, beq_self_eq_true, ↓reduceIte]
      exact parseShapeLoop_stop (f' + 1) 0 _ _ _ (by omega) (notShapeCont_rparen _ _)
  | varS _ nm =>
      intro seed fuel pre rem cov hwf hfl hst
      have hlen := wrapHostileParens_len_ge seed [.ident nm]
      apply parseShapeAtom_wrap fuel seed (.varS Span.empty nm) _ pre rem cov (by simp only [renderShapeToks] at hfl; omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 2 := ⟨f - 2, by simp at hf; omega⟩
      have hnb : nm ≠ "box" := validUserIdent_ne_kw hwf (by decide)
      have hns : nm ≠ "sphere" := validUserIdent_ne_kw hwf (by decide)
      refine ⟨.varS sp1 nm, c ||| covBit 31, ?_, rfl⟩
      simp only [List.cons_append, List.nil_append]
      rw [parseShapeExprF]
      have hatom : parseShapeAtomF (f' + 1) (⟨.ident nm, sp1⟩ :: ⟨.rparen, spR⟩ :: rem') c =
          .ok (.varS sp1 nm, ⟨.rparen, spR⟩ :: rem', c ||| covBit 31) := by
        simp only [shapeExprWF] at hwf
        simp only [parseShapeAtomF, hwf, ↓reduceIte]
      simp only [hatom, Bind.bind, Except.bind]
      exact parseShapeLoop_stop (f' + 1) 0 _ _ _ (by omega) (notShapeCont_rparen _ _)
  | unionS _ a b iha ihb =>
      intro seed fuel pre rem cov ⟨ha, hb⟩ hfl hst
      have hlen := wrapHostileParens_len_ge seed (renderShapeToks a (seed + 1) ++ [.pipe] ++ renderShapeToks b (seed + 2))
      apply parseShapeAtom_wrap fuel seed (.unionS Span.empty a b) _ pre rem cov (by simp only [renderShapeToks] at hfl; omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨pA, pRest, rfl, hpA, hpRest⟩ := stripTokenSpans_eq_append pIn (renderShapeToks a (seed + 1)) (.pipe :: renderShapeToks b (seed + 2)) (by simpa [List.append_assoc] using hpIn)
      obtain ⟨spOp, pB, rfl, hpB⟩ := stripTokenSpans_eq_cons hpRest
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by simp at hf; omega⟩
      have hflA : (renderShapeToks a (seed + 1)).length * 6 + 6 ≤ f' + 2 := by simp [List.length_append] at hf; omega
      have hflB : (renderShapeToks b (seed + 2)).length * 6 + 6 ≤ f' := by simp [List.length_append] at hf; omega
      obtain ⟨a', c1, ha', herA⟩ := iha (seed + 1) (f' + 2) pA (⟨.pipe, spOp⟩ :: (pB ++ ⟨.rparen, spR⟩ :: rem')) c ha hflA hpA
      obtain ⟨b', c2, hb', herB⟩ := ihb (seed + 2) f' pB (⟨.rparen, spR⟩ :: rem') (c1 ||| covBit 26) hb hflB hpB
      refine ⟨.unionS (spanJoin a'.span b'.span) a' b', c2, ?_, by simp [ShapeExpr.eraseSpans, herA, herB]⟩
      simp only [List.append_assoc, List.cons_append]
      rw [parseShapeExprF]; simp only [ha', Bind.bind, Except.bind]
      rw [parseShapeLoopF]; simp only [show ¬ (4 < 0) by omega, ↓reduceIte]
      rw [parseShapeExprF]; simp only [hb', Bind.bind, Except.bind]
      rw [parseShapeLoop_stop f' 5 b' (⟨.rparen, spR⟩ :: rem') c2 (by omega) (notShapeCont_rparen _ _)]
      exact parseShapeLoop_stop (f' + 1) 0 _ _ _ (by omega) (notShapeCont_rparen _ _)
  | interS _ a b iha ihb =>
      intro seed fuel pre rem cov ⟨ha, hb⟩ hfl hst
      have hlen := wrapHostileParens_len_ge seed (renderShapeToks a (seed + 1) ++ [.amp] ++ renderShapeToks b (seed + 2))
      apply parseShapeAtom_wrap fuel seed (.interS Span.empty a b) _ pre rem cov (by simp only [renderShapeToks] at hfl; omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨pA, pRest, rfl, hpA, hpRest⟩ := stripTokenSpans_eq_append pIn (renderShapeToks a (seed + 1)) (.amp :: renderShapeToks b (seed + 2)) (by simpa [List.append_assoc] using hpIn)
      obtain ⟨spOp, pB, rfl, hpB⟩ := stripTokenSpans_eq_cons hpRest
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by simp at hf; omega⟩
      have hflA : (renderShapeToks a (seed + 1)).length * 6 + 6 ≤ f' + 2 := by simp [List.length_append] at hf; omega
      have hflB : (renderShapeToks b (seed + 2)).length * 6 + 6 ≤ f' := by simp [List.length_append] at hf; omega
      obtain ⟨a', c1, ha', herA⟩ := iha (seed + 1) (f' + 2) pA (⟨.amp, spOp⟩ :: (pB ++ ⟨.rparen, spR⟩ :: rem')) c ha hflA hpA
      obtain ⟨b', c2, hb', herB⟩ := ihb (seed + 2) f' pB (⟨.rparen, spR⟩ :: rem') (c1 ||| covBit 27) hb hflB hpB
      refine ⟨.interS (spanJoin a'.span b'.span) a' b', c2, ?_, by simp [ShapeExpr.eraseSpans, herA, herB]⟩
      simp only [List.append_assoc, List.cons_append]
      rw [parseShapeExprF]; simp only [ha', Bind.bind, Except.bind]
      rw [parseShapeLoopF]; simp only [show ¬ (6 < 0) by omega, ↓reduceIte]
      rw [parseShapeExprF]; simp only [hb', Bind.bind, Except.bind]
      rw [parseShapeLoop_stop f' 7 b' (⟨.rparen, spR⟩ :: rem') c2 (by omega) (notShapeCont_rparen _ _)]
      exact parseShapeLoop_stop (f' + 1) 0 _ _ _ (by omega) (notShapeCont_rparen _ _)
  | diffS _ a b iha ihb =>
      intro seed fuel pre rem cov ⟨ha, hb⟩ hfl hst
      have hlen := wrapHostileParens_len_ge seed (renderShapeToks a (seed + 1) ++ [.backslash] ++ renderShapeToks b (seed + 2))
      apply parseShapeAtom_wrap fuel seed (.diffS Span.empty a b) _ pre rem cov (by simp only [renderShapeToks] at hfl; omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨pA, pRest, rfl, hpA, hpRest⟩ := stripTokenSpans_eq_append pIn (renderShapeToks a (seed + 1)) (.backslash :: renderShapeToks b (seed + 2)) (by simpa [List.append_assoc] using hpIn)
      obtain ⟨spOp, pB, rfl, hpB⟩ := stripTokenSpans_eq_cons hpRest
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by simp at hf; omega⟩
      have hflA : (renderShapeToks a (seed + 1)).length * 6 + 6 ≤ f' + 2 := by simp [List.length_append] at hf; omega
      have hflB : (renderShapeToks b (seed + 2)).length * 6 + 6 ≤ f' := by simp [List.length_append] at hf; omega
      obtain ⟨a', c1, ha', herA⟩ := iha (seed + 1) (f' + 2) pA (⟨.backslash, spOp⟩ :: (pB ++ ⟨.rparen, spR⟩ :: rem')) c ha hflA hpA
      obtain ⟨b', c2, hb', herB⟩ := ihb (seed + 2) f' pB (⟨.rparen, spR⟩ :: rem') (c1 ||| covBit 28) hb hflB hpB
      refine ⟨.diffS (spanJoin a'.span b'.span) a' b', c2, ?_, by simp [ShapeExpr.eraseSpans, herA, herB]⟩
      simp only [List.append_assoc, List.cons_append]
      rw [parseShapeExprF]; simp only [ha', Bind.bind, Except.bind]
      rw [parseShapeLoopF]; simp only [show ¬ (6 < 0) by omega, ↓reduceIte]
      rw [parseShapeExprF]; simp only [hb', Bind.bind, Except.bind]
      rw [parseShapeLoop_stop f' 7 b' (⟨.rparen, spR⟩ :: rem') c2 (by omega) (notShapeCont_rparen _ _)]
      exact parseShapeLoop_stop (f' + 1) 0 _ _ _ (by omega) (notShapeCont_rparen _ _)
  | moveS _ a dx dy dz ih =>
      intro seed fuel pre rem cov ha hfl hst
      have hlen := wrapHostileParens_len_ge seed (renderShapeToks a (seed + 1) ++ [.at, .ident "move", .lparen] ++
        renderSignedIntToks dx ++ [.comma] ++ renderSignedIntToks dy ++ [.comma] ++ renderSignedIntToks dz ++ [.rparen])
      apply parseShapeAtom_wrap fuel seed (.moveS Span.empty a dx dy dz) _ pre rem cov (by simp only [renderShapeToks] at hfl; omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨pA, pRest, rfl, hpA, hpRest⟩ := stripTokenSpans_eq_append pIn (renderShapeToks a (seed + 1)) _ (by simpa [List.append_assoc] using hpIn)
      obtain ⟨spAt, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpRest
      obtain ⟨spMv, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spLp, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pDx, p4, rfl, hpDx, h4⟩ := stripTokenSpans_eq_append p3 (renderSignedIntToks dx) _ (by simpa [List.append_assoc] using h3)
      obtain ⟨spC1, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨pDy, p6, rfl, hpDy, h6⟩ := stripTokenSpans_eq_append p5 (renderSignedIntToks dy) _ (by simpa [List.append_assoc] using h5)
      obtain ⟨spC2, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨pDz, p8, rfl, hpDz, h8⟩ := stripTokenSpans_eq_append p7 (renderSignedIntToks dz) [.rparen] h7
      obtain ⟨spRp, pEnd, rfl, hEnd⟩ := stripTokenSpans_eq_cons h8
      have hpNil := stripTokenSpans_eq_nil hEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by simp at hf; omega⟩
      have hflA : (renderShapeToks a (seed + 1)).length * 6 + 6 ≤ f' + 2 := by simp [List.length_append] at hf; omega
      obtain ⟨a', c1, ha', herA⟩ := ih (seed + 1) (f' + 2) pA (⟨.at, spAt⟩ :: ⟨.ident "move", spMv⟩ :: ⟨.lparen, spLp⟩ :: (pDx ++ ⟨.comma, spC1⟩ :: (pDy ++ ⟨.comma, spC2⟩ :: (pDz ++ ⟨.rparen, spRp⟩ :: ⟨.rparen, spR⟩ :: rem')))) c ha hflA hpA
      refine ⟨.moveS (spanJoin a'.span spRp) a' dx dy dz, c1 ||| covBit 29, ?_, by simp [ShapeExpr.eraseSpans, herA]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append]
      rw [parseShapeExprF]; simp only [ha', Bind.bind, Except.bind]
      rw [parseShapeLoopF]; simp only [show ¬ (9 < 0) by omega, ↓reduceIte]
      rw [parseSignedInt_render dx pDx _ c1 hpDx]
      simp only [Bind.bind, Except.bind, expectTok, beq_self_eq_true, ↓reduceIte]
      rw [parseSignedInt_render dy pDy _ c1 hpDy]
      simp only [Bind.bind, Except.bind, expectTok, beq_self_eq_true, ↓reduceIte]
      rw [parseSignedInt_render dz pDz _ c1 hpDz]
      simp only [Bind.bind, Except.bind, expectClose, beq_self_eq_true, ↓reduceIte]
      exact parseShapeLoop_stop (f' + 1) 0 _ _ _ (by omega) (notShapeCont_rparen _ _)
  | rotorS _ a rx ry rz rw' ih =>
      intro seed fuel pre rem cov ha hfl hst
      have hlen := wrapHostileParens_len_ge seed (renderShapeToks a (seed + 1) ++ [.at, .ident "rotor", .lparen] ++
        renderSignedIntToks rx ++ [.comma] ++ renderSignedIntToks ry ++ [.comma] ++
        renderSignedIntToks rz ++ [.comma] ++ renderSignedIntToks rw' ++ [.rparen])
      apply parseShapeAtom_wrap fuel seed (.rotorS Span.empty a rx ry rz rw') _ pre rem cov (by simp only [renderShapeToks] at hfl; omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨pA, pRest, rfl, hpA, hpRest⟩ := stripTokenSpans_eq_append pIn (renderShapeToks a (seed + 1)) _ (by simpa [List.append_assoc] using hpIn)
      obtain ⟨spAt, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpRest
      obtain ⟨spRt, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spLp, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pRx, p4, rfl, hpRx, h4⟩ := stripTokenSpans_eq_append p3 (renderSignedIntToks rx) _ (by simpa [List.append_assoc] using h3)
      obtain ⟨spC1, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨pRy, p6, rfl, hpRy, h6⟩ := stripTokenSpans_eq_append p5 (renderSignedIntToks ry) _ (by simpa [List.append_assoc] using h5)
      obtain ⟨spC2, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨pRz, p8, rfl, hpRz, h8⟩ := stripTokenSpans_eq_append p7 (renderSignedIntToks rz) _ (by simpa [List.append_assoc] using h7)
      obtain ⟨spC3, p9, rfl, h9⟩ := stripTokenSpans_eq_cons h8
      obtain ⟨pRw, p10, rfl, hpRw, h10⟩ := stripTokenSpans_eq_append p9 (renderSignedIntToks rw') [.rparen] h9
      obtain ⟨spRp, pEnd, rfl, hEnd⟩ := stripTokenSpans_eq_cons h10
      have hpNil := stripTokenSpans_eq_nil hEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by simp at hf; omega⟩
      have hflA : (renderShapeToks a (seed + 1)).length * 6 + 6 ≤ f' + 2 := by simp [List.length_append] at hf; omega
      obtain ⟨a', c1, ha', herA⟩ := ih (seed + 1) (f' + 2) pA (⟨.at, spAt⟩ :: ⟨.ident "rotor", spRt⟩ :: ⟨.lparen, spLp⟩ :: (pRx ++ ⟨.comma, spC1⟩ :: (pRy ++ ⟨.comma, spC2⟩ :: (pRz ++ ⟨.comma, spC3⟩ :: (pRw ++ ⟨.rparen, spRp⟩ :: ⟨.rparen, spR⟩ :: rem'))))) c ha hflA hpA
      refine ⟨.rotorS (spanJoin a'.span spRp) a' rx ry rz rw', c1 ||| covBit 29, ?_, by simp [ShapeExpr.eraseSpans, herA]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append]
      rw [parseShapeExprF]; simp only [ha', Bind.bind, Except.bind]
      rw [parseShapeLoopF]; simp only [show ¬ (9 < 0) by omega, ↓reduceIte]
      rw [parseSignedInt_render rx pRx _ c1 hpRx]
      simp only [Bind.bind, Except.bind, expectTok, beq_self_eq_true, ↓reduceIte]
      rw [parseSignedInt_render ry pRy _ c1 hpRy]
      simp only [Bind.bind, Except.bind, expectTok, beq_self_eq_true, ↓reduceIte]
      rw [parseSignedInt_render rz pRz _ c1 hpRz]
      simp only [Bind.bind, Except.bind, expectTok, beq_self_eq_true, ↓reduceIte]
      rw [parseSignedInt_render rw' pRw _ c1 hpRw]
      simp only [Bind.bind, Except.bind, expectClose, beq_self_eq_true, ↓reduceIte]
      exact parseShapeLoop_stop (f' + 1) 0 _ _ _ (by omega) (notShapeCont_rparen _ _)
  | repS _ a rx ry rz ih =>
      intro seed fuel pre rem cov ha hfl hst
      have hlen := wrapHostileParens_len_ge seed (renderShapeToks a (seed + 1) ++
        [.at, .ident "rep", .lparen, .num rx, .comma, .num ry, .comma, .num rz, .rparen])
      apply parseShapeAtom_wrap fuel seed (.repS Span.empty a rx ry rz) _ pre rem cov (by simp only [renderShapeToks] at hfl; omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨pA, pRest, rfl, hpA, hpRest⟩ := stripTokenSpans_eq_append pIn (renderShapeToks a (seed + 1)) _ (by simpa [List.append_assoc] using hpIn)
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpRest
      obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨sp5, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨sp6, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨sp7, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨sp8, p8, rfl, h8⟩ := stripTokenSpans_eq_cons h7
      obtain ⟨sp9, p9, rfl, h9⟩ := stripTokenSpans_eq_cons h8
      have hpNil := stripTokenSpans_eq_nil h9; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by simp at hf; omega⟩
      have hflA : (renderShapeToks a (seed + 1)).length * 6 + 6 ≤ f' + 2 := by simp [List.length_append] at hf; omega
      obtain ⟨a', c1, ha', herA⟩ := ih (seed + 1) (f' + 2) pA (⟨.at, sp1⟩ :: ⟨.ident "rep", sp2⟩ :: ⟨.lparen, sp3⟩ :: ⟨.num rx, sp4⟩ :: ⟨.comma, sp5⟩ :: ⟨.num ry, sp6⟩ :: ⟨.comma, sp7⟩ :: ⟨.num rz, sp8⟩ :: ⟨.rparen, sp9⟩ :: ⟨.rparen, spR⟩ :: rem') c ha hflA hpA
      refine ⟨.repS (spanJoin a'.span sp9) a' rx ry rz, c1 ||| covBit 30, ?_, by simp [ShapeExpr.eraseSpans, herA]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append]
      rw [parseShapeExprF]; simp only [ha', Bind.bind, Except.bind]
      rw [parseShapeLoopF]; simp only [show ¬ (9 < 0) by omega, ↓reduceIte, Bind.bind, Except.bind, expectClose, beq_self_eq_true]
      exact parseShapeLoop_stop (f' + 1) 0 _ _ _ (by omega) (notShapeCont_rparen _ _)

private theorem parseShapeExprF_render (s : ShapeExpr) (seed fuel minPrec : Nat)
    (pre rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hwf : shapeExprWF s) (hrem : notShapeCont rem)
    (hfl : (renderShapeToks s seed).length * 6 + 7 ≤ fuel)
    (hst : stripTokenSpans pre = renderShapeToks s seed) :
    ∃ s' c', parseShapeExprF fuel minPrec (pre ++ rem) cov = .ok (s', rem, c') ∧
      s'.eraseSpans = s.eraseSpans := by
  obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
  obtain ⟨s', c', ha, her⟩ := parseShapeAtomF_render s seed f pre rem cov hwf (by omega) hst
  refine ⟨s', c', ?_, her⟩
  rw [parseShapeExprF]; simp only [ha, Bind.bind, Except.bind]
  exact parseShapeLoop_stop f minPrec s' rem c' (by omega) hrem

private theorem parsePostfix_stop (fuel : Nat) (e : DeclExpr)
    (rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hfl : 1 ≤ fuel) (hnd : notDotHead rem) :
    parsePostfixF fuel e rem cov = .ok (e, rem, cov) := by
  obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
  cases rem with
  | nil => rfl
  | cons r0 rs =>
      cases r0 with | mk rv rsp =>
        cases rv with
        | dot => exact False.elim hnd
        | _ => rfl

private theorem parsePrattLoop_stop (fuel minPrec : Nat) (na : Bool) (e : DeclExpr)
    (rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hfl : 1 ≤ fuel) (hrem : notExprCont rem) :
    parsePrattLoopF fuel minPrec na e rem cov = .ok (e, rem, cov) := by
  obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
  cases rem with
  | nil => rfl
  | cons r0 rs =>
      cases r0 with | mk rv rsp =>
        rw [parsePrattLoopF]; simp only [hrem.2]

private theorem parseDeclAtom_wrap (fuel seed : Nat) (e : DeclExpr)
    (inner : List DeclToken) (pre rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hfl : 4 ≤ fuel)
    (hst : stripTokenSpans pre = wrapHostileParens seed inner)
    (hinner : ∀ f pIn spR rem' c, fuel - 4 ≤ f → stripTokenSpans pIn = inner →
      ∃ e' c', parseDeclExprF f 0 (pIn ++ ⟨.rparen, spR⟩ :: rem') c = .ok (e', ⟨.rparen, spR⟩ :: rem', c') ∧
        e'.eraseSpans = e.eraseSpans) :
    ∃ e' c', parseDeclAtomF fuel (pre ++ rem) cov = parsePostfixF (fuel - 1) e' rem c' ∧
      e'.eraseSpans = e.eraseSpans := by
  simp only [wrapHostileParens] at hst
  split at hst
  · obtain ⟨spL, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
    obtain ⟨pIn, pR, rfl, hpIn, hpR⟩ := stripTokenSpans_eq_append p1 inner [.rparen] h1
    obtain ⟨spR, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons hpR
    have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 2 := ⟨fuel - 2, by omega⟩
    obtain ⟨e', c', he', her⟩ := hinner (f + 1) pIn spR rem cov (by omega) hpIn
    refine ⟨e', c', ?_, her⟩
    have hsub : f + 2 - 1 = f + 1 := by omega
    rw [hsub]
    simp only [List.cons_append, List.append_assoc, List.nil_append]
    rw [parseDeclAtomF]; simp only [he', Bind.bind, Except.bind, expectClose_self]
  · obtain ⟨spL1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
    obtain ⟨spL2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
    obtain ⟨pIn, pR, rfl, hpIn, hpR⟩ := stripTokenSpans_eq_append p2 inner [.rparen, .rparen] h2
    obtain ⟨spR1, pR2, rfl, hpR2⟩ := stripTokenSpans_eq_cons hpR
    obtain ⟨spR2, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons hpR2
    have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 4 := ⟨fuel - 4, by omega⟩
    obtain ⟨e', c', he', her⟩ := hinner (f + 1) pIn spR1 (⟨.rparen, spR2⟩ :: rem) cov (by omega) hpIn
    refine ⟨e', c', ?_, her⟩
    have hsub : f + 4 - 1 = f + 3 := by omega
    rw [hsub]
    simp only [List.cons_append, List.append_assoc, List.nil_append]
    rw [parseDeclAtomF]; simp only []
    rw [parseDeclExprF]; simp only []
    rw [parseDeclAtomF]; simp only [he', Bind.bind, Except.bind, expectClose_self]
    rw [parsePostfix_stop (f + 1) e' (⟨.rparen, spR2⟩ :: rem) c' (by omega) trivial]
    dsimp only
    rw [parsePrattLoop_stop (f + 2) 0 false e' (⟨.rparen, spR2⟩ :: rem) c' (by omega) (notExprCont_rparen _ _)]
    simp only [expectClose_self]

private theorem tokToBinOp_render (op : DeclBinOp) : tokToBinOp (renderBinOpTok op) = some (op, 48) := by
  cases op <;> rfl

private theorem parseSoacOp_render (op : SoacOp) (sp : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64) :
    parseSoacOp (⟨renderSoacOpTok op, sp⟩ :: rem) cov = .ok (op, rem, cov) := by
  cases op <;> rfl

private theorem parseShearOp_render (op : ShearOp) (sp : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64) :
    parseShearOp (⟨renderShearOpTok op, sp⟩ :: rem) cov = .ok (op, rem, cov) := by
  cases op <;> rfl

private theorem wrapHostileParens_head_lparen (seed : Nat) (inner : List DeclToken) :
    ∃ tail, wrapHostileParens seed inner = .lparen :: tail := by
  simp only [wrapHostileParens]; split
  · exact ⟨inner ++ [.rparen], rfl⟩
  · exact ⟨.lparen :: inner ++ [.rparen, .rparen], rfl⟩

private theorem renderExprToks_head_lparen (e : DeclExpr) (seed : Nat) :
    ∃ tail, renderExprToks e seed = .lparen :: tail := by
  cases e with
  | boolLit _ b => cases b <;> exact wrapHostileParens_head_lparen _ _
  | _ => exact wrapHostileParens_head_lparen _ _

private theorem parseDeclAtomF_userIdent_var (f : Nat) (s : String) (sp0 spR : Span)
    (rem : List (Spanned DeclToken)) (cov : BitVec 64) (hs : validUserIdent s = true) (hf : 1 ≤ f) :
    parseDeclAtomF (f + 1) (⟨.ident s, sp0⟩ :: ⟨.rparen, spR⟩ :: rem) cov =
      .ok (.var sp0 s, ⟨.rparen, spR⟩ :: rem, cov) := by
  have h1 : s ≠ "true" := validUserIdent_ne_kw hs (by decide)
  have h2 : s ≠ "false" := validUserIdent_ne_kw hs (by decide)
  have h3 : s ≠ "prev" := validUserIdent_ne_kw hs (by decide)
  have h4 : s ≠ "hold" := validUserIdent_ne_kw hs (by decide)
  have h5 : s ≠ "vec3" := validUserIdent_ne_kw hs (by decide)
  have h6 : s ≠ "let" := validUserIdent_ne_kw hs (by decide)
  have h7 : s ≠ "if" := validUserIdent_ne_kw hs (by decide)
  have h8 : s ≠ "match" := validUserIdent_ne_kw hs (by decide)
  have h9 : s ≠ "repeat" := validUserIdent_ne_kw hs (by decide)
  have h10 : s ≠ "fold" := validUserIdent_ne_kw hs (by decide)
  have h11 : s ≠ "for" := validUserIdent_ne_kw hs (by decide)
  have h12 : s ≠ "map" := validUserIdent_ne_kw hs (by decide)
  have h13 : s ≠ "reduce" := validUserIdent_ne_kw hs (by decide)
  have h14 : s ≠ "scan" := validUserIdent_ne_kw hs (by decide)
  have h15 : s ≠ "scatter" := validUserIdent_ne_kw hs (by decide)
  conv => lhs; unfold parseDeclAtomF
  simp only [h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, hs, ↓reduceIte]
  exact parsePostfix_stop f _ _ cov hf trivial

private theorem parseDeclAtomF_userIdent_call (f : Nat) (s : String) (sp0 lSp : Span)
    (rest : List (Spanned DeclToken)) (cov : BitVec 64) (hs : validUserIdent s = true ∨ s = "max") :
    parseDeclAtomF (f + 1) (⟨.ident s, sp0⟩ :: ⟨.lparen, lSp⟩ :: rest) cov =
      (do
        let (args, r1, c1) ← parseExprArgsF f lSp rest cov
        let (rSp, r2) ← expectClose lSp .rparen ")" r1
        parsePostfixF f (.call (spanJoin sp0 rSp) s args) r2 c1) := by
  rcases hs with hs | rfl
  case inr => rfl
  have h1 : s ≠ "true" := validUserIdent_ne_kw hs (by decide)
  have h2 : s ≠ "false" := validUserIdent_ne_kw hs (by decide)
  have h3 : s ≠ "prev" := validUserIdent_ne_kw hs (by decide)
  have h4 : s ≠ "hold" := validUserIdent_ne_kw hs (by decide)
  have h5 : s ≠ "vec3" := validUserIdent_ne_kw hs (by decide)
  have h6 : s ≠ "let" := validUserIdent_ne_kw hs (by decide)
  have h7 : s ≠ "if" := validUserIdent_ne_kw hs (by decide)
  have h8 : s ≠ "match" := validUserIdent_ne_kw hs (by decide)
  have h9 : s ≠ "repeat" := validUserIdent_ne_kw hs (by decide)
  have h10 : s ≠ "fold" := validUserIdent_ne_kw hs (by decide)
  have h11 : s ≠ "for" := validUserIdent_ne_kw hs (by decide)
  have h12 : s ≠ "map" := validUserIdent_ne_kw hs (by decide)
  have h13 : s ≠ "reduce" := validUserIdent_ne_kw hs (by decide)
  have h14 : s ≠ "scan" := validUserIdent_ne_kw hs (by decide)
  have h15 : s ≠ "scatter" := validUserIdent_ne_kw hs (by decide)
  conv => lhs; unfold parseDeclAtomF
  simp only [h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, hs, Bool.true_or, ↓reduceIte]

private theorem parseDeclAtomF_userIdent_slice (f : Nat) (s fld : String) (sp0 sp1 sp2 sp3 sp4 spF spR : Span)
    (rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hs : validUserIdent s = true) (hfld : validUserIdent fld = true) (hf : 1 ≤ f) :
    parseDeclAtomF (f + 1) (⟨.ident s, sp0⟩ :: ⟨.lbracket, sp1⟩ :: ⟨.star, sp2⟩ ::
        ⟨.rbracket, sp3⟩ :: ⟨.dot, sp4⟩ :: ⟨.ident fld, spF⟩ :: ⟨.rparen, spR⟩ :: rem) cov =
      .ok (.sliceAll (spanJoin sp0 spF) s fld, ⟨.rparen, spR⟩ :: rem, cov) := by
  have h1 : s ≠ "true" := validUserIdent_ne_kw hs (by decide)
  have h2 : s ≠ "false" := validUserIdent_ne_kw hs (by decide)
  have h3 : s ≠ "prev" := validUserIdent_ne_kw hs (by decide)
  have h4 : s ≠ "hold" := validUserIdent_ne_kw hs (by decide)
  have h5 : s ≠ "vec3" := validUserIdent_ne_kw hs (by decide)
  have h6 : s ≠ "let" := validUserIdent_ne_kw hs (by decide)
  have h7 : s ≠ "if" := validUserIdent_ne_kw hs (by decide)
  have h8 : s ≠ "match" := validUserIdent_ne_kw hs (by decide)
  have h9 : s ≠ "repeat" := validUserIdent_ne_kw hs (by decide)
  have h10 : s ≠ "fold" := validUserIdent_ne_kw hs (by decide)
  have h11 : s ≠ "for" := validUserIdent_ne_kw hs (by decide)
  have h12 : s ≠ "map" := validUserIdent_ne_kw hs (by decide)
  have h13 : s ≠ "reduce" := validUserIdent_ne_kw hs (by decide)
  have h14 : s ≠ "scan" := validUserIdent_ne_kw hs (by decide)
  have h15 : s ≠ "scatter" := validUserIdent_ne_kw hs (by decide)
  conv => lhs; unfold parseDeclAtomF
  simp only [h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15,
    hs, hfld, Bool.and_self, ↓reduceIte]
  exact parsePostfix_stop f _ _ cov hf trivial

private theorem parseDeclAtomF_userIdent_lbracket_lparen (f : Nat) (s : String) (sp0 lSp spLP : Span)
    (rest : List (Spanned DeclToken)) (cov : BitVec 64) (hs : validUserIdent s = true) :
    parseDeclAtomF (f + 1) (⟨.ident s, sp0⟩ :: ⟨.lbracket, lSp⟩ :: ⟨.lparen, spLP⟩ :: rest) cov =
      (do
        let (idx1, r1, c1) ← parseDeclExprF f 0 (⟨.lparen, spLP⟩ :: rest) cov
        match r1 with
        | ⟨.comma, _⟩ :: r1' => do
            let (idx2, r2, c2) ← parseDeclExprF f 0 r1' c1
            let (rSp, r3) ← expectClose lSp .rbracket "]" r2
            match r3 with
            | ⟨.dot, _⟩ :: ⟨.ident fld, fSp⟩ :: r4 =>
                if validUserIdent fld then
                  parsePostfixF f (.entityField2 (spanJoin sp0 fSp) s idx1 idx2 fld) r4 c2
                else CheckM.fail "E1002" fSp s!"invalid field name `{fld}`"
            | _ => parsePostfixF f (.indexGet2 (spanJoin sp0 rSp) s idx1 idx2) r3 c2
        | _ => do
            let (rSp, r2) ← expectClose lSp .rbracket "]" r1
            match r2 with
            | ⟨.dot, _⟩ :: ⟨.ident fld, fSp⟩ :: r3 =>
                if validUserIdent fld then
                  parsePostfixF f (.entityField (spanJoin sp0 fSp) s idx1 fld) r3 c1
                else CheckM.fail "E1002" fSp s!"invalid field name `{fld}`"
            | _ => parsePostfixF f (.indexGet (spanJoin sp0 rSp) s idx1) r2 c1) := by
  have h1 : s ≠ "true" := validUserIdent_ne_kw hs (by decide)
  have h2 : s ≠ "false" := validUserIdent_ne_kw hs (by decide)
  have h3 : s ≠ "prev" := validUserIdent_ne_kw hs (by decide)
  have h4 : s ≠ "hold" := validUserIdent_ne_kw hs (by decide)
  have h5 : s ≠ "vec3" := validUserIdent_ne_kw hs (by decide)
  have h6 : s ≠ "let" := validUserIdent_ne_kw hs (by decide)
  have h7 : s ≠ "if" := validUserIdent_ne_kw hs (by decide)
  have h8 : s ≠ "match" := validUserIdent_ne_kw hs (by decide)
  have h9 : s ≠ "repeat" := validUserIdent_ne_kw hs (by decide)
  have h10 : s ≠ "fold" := validUserIdent_ne_kw hs (by decide)
  have h11 : s ≠ "for" := validUserIdent_ne_kw hs (by decide)
  have h12 : s ≠ "map" := validUserIdent_ne_kw hs (by decide)
  have h13 : s ≠ "reduce" := validUserIdent_ne_kw hs (by decide)
  have h14 : s ≠ "scan" := validUserIdent_ne_kw hs (by decide)
  have h15 : s ≠ "scatter" := validUserIdent_ne_kw hs (by decide)
  conv => lhs; unfold parseDeclAtomF
  simp only [h1, h2, h3, h4, h5, h6, h7, h8, h9, h10, h11, h12, h13, h14, h15, hs, ↓reduceIte]
  rfl

private theorem notExprCont_semi (sp : Span) (rs : List (Spanned DeclToken)) :
    notExprCont (⟨.semi, sp⟩ :: rs) := ⟨DeclToken.noConfusion, rfl⟩

private theorem notExprCont_comma (sp : Span) (rs : List (Spanned DeclToken)) :
    notExprCont (⟨.comma, sp⟩ :: rs) := ⟨DeclToken.noConfusion, rfl⟩

private theorem notExprCont_rbracket (sp : Span) (rs : List (Spanned DeclToken)) :
    notExprCont (⟨.rbracket, sp⟩ :: rs) := ⟨DeclToken.noConfusion, rfl⟩

private theorem notExprCont_rbrace (sp : Span) (rs : List (Spanned DeclToken)) :
    notExprCont (⟨.rbrace, sp⟩ :: rs) := ⟨DeclToken.noConfusion, rfl⟩

private theorem notExprCont_lbrace (sp : Span) (rs : List (Spanned DeclToken)) :
    notExprCont (⟨.lbrace, sp⟩ :: rs) := ⟨DeclToken.noConfusion, rfl⟩

set_option maxHeartbeats 600000 in
mutual
private theorem parseDeclExprF_render_core (e : DeclExpr) (seed fuel minPrec : Nat)
    (pre rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hwf : declExprWF e) (hrem : notExprCont rem)
    (hfl : (renderExprToks e seed).length * 7 + 17 ≤ fuel)
    (hst : stripTokenSpans pre = renderExprToks e seed) :
    ∃ e' cov', parseDeclExprF fuel minPrec (pre ++ rem) cov = .ok (e', rem, cov') ∧
      e'.eraseSpans = e.eraseSpans := by
  obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
  have hnd : notDotHead rem := by
    cases rem with
    | nil => trivial
    | cons r0 rs =>
        cases r0 with | mk rv rsp =>
          cases rv with
          | dot => exact False.elim (hrem.1 rfl)
          | _ => trivial
  obtain ⟨e', c', ha, her⟩ := parseDeclAtomF_render e seed f pre rem cov hwf (by omega) hst
  refine ⟨e', c', ?_, her⟩
  rw [parseDeclExprF]; simp only [ha]
  rw [parsePostfix_stop (f - 1) e' rem c' (by omega) hnd]
  exact parsePrattLoop_stop f minPrec false e' rem c' (by omega) hrem
termination_by sizeOf e * 4 + 1

private theorem parseDeclAtomF_render : ∀ (e : DeclExpr) (seed fuel : Nat)
    (pre rem : List (Spanned DeclToken)) (cov : BitVec 64),
    declExprWF e →
    (renderExprToks e seed).length * 7 + 16 ≤ fuel →
    stripTokenSpans pre = renderExprToks e seed →
    ∃ e' cov', parseDeclAtomF fuel (pre ++ rem) cov = parsePostfixF (fuel - 1) e' rem cov' ∧
      e'.eraseSpans = e.eraseSpans
  | .lit _ n, seed, fuel, pre, rem, cov, _, hfl, hst => by
      apply parseDeclAtom_wrap fuel seed (.lit Span.empty n) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 2 := ⟨f - 2, by omega⟩
      refine ⟨.lit sp1 n, c, ?_, rfl⟩
      simp only [List.cons_append, List.nil_append]
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]
      exact parsePrattLoop_stop (f' + 1) 0 false _ _ c (by omega) (notExprCont_rparen _ _)
  | .boolLit _ b, seed, fuel, pre, rem, cov, _, hfl, hst => by
      cases b
      · apply parseDeclAtom_wrap fuel seed (.boolLit Span.empty false) _ pre rem cov (by omega) hst
        intro f pIn spR rem' c hf hpIn
        obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
        have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
        obtain ⟨f', rfl⟩ : ∃ f', f = f' + 2 := ⟨f - 2, by omega⟩
        refine ⟨.boolLit sp1 false, c, ?_, rfl⟩
        simp only [List.cons_append, List.nil_append]
        rw [parseDeclExprF]; simp only []
        rw [parseDeclAtomF]
        exact parsePrattLoop_stop (f' + 1) 0 false _ _ c (by omega) (notExprCont_rparen _ _)
      · apply parseDeclAtom_wrap fuel seed (.boolLit Span.empty true) _ pre rem cov (by omega) hst
        intro f pIn spR rem' c hf hpIn
        obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
        have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
        obtain ⟨f', rfl⟩ : ∃ f', f = f' + 2 := ⟨f - 2, by omega⟩
        refine ⟨.boolLit sp1 true, c, ?_, rfl⟩
        simp only [List.cons_append, List.nil_append]
        rw [parseDeclExprF]; simp only []
        rw [parseDeclAtomF]
        exact parsePrattLoop_stop (f' + 1) 0 false _ _ c (by omega) (notExprCont_rparen _ _)
  | .strLit _ s, seed, fuel, pre, rem, cov, _, hfl, hst => by
      apply parseDeclAtom_wrap fuel seed (.strLit Span.empty s) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 2 := ⟨f - 2, by omega⟩
      refine ⟨.strLit sp1 s, c, ?_, rfl⟩
      simp only [List.cons_append, List.nil_append]
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]
      exact parsePrattLoop_stop (f' + 1) 0 false _ _ c (by omega) (notExprCont_rparen _ _)
  | .var _ x, seed, fuel, pre, rem, cov, hwf, hfl, hst => by
      apply parseDeclAtom_wrap fuel seed (.var Span.empty x) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      refine ⟨.var sp1 x, c, ?_, rfl⟩
      simp only [List.cons_append, List.nil_append]
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF_userIdent_var (f' + 1) x sp1 spR rem' c hwf (by omega)]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ c (by omega) (notExprCont_rparen _ _)
  | .unop _ op a, seed, fuel, pre, rem, cov, hwf, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed (renderUnOpTok op :: renderExprToks a (seed + 1))
      apply parseDeclAtom_wrap fuel seed (.unop Span.empty op a) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨spOp, pA, rfl, hpA⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflA : (renderExprToks a (seed + 1)).length * 7 + 17 ≤ f' + 1 := by
        simp only [renderExprToks] at hfl; simp only [List.length_cons] at hlen; omega
      obtain ⟨a', ca, hexpr, hae⟩ := parseDeclExprF_render_core a (seed + 1) (f' + 1) declPrefixPrec pA (⟨.rparen, spR⟩ :: rem') (c ||| covBit 49) hwf (notExprCont_rparen _ _) hflA hpA
      refine ⟨.unop (spanJoin spOp a'.span) op a', ca, ?_, by simp [DeclExpr.eraseSpans, hae]⟩
      simp only [List.cons_append]
      rw [parseDeclExprF]; simp only []
      cases op <;> (
        simp only [renderUnOpTok]
        rw [parseDeclAtomF]; simp only [hexpr, Bind.bind, Except.bind]
        exact parsePrattLoop_stop (f' + 2) 0 false _ _ ca (by omega) (notExprCont_rparen _ _))
  | .binop _ op a b, seed, fuel, pre, rem, cov, ⟨ha, hb⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed (renderExprToks a (seed + 1) ++ [renderBinOpTok op] ++ renderExprToks b (seed + 2))
      apply parseDeclAtom_wrap fuel seed (.binop Span.empty op a b) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨pA, pRest, rfl, hpA, hpRest⟩ := stripTokenSpans_eq_append pIn (renderExprToks a (seed + 1)) (renderBinOpTok op :: renderExprToks b (seed + 2)) (by simpa [List.append_assoc] using hpIn)
      obtain ⟨spOp, pB, rfl, hpB⟩ := stripTokenSpans_eq_cons hpRest
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflA : (renderExprToks a (seed + 1)).length * 7 + 16 ≤ f' + 2 := by
        simp only [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflB : (renderExprToks b (seed + 2)).length * 7 + 17 ≤ f' + 1 := by
        simp only [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hndOp : notDotHead (⟨renderBinOpTok op, spOp⟩ :: (pB ++ ⟨.rparen, spR⟩ :: rem')) := by cases op <;> trivial
      obtain ⟨a', ca, ha', hae⟩ := parseDeclAtomF_render a (seed + 1) (f' + 2) pA (⟨renderBinOpTok op, spOp⟩ :: (pB ++ ⟨.rparen, spR⟩ :: rem')) c ha hflA hpA
      obtain ⟨b', cb, hexprB, hbe⟩ := parseDeclExprF_render_core b (seed + 2) (f' + 1) (op.prec + 1) pB (⟨.rparen, spR⟩ :: rem') (ca ||| covBit 48) hb (notExprCont_rparen _ _) hflB hpB
      refine ⟨.binop (spanJoin a'.span b'.span) op a' b', cb, ?_, by simp [DeclExpr.eraseSpans, hae, hbe]⟩
      simp only [List.append_assoc, List.cons_append] at ha' ⊢
      rw [parseDeclExprF]; simp only [ha']
      have hsub : f' + 2 - 1 = f' + 1 := by omega
      rw [hsub, parsePostfix_stop (f' + 1) a' _ ca (by omega) hndOp]
      simp only [Bind.bind, Except.bind]
      rw [parsePrattLoopF]; simp only [tokToBinOp_render, Nat.not_lt_zero, Bool.and_false, Bool.false_eq_true, ↓reduceIte, hexprB, Bind.bind, Except.bind]
      exact parsePrattLoop_stop (f' + 1) 0 _ _ _ cb (by omega) (notExprCont_rparen _ _)
  | .vec3Lit _ x y z, seed, fuel, pre, rem, cov, ⟨hx, hy, hz⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "vec3", .lparen] ++ renderExprToks x (seed + 1) ++ [.comma] ++ renderExprToks y (seed + 2) ++ [.comma] ++ renderExprToks z (seed + 3) ++ [.rparen])
      apply parseDeclAtom_wrap fuel seed (.vec3Lit Span.empty x y z) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pX, p3, rfl, hpX, h3⟩ := stripTokenSpans_eq_append p2 (renderExprToks x (seed + 1)) (.comma :: renderExprToks y (seed + 2) ++ [.comma] ++ renderExprToks z (seed + 3) ++ [.rparen]) (by simpa [List.append_assoc] using h2)
      obtain ⟨spC1, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨pY, p5, rfl, hpY, h5⟩ := stripTokenSpans_eq_append p4 (renderExprToks y (seed + 2)) (.comma :: renderExprToks z (seed + 3) ++ [.rparen]) (by simpa [List.append_assoc] using h4)
      obtain ⟨spC2, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨pZ, p7, rfl, hpZ, h7⟩ := stripTokenSpans_eq_append p6 (renderExprToks z (seed + 3)) [.rparen] (by simpa [List.append_assoc] using h6)
      obtain ⟨spRP, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h7
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflX : (renderExprToks x (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflY : (renderExprToks y (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflZ : (renderExprToks z (seed + 3)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨x', cx, hexX, hxe⟩ := parseDeclExprF_render_core x (seed + 1) (f' + 1) 0 pX (⟨.comma, spC1⟩ :: pY ++ ⟨.comma, spC2⟩ :: pZ ++ ⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') c hx (notExprCont_comma _ _) hflX hpX
      obtain ⟨y', cy, hexY, hye⟩ := parseDeclExprF_render_core y (seed + 2) (f' + 1) 0 pY (⟨.comma, spC2⟩ :: pZ ++ ⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') cx hy (notExprCont_comma _ _) hflY hpY
      obtain ⟨z', cz, hexZ, hze⟩ := parseDeclExprF_render_core z (seed + 3) (f' + 1) 0 pZ (⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') cy hz (notExprCont_rparen _ _) hflZ hpZ
      refine ⟨.vec3Lit (spanJoin sp0 spRP) x' y' z', cz ||| covBit 50, ?_, by simp [DeclExpr.eraseSpans, hxe, hye, hze]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hexX hexY hexZ ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [hexX, hexY, hexZ, Bind.bind, Except.bind, expectTok_self, expectClose_self]
      rw [parsePostfix_stop (f' + 1) _ (⟨.rparen, spR⟩ :: rem') _ (by omega) trivial]
      dsimp only
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .fieldGet _ e fld, seed, fuel, pre, rem, cov, ⟨he, hfld⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed (renderExprToks e (seed + 1) ++ [.dot, .ident fld])
      apply parseDeclAtom_wrap fuel seed (.fieldGet Span.empty e fld) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨pE, pDot, rfl, hpE, hpDot⟩ := stripTokenSpans_eq_append pIn (renderExprToks e (seed + 1)) [.dot, .ident fld] hpIn
      obtain ⟨spD, pF, rfl, hpF⟩ := stripTokenSpans_eq_cons hpDot
      obtain ⟨spF, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons hpF
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflE : (renderExprToks e (seed + 1)).length * 7 + 16 ≤ f' + 2 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨e', ce, he', hee⟩ := parseDeclAtomF_render e (seed + 1) (f' + 2) pE (⟨.dot, spD⟩ :: ⟨.ident fld, spF⟩ :: ⟨.rparen, spR⟩ :: rem') c he hflE hpE
      refine ⟨.fieldGet (spanJoin e'.span spF) e' fld, ce, ?_, by simp [DeclExpr.eraseSpans, hee]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at he' ⊢
      rw [parseDeclExprF]; simp only [he']
      have hsub : f' + 2 - 1 = f' + 1 := by omega
      rw [hsub]
      conv => lhs; arg 1; unfold parsePostfixF
      simp only [hfld, ↓reduceIte]
      rw [parsePostfix_stop f' _ (⟨.rparen, spR⟩ :: rem') ce (by omega) trivial]
      simp only [Bind.bind, Except.bind]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ ce (by omega) (notExprCont_rparen _ _)
  | .call _ fn args, seed, fuel, pre, rem, cov, ⟨hfn, hargs⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident fn, .lparen] ++ renderExprArgsToks args (seed + 1) ++ [.rparen])
      apply parseDeclAtom_wrap fuel seed (.call Span.empty fn args) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pArgs, p3, rfl, hpArgs, h3⟩ := stripTokenSpans_eq_append p2 (renderExprArgsToks args (seed + 1)) [.rparen] (by simpa [List.append_assoc] using h2)
      obtain ⟨spRP, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h3
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflA : (renderExprArgsToks args (seed + 1)).length * 7 + 20 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨args', ca, ha', hae⟩ := parseExprArgsF_render args (seed + 1) (f' + 1) spLP pArgs (⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') c hargs spRP ⟨⟨.rparen, spR⟩ :: rem', rfl⟩ hflA hpArgs
      refine ⟨.call (spanJoin sp0 spRP) fn args', ca, ?_, by rw [DeclExpr.eraseSpans, DeclExpr.eraseSpans, hae]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at ha' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF_userIdent_call (f' + 1) fn sp0 spLP _ c hfn]
      simp only [ha', Bind.bind, Except.bind, expectClose_self]
      rw [parsePostfix_stop (f' + 1) _ (⟨.rparen, spR⟩ :: rem') ca (by omega) trivial]
      dsimp only
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ ca (by omega) (notExprCont_rparen _ _)
  | .indexGet _ arr idx, seed, fuel, pre, rem, cov, ⟨harr, hidx⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident arr, .lbracket] ++ renderExprToks idx (seed + 1) ++ [.rbracket])
      apply parseDeclAtom_wrap fuel seed (.indexGet Span.empty arr idx) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLB, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pI, p3, rfl, hpI, h3⟩ := stripTokenSpans_eq_append p2 (renderExprToks idx (seed + 1)) [.rbracket] (by simpa [List.append_assoc] using h2)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h3
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨tailI, hheadI⟩ := renderExprToks_head_lparen idx (seed + 1)
      obtain ⟨spLP, pItail, rfl, _⟩ := stripTokenSpans_eq_cons (hheadI ▸ hpI)
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflI : (renderExprToks idx (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨idx', ci, hi', hie⟩ := parseDeclExprF_render_core idx (seed + 1) (f' + 1) 0 (⟨.lparen, spLP⟩ :: pItail) (⟨.rbracket, spRB⟩ :: ⟨.rparen, spR⟩ :: rem') c hidx (notExprCont_rbracket _ _) hflI hpI
      refine ⟨.indexGet (spanJoin sp0 spRB) arr idx', ci, ?_, by simp [DeclExpr.eraseSpans, hie]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF_userIdent_lbracket_lparen (f' + 1) arr sp0 spLB spLP _ c harr]
      simp only [hi', Bind.bind, Except.bind, expectClose_self]
      rw [parsePostfix_stop (f' + 1) _ (⟨.rparen, spR⟩ :: rem') ci (by omega) trivial]
      dsimp only
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ ci (by omega) (notExprCont_rparen _ _)
  | .indexGet2 _ arr i1 i2, seed, fuel, pre, rem, cov, ⟨harr, hi1, hi2⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident arr, .lbracket] ++ renderExprToks i1 (seed + 1) ++ [.comma] ++ renderExprToks i2 (seed + 2) ++ [.rbracket])
      apply parseDeclAtom_wrap fuel seed (.indexGet2 Span.empty arr i1 i2) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLB, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pI1, p3, rfl, hpI1, h3⟩ := stripTokenSpans_eq_append p2 (renderExprToks i1 (seed + 1)) (.comma :: renderExprToks i2 (seed + 2) ++ [.rbracket]) (by simpa [List.append_assoc] using h2)
      obtain ⟨spC, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨pI2, p5, rfl, hpI2, h5⟩ := stripTokenSpans_eq_append p4 (renderExprToks i2 (seed + 2)) [.rbracket] (by simpa [List.append_assoc] using h4)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h5
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨tailI, hheadI⟩ := renderExprToks_head_lparen i1 (seed + 1)
      obtain ⟨spLP, pI1tail, rfl, _⟩ := stripTokenSpans_eq_cons (hheadI ▸ hpI1)
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hfl1 : (renderExprToks i1 (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hfl2 : (renderExprToks i2 (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨i1', c1, hi1', h1e⟩ := parseDeclExprF_render_core i1 (seed + 1) (f' + 1) 0 (⟨.lparen, spLP⟩ :: pI1tail) (⟨.comma, spC⟩ :: pI2 ++ ⟨.rbracket, spRB⟩ :: ⟨.rparen, spR⟩ :: rem') c hi1 (notExprCont_comma _ _) hfl1 hpI1
      obtain ⟨i2', c2, hi2', h2e⟩ := parseDeclExprF_render_core i2 (seed + 2) (f' + 1) 0 pI2 (⟨.rbracket, spRB⟩ :: ⟨.rparen, spR⟩ :: rem') c1 hi2 (notExprCont_rbracket _ _) hfl2 hpI2
      refine ⟨.indexGet2 (spanJoin sp0 spRB) arr i1' i2', c2, ?_, by simp [DeclExpr.eraseSpans, h1e, h2e]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi1' hi2' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF_userIdent_lbracket_lparen (f' + 1) arr sp0 spLB spLP _ c harr]
      simp only [hi1', hi2', Bind.bind, Except.bind, expectClose_self]
      rw [parsePostfix_stop (f' + 1) _ (⟨.rparen, spR⟩ :: rem') c2 (by omega) trivial]
      dsimp only
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ c2 (by omega) (notExprCont_rparen _ _)
  | .entityField _ ent idx fld, seed, fuel, pre, rem, cov, ⟨hent, hidx, hfld⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident ent, .lbracket] ++ renderExprToks idx (seed + 1) ++ [.rbracket, .dot, .ident fld])
      apply parseDeclAtom_wrap fuel seed (.entityField Span.empty ent idx fld) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLB, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pI, p3, rfl, hpI, h3⟩ := stripTokenSpans_eq_append p2 (renderExprToks idx (seed + 1)) [.rbracket, .dot, .ident fld] (by simpa [List.append_assoc] using h2)
      obtain ⟨spRB, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spD, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spF, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h5
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨tailI, hheadI⟩ := renderExprToks_head_lparen idx (seed + 1)
      obtain ⟨spLP, pItail, rfl, _⟩ := stripTokenSpans_eq_cons (hheadI ▸ hpI)
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflI : (renderExprToks idx (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨idx', ci, hi', hie⟩ := parseDeclExprF_render_core idx (seed + 1) (f' + 1) 0 (⟨.lparen, spLP⟩ :: pItail) (⟨.rbracket, spRB⟩ :: ⟨.dot, spD⟩ :: ⟨.ident fld, spF⟩ :: ⟨.rparen, spR⟩ :: rem') c hidx (notExprCont_rbracket _ _) hflI hpI
      refine ⟨.entityField (spanJoin sp0 spF) ent idx' fld, ci, ?_, by simp [DeclExpr.eraseSpans, hie]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF_userIdent_lbracket_lparen (f' + 1) ent sp0 spLB spLP _ c hent]
      simp only [hi', hfld, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]
      rw [parsePostfix_stop (f' + 1) _ (⟨.rparen, spR⟩ :: rem') ci (by omega) trivial]
      dsimp only
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ ci (by omega) (notExprCont_rparen _ _)
  | .entityField2 _ ent i1 i2 fld, seed, fuel, pre, rem, cov, ⟨hent, hi1, hi2, hfld⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident ent, .lbracket] ++ renderExprToks i1 (seed + 1) ++ [.comma] ++ renderExprToks i2 (seed + 2) ++ [.rbracket, .dot, .ident fld])
      apply parseDeclAtom_wrap fuel seed (.entityField2 Span.empty ent i1 i2 fld) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLB, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pI1, p3, rfl, hpI1, h3⟩ := stripTokenSpans_eq_append p2 (renderExprToks i1 (seed + 1)) (.comma :: renderExprToks i2 (seed + 2) ++ [.rbracket, .dot, .ident fld]) (by simpa [List.append_assoc] using h2)
      obtain ⟨spC, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨pI2, p5, rfl, hpI2, h5⟩ := stripTokenSpans_eq_append p4 (renderExprToks i2 (seed + 2)) [.rbracket, .dot, .ident fld] (by simpa [List.append_assoc] using h4)
      obtain ⟨spRB, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨spD, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨spF, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h7
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨tailI, hheadI⟩ := renderExprToks_head_lparen i1 (seed + 1)
      obtain ⟨spLP, pI1tail, rfl, _⟩ := stripTokenSpans_eq_cons (hheadI ▸ hpI1)
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hfl1 : (renderExprToks i1 (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hfl2 : (renderExprToks i2 (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨i1', c1, hi1', h1e⟩ := parseDeclExprF_render_core i1 (seed + 1) (f' + 1) 0 (⟨.lparen, spLP⟩ :: pI1tail) (⟨.comma, spC⟩ :: pI2 ++ ⟨.rbracket, spRB⟩ :: ⟨.dot, spD⟩ :: ⟨.ident fld, spF⟩ :: ⟨.rparen, spR⟩ :: rem') c hi1 (notExprCont_comma _ _) hfl1 hpI1
      obtain ⟨i2', c2, hi2', h2e⟩ := parseDeclExprF_render_core i2 (seed + 2) (f' + 1) 0 pI2 (⟨.rbracket, spRB⟩ :: ⟨.dot, spD⟩ :: ⟨.ident fld, spF⟩ :: ⟨.rparen, spR⟩ :: rem') c1 hi2 (notExprCont_rbracket _ _) hfl2 hpI2
      refine ⟨.entityField2 (spanJoin sp0 spF) ent i1' i2' fld, c2, ?_, by simp [DeclExpr.eraseSpans, h1e, h2e]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi1' hi2' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF_userIdent_lbracket_lparen (f' + 1) ent sp0 spLB spLP _ c hent]
      simp only [hi1', hi2', hfld, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]
      rw [parsePostfix_stop (f' + 1) _ (⟨.rparen, spR⟩ :: rem') c2 (by omega) trivial]
      dsimp only
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ c2 (by omega) (notExprCont_rparen _ _)
  | .sliceAll _ ent fld, seed, fuel, pre, rem, cov, ⟨hent, hfld⟩, hfl, hst => by
      apply parseDeclAtom_wrap fuel seed (.sliceAll Span.empty ent fld) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨sp1, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨sp2, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨sp3, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨sp4, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spF, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h5
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      refine ⟨.sliceAll (spanJoin sp0 spF) ent fld, c, ?_, rfl⟩
      simp only [List.cons_append, List.nil_append]
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF_userIdent_slice (f' + 1) ent fld sp0 sp1 sp2 sp3 sp4 spF spR rem' c hent hfld (by omega)]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ c (by omega) (notExprCont_rparen _ _)
  | .letE _ x v b, seed, fuel, pre, rem, cov, ⟨hx, hv, hb⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "let", .ident x, .assign] ++ renderExprToks v (seed + 1) ++ [.semi] ++ renderExprToks b (seed + 2))
      apply parseDeclAtom_wrap fuel seed (.letE Span.empty x v b) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spX, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spEq, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pV, p4, rfl, hpV, h4⟩ := stripTokenSpans_eq_append p3 (renderExprToks v (seed + 1)) (.semi :: renderExprToks b (seed + 2)) (by simpa [List.append_assoc] using h3)
      obtain ⟨spS, pB, rfl, hpB⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflV : (renderExprToks v (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflB : (renderExprToks b (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨v', cv, hv', hve⟩ := parseDeclExprF_render_core v (seed + 1) (f' + 1) 0 pV (⟨.semi, spS⟩ :: pB ++ ⟨.rparen, spR⟩ :: rem') c hv (notExprCont_semi _ _) hflV hpV
      obtain ⟨b', cb, hb', hbe⟩ := parseDeclExprF_render_core b (seed + 2) (f' + 1) 0 pB (⟨.rparen, spR⟩ :: rem') cv hb (notExprCont_rparen _ _) hflB hpB
      refine ⟨.letE (spanJoin sp0 b'.span) x v' b', cb ||| covBit 51, ?_, by simp [DeclExpr.eraseSpans, hve, hbe]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hv' hb' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [hx, ↓reduceIte, hv', hb', Bind.bind, Except.bind, expectTok_self]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .ifE _ cond thn els, seed, fuel, pre, rem, cov, ⟨hc, ht, he⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "if"] ++ renderExprToks cond (seed + 1) ++ [.lbrace] ++ renderExprToks thn (seed + 2) ++ [.rbrace, .ident "else", .lbrace] ++ renderExprToks els (seed + 3) ++ [.rbrace])
      apply parseDeclAtom_wrap fuel seed (.ifE Span.empty cond thn els) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨pC, p2, rfl, hpC, h2⟩ := stripTokenSpans_eq_append p1 (renderExprToks cond (seed + 1)) (.lbrace :: renderExprToks thn (seed + 2) ++ [.rbrace, .ident "else", .lbrace] ++ renderExprToks els (seed + 3) ++ [.rbrace]) (by simpa [List.append_assoc] using h1)
      obtain ⟨spLB1, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pT, p4, rfl, hpT, h4⟩ := stripTokenSpans_eq_append p3 (renderExprToks thn (seed + 2)) (.rbrace :: .ident "else" :: .lbrace :: renderExprToks els (seed + 3) ++ [.rbrace]) (by simpa [List.append_assoc] using h3)
      obtain ⟨spRB1, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spEl, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨spLB2, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨pE, p8, rfl, hpE, h8⟩ := stripTokenSpans_eq_append p7 (renderExprToks els (seed + 3)) [.rbrace] (by simpa [List.append_assoc] using h7)
      obtain ⟨spRB2, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h8
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflC : (renderExprToks cond (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflT : (renderExprToks thn (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflE : (renderExprToks els (seed + 3)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨c', cc, hc', hce⟩ := parseDeclExprF_render_core cond (seed + 1) (f' + 1) 0 pC (⟨.lbrace, spLB1⟩ :: pT ++ ⟨.rbrace, spRB1⟩ :: ⟨.ident "else", spEl⟩ :: ⟨.lbrace, spLB2⟩ :: pE ++ ⟨.rbrace, spRB2⟩ :: ⟨.rparen, spR⟩ :: rem') c hc (notExprCont_lbrace _ _) hflC hpC
      obtain ⟨t', ct, ht', hte⟩ := parseDeclExprF_render_core thn (seed + 2) (f' + 1) 0 pT (⟨.rbrace, spRB1⟩ :: ⟨.ident "else", spEl⟩ :: ⟨.lbrace, spLB2⟩ :: pE ++ ⟨.rbrace, spRB2⟩ :: ⟨.rparen, spR⟩ :: rem') cc ht (notExprCont_rbrace _ _) hflT hpT
      obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core els (seed + 3) (f' + 1) 0 pE (⟨.rbrace, spRB2⟩ :: ⟨.rparen, spR⟩ :: rem') ct he (notExprCont_rbrace _ _) hflE hpE
      refine ⟨.ifE (spanJoin sp0 spRB2) c' t' e', ce ||| covBit 52, ?_, by simp [DeclExpr.eraseSpans, hce, hte, hee]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hc' ht' he' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [hc', ht', he', Bind.bind, Except.bind, expectTok_self, expectClose_self, expectKw_self]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .matchE _ scrut arms, seed, fuel, pre, rem, cov, ⟨hs, harms⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "match"] ++ renderExprToks scrut (seed + 1) ++ [.lbrace] ++ renderMatchArmsToks arms (seed + 2) ++ [.rbrace])
      apply parseDeclAtom_wrap fuel seed (.matchE Span.empty scrut arms) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨pS, p2, rfl, hpS, h2⟩ := stripTokenSpans_eq_append p1 (renderExprToks scrut (seed + 1)) (.lbrace :: renderMatchArmsToks arms (seed + 2) ++ [.rbrace]) (by simpa [List.append_assoc] using h1)
      obtain ⟨spLB, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pArms, p4, rfl, hpArms, h4⟩ := stripTokenSpans_eq_append p3 (renderMatchArmsToks arms (seed + 2)) [.rbrace] (by simpa [List.append_assoc] using h3)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h4
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflS : (renderExprToks scrut (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflA : (renderMatchArmsToks arms (seed + 2)).length * 7 + 20 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨s', cs, hs', hse⟩ := parseDeclExprF_render_core scrut (seed + 1) (f' + 1) 0 pS (⟨.lbrace, spLB⟩ :: pArms ++ ⟨.rbrace, spRB⟩ :: ⟨.rparen, spR⟩ :: rem') c hs (notExprCont_lbrace _ _) hflS hpS
      obtain ⟨arms', ca, ha', hae⟩ := parseMatchArmsF_render arms (seed + 2) (f' + 1) spLB pArms spRB (⟨.rparen, spR⟩ :: rem') cs harms hflA hpArms
      refine ⟨.matchE (spanJoin sp0 spRB) s' arms', ca ||| covBit 53, ?_, by rw [DeclExpr.eraseSpans, DeclExpr.eraseSpans, hse, hae]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hs' ha' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [hs', ha', Bind.bind, Except.bind, expectTok_self, expectClose_self]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .repeatE _ k acc init body, seed, fuel, pre, rem, cov, ⟨hacc, hinit, hbody⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "repeat", .lparen, .ident "max", .colon, .num k, .comma, .ident acc, .assign] ++ renderExprToks init (seed + 1) ++ [.rparen, .lbrace] ++ renderExprToks body (seed + 2) ++ [.rbrace])
      apply parseDeclAtom_wrap fuel seed (.repeatE Span.empty k acc init body) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spMx, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spCl, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spK, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spCm, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨spAc, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨spEq, p8, rfl, h8⟩ := stripTokenSpans_eq_cons h7
      obtain ⟨pInit, p9, rfl, hpInit, h9⟩ := stripTokenSpans_eq_append p8 (renderExprToks init (seed + 1)) (.rparen :: .lbrace :: renderExprToks body (seed + 2) ++ [.rbrace]) (by simpa [List.append_assoc] using h8)
      obtain ⟨spRP, p10, rfl, h10⟩ := stripTokenSpans_eq_cons h9
      obtain ⟨spLB, p11, rfl, h11⟩ := stripTokenSpans_eq_cons h10
      obtain ⟨pBody, p12, rfl, hpBody, h12⟩ := stripTokenSpans_eq_append p11 (renderExprToks body (seed + 2)) [.rbrace] (by simpa [List.append_assoc] using h11)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h12
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflI : (renderExprToks init (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflB : (renderExprToks body (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨init', ci, hi', hie⟩ := parseDeclExprF_render_core init (seed + 1) (f' + 1) 0 pInit (⟨.rparen, spRP⟩ :: ⟨.lbrace, spLB⟩ :: pBody ++ ⟨.rbrace, spRB⟩ :: ⟨.rparen, spR⟩ :: rem') c hinit (notExprCont_rparen _ _) hflI hpInit
      obtain ⟨body', cb, hb', hbe⟩ := parseDeclExprF_render_core body (seed + 2) (f' + 1) 0 pBody (⟨.rbrace, spRB⟩ :: ⟨.rparen, spR⟩ :: rem') ci hbody (notExprCont_rbrace _ _) hflB hpBody
      refine ⟨.repeatE (spanJoin sp0 spRB) k acc init' body', cb ||| covBit 54, ?_, by simp [DeclExpr.eraseSpans, hie, hbe]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi' hb' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [hacc, ↓reduceIte, hi', hb', Bind.bind, Except.bind, expectTok_self, expectClose_self]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .foldE _ v dom acc init body, seed, fuel, pre, rem, cov, ⟨hv, hdom, hacc, hinit, hbody⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "fold", .lparen, .ident v, .colon, .ident dom, .comma, .ident acc, .assign] ++ renderExprToks init (seed + 1) ++ [.rparen, .lbrace] ++ renderExprToks body (seed + 2) ++ [.rbrace])
      apply parseDeclAtom_wrap fuel seed (.foldE Span.empty v dom acc init body) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spV, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spCl, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spD, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spCm, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨spAc, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨spEq, p8, rfl, h8⟩ := stripTokenSpans_eq_cons h7
      obtain ⟨pInit, p9, rfl, hpInit, h9⟩ := stripTokenSpans_eq_append p8 (renderExprToks init (seed + 1)) (.rparen :: .lbrace :: renderExprToks body (seed + 2) ++ [.rbrace]) (by simpa [List.append_assoc] using h8)
      obtain ⟨spRP, p10, rfl, h10⟩ := stripTokenSpans_eq_cons h9
      obtain ⟨spLB, p11, rfl, h11⟩ := stripTokenSpans_eq_cons h10
      obtain ⟨pBody, p12, rfl, hpBody, h12⟩ := stripTokenSpans_eq_append p11 (renderExprToks body (seed + 2)) [.rbrace] (by simpa [List.append_assoc] using h11)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h12
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflI : (renderExprToks init (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflB : (renderExprToks body (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨init', ci, hi', hie⟩ := parseDeclExprF_render_core init (seed + 1) (f' + 1) 0 pInit (⟨.rparen, spRP⟩ :: ⟨.lbrace, spLB⟩ :: pBody ++ ⟨.rbrace, spRB⟩ :: ⟨.rparen, spR⟩ :: rem') c hinit (notExprCont_rparen _ _) hflI hpInit
      obtain ⟨body', cb, hb', hbe⟩ := parseDeclExprF_render_core body (seed + 2) (f' + 1) 0 pBody (⟨.rbrace, spRB⟩ :: ⟨.rparen, spR⟩ :: rem') ci hbody (notExprCont_rbrace _ _) hflB hpBody
      refine ⟨.foldE (spanJoin sp0 spRB) v dom acc init' body', cb ||| covBit 55, ?_, by simp [DeclExpr.eraseSpans, hie, hbe]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi' hb' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [hv, hdom, hacc, Bool.and_self, ↓reduceIte, hi', hb', Bind.bind, Except.bind, expectTok_self, expectClose_self]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .forExpr _ v dom body, seed, fuel, pre, rem, cov, ⟨hv, hdom, hbody⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "for", .ident v, .colon, .ident dom, .fatArrow] ++ renderExprToks body (seed + 1))
      apply parseDeclAtom_wrap fuel seed (.forExpr Span.empty v dom body) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spV, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spCl, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spD, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spFA, pBody, rfl, hpBody⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflB : (renderExprToks body (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨body', cb, hb', hbe⟩ := parseDeclExprF_render_core body (seed + 1) (f' + 1) 0 pBody (⟨.rparen, spR⟩ :: rem') c hbody (notExprCont_rparen _ _) hflB hpBody
      refine ⟨.forExpr (spanJoin sp0 body'.span) v dom body', cb ||| covBit 47, ?_, by simp [DeclExpr.eraseSpans, hbe]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hb' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [hv, hdom, Bool.and_self, ↓reduceIte, hb', Bind.bind, Except.bind]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .soacMap _ v dom body, seed, fuel, pre, rem, cov, ⟨hv, hdom, hbody⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "map", .lparen, .ident v, .colon, .ident dom, .fatArrow] ++ renderExprToks body (seed + 1) ++ [.rparen])
      apply parseDeclAtom_wrap fuel seed (.soacMap Span.empty v dom body) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spV, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spCl, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spD, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spFA, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨pBody, p7, rfl, hpBody, h7⟩ := stripTokenSpans_eq_append p6 (renderExprToks body (seed + 1)) [.rparen] (by simpa [List.append_assoc] using h6)
      obtain ⟨spRP, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h7
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflB : (renderExprToks body (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨body', cb, hb', hbe⟩ := parseDeclExprF_render_core body (seed + 1) (f' + 1) 0 pBody (⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') c hbody (notExprCont_rparen _ _) hflB hpBody
      refine ⟨.soacMap (spanJoin sp0 spRP) v dom body', cb ||| covBit 43, ?_, by simp [DeclExpr.eraseSpans, hbe]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hb' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [hv, hdom, Bool.and_self, ↓reduceIte, hb', Bind.bind, Except.bind, expectClose_self]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .soacReduce _ op init src, seed, fuel, pre, rem, cov, ⟨hinit, hsrc⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "reduce", .lparen, renderSoacOpTok op, .comma] ++ renderExprToks init (seed + 1) ++ [.comma] ++ renderExprToks src (seed + 2) ++ [.rparen])
      apply parseDeclAtom_wrap fuel seed (.soacReduce Span.empty op init src) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spOp, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spC1, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨pInit, p5, rfl, hpInit, h5⟩ := stripTokenSpans_eq_append p4 (renderExprToks init (seed + 1)) (.comma :: renderExprToks src (seed + 2) ++ [.rparen]) (by simpa [List.append_assoc] using h4)
      obtain ⟨spC2, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨pSrc, p7, rfl, hpSrc, h7⟩ := stripTokenSpans_eq_append p6 (renderExprToks src (seed + 2)) [.rparen] (by simpa [List.append_assoc] using h6)
      obtain ⟨spRP, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h7
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflI : (renderExprToks init (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflS : (renderExprToks src (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨init', ci, hi', hie⟩ := parseDeclExprF_render_core init (seed + 1) (f' + 1) 0 pInit (⟨.comma, spC2⟩ :: pSrc ++ ⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') c hinit (notExprCont_comma _ _) hflI hpInit
      obtain ⟨src', cs, hs', hse⟩ := parseDeclExprF_render_core src (seed + 2) (f' + 1) 0 pSrc (⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') ci hsrc (notExprCont_rparen _ _) hflS hpSrc
      refine ⟨.soacReduce (spanJoin sp0 spRP) op init' src', cs ||| covBit 44, ?_, by simp [DeclExpr.eraseSpans, hie, hse]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi' hs' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [parseSoacOp_render, hi', hs', Bind.bind, Except.bind, expectTok_self, expectClose_self]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .soacScan _ op init src, seed, fuel, pre, rem, cov, ⟨hinit, hsrc⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "scan", .lparen, renderSoacOpTok op, .comma] ++ renderExprToks init (seed + 1) ++ [.comma] ++ renderExprToks src (seed + 2) ++ [.rparen])
      apply parseDeclAtom_wrap fuel seed (.soacScan Span.empty op init src) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spOp, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spC1, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨pInit, p5, rfl, hpInit, h5⟩ := stripTokenSpans_eq_append p4 (renderExprToks init (seed + 1)) (.comma :: renderExprToks src (seed + 2) ++ [.rparen]) (by simpa [List.append_assoc] using h4)
      obtain ⟨spC2, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨pSrc, p7, rfl, hpSrc, h7⟩ := stripTokenSpans_eq_append p6 (renderExprToks src (seed + 2)) [.rparen] (by simpa [List.append_assoc] using h6)
      obtain ⟨spRP, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h7
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflI : (renderExprToks init (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflS : (renderExprToks src (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨init', ci, hi', hie⟩ := parseDeclExprF_render_core init (seed + 1) (f' + 1) 0 pInit (⟨.comma, spC2⟩ :: pSrc ++ ⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') c hinit (notExprCont_comma _ _) hflI hpInit
      obtain ⟨src', cs, hs', hse⟩ := parseDeclExprF_render_core src (seed + 2) (f' + 1) 0 pSrc (⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') ci hsrc (notExprCont_rparen _ _) hflS hpSrc
      refine ⟨.soacScan (spanJoin sp0 spRP) op init' src', cs ||| covBit 45, ?_, by simp [DeclExpr.eraseSpans, hie, hse]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi' hs' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [parseSoacOp_render, hi', hs', Bind.bind, Except.bind, expectTok_self, expectClose_self]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
  | .soacScatter _ op dst idx src, seed, fuel, pre, rem, cov, ⟨hdst, hidx, hsrc⟩, hfl, hst => by
      have hlen := wrapHostileParens_len_ge seed ([.ident "scatter", .lparen, renderSoacOpTok op, .comma, .ident dst, .comma] ++ renderExprToks idx (seed + 1) ++ [.comma] ++ renderExprToks src (seed + 2) ++ [.rparen])
      apply parseDeclAtom_wrap fuel seed (.soacScatter Span.empty op dst idx src) _ pre rem cov (by omega) hst
      intro f pIn spR rem' c hf hpIn
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpIn
      obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spOp, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spC1, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spDst, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spC2, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨pIdx, p7, rfl, hpIdx, h7⟩ := stripTokenSpans_eq_append p6 (renderExprToks idx (seed + 1)) (.comma :: renderExprToks src (seed + 2) ++ [.rparen]) (by simpa [List.append_assoc] using h6)
      obtain ⟨spC3, p8, rfl, h8⟩ := stripTokenSpans_eq_cons h7
      obtain ⟨pSrc, p9, rfl, hpSrc, h9⟩ := stripTokenSpans_eq_append p8 (renderExprToks src (seed + 2)) [.rparen] (by simpa [List.append_assoc] using h8)
      obtain ⟨spRP, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h9
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f', rfl⟩ : ∃ f', f = f' + 3 := ⟨f - 3, by omega⟩
      have hflI : (renderExprToks idx (seed + 1)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      have hflS : (renderExprToks src (seed + 2)).length * 7 + 17 ≤ f' + 1 := by rw [renderExprToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hlen; omega
      obtain ⟨idx', ci, hi', hie⟩ := parseDeclExprF_render_core idx (seed + 1) (f' + 1) 0 pIdx (⟨.comma, spC3⟩ :: pSrc ++ ⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') c hidx (notExprCont_comma _ _) hflI hpIdx
      obtain ⟨src', cs, hs', hse⟩ := parseDeclExprF_render_core src (seed + 2) (f' + 1) 0 pSrc (⟨.rparen, spRP⟩ :: ⟨.rparen, spR⟩ :: rem') ci hsrc (notExprCont_rparen _ _) hflS hpSrc
      refine ⟨.soacScatter (spanJoin sp0 spRP) op dst idx' src', cs ||| covBit 46, ?_, by simp [DeclExpr.eraseSpans, hie, hse]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi' hs' ⊢
      rw [parseDeclExprF]; simp only []
      rw [parseDeclAtomF]; simp only [parseSoacOp_render, parseUserIdent, hdst, ↓reduceIte, hi', hs', Bind.bind, Except.bind, expectTok_self, expectClose_self]
      exact parsePrattLoop_stop (f' + 2) 0 false _ _ _ (by omega) (notExprCont_rparen _ _)
termination_by e => sizeOf e * 4

private theorem parseExprArgsTailF_render : ∀ (es : List DeclExpr) (seed fuel : Nat)
    (lSp : Span) (acc : List DeclExpr) (pre : List (Spanned DeclToken))
    (spRP : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    declExprListWF es →
    (renderExprArgsToks es seed).length * 7 + 19 ≤ fuel →
    stripTokenSpans pre = (match es with | [] => [] | _ => .comma :: renderExprArgsToks es seed) →
    ∃ es' cov', parseExprArgsTailF fuel lSp acc (pre ++ ⟨.rparen, spRP⟩ :: rem) cov =
        .ok (acc ++ es', ⟨.rparen, spRP⟩ :: rem, cov') ∧
      eraseExprList es' = eraseExprList es
  | [], seed, fuel, lSp, acc, pre, spRP, rem, cov, _, hfl, hst => by
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨[], cov, by simp [parseExprArgsTailF], rfl⟩
  | [e], seed, fuel, lSp, acc, pre, spRP, rem, cov, ⟨he, _⟩, hfl, hst => by
      obtain ⟨spC, pE, rfl, hpE⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 2 := ⟨fuel - 2, by omega⟩
      have hflE : (renderExprToks e seed).length * 7 + 17 ≤ f + 1 := by rw [renderExprArgsToks] at hfl; omega
      obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core e seed (f + 1) 0 pE (⟨.rparen, spRP⟩ :: rem) cov he (notExprCont_rparen _ _) hflE hpE
      refine ⟨[e'], ce, ?_, by simp [eraseExprList, hee]⟩
      simp only [List.cons_append]
      rw [parseExprArgsTailF]; simp only [he', Bind.bind, Except.bind]
      rfl
  | e :: e2 :: es, seed, fuel, lSp, acc, pre, spRP, rem, cov, ⟨he, hrest⟩, hfl, hst => by
      obtain ⟨spC, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨pE, pTail, rfl, hpE, hpTail⟩ := stripTokenSpans_eq_append pRest (renderExprToks e seed) (.comma :: renderExprArgsToks (e2 :: es) (seed + 1)) (by simpa [renderExprArgsToks, List.append_assoc] using hpRest)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflEq : renderExprArgsToks (e :: e2 :: es) seed = renderExprToks e seed ++ [.comma] ++ renderExprArgsToks (e2 :: es) (seed + 1) := rfl
      rw [hflEq] at hfl
      have hflE : (renderExprToks e seed).length * 7 + 17 ≤ f := by
        simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflT : (renderExprArgsToks (e2 :: es) (seed + 1)).length * 7 + 19 ≤ f := by
        simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨spC2, pTail2, rfl, _⟩ := stripTokenSpans_eq_cons hpTail
      obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core e seed f 0 pE (⟨.comma, spC2⟩ :: pTail2 ++ ⟨.rparen, spRP⟩ :: rem) cov he (notExprCont_comma _ _) hflE hpE
      obtain ⟨es', ces, hes', hese⟩ := parseExprArgsTailF_render (e2 :: es) (seed + 1) f lSp (acc ++ [e']) (⟨.comma, spC2⟩ :: pTail2) spRP rem ce hrest hflT hpTail
      refine ⟨e' :: es', ces, ?_, by simp [eraseExprList, hee, hese]⟩
      simp only [List.append_assoc, List.cons_append] at he' hes' ⊢
      rw [parseExprArgsTailF]; simp only [he', Bind.bind, Except.bind]
      rw [hes']; simp [List.append_assoc]
termination_by es => sizeOf es * 4 + 2

private theorem parseExprArgsF_render (es : List DeclExpr) (seed fuel : Nat)
    (lSp : Span) (pre rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hwf : declExprListWF es) (spRP : Span)
    (hrem : ∃ rem', rem = ⟨.rparen, spRP⟩ :: rem')
    (hfl : (renderExprArgsToks es seed).length * 7 + 20 ≤ fuel)
    (hst : stripTokenSpans pre = renderExprArgsToks es seed) :
    ∃ es' cov', parseExprArgsF fuel lSp (pre ++ rem) cov = .ok (es', rem, cov') ∧
      eraseExprList es' = eraseExprList es := by
  obtain ⟨rem', rfl⟩ := hrem
  cases es with
  | nil =>
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨[], cov, by simp [parseExprArgsF], rfl⟩
  | cons e rest =>
      cases rest with
      | nil =>
          obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 2 := ⟨fuel - 2, by omega⟩
          rw [renderExprArgsToks] at hst
          obtain ⟨tailE, hheadE⟩ := renderExprToks_head_lparen e seed
          obtain ⟨spLP, pEtail, rfl, _⟩ := stripTokenSpans_eq_cons (hheadE ▸ hst)
          have hflE : (renderExprToks e seed).length * 7 + 17 ≤ f + 1 := by rw [renderExprArgsToks] at hfl; omega
          obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core e seed (f + 1) 0 (⟨.lparen, spLP⟩ :: pEtail) (⟨.rparen, spRP⟩ :: rem') cov hwf.1 (notExprCont_rparen _ _) hflE hst
          refine ⟨[e'], ce, ?_, by simp [eraseExprList, hee]⟩
          simp only [List.cons_append] at he' ⊢
          conv => lhs; unfold parseExprArgsF
          simp only [he', Bind.bind, Except.bind]
          rfl
      | cons e2 es2 =>
          obtain ⟨pE, pTail, rfl, hpE, hpTail⟩ := stripTokenSpans_eq_append pre (renderExprToks e seed) (.comma :: renderExprArgsToks (e2 :: es2) (seed + 1)) (by simpa [renderExprArgsToks, List.append_assoc] using hst)
          obtain ⟨tailE, hheadE⟩ := renderExprToks_head_lparen e seed
          obtain ⟨spLP, pEtail, rfl, _⟩ := stripTokenSpans_eq_cons (hheadE ▸ hpE)
          obtain ⟨spC2, pTail2, rfl, _⟩ := stripTokenSpans_eq_cons hpTail
          obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
          have hflEq : renderExprArgsToks (e :: e2 :: es2) seed = renderExprToks e seed ++ [.comma] ++ renderExprArgsToks (e2 :: es2) (seed + 1) := rfl
          rw [hflEq] at hfl
          have hflE : (renderExprToks e seed).length * 7 + 17 ≤ f := by
            simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          have hflT : (renderExprArgsToks (e2 :: es2) (seed + 1)).length * 7 + 19 ≤ f := by
            simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core e seed f 0 (⟨.lparen, spLP⟩ :: pEtail) (⟨.comma, spC2⟩ :: pTail2 ++ ⟨.rparen, spRP⟩ :: rem') cov hwf.1 (notExprCont_comma _ _) hflE hpE
          obtain ⟨es', ces, hes', hese⟩ := parseExprArgsTailF_render (e2 :: es2) (seed + 1) f lSp [e'] (⟨.comma, spC2⟩ :: pTail2) spRP rem' ce hwf.2 hflT hpTail
          refine ⟨e' :: es', ces, ?_, by simp [eraseExprList, hee, hese]⟩
          simp only [List.append_assoc, List.cons_append] at he' hes' ⊢
          conv => lhs; unfold parseExprArgsF
          simp only [he', Bind.bind, Except.bind]
          rw [hes']; rfl
termination_by sizeOf es * 4 + 3

private theorem parseMatchArmsF_render : ∀ (arms : List (DeclPat × DeclExpr)) (seed fuel : Nat)
    (lb : Span) (pre : List (Spanned DeclToken)) (spRB : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    declArmListWF arms →
    (renderMatchArmsToks arms seed).length * 7 + 20 ≤ fuel →
    stripTokenSpans pre = renderMatchArmsToks arms seed →
    ∃ arms' cov', parseMatchArmsF fuel lb (pre ++ ⟨.rbrace, spRB⟩ :: rem) cov =
        .ok (arms', ⟨.rbrace, spRB⟩ :: rem, cov') ∧
      eraseArmList arms' = eraseArmList arms
  | [], _, fuel, lb, pre, spRB, rem, cov, _, hfl, hst => by
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨[], cov, by simp [parseMatchArmsF], rfl⟩
  | (p, e) :: rest, seed, fuel, lb, pre, spRB, rem, cov, ⟨hp, he, hrest⟩, hfl, hst => by
      obtain ⟨pPat, p1, rfl, hpPat, h1⟩ := stripTokenSpans_eq_append pre (renderDeclPatToks p) (.fatArrow :: renderExprToks e seed ++ [.semi] ++ renderMatchArmsToks rest (seed + 1)) (by simpa [renderMatchArmsToks, List.append_assoc] using hst)
      obtain ⟨spFA, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pE, p3, rfl, hpE, h3⟩ := stripTokenSpans_eq_append p2 (renderExprToks e seed) (.semi :: renderMatchArmsToks rest (seed + 1)) (by simpa [List.append_assoc] using h2)
      obtain ⟨spS, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hPatLen : 1 ≤ (renderDeclPatToks p).length := by
        cases p with
        | lit _ => simp [renderDeclPatToks]
        | boolLit b => cases b <;> simp [renderDeclPatToks]
        | wild => simp [renderDeclPatToks]
        | variant _ mb => cases mb <;> simp [renderDeclPatToks]
      have hflE : (renderExprToks e seed).length * 7 + 17 ≤ f := by rw [renderMatchArmsToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflR : (renderMatchArmsToks rest (seed + 1)).length * 7 + 20 ≤ f := by rw [renderMatchArmsToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hPatHead : ¬ ∃ sp t, pPat = ⟨.rbrace, sp⟩ :: t := by
        intro ⟨sp, t, hEq⟩; subst hEq
        have : (.rbrace :: stripTokenSpans t) = renderDeclPatToks p := hpPat
        cases p with
        | lit _ => simp [renderDeclPatToks] at this
        | boolLit b => cases b <;> simp [renderDeclPatToks] at this
        | wild => simp [renderDeclPatToks] at this
        | variant _ mb => cases mb <;> simp [renderDeclPatToks] at this
      have hPatNeNil : pPat ≠ [] := by
        intro hEq; subst hEq; have := congrArg List.length hpPat; simp [stripTokenSpans] at this; omega
      have hpat := parseDeclPat_render p pPat (⟨.fatArrow, spFA⟩ :: pE ++ ⟨.semi, spS⟩ :: pRest ++ ⟨.rbrace, spRB⟩ :: rem) cov hp trivial hpPat
      obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core e seed f 0 pE (⟨.semi, spS⟩ :: pRest ++ ⟨.rbrace, spRB⟩ :: rem) cov he (notExprCont_semi _ _) hflE hpE
      obtain ⟨rest', cr, hr', hre⟩ := parseMatchArmsF_render rest (seed + 1) f lb pRest spRB rem ce hrest hflR hpRest
      refine ⟨(p, e') :: rest', cr, ?_, by simp [eraseArmList, hee, hre]⟩
      cases pPat with
      | nil => exact absurd rfl hPatNeNil
      | cons t0 ts0 =>
          cases t0 with | mk tv0 tsp0 =>
            have hneRB : tv0 ≠ .rbrace := fun h => hPatHead ⟨tsp0, ts0, by rw [h]⟩
            simp only [List.append_assoc, List.cons_append] at hpat he' hr' ⊢
            cases tv0 with
            | rbrace => exact absurd rfl hneRB
            | _ =>
                conv => lhs; unfold parseMatchArmsF
                simp only [hpat, Bind.bind, Except.bind, expectTok_self, he', hr']
termination_by arms => sizeOf arms * 4 + 2
end

/-! ## 5. Statement, World-Item & Program Round-Trip (`decl_roundtrip_sound`) -/

private theorem parseShearTarget_render (tgt : ShearTarget) (pre rem : List (Spanned DeclToken))
    (cov : BitVec 64) (hwf : shearTargetWF tgt)
    (hrem : match rem with | ⟨.lbracket, _⟩ :: _ => False | ⟨.dot, _⟩ :: _ => False | _ => True)
    (hst : stripTokenSpans pre = renderShearTargetToks tgt) :
    ∃ sp, parseShearTarget (pre ++ rem) cov = .ok ((tgt, sp), rem, cov) := by
  cases tgt with
  | varT v =>
      simp only [shearTargetWF] at hwf
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
      refine ⟨sp0, ?_⟩
      cases rem with
      | nil => simp [parseShearTarget, hwf]
      | cons r0 rs =>
          cases r0 with | mk rv rsp =>
            cases rv with
            | lbracket => exact False.elim hrem
            | _ => simp [parseShearTarget, hwf]
  | fieldT f i =>
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spLB, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spI, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h3
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      refine ⟨spanJoin sp0 spRB, ?_⟩
      cases rem with
      | nil =>
          simp only [List.cons_append, List.nil_append, parseShearTarget,
            hwf.1, hwf.2, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]
      | cons r0 rs =>
          cases r0 with | mk rv rsp =>
            cases rv with
            | dot => exact False.elim hrem
            | _ =>
                simp only [List.cons_append, List.nil_append, parseShearTarget,
                  hwf.1, hwf.2, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]
  | field2T f i j =>
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spLB, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spI, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spC, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spJ, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h5
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      refine ⟨spanJoin sp0 spRB, ?_⟩
      cases rem with
      | nil =>
          simp only [List.cons_append, List.nil_append, parseShearTarget,
            hwf.1, hwf.2.1, hwf.2.2, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]
      | cons r0 rs =>
          cases r0 with | mk rv rsp =>
            cases rv with
            | dot => exact False.elim hrem
            | _ =>
                simp only [List.cons_append, List.nil_append, parseShearTarget,
                  hwf.1, hwf.2.1, hwf.2.2, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]
  | entityT e i f =>
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spLB, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spI, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spRB, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spD, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spF, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h5
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      refine ⟨spanJoin sp0 spF, ?_⟩
      simp only [List.cons_append, List.nil_append, parseShearTarget,
        hwf.1, hwf.2.1, hwf.2.2, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]
  | entity2T e i j f =>
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spLB, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spI, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spC, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spJ, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spRB, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨spD, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨spF, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h7
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      refine ⟨spanJoin sp0 spF, ?_⟩
      simp only [List.cons_append, List.nil_append, parseShearTarget,
        hwf.1, hwf.2.1, hwf.2.2.1, hwf.2.2.2, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]

private theorem renderDynStmtToks_head_ident (s : DynStmt) (seed : Nat) :
    ∃ kw tail, renderDynStmtToks s seed = .ident kw :: tail := by
  cases s with
  | letS _ _ _ => exact ⟨"let", _, rfl⟩
  | store _ _ _ _ => exact ⟨"store", _, rfl⟩
  | shear _ _ _ _ => exact ⟨"shear", _, rfl⟩
  | flux _ _ _ _ _ => exact ⟨"flux", _, rfl⟩
  | forEach _ _ _ _ => exact ⟨"for", _, rfl⟩
  | forEdge _ _ _ _ _ => exact ⟨"for", _, rfl⟩
  | spawn _ _ _ => exact ⟨"spawn", _, rfl⟩
  | retire _ _ _ => exact ⟨"retire", _, rfl⟩
  | pushChan _ _ _ => exact ⟨"push", _, rfl⟩
  | popChan _ _ _ => exact ⟨"pop", _, rfl⟩

mutual
private theorem parseDynStmtF_render : ∀ (s : DynStmt) (seed fuel : Nat)
    (pre rem : List (Spanned DeclToken)) (cov : BitVec 64),
    dynStmtWF s →
    (renderDynStmtToks s seed).length * 7 + 20 ≤ fuel →
    stripTokenSpans pre = renderDynStmtToks s seed →
    ∃ s' cov', parseDynStmtF fuel (pre ++ rem) cov = .ok (s', rem, cov') ∧
      s'.eraseSpans = s.eraseSpans
  | .letS _ x e, seed, fuel, pre, rem, cov, ⟨hx, he⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spX, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spEq, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pE, p4, rfl, hpE, h4⟩ := stripTokenSpans_eq_append p3 (renderExprToks e seed) [.semi] (by simpa [List.append_assoc] using h3)
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h4
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflE : (renderExprToks e seed).length * 7 + 17 ≤ f := by
        rw [renderDynStmtToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core e seed f 0 pE (⟨.semi, spS⟩ :: rem) cov he (notExprCont_semi _ _) hflE hpE
      refine ⟨.letS (spanJoin sp0 spS) x e', ce ||| covBit 34, ?_, by simp [DynStmt.eraseSpans, hee]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at he' ⊢
      rw [parseDynStmtF]; simp only [hx, ↓reduceIte, he', Bind.bind, Except.bind, expectTok_self]
  | .shear _ tgt op rhs, seed, fuel, pre, rem, cov, ⟨htgt, hrhs⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨pT, p2, rfl, hpT, h2⟩ := stripTokenSpans_eq_append p1 (renderShearTargetToks tgt) (renderShearOpTok op :: renderExprToks rhs seed ++ [.semi]) (by simpa [List.append_assoc] using h1)
      obtain ⟨spOp, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pR, p4, rfl, hpR, h4⟩ := stripTokenSpans_eq_append p3 (renderExprToks rhs seed) [.semi] (by simpa [List.append_assoc] using h3)
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h4
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflR : (renderExprToks rhs seed).length * 7 + 17 ≤ f := by
        rw [renderDynStmtToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hremT : match (⟨renderShearOpTok op, spOp⟩ :: pR ++ ⟨.semi, spS⟩ :: rem) with
          | ⟨.lbracket, _⟩ :: _ => False | ⟨.dot, _⟩ :: _ => False | _ => True := by cases op <;> trivial
      obtain ⟨spT, htgt'⟩ := parseShearTarget_render tgt pT (⟨renderShearOpTok op, spOp⟩ :: pR ++ ⟨.semi, spS⟩ :: rem) cov htgt hremT hpT
      obtain ⟨r', cr, hr', hre⟩ := parseDeclExprF_render_core rhs seed f 0 pR (⟨.semi, spS⟩ :: rem) cov hrhs (notExprCont_semi _ _) hflR hpR
      refine ⟨.shear (spanJoin sp0 spS) tgt op r', cr ||| covBit 35, ?_, by simp [DynStmt.eraseSpans, hre]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at htgt' hr' ⊢
      rw [parseDynStmtF]; simp only [htgt', parseShearOp_render, hr', Bind.bind, Except.bind, expectTok_self]
  | .store _ fn u q, seed, fuel, pre, rem, cov, ⟨hfn, hu, hq⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spF, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spLB, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spU, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spRB, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spEq, p8, rfl, h8⟩ := stripTokenSpans_eq_cons h7
      obtain ⟨pQ, p9, rfl, hpQ, h9⟩ := stripTokenSpans_eq_append p8 (renderExprToks q seed) [.semi] (by simpa [List.append_assoc] using h8)
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h9
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflQ : (renderExprToks q seed).length * 7 + 17 ≤ f := by
        rw [renderDynStmtToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨q', cq, hq', hqe⟩ := parseDeclExprF_render_core q seed f 0 pQ (⟨.semi, spS⟩ :: rem) cov hq (notExprCont_semi _ _) hflQ hpQ
      refine ⟨.store (spanJoin sp0 spS) fn u q', cq ||| covBit 56, ?_, by simp [DynStmt.eraseSpans, hqe]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hq' ⊢
      rw [parseDynStmtF]; simp only [hfn, hu, Bool.and_self, ↓reduceIte, hq', Bind.bind, Except.bind, expectClose_self, expectTok_self]
  | .flux _ fn u v q, seed, fuel, pre, rem, cov, ⟨hfn, hu, hv, hq⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spF, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spLB, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spU, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spAr, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spV, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨spRB, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨spEq, p8, rfl, h8⟩ := stripTokenSpans_eq_cons h7
      obtain ⟨pQ, p9, rfl, hpQ, h9⟩ := stripTokenSpans_eq_append p8 (renderExprToks q seed) [.semi] (by simpa [List.append_assoc] using h8)
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h9
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflQ : (renderExprToks q seed).length * 7 + 17 ≤ f := by
        rw [renderDynStmtToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨q', cq, hq', hqe⟩ := parseDeclExprF_render_core q seed f 0 pQ (⟨.semi, spS⟩ :: rem) cov hq (notExprCont_semi _ _) hflQ hpQ
      refine ⟨.flux (spanJoin sp0 spS) fn u v q', cq ||| covBit 36, ?_, by simp [DynStmt.eraseSpans, hqe]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hq' ⊢
      rw [parseDynStmtF]; simp only [hfn, hu, hv, Bool.and_self, ↓reduceIte, hq', Bind.bind, Except.bind, expectClose_self, expectTok_self]
  | .forEach _ v dom body, seed, fuel, pre, rem, cov, ⟨hv, hdom, hbody⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spV, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spCl, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spD, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spLB, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨pB, p6, rfl, hpB, h6⟩ := stripTokenSpans_eq_append p5 (renderDynStmtListToks body (seed + 1)) [.rbrace] (by simpa [List.append_assoc] using h5)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h6
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflB : (renderDynStmtListToks body (seed + 1)).length * 7 + 21 ≤ f := by
        rw [renderDynStmtToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨b', cb, hb', hbe⟩ := parseDynStmtListF_render body (seed + 1) f spLB pB spRB rem cov hbody hflB hpB
      refine ⟨.forEach (spanJoin sp0 spRB) v dom b', cb ||| covBit 37, ?_, by rw [DynStmt.eraseSpans, DynStmt.eraseSpans, hbe]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hb' ⊢
      rw [parseDynStmtF]; simp only [hv, parseUserIdent, hdom, ↓reduceIte, hb', Bind.bind, Except.bind, expectTok_self, expectClose_self]
  | .forEdge _ u v dom body, seed, fuel, pre, rem, cov, ⟨hu, hv, hdom, hbody⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spU, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spCm, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spV, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spRP, p6, rfl, h6⟩ := stripTokenSpans_eq_cons h5
      obtain ⟨spCl, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
      obtain ⟨spD, p8, rfl, h8⟩ := stripTokenSpans_eq_cons h7
      obtain ⟨spLB, p9, rfl, h9⟩ := stripTokenSpans_eq_cons h8
      obtain ⟨pB, p10, rfl, hpB, h10⟩ := stripTokenSpans_eq_append p9 (renderDynStmtListToks body (seed + 1)) [.rbrace] (by simpa [List.append_assoc] using h9)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h10
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflB : (renderDynStmtListToks body (seed + 1)).length * 7 + 21 ≤ f := by
        rw [renderDynStmtToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨b', cb, hb', hbe⟩ := parseDynStmtListF_render body (seed + 1) f spLB pB spRB rem cov hbody hflB hpB
      refine ⟨.forEdge (spanJoin sp0 spRB) u v dom b', cb ||| covBit 38, ?_, by rw [DynStmt.eraseSpans, DynStmt.eraseSpans, hbe]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hb' ⊢
      rw [parseDynStmtF]; simp only [hu, hv, Bool.and_self, parseUserIdent, hdom, ↓reduceIte, hb', Bind.bind, Except.bind, expectClose_self, expectTok_self]
  | .spawn _ p init, seed, fuel, pre, rem, cov, ⟨hp, hinit⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spLP, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pI, p4, rfl, hpI, h4⟩ := stripTokenSpans_eq_append p3 (renderExprToks init seed) [.rparen, .semi] (by simpa [List.append_assoc] using h3)
      obtain ⟨spRP, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h5
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflI : (renderExprToks init seed).length * 7 + 17 ≤ f := by
        rw [renderDynStmtToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨i', ci, hi', hie⟩ := parseDeclExprF_render_core init seed f 0 pI (⟨.rparen, spRP⟩ :: ⟨.semi, spS⟩ :: rem) cov hinit (notExprCont_rparen _ _) hflI hpI
      refine ⟨.spawn (spanJoin sp0 spS) p i', ci ||| covBit 39, ?_, by simp [DynStmt.eraseSpans, hie]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hi' ⊢
      rw [parseDynStmtF]; simp only [hp, ↓reduceIte, hi', Bind.bind, Except.bind, expectClose_self, expectTok_self]
  | .retire _ p idx, seed, fuel, pre, rem, cov, ⟨hp, hidx⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spLP, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spI, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spRP, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h5
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      refine ⟨.retire (spanJoin sp0 spS) p idx, cov ||| covBit 40, ?_, rfl⟩
      simp only [List.cons_append, List.nil_append]
      rw [parseDynStmtF]; simp only [hp, hidx, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectClose_self, expectTok_self]
  | .pushChan _ ch v, seed, fuel, pre, rem, cov, ⟨hch, hv⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spC, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spLP, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pV, p4, rfl, hpV, h4⟩ := stripTokenSpans_eq_append p3 (renderExprToks v seed) [.rparen, .semi] (by simpa [List.append_assoc] using h3)
      obtain ⟨spRP, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h5
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflV : (renderExprToks v seed).length * 7 + 17 ≤ f := by
        rw [renderDynStmtToks] at hfl; simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨v', cv, hv', hve⟩ := parseDeclExprF_render_core v seed f 0 pV (⟨.rparen, spRP⟩ :: ⟨.semi, spS⟩ :: rem) cov hv (notExprCont_rparen _ _) hflV hpV
      refine ⟨.pushChan (spanJoin sp0 spS) ch v', cv ||| covBit 41, ?_, by simp [DynStmt.eraseSpans, hve]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hv' ⊢
      rw [parseDynStmtF]; simp only [hch, ↓reduceIte, hv', Bind.bind, Except.bind, expectClose_self, expectTok_self]
  | .popChan _ b ch, seed, fuel, pre, rem, cov, ⟨hb, hch⟩, hfl, hst => by
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spB, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spLT, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spMn, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      obtain ⟨spC, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h5
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      refine ⟨.popChan (spanJoin sp0 spS) b ch, cov ||| covBit 42, ?_, rfl⟩
      simp only [List.cons_append, List.nil_append]
      rw [parseDynStmtF]; simp only [hb, hch, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectTok_self]
termination_by s => sizeOf s * 2

private theorem parseDynStmtListF_render : ∀ (ss : List DynStmt) (seed fuel : Nat)
    (lb : Span) (pre : List (Spanned DeclToken)) (spRB : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    dynStmtListWF ss →
    (renderDynStmtListToks ss seed).length * 7 + 21 ≤ fuel →
    stripTokenSpans pre = renderDynStmtListToks ss seed →
    ∃ ss' cov', parseDynStmtListF fuel lb (pre ++ ⟨.rbrace, spRB⟩ :: rem) cov =
        .ok (ss', ⟨.rbrace, spRB⟩ :: rem, cov') ∧
      eraseStmtList ss' = eraseStmtList ss
  | [], _, fuel, lb, pre, spRB, rem, cov, _, hfl, hst => by
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨[], cov, by simp [parseDynStmtListF], rfl⟩
  | s :: rest, seed, fuel, lb, pre, spRB, rem, cov, ⟨hs, hrest⟩, hfl, hst => by
      obtain ⟨pS, pRest, rfl, hpS, hpRest⟩ := stripTokenSpans_eq_append pre (renderDynStmtToks s seed) (renderDynStmtListToks rest (seed + 1)) hst
      obtain ⟨kw, tailS, hheadS⟩ := renderDynStmtToks_head_ident s seed
      obtain ⟨spKw, pStail, rfl, _⟩ := stripTokenSpans_eq_cons (hheadS ▸ hpS)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hSLen : 1 ≤ (renderDynStmtToks s seed).length := by rw [hheadS]; simp
      have hflS : (renderDynStmtToks s seed).length * 7 + 20 ≤ f := by
        rw [renderDynStmtListToks] at hfl; simp only [List.length_append] at hfl; omega
      have hflR : (renderDynStmtListToks rest (seed + 1)).length * 7 + 21 ≤ f := by
        rw [renderDynStmtListToks] at hfl; simp only [List.length_append] at hfl; omega
      obtain ⟨s', cs, hs', hse⟩ := parseDynStmtF_render s seed f (⟨.ident kw, spKw⟩ :: pStail) (pRest ++ ⟨.rbrace, spRB⟩ :: rem) cov hs hflS hpS
      obtain ⟨rest', cr, hr', hre⟩ := parseDynStmtListF_render rest (seed + 1) f lb pRest spRB rem cs hrest hflR hpRest
      refine ⟨s' :: rest', cr, ?_, by simp [eraseStmtList, hse, hre]⟩
      simp only [List.append_assoc, List.cons_append] at hs' hr' ⊢
      conv => lhs; unfold parseDynStmtListF
      simp only [hs', hr', Bind.bind, Except.bind]
termination_by ss => sizeOf ss * 2 + 1
end

theorem parseFieldInit_render (ty : DeclTy) (n : Nat) (site : Option Nat)
    (hex : Option String) (hwf : ∀ text, hex = some text → n = 0 ∧ site = none ∧ validDeclStr text)
    (pre rem : List (Spanned DeclToken)) (hst : stripTokenSpans pre = renderFieldInit n site hex) :
    parseFieldInit ty (pre ++ rem) = .ok (n,site,hex,rem) := by
  cases hex with
  | some s =>
    obtain ⟨rfl,rfl,_⟩ := hwf s rfl
    obtain ⟨_,_,rfl,e1⟩ := stripTokenSpans_eq_cons hst
    obtain ⟨_,_,rfl,e2⟩ := stripTokenSpans_eq_cons e1
    obtain ⟨_,_,rfl,e3⟩ := stripTokenSpans_eq_cons e2
    obtain ⟨_,_,rfl,e4⟩ := stripTokenSpans_eq_cons e3
    have hn := stripTokenSpans_eq_nil e4
    subst hn
    rfl
  | none =>
    cases site with
    | none =>
      obtain ⟨_,_,rfl,e⟩ := stripTokenSpans_eq_cons hst
      have hn := stripTokenSpans_eq_nil e
      subst hn
      rfl
    | some i =>
      obtain ⟨_,_,rfl,e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨_,_,rfl,e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨_,_,rfl,e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨_,_,rfl,e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨_,_,rfl,e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨_,_,rfl,e6⟩ := stripTokenSpans_eq_cons e5
      have hn := stripTokenSpans_eq_nil e6
      subst hn
      rfl

private theorem parseStateAnnotations_render (clk : Option String) (bk : BlanketKind)
    (pre rem : List (Spanned DeclToken))
    (hwf : stateClkWF clk)
    (hrem : match rem with | ⟨.at, _⟩ :: _ => False | _ => True)
    (hst : stripTokenSpans pre = renderStateAnnotToks clk bk) :
    parseStateAnnotations (pre ++ rem) = .ok (clk, bk, rem) := by
  have hstop : ∀ c0 b0 f, parseStateAnnotations.go c0 b0 (f + 1) rem = .ok (c0, b0, rem) := by
    intro c0 b0 f; cases rem with
    | nil => rfl
    | cons r0 rs =>
        cases r0 with | mk rv rsp =>
          cases rv with
          | «at» => exact False.elim hrem
          | _ => rfl
  cases clk with
  | none =>
      cases bk with
      | implicit =>
          have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
          exact hstop none .implicit 3
      | world =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          have hpNil := stripTokenSpans_eq_nil h2; subst hpNil
          simp only [List.cons_append, List.nil_append, parseStateAnnotations, parseStateAnnotations.go]
          exact hstop none .world 2
      | sensorium =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          have hpNil := stripTokenSpans_eq_nil h2; subst hpNil
          simp only [List.cons_append, List.nil_append, parseStateAnnotations, parseStateAnnotations.go,
            beq_self_eq_true, ↓reduceIte]
          exact hstop none .sensorium 2
      | mind =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          have hpNil := stripTokenSpans_eq_nil h2; subst hpNil
          simp only [List.cons_append, List.nil_append, parseStateAnnotations, parseStateAnnotations.go]
          exact hstop none .mind 2
      | actuator =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          have hpNil := stripTokenSpans_eq_nil h2; subst hpNil
          simp only [List.cons_append, List.nil_append, parseStateAnnotations, parseStateAnnotations.go]
          exact hstop none .actuator 2
  | some c =>
      obtain ⟨hc, hne1, hne2, hne3⟩ := hwf
      have hb1 : (c == "sensorium") = false := beq_false_of_ne hne1
      have hb2 : (c == "mind") = false := beq_false_of_ne hne2
      have hb3 : (c == "actuator") = false := beq_false_of_ne hne3
      have hb4 : (c == "world") = false := beq_false_of_ne (validUserIdent_ne_kw hc (by decide))
      cases bk with
      | implicit =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          have hpNil := stripTokenSpans_eq_nil h2; subst hpNil
          simp only [List.cons_append, List.nil_append, parseStateAnnotations, parseStateAnnotations.go,
            hb1, hb2, hb3, hb4, hc, Bool.false_eq_true, ↓reduceIte]
          exact hstop (some c) .implicit 2
      | world =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
          obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
          have hpNil := stripTokenSpans_eq_nil h4; subst hpNil
          simp only [List.cons_append, List.nil_append, parseStateAnnotations, parseStateAnnotations.go,
            hb1, hb2, hb3, hb4, hc, Bool.false_eq_true, ↓reduceIte]
          exact hstop (some c) .world 1
      | sensorium =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
          obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
          have hpNil := stripTokenSpans_eq_nil h4; subst hpNil
          simp only [List.cons_append, List.nil_append, parseStateAnnotations, parseStateAnnotations.go,
            hb1, hb2, hb3, hb4, hc, Bool.false_eq_true, beq_self_eq_true, ↓reduceIte]
          exact hstop (some c) .sensorium 1
      | mind =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
          obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
          have hpNil := stripTokenSpans_eq_nil h4; subst hpNil
          simp only [List.cons_append, List.nil_append, parseStateAnnotations, parseStateAnnotations.go,
            hb1, hb2, hb3, hb4, hc, Bool.false_eq_true, ↓reduceIte]
          exact hstop (some c) .mind 1
      | actuator =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
          obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
          have hpNil := stripTokenSpans_eq_nil h4; subst hpNil
          simp only [List.cons_append, List.nil_append, parseStateAnnotations, parseStateAnnotations.go,
            hb1, hb2, hb3, hb4, hc, Bool.false_eq_true, ↓reduceIte]
          exact hstop (some c) .actuator 1

private theorem parseModuleArgsF_render : ∀ (as' : List ModuleArg) (fuel : Nat)
    (ltSp : Span) (pre : List (Spanned DeclToken)) (spGT : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    (∀ a ∈ as', moduleArgWF a) →
    (renderModuleArgsToks as').length + 3 ≤ fuel →
    stripTokenSpans pre = renderModuleArgsToks as' →
    ∃ cov', parseModuleArgsF fuel ltSp (pre ++ ⟨.gt, spGT⟩ :: rem) cov = .ok (as', ⟨.gt, spGT⟩ :: rem, cov') := by
  intro as'
  induction as' with
  | nil =>
      intro fuel ltSp pre spGT rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨cov, rfl⟩
  | cons a rest ih =>
      intro fuel ltSp pre spGT rem cov hall hfl hst
      have ha0 := hall a (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      cases rest with
      | nil =>
          simp only [renderModuleArgsToks] at hfl hst
          cases a with
          | natArg n =>
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
              exact ⟨cov, rfl⟩
          | identArg s =>
              simp only [moduleArgWF] at ha0
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
              refine ⟨cov, ?_⟩
              simp only [List.cons_append, List.nil_append]
              conv => lhs; unfold parseModuleArgsF
              simp only [ha0, ↓reduceIte, Bind.bind, Except.bind]
          | tyArg ty =>
              simp only [renderModuleArgToks] at hfl hst
              simp only [moduleArgWF] at ha0
              have hHeadKw : ∃ kw tail, renderDeclTyToks ty = .ident kw :: tail ∧ validUserIdent kw = false := by
                cases ty with
                | named _ => exact False.elim ha0.2
                | vec3 _ => exact ⟨"vec3", _, rfl, by decide⟩
                | fiber8 _ => exact ⟨"fiber8", _, rfl, by decide⟩
                | leech24 => exact ⟨"leech24", _, rfl, by decide⟩
                | htable8 => exact ⟨"htable8", _, rfl, by decide⟩
                | idx _ => exact ⟨"idx", _, rfl, by decide⟩
                | i8 => exact ⟨"i8", _, rfl, by decide⟩ | i16 => exact ⟨"i16", _, rfl, by decide⟩
                | i32 => exact ⟨"i32", _, rfl, by decide⟩ | i64 => exact ⟨"i64", _, rfl, by decide⟩
                | u8 => exact ⟨"u8", _, rfl, by decide⟩ | u16 => exact ⟨"u16", _, rfl, by decide⟩
                | u32 => exact ⟨"u32", _, rfl, by decide⟩ | u64 => exact ⟨"u64", _, rfl, by decide⟩
                | sat8 => exact ⟨"sat8", _, rfl, by decide⟩ | sat16 => exact ⟨"sat16", _, rfl, by decide⟩
                | sat32 => exact ⟨"sat32", _, rfl, by decide⟩ | sat64 => exact ⟨"sat64", _, rfl, by decide⟩
                | fix16 => exact ⟨"fix16", _, rfl, by decide⟩ | q15 => exact ⟨"q15", _, rfl, by decide⟩
                | q12 => exact ⟨"q12", _, rfl, by decide⟩ | bam16 => exact ⟨"bam16", _, rfl, by decide⟩
                | bool => exact ⟨"bool", _, rfl, by decide⟩ | hv4k => exact ⟨"hv4k", _, rfl, by decide⟩
              obtain ⟨kw, tail, htyEq, hkwF⟩ := hHeadKw
              obtain ⟨spKw, pTail, rfl, _⟩ := stripTokenSpans_eq_cons (htyEq ▸ hst)
              obtain ⟨ct, hty⟩ := parseDeclTy_render ty f (⟨.ident kw, spKw⟩ :: pTail) (⟨.gt, spGT⟩ :: rem) cov ha0.1 trivial (by omega) hst
              refine ⟨ct, ?_⟩
              simp only [List.cons_append] at hty ⊢
              rw [parseModuleArgsF]; simp only [hkwF, Bool.false_eq_true, ↓reduceIte, hty, Bind.bind, Except.bind]
      | cons a2 rest2 =>
          simp only [renderModuleArgsToks] at hfl hst
          obtain ⟨pA, pTail, rfl, hpA, hpTail⟩ := stripTokenSpans_eq_append pre (renderModuleArgToks a) (.comma :: renderModuleArgsToks (a2 :: rest2)) (by simpa [List.append_assoc] using hst)
          obtain ⟨spC, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons hpTail
          have hflR : (renderModuleArgsToks (a2 :: rest2)).length + 3 ≤ f := by
            have hALen : 1 ≤ (renderModuleArgToks a).length := by
              cases a with
              | natArg _ => simp [renderModuleArgToks]
              | identArg _ => simp [renderModuleArgToks]
              | tyArg ty => cases ty <;> simp [renderModuleArgToks, renderDeclTyToks]
            simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          cases a with
          | natArg n =>
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpA
              have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
              obtain ⟨cr, hr⟩ := ih f ltSp pRest spGT rem cov hrest hflR hpRest
              refine ⟨cr, ?_⟩
              simp only [List.cons_append, List.nil_append, parseModuleArgsF, hr, Bind.bind, Except.bind]
          | identArg s =>
              simp only [moduleArgWF] at ha0
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hpA
              have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
              obtain ⟨cr, hr⟩ := ih f ltSp pRest spGT rem cov hrest hflR hpRest
              refine ⟨cr, ?_⟩
              simp only [List.cons_append, List.nil_append, parseModuleArgsF, ha0, ↓reduceIte, hr, Bind.bind, Except.bind]
          | tyArg ty =>
              simp only [renderModuleArgToks] at hpA
              simp only [moduleArgWF] at ha0
              have hHeadKw : ∃ kw tail, renderDeclTyToks ty = .ident kw :: tail ∧ validUserIdent kw = false := by
                cases ty with
                | named _ => exact False.elim ha0.2
                | vec3 _ => exact ⟨"vec3", _, rfl, by decide⟩
                | fiber8 _ => exact ⟨"fiber8", _, rfl, by decide⟩
                | leech24 => exact ⟨"leech24", _, rfl, by decide⟩
                | htable8 => exact ⟨"htable8", _, rfl, by decide⟩
                | idx _ => exact ⟨"idx", _, rfl, by decide⟩
                | i8 => exact ⟨"i8", _, rfl, by decide⟩ | i16 => exact ⟨"i16", _, rfl, by decide⟩
                | i32 => exact ⟨"i32", _, rfl, by decide⟩ | i64 => exact ⟨"i64", _, rfl, by decide⟩
                | u8 => exact ⟨"u8", _, rfl, by decide⟩ | u16 => exact ⟨"u16", _, rfl, by decide⟩
                | u32 => exact ⟨"u32", _, rfl, by decide⟩ | u64 => exact ⟨"u64", _, rfl, by decide⟩
                | sat8 => exact ⟨"sat8", _, rfl, by decide⟩ | sat16 => exact ⟨"sat16", _, rfl, by decide⟩
                | sat32 => exact ⟨"sat32", _, rfl, by decide⟩ | sat64 => exact ⟨"sat64", _, rfl, by decide⟩
                | fix16 => exact ⟨"fix16", _, rfl, by decide⟩ | q15 => exact ⟨"q15", _, rfl, by decide⟩
                | q12 => exact ⟨"q12", _, rfl, by decide⟩ | bam16 => exact ⟨"bam16", _, rfl, by decide⟩
                | bool => exact ⟨"bool", _, rfl, by decide⟩ | hv4k => exact ⟨"hv4k", _, rfl, by decide⟩
              obtain ⟨kw, tail, htyEq, hkwF⟩ := hHeadKw
              obtain ⟨spKw, pTailA, rfl, _⟩ := stripTokenSpans_eq_cons (htyEq ▸ hpA)
              have hflTy : (renderDeclTyToks ty).length + 1 ≤ f := by
                simp only [renderModuleArgToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
              obtain ⟨ct, hty⟩ := parseDeclTy_render ty f (⟨.ident kw, spKw⟩ :: pTailA) (⟨.comma, spC⟩ :: pRest ++ ⟨.gt, spGT⟩ :: rem) cov ha0.1 trivial hflTy hpA
              obtain ⟨cr, hr⟩ := ih f ltSp pRest spGT rem ct hrest hflR hpRest
              refine ⟨cr, ?_⟩
              simp only [List.append_assoc, List.cons_append] at hty hr ⊢
              rw [parseModuleArgsF]; simp only [hkwF, Bool.false_eq_true, ↓reduceIte, hty, hr, Bind.bind, Except.bind]

private theorem parseEnumVariantsF_render : ∀ (vs : List (String × Option DeclTy)) (fuel : Nat)
    (lb : Span) (pre : List (Spanned DeclToken)) (spRB : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    (∀ v ∈ vs, validUserIdent v.1 = true ∧ match v.2 with | none => True | some ty => declTyWF ty) →
    (renderEnumVariantsToks vs).length + 3 ≤ fuel →
    stripTokenSpans pre = renderEnumVariantsToks vs →
    ∃ cov', parseEnumVariantsF fuel lb (pre ++ ⟨.rbrace, spRB⟩ :: rem) cov = .ok (vs, ⟨.rbrace, spRB⟩ :: rem, cov') := by
  intro vs
  induction vs with
  | nil =>
      intro fuel lb pre spRB rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨cov, rfl⟩
  | cons v rest ih =>
      rcases v with ⟨nm, mty⟩
      intro fuel lb pre spRB rem cov hall hfl hst
      have hv0 := hall (nm, mty) (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      cases rest with
      | nil =>
          cases mty with
          | none =>
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
              refine ⟨cov, ?_⟩
              conv => lhs; unfold parseEnumVariantsF
              simp only [List.cons_append, List.nil_append, parseUserIdent, hv0.1, ↓reduceIte, Bind.bind, Except.bind]
          | some ty =>
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
              obtain ⟨pTy, p3, rfl, hpTy, h3⟩ := stripTokenSpans_eq_append p2 (renderDeclTyToks ty) [.rparen] (by simpa [renderEnumVariantsToks, List.append_assoc] using h2)
              obtain ⟨spRP, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h3
              have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
              have hflTy : (renderDeclTyToks ty).length + 1 ≤ f := by
                simp only [renderEnumVariantsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
              obtain ⟨ct, hty⟩ := parseDeclTy_render ty f pTy (⟨.rparen, spRP⟩ :: ⟨.rbrace, spRB⟩ :: rem) cov hv0.2 trivial hflTy hpTy
              refine ⟨ct, ?_⟩
              simp only [List.append_assoc, List.cons_append, List.nil_append] at hty ⊢
              conv => lhs; unfold parseEnumVariantsF
              simp only [parseUserIdent, hv0.1, ↓reduceIte, hty, Bind.bind, Except.bind, expectClose_self]
      | cons v2 rest2 =>
          cases mty with
          | none =>
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              obtain ⟨spCm, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h1
              have hflR : (renderEnumVariantsToks (v2 :: rest2)).length + 3 ≤ f := by
                simp only [renderEnumVariantsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
              obtain ⟨cr, hr⟩ := ih f lb pRest spRB rem cov hrest hflR hpRest
              refine ⟨cr, ?_⟩
              simp only [List.cons_append] at hr ⊢
              conv => lhs; unfold parseEnumVariantsF
              simp only [parseUserIdent, hv0.1, ↓reduceIte, hr, Bind.bind, Except.bind]
          | some ty =>
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              obtain ⟨spLP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
              obtain ⟨pTy, p3, rfl, hpTy, h3⟩ := stripTokenSpans_eq_append p2 (renderDeclTyToks ty) (.rparen :: .comma :: renderEnumVariantsToks (v2 :: rest2)) (by simpa [renderEnumVariantsToks, List.append_assoc] using h2)
              obtain ⟨spRP, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
              obtain ⟨spCm, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h4
              have hflTy : (renderDeclTyToks ty).length + 1 ≤ f := by
                simp only [renderEnumVariantsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
              have hflR : (renderEnumVariantsToks (v2 :: rest2)).length + 3 ≤ f := by
                simp only [renderEnumVariantsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
              obtain ⟨ct, hty⟩ := parseDeclTy_render ty f pTy (⟨.rparen, spRP⟩ :: ⟨.comma, spCm⟩ :: pRest ++ ⟨.rbrace, spRB⟩ :: rem) cov hv0.2 trivial hflTy hpTy
              obtain ⟨cr, hr⟩ := ih f lb pRest spRB rem ct hrest hflR hpRest
              refine ⟨cr, ?_⟩
              simp only [List.append_assoc, List.cons_append] at hty hr ⊢
              conv => lhs; unfold parseEnumVariantsF
              simp only [parseUserIdent, hv0.1, ↓reduceIte, hty, hr, Bind.bind, Except.bind, expectClose_self]

private theorem parseRecordFieldsF_render : ∀ (fs : List (String × DeclTy)) (fuel : Nat)
    (lb : Span) (pre : List (Spanned DeclToken)) (spRB : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    (∀ fl ∈ fs, validUserIdent fl.1 = true ∧ declTyWF fl.2) →
    (renderRecordFieldsToks fs).length + 3 ≤ fuel →
    stripTokenSpans pre = renderRecordFieldsToks fs →
    ∃ cov', parseRecordFieldsF fuel lb (pre ++ ⟨.rbrace, spRB⟩ :: rem) cov = .ok (fs, ⟨.rbrace, spRB⟩ :: rem, cov') := by
  intro fs
  induction fs with
  | nil =>
      intro fuel lb pre spRB rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨cov, rfl⟩
  | cons fl rest ih =>
      rcases fl with ⟨nm, ty⟩
      intro fuel lb pre spRB rem cov hall hfl hst
      have hf0 := hall (nm, ty) (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spCl, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pTy, p3, rfl, hpTy, h3⟩ := stripTokenSpans_eq_append p2 (renderDeclTyToks ty) (.semi :: renderRecordFieldsToks rest) (by simpa [renderRecordFieldsToks, List.append_assoc] using h2)
      obtain ⟨spS, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h3
      have hflTy : (renderDeclTyToks ty).length + 1 ≤ f := by
        simp only [renderRecordFieldsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflR : (renderRecordFieldsToks rest).length + 3 ≤ f := by
        simp only [renderRecordFieldsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨ct, hty⟩ := parseDeclTy_render ty f pTy (⟨.semi, spS⟩ :: pRest ++ ⟨.rbrace, spRB⟩ :: rem) cov hf0.2 trivial hflTy hpTy
      obtain ⟨cr, hr⟩ := ih f lb pRest spRB rem ct hrest hflR hpRest
      refine ⟨cr, ?_⟩
      simp only [List.append_assoc, List.cons_append] at hty hr ⊢
      conv => lhs; unfold parseRecordFieldsF
      simp only [parseUserIdent, hf0.1, ↓reduceIte, hty, hr, Bind.bind, Except.bind, expectTok_self]

private theorem parseStepParamsF_render : ∀ (ps : List (String × DeclTy)) (fuel : Nat)
    (lp : Span) (pre : List (Spanned DeclToken)) (spRP : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    (∀ pr ∈ ps, validUserIdent pr.1 = true ∧ declTyWF pr.2) →
    (renderStepParamsToks ps).length + 3 ≤ fuel →
    stripTokenSpans pre = renderStepParamsToks ps →
    ∃ cov', parseStepParamsF fuel lp (pre ++ ⟨.rparen, spRP⟩ :: rem) cov = .ok (ps, ⟨.rparen, spRP⟩ :: rem, cov') := by
  intro ps
  induction ps with
  | nil =>
      intro fuel lp pre spRP rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨cov, rfl⟩
  | cons pr rest ih =>
      rcases pr with ⟨nm, ty⟩
      intro fuel lp pre spRP rem cov hall hfl hst
      have hp0 := hall (nm, ty) (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      cases rest with
      | nil =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨spCl, pTy, rfl, hpTy⟩ := stripTokenSpans_eq_cons h1
          have hflTy : (renderDeclTyToks ty).length + 1 ≤ f := by
            simp only [renderStepParamsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨ct, hty⟩ := parseDeclTy_render ty f pTy (⟨.rparen, spRP⟩ :: rem) cov hp0.2 trivial hflTy hpTy
          refine ⟨ct, ?_⟩
          simp only [List.cons_append] at hty ⊢
          conv => lhs; unfold parseStepParamsF
          simp only [parseUserIdent, hp0.1, ↓reduceIte, hty, Bind.bind, Except.bind, expectTok_self]
      | cons pr2 rest2 =>
          obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨spCl, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          obtain ⟨pTy, p3, rfl, hpTy, h3⟩ := stripTokenSpans_eq_append p2 (renderDeclTyToks ty) (.comma :: renderStepParamsToks (pr2 :: rest2)) (by simpa [renderStepParamsToks, List.append_assoc] using h2)
          obtain ⟨spCm, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h3
          have hflTy : (renderDeclTyToks ty).length + 1 ≤ f := by
            simp only [renderStepParamsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
          have hflR : (renderStepParamsToks (pr2 :: rest2)).length + 3 ≤ f := by
            simp only [renderStepParamsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨ct, hty⟩ := parseDeclTy_render ty f pTy (⟨.comma, spCm⟩ :: pRest ++ ⟨.rparen, spRP⟩ :: rem) cov hp0.2 trivial hflTy hpTy
          obtain ⟨cr, hr⟩ := ih f lp pRest spRP rem ct hrest hflR hpRest
          refine ⟨cr, ?_⟩
          simp only [List.append_assoc, List.cons_append] at hty hr ⊢
          conv => lhs; unfold parseStepParamsF
          simp only [parseUserIdent, hp0.1, ↓reduceIte, hty, hr, Bind.bind, Except.bind, expectTok_self]

private theorem parseShapeLetsF_render : ∀ (ls : List (String × ShapeExpr)) (seed fuel : Nat)
    (pre : List (Spanned DeclToken)) (spEv : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    (∀ l ∈ ls, validUserIdent l.1 = true ∧ shapeExprWF l.2) →
    (renderShapeLetsToks ls seed).length * 6 + 18 ≤ fuel →
    stripTokenSpans pre = renderShapeLetsToks ls seed →
    ∃ ls' cov', parseShapeLetsF fuel (pre ++ ⟨.ident "eval", spEv⟩ :: rem) cov =
        .ok (ls', ⟨.ident "eval", spEv⟩ :: rem, cov') ∧
      ls'.map (fun p => (p.1, p.2.eraseSpans)) = ls.map (fun p => (p.1, p.2.eraseSpans)) := by
  intro ls
  induction ls with
  | nil =>
      intro seed fuel pre spEv rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨[], cov, rfl, rfl⟩
  | cons l rest ih =>
      rcases l with ⟨nm, se⟩
      intro seed fuel pre spEv rem cov hall hfl hst
      have hl0 := hall (nm, se) (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨spLet, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spNm, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spEq, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨pS, p4, rfl, hpS, h4⟩ := stripTokenSpans_eq_append p3 (renderShapeToks se seed) (.semi :: renderShapeLetsToks rest (seed + 1)) (by simpa [renderShapeLetsToks, List.append_assoc] using h3)
      obtain ⟨spSm, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h4
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflS : (renderShapeToks se seed).length * 6 + 7 ≤ f := by
        simp only [renderShapeLetsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflR : (renderShapeLetsToks rest (seed + 1)).length * 6 + 18 ≤ f := by
        simp only [renderShapeLetsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hns : notShapeCont (⟨.semi, spSm⟩ :: pRest ++ ⟨.ident "eval", spEv⟩ :: rem) :=
        ⟨DeclToken.noConfusion, DeclToken.noConfusion, DeclToken.noConfusion, DeclToken.noConfusion⟩
      obtain ⟨se', cs, hs', hse⟩ := parseShapeExprF_render se seed f 0 pS (⟨.semi, spSm⟩ :: pRest ++ ⟨.ident "eval", spEv⟩ :: rem) cov hl0.2 hns hflS hpS
      obtain ⟨rest', cr, hr', hre⟩ := ih (seed + 1) f pRest spEv rem cs hrest hflR hpRest
      refine ⟨(nm, se') :: rest', cr, ?_, by simp [hse, hre]⟩
      simp only [List.append_assoc, List.cons_append] at hs' hr' ⊢
      rw [parseShapeLetsF]; simp only [hl0.1, ↓reduceIte, hs', hr', Bind.bind, Except.bind, expectTok_self]

private theorem parsePlasticityRulesF_render : ∀ (rs : List PlasticityRule) (fuel : Nat)
    (lb : Span) (pre : List (Spanned DeclToken)) (spRB : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    (∀ r ∈ rs, plasticityRuleWF r) →
    (rs.flatMap renderPlasticityRuleToks).length + 3 ≤ fuel →
    stripTokenSpans pre = rs.flatMap renderPlasticityRuleToks →
    ∃ cov', parsePlasticityRulesF fuel lb (pre ++ ⟨.rbrace, spRB⟩ :: rem) cov = .ok (rs, ⟨.rbrace, spRB⟩ :: rem, cov') := by
  intro rs
  induction rs with
  | nil =>
      intro fuel lb pre spRB rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨cov, rfl⟩
  | cons r rest ih =>
      intro fuel lb pre spRB rem cov hall hfl hst
      have hr0 := hall r (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      simp only [List.flatMap_cons] at hfl hst
      obtain ⟨pR, pRest, rfl, hpR, hpRest⟩ := stripTokenSpans_eq_append pre (renderPlasticityRuleToks r) (rest.flatMap renderPlasticityRuleToks) hst
      have hRLen : 1 ≤ (renderPlasticityRuleToks r).length := by cases r <;> simp [renderPlasticityRuleToks]
      have hflRest : (rest.flatMap renderPlasticityRuleToks).length + 3 ≤ f := by
        simp only [List.length_append] at hfl; omega
      obtain ⟨cr, hrec⟩ := ih f lb pRest spRB rem cov hrest hflRest hpRest
      refine ⟨cr, ?_⟩
      cases r with
      | hebbian rate clk =>
          simp only [plasticityRuleWF] at hr0
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpR
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp7, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp8, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          obtain ⟨sp9, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
          have hpNil := stripTokenSpans_eq_nil e9; subst hpNil
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parsePlasticityRulesF]; simp only [parseUserIdent, hr0, ↓reduceIte, hrec, Bind.bind, Except.bind, expectClose_self, expectTok_self]
      | homeostasis bps clk =>
          simp only [plasticityRuleWF] at hr0
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpR
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp7, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp8, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          obtain ⟨sp9, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
          have hpNil := stripTokenSpans_eq_nil e9; subst hpNil
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parsePlasticityRulesF]; simp only [parseUserIdent, hr0, ↓reduceIte, hrec, Bind.bind, Except.bind, expectClose_self, expectTok_self]
      | neurogenesis trig thr clk =>
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpR
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp7, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp8, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          obtain ⟨sp9, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
          obtain ⟨sp10, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
          obtain ⟨sp11, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
          have hpNil := stripTokenSpans_eq_nil e11; subst hpNil
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parsePlasticityRulesF]; simp only [parseUserIdent, hr0.1, hr0.2, ↓reduceIte, hrec, Bind.bind, Except.bind, expectClose_self, expectTok_self]
      | bundleHv tgt clk =>
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpR
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp7, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          have hpNil := stripTokenSpans_eq_nil e7; subst hpNil
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parsePlasticityRulesF]; simp only [parseUserIdent, hr0.1, hr0.2, ↓reduceIte, hrec, Bind.bind, Except.bind, expectClose_self, expectTok_self]
      | consolidate tgt clk =>
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpR
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp7, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          have hpNil := stripTokenSpans_eq_nil e7; subst hpNil
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parsePlasticityRulesF]; simp only [parseUserIdent, hr0.1, hr0.2, ↓reduceIte, hrec, Bind.bind, Except.bind, expectClose_self, expectTok_self]

private theorem parseCortexEntriesF_render : ∀ (es : List CortexEntry) (fuel : Nat)
    (lb : Span) (pre : List (Spanned DeclToken)) (spRB : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    (∀ e ∈ es, cortexEntryWF e) →
    (es.flatMap renderCortexEntryToks).length + 4 ≤ fuel →
    stripTokenSpans pre = es.flatMap renderCortexEntryToks →
    ∃ cov', parseCortexEntriesF fuel lb (pre ++ ⟨.rbrace, spRB⟩ :: rem) cov = .ok (es, ⟨.rbrace, spRB⟩ :: rem, cov') := by
  intro es
  induction es with
  | nil =>
      intro fuel lb pre spRB rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨cov, rfl⟩
  | cons e rest ih =>
      intro fuel lb pre spRB rem cov hall hfl hst
      have he0 := hall e (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      simp only [List.flatMap_cons] at hfl hst
      obtain ⟨pE, pRest, rfl, hpE, hpRest⟩ := stripTokenSpans_eq_append pre (renderCortexEntryToks e) (rest.flatMap renderCortexEntryToks) hst
      have hELen : 3 ≤ (renderCortexEntryToks e).length := by cases e <;> simp [renderCortexEntryToks]
      have hflRest : (rest.flatMap renderCortexEntryToks).length + 4 ≤ f := by
        simp only [List.length_append] at hfl; omega
      cases e with
      | hotState sz =>
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpE
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          have hpNil := stripTokenSpans_eq_nil e5; subst hpNil
          obtain ⟨cr, hrec⟩ := ih f lb pRest spRB rem cov hrest hflRest hpRest
          refine ⟨cr, ?_⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parseCortexEntriesF]; simp only [parseByteSize, hrec, Bind.bind, Except.bind, expectTok_self]
      | weights k p clk =>
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpE
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp7, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp8, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          obtain ⟨sp9, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
          have hpNil := stripTokenSpans_eq_nil e9; subst hpNil
          obtain ⟨cr, hrec⟩ := ih f lb pRest spRB rem cov hrest hflRest hpRest
          refine ⟨cr, ?_⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parseCortexEntriesF]; simp only [parseUserIdent, he0.1, he0.2, ↓reduceIte, hrec, Bind.bind, Except.bind, expectClose_self, expectTok_self]
      | dendrites k clk =>
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpE
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          have hpNil := stripTokenSpans_eq_nil e6; subst hpNil
          obtain ⟨cr, hrec⟩ := ih f lb pRest spRB rem cov hrest hflRest hpRest
          refine ⟨cr, ?_⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parseCortexEntriesF]; simp only [parseUserIdent, he0.1, he0.2, ↓reduceIte, hrec, Bind.bind, Except.bind, expectTok_self]
      | transform k =>
          simp only [cortexEntryWF] at he0
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpE
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          have hpNil := stripTokenSpans_eq_nil e4; subst hpNil
          obtain ⟨cr, hrec⟩ := ih f lb pRest spRB rem cov hrest hflRest hpRest
          refine ⟨cr, ?_⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parseCortexEntriesF]; simp only [he0, ↓reduceIte, hrec, Bind.bind, Except.bind, expectTok_self]
      | memory k b clk =>
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpE
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp7, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp8, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          obtain ⟨sp9, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
          have hpNil := stripTokenSpans_eq_nil e9; subst hpNil
          obtain ⟨cr, hrec⟩ := ih f lb pRest spRB rem cov hrest hflRest hpRest
          refine ⟨cr, ?_⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parseCortexEntriesF]; simp only [parseUserIdent, he0.1, he0.2, ↓reduceIte, hrec, Bind.bind, Except.bind, expectClose_self, expectTok_self]
      | coldBank sl lr del clk =>
          simp only [cortexEntryWF] at he0
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpE
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp7, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp8, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          obtain ⟨sp9, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
          obtain ⟨sp10, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
          obtain ⟨sp11, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
          obtain ⟨sp12, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
          obtain ⟨sp13, q13, rfl, e13⟩ := stripTokenSpans_eq_cons e12
          obtain ⟨sp14, q14, rfl, e14⟩ := stripTokenSpans_eq_cons e13
          obtain ⟨sp15, q15, rfl, e15⟩ := stripTokenSpans_eq_cons e14
          obtain ⟨sp16, q16, rfl, e16⟩ := stripTokenSpans_eq_cons e15
          obtain ⟨sp17, q17, rfl, e17⟩ := stripTokenSpans_eq_cons e16
          obtain ⟨sp18, q18, rfl, e18⟩ := stripTokenSpans_eq_cons e17
          obtain ⟨sp19, q19, rfl, e19⟩ := stripTokenSpans_eq_cons e18
          have hpNil := stripTokenSpans_eq_nil e19; subst hpNil
          obtain ⟨cr, hrec⟩ := ih f lb pRest spRB rem cov hrest hflRest hpRest
          refine ⟨cr, ?_⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parseCortexEntriesF]; simp only [parseByteSize, parseUserIdent, he0, ↓reduceIte, hrec, Bind.bind, Except.bind, expectTok_self, expectKw_self, expectClose_self]
      | formulaSlab b m lr del clk =>
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpE
          obtain ⟨sp2, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp3, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp4, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp5, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp6, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp7, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp8, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          obtain ⟨sp9, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
          obtain ⟨sp10, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
          obtain ⟨sp11, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
          obtain ⟨sp12, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
          obtain ⟨sp13, q13, rfl, e13⟩ := stripTokenSpans_eq_cons e12
          obtain ⟨sp14, q14, rfl, e14⟩ := stripTokenSpans_eq_cons e13
          obtain ⟨sp15, q15, rfl, e15⟩ := stripTokenSpans_eq_cons e14
          obtain ⟨sp16, q16, rfl, e16⟩ := stripTokenSpans_eq_cons e15
          obtain ⟨sp17, q17, rfl, e17⟩ := stripTokenSpans_eq_cons e16
          obtain ⟨sp18, q18, rfl, e18⟩ := stripTokenSpans_eq_cons e17
          obtain ⟨sp19, q19, rfl, e19⟩ := stripTokenSpans_eq_cons e18
          obtain ⟨sp20, q20, rfl, e20⟩ := stripTokenSpans_eq_cons e19
          obtain ⟨sp21, q21, rfl, e21⟩ := stripTokenSpans_eq_cons e20
          obtain ⟨sp22, q22, rfl, e22⟩ := stripTokenSpans_eq_cons e21
          obtain ⟨sp23, q23, rfl, e23⟩ := stripTokenSpans_eq_cons e22
          obtain ⟨sp24, q24, rfl, e24⟩ := stripTokenSpans_eq_cons e23
          have hpNil := stripTokenSpans_eq_nil e24; subst hpNil
          obtain ⟨cr, hrec⟩ := ih f lb pRest spRB rem cov hrest hflRest hpRest
          refine ⟨cr, ?_⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrec ⊢
          rw [parseCortexEntriesF]; simp only [parseByteSize, parseUserIdent, he0.1, he0.2.1, he0.2.2, Bool.and_self, ↓reduceIte, hrec, Bind.bind, Except.bind, expectTok_self, expectKw_self, expectClose_self]
      | plasticity rs =>
          obtain ⟨sp1, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hpE
          obtain ⟨spPLB, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨pRs, q3, rfl, hpRs, e3⟩ := stripTokenSpans_eq_append q2 (rs.flatMap renderPlasticityRuleToks) [.rbrace] (by simpa [renderCortexEntryToks, List.append_assoc] using e2)
          obtain ⟨spPRB, qEnd, rfl, hEnd⟩ := stripTokenSpans_eq_cons e3
          have hpNil := stripTokenSpans_eq_nil hEnd; subst hpNil
          have hflRs : (rs.flatMap renderPlasticityRuleToks).length + 3 ≤ f := by
            simp only [renderCortexEntryToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨crs, hrs⟩ := parsePlasticityRulesF_render rs f spPLB pRs spPRB (pRest ++ ⟨.rbrace, spRB⟩ :: rem) cov he0 hflRs hpRs
          obtain ⟨cr, hrec⟩ := ih f lb pRest spRB rem crs hrest hflRest hpRest
          refine ⟨cr, ?_⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hrs hrec ⊢
          rw [parseCortexEntriesF]; simp only [hrs, hrec, Bind.bind, Except.bind, expectClose_self]

private theorem parseTunePassesF_render : ∀ (ps : List TunePass) (fuel : Nat)
    (pre : List (Spanned DeclToken)) (spS : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    ps ≠ [] →
    (∀ p ∈ ps, validUserIdent p.name = true) →
    (renderTunePassesToks ps).length + 3 ≤ fuel →
    stripTokenSpans pre = renderTunePassesToks ps →
    ∃ cov', parseTunePassesF fuel (pre ++ ⟨.semi, spS⟩ :: rem) cov = .ok (ps, ⟨.semi, spS⟩ :: rem, cov') := by
  intro ps
  induction ps with
  | nil => intro _ _ _ _ _ hne; exact False.elim (hne rfl)
  | cons p rest ih =>
      intro fuel pre spS rem cov _ hall hfl hst
      have hp0 := hall p (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      cases rest with
      | nil =>
          cases harg : p.arg with
          | none =>
              simp only [renderTunePassesToks, harg, List.append_nil] at hst
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              have hpNil := stripTokenSpans_eq_nil h1; subst hpNil
              refine ⟨cov, ?_⟩
              simp only [List.cons_append, List.nil_append, parseTunePassesF, parseUserIdent, hp0, ↓reduceIte, Bind.bind, Except.bind]
              cases p; simp only at harg; subst harg; rfl
          | some n =>
              simp only [renderTunePassesToks, harg] at hst
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              obtain ⟨sp2, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
              obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
              obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
              have hpNil := stripTokenSpans_eq_nil h4; subst hpNil
              refine ⟨cov, ?_⟩
              simp only [List.cons_append, List.nil_append, parseTunePassesF, parseUserIdent, hp0, ↓reduceIte, Bind.bind, Except.bind, expectClose_self]
              cases p; simp only at harg; subst harg; rfl
      | cons p2 rest2 =>
          cases harg : p.arg with
          | none =>
              simp only [renderTunePassesToks, harg, List.append_nil, List.cons_append, List.nil_append] at hfl hst
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              obtain ⟨spPl, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h1
              have hflR : (renderTunePassesToks (p2 :: rest2)).length + 3 ≤ f := by
                simp only [List.length_cons] at hfl; omega
              obtain ⟨cr, hr⟩ := ih f pRest spS rem cov (List.cons_ne_nil _ _) hrest hflR hpRest
              refine ⟨cr, ?_⟩
              simp only [List.cons_append] at hr ⊢
              rw [parseTunePassesF]; simp only [parseUserIdent, hp0, ↓reduceIte, hr, Bind.bind, Except.bind]
              cases p; simp only at harg; subst harg; rfl
          | some n =>
              simp only [renderTunePassesToks, harg, List.cons_append, List.nil_append] at hfl hst
              obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
              obtain ⟨sp2, p2', rfl, h2⟩ := stripTokenSpans_eq_cons h1
              obtain ⟨sp3, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
              obtain ⟨sp4, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
              obtain ⟨spPl, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h4
              have hflR : (renderTunePassesToks (p2 :: rest2)).length + 3 ≤ f := by
                simp only [List.length_cons] at hfl; omega
              obtain ⟨cr, hr⟩ := ih f pRest spS rem cov (List.cons_ne_nil _ _) hrest hflR hpRest
              refine ⟨cr, ?_⟩
              simp only [List.cons_append] at hr ⊢
              rw [parseTunePassesF]; simp only [parseUserIdent, hp0, ↓reduceIte, hr, Bind.bind, Except.bind, expectClose_self]
              cases p; simp only at harg; subst harg; rfl

private theorem parseTuneEntriesF_render : ∀ (es : List TuneEntry) (fuel : Nat)
    (lb : Span) (pre : List (Spanned DeclToken)) (spRB : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    (∀ e ∈ es, validUserIdent e.target = true ∧ e.passes ≠ [] ∧ ∀ p ∈ e.passes, validUserIdent p.name = true) →
    (renderTuneEntriesToks es).length + 4 ≤ fuel →
    stripTokenSpans pre = renderTuneEntriesToks es →
    ∃ cov', parseTuneEntriesF fuel lb (pre ++ ⟨.rbrace, spRB⟩ :: rem) cov = .ok (es, ⟨.rbrace, spRB⟩ :: rem, cov') := by
  intro es
  induction es with
  | nil =>
      intro fuel lb pre spRB rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨cov, rfl⟩
  | cons e rest ih =>
      intro fuel lb pre spRB rem cov hall hfl hst
      have he0 := hall e (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      obtain ⟨sp1, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spCl, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨pPs, p3, rfl, hpPs, h3⟩ := stripTokenSpans_eq_append p2 (renderTunePassesToks e.passes) (.semi :: renderTuneEntriesToks rest) (by simpa [renderTuneEntriesToks, List.append_assoc] using h2)
      obtain ⟨spS, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h3
      have hflP : (renderTunePassesToks e.passes).length + 3 ≤ f := by
        simp only [renderTuneEntriesToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflR : (renderTuneEntriesToks rest).length + 4 ≤ f := by
        simp only [renderTuneEntriesToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨cp, hps⟩ := parseTunePassesF_render e.passes f pPs spS (pRest ++ ⟨.rbrace, spRB⟩ :: rem) cov he0.2.1 he0.2.2 hflP hpPs
      obtain ⟨cr, hr⟩ := ih f lb pRest spRB rem cp hrest hflR hpRest
      refine ⟨cr, ?_⟩
      simp only [List.append_assoc, List.cons_append] at hps hr ⊢
      conv => lhs; unfold parseTuneEntriesF
      simp only [parseUserIdent, he0.1, ↓reduceIte, hps, hr, Bind.bind, Except.bind, expectTok_self]

private theorem parseTestAssertsF_render : ∀ (es : List DeclExpr) (seed fuel : Nat)
    (lb : Span) (pre : List (Spanned DeclToken)) (spRB : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    declExprListWF es →
    (renderTestAssertsToks es seed).length * 7 + 20 ≤ fuel →
    stripTokenSpans pre = renderTestAssertsToks es seed →
    ∃ es' cov', parseTestAssertsF fuel lb (pre ++ ⟨.rbrace, spRB⟩ :: rem) cov =
        .ok (es', ⟨.rbrace, spRB⟩ :: rem, cov') ∧
      eraseExprList es' = eraseExprList es := by
  intro es
  induction es with
  | nil =>
      intro seed fuel lb pre spRB rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨[], cov, rfl, rfl⟩
  | cons e rest ih =>
      intro seed fuel lb pre spRB rem cov ⟨he, hrest⟩ hfl hst
      obtain ⟨spA, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨pE, p2, rfl, hpE, h2⟩ := stripTokenSpans_eq_append p1 (renderExprToks e seed) (.semi :: renderTestAssertsToks rest (seed + 1)) (by simpa [renderTestAssertsToks, List.append_assoc] using h1)
      obtain ⟨spS, pRest, rfl, hpRest⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hflE : (renderExprToks e seed).length * 7 + 17 ≤ f := by
        simp only [renderTestAssertsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflR : (renderTestAssertsToks rest (seed + 1)).length * 7 + 20 ≤ f := by
        simp only [renderTestAssertsToks, List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core e seed f 0 pE (⟨.semi, spS⟩ :: pRest ++ ⟨.rbrace, spRB⟩ :: rem) cov he (notExprCont_semi _ _) hflE hpE
      obtain ⟨rest', cr, hr', hre⟩ := ih (seed + 1) f lb pRest spRB rem ce hrest hflR hpRest
      refine ⟨e' :: rest', cr, ?_, by simp [eraseExprList, hee, hre]⟩
      simp only [List.append_assoc, List.cons_append] at he' hr' ⊢
      rw [parseTestAssertsF]; simp only [he', hr', Bind.bind, Except.bind, expectTok_self]

private theorem renderWorldItemToks_head_ident (it : WorldItem) (seed : Nat) :
    ∃ kw tail, renderWorldItemToks it seed = .ident kw :: tail := by
  cases it with
  | importDecl _ => exact ⟨"import", _, rfl⟩
  | typeDecl d => cases hb : d.body <;> (simp only [renderWorldItemToks, hb]; exact ⟨"type", _, rfl⟩)
  | indexDecl _ => exact ⟨"index", _, rfl⟩
  | poolDecl _ => exact ⟨"pool", _, rfl⟩
  | clockDecl _ => exact ⟨"clock", _, rfl⟩
  | fieldDecl _ => exact ⟨"field", _, rfl⟩
  | channelDecl _ => exact ⟨"channel", _, rfl⟩
  | entityDecl _ => exact ⟨"entity", _, rfl⟩
  | htableDecl _ => exact ⟨"htable", _, rfl⟩
  | shapeDecl _ => exact ⟨"shape", _, rfl⟩
  | cortexDecl _ => exact ⟨"cortex", _, rfl⟩
  | stepDecl _ => exact ⟨"step", _, rfl⟩
  | dynamicsDecl _ => exact ⟨"dynamics", _, rfl⟩
  | lawDecl _ => exact ⟨"law", _, rfl⟩
  | probeDecl _ => exact ⟨"probe", _, rfl⟩
  | tuneDecl _ => exact ⟨"tune", _, rfl⟩
  | bundleDecl _ => exact ⟨"bundle", _, rfl⟩
  | testDecl _ => exact ⟨"test", _, rfl⟩

private theorem parseStepAccess_render (flag : Bool) (name : String)
    (pre rem : List (Spanned DeclToken)) (tail : List DeclToken)
    (h : stripTokenSpans pre = stepAccessToks flag ++ .ident name :: tail) :
    ∃ sp next, stepAccess (pre ++ rem) = (flag,⟨.ident name,sp⟩ :: (next ++ rem)) ∧
      stripTokenSpans next = tail := by
  cases flag with
  | false =>
    simp only [stepAccessToks, Bool.false_eq_true, ↓reduceIte, List.nil_append] at h
    obtain ⟨sp,next,rfl,eq⟩ := stripTokenSpans_eq_cons h
    exact ⟨sp,next,rfl,eq⟩
  | true =>
    simp only [stepAccessToks, ↓reduceIte, List.cons_append, List.nil_append] at h
    obtain ⟨atSp,r1,rfl,e1⟩ := stripTokenSpans_eq_cons h
    obtain ⟨tagSp,r2,rfl,e2⟩ := stripTokenSpans_eq_cons e1
    obtain ⟨sp,next,rfl,eq⟩ := stripTokenSpans_eq_cons e2
    exact ⟨sp,next,rfl,eq⟩

set_option maxHeartbeats 600000 in
private theorem parseWorldItemF_render (it : WorldItem) (seed fuel : Nat)
    (pre rem : List (Spanned DeclToken)) (cov : BitVec 64)
    (hwf : worldItemWF it)
    (hfl : (renderWorldItemToks it seed).length * 7 + 22 ≤ fuel)
    (hst : stripTokenSpans pre = renderWorldItemToks it seed) :
    ∃ it' cov', parseWorldItemF fuel (pre ++ rem) cov = .ok (it', rem, cov') ∧
      it'.eraseSpans = it.eraseSpans := by
  cases it with
  | importDecl d =>
      simp only [renderWorldItemToks] at hfl hst
      obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨spP, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
      obtain ⟨spAs, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
      obtain ⟨spAl, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
      cases hargs : d.args with
      | nil =>
          simp only [hargs, List.isEmpty_nil, ↓reduceIte, List.nil_append] at h4
          obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h4
          have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
          refine ⟨.importDecl { d with span := spanJoin sp0 spS }, cov, ?_, by simp [WorldItem.eraseSpans]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseImportDeclF,
            parseUserIdent, hwf.2.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self]
          cases d; simp only at hargs; subst hargs; rfl
      | cons a rest =>
          simp only [hargs, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.nil_append] at hfl h4
          obtain ⟨spLT, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
          obtain ⟨pAs, p6, rfl, hpAs, h6⟩ := stripTokenSpans_eq_append p5 (renderModuleArgsToks (a :: rest)) [.gt, .semi] (by simpa [List.append_assoc] using h5)
          obtain ⟨spGT, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
          obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h7
          have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
          have hflA : (renderModuleArgsToks (a :: rest)).length + 3 ≤ fuel := by
            simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          have hwfA : ∀ x ∈ (a :: rest), moduleArgWF x := by rw [← hargs]; exact hwf.2.2
          obtain ⟨ca, ha⟩ := parseModuleArgsF_render (a :: rest) fuel spLT pAs spGT (⟨.semi, spS⟩ :: rem) cov hwfA hflA hpAs
          refine ⟨.importDecl { d with span := spanJoin sp0 spS }, ca, ?_, by simp [WorldItem.eraseSpans]⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at ha ⊢
          rw [parseWorldItemF]; simp only [parseImportDeclF, parseUserIdent, hwf.2.1, ↓reduceIte, ha, Bind.bind, Except.bind, expectCloseGt_self, expectTok_self]
          cases d; simp only at hargs; subst hargs; rfl
  | typeDecl d =>
      cases hb : d.body with
      | enumT vs =>
          simp only [renderWorldItemToks, hb] at hfl hst
          simp only [worldItemWF, hb] at hwf
          obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨spN, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          obtain ⟨spEq, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
          obtain ⟨spEn, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
          obtain ⟨spLB, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
          obtain ⟨pVs, p6, rfl, hpVs, h6⟩ := stripTokenSpans_eq_append p5 (renderEnumVariantsToks vs) [.rbrace, .semi] (by simpa [List.append_assoc] using h5)
          obtain ⟨spRB, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
          obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h7
          have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
          have hflV : (renderEnumVariantsToks vs).length + 3 ≤ fuel := by
            simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨cv, hv⟩ := parseEnumVariantsF_render vs fuel spLB pVs spRB (⟨.semi, spS⟩ :: rem) cov hwf.2 hflV hpVs
          refine ⟨.typeDecl { name := d.name, body := .enumT vs, span := spanJoin sp0 spS }, cv ||| covBit 0, ?_, by simp [WorldItem.eraseSpans, hb]⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hv ⊢
          rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, hv, Bind.bind, Except.bind, expectTok_self, expectClose_self]
      | recordT fs =>
          simp only [renderWorldItemToks, hb] at hfl hst
          simp only [worldItemWF, hb] at hwf
          obtain ⟨sp0, p1, rfl, h1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨spN, p2, rfl, h2⟩ := stripTokenSpans_eq_cons h1
          obtain ⟨spEq, p3, rfl, h3⟩ := stripTokenSpans_eq_cons h2
          obtain ⟨spRc, p4, rfl, h4⟩ := stripTokenSpans_eq_cons h3
          obtain ⟨spLB, p5, rfl, h5⟩ := stripTokenSpans_eq_cons h4
          obtain ⟨pFs, p6, rfl, hpFs, h6⟩ := stripTokenSpans_eq_append p5 (renderRecordFieldsToks fs) [.rbrace, .semi] (by simpa [List.append_assoc] using h5)
          obtain ⟨spRB, p7, rfl, h7⟩ := stripTokenSpans_eq_cons h6
          obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons h7
          have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
          have hflF : (renderRecordFieldsToks fs).length + 3 ≤ fuel := by
            simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨cf, hf'⟩ := parseRecordFieldsF_render fs fuel spLB pFs spRB (⟨.semi, spS⟩ :: rem) cov hwf.2 hflF hpFs
          refine ⟨.typeDecl { name := d.name, body := .recordT fs, span := spanJoin sp0 spS }, cf ||| covBit 1, ?_, by simp [WorldItem.eraseSpans, hb]⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at hf' ⊢
          rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, hf', Bind.bind, Except.bind, expectTok_self, expectClose_self]
  | indexDecl d =>
      cases hk : d.kind with
      | fin n =>
          simp only [renderWorldItemToks, hk, worldItemWF] at hfl hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          have hpNil := stripTokenSpans_eq_nil e8; subst hpNil
          refine ⟨.indexDecl { name := d.name, kind := .fin n, span := spanJoin sp0 sp7 }, cov ||| covBit 2, ?_, by simp [WorldItem.eraseSpans, hk]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]
      | morton2d n =>
          simp only [renderWorldItemToks, hk, worldItemWF] at hfl hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          have hpNil := stripTokenSpans_eq_nil e8; subst hpNil
          refine ⟨.indexDecl { name := d.name, kind := .morton2d n, span := spanJoin sp0 sp7 }, cov ||| covBit 3, ?_, by simp [WorldItem.eraseSpans, hk]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]
      | grid2d nx ny =>
          simp only [renderWorldItemToks, hk, worldItemWF] at hfl hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
          obtain ⟨sp9, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
          have hpNil := stripTokenSpans_eq_nil e10; subst hpNil
          refine ⟨.indexDecl { name := d.name, kind := .grid2d nx ny, span := spanJoin sp0 sp9 }, cov ||| covBit 3, ?_, by simp [WorldItem.eraseSpans, hk]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]
      | morton3d n =>
          simp only [renderWorldItemToks, hk, worldItemWF] at hfl hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          have hpNil := stripTokenSpans_eq_nil e8; subst hpNil
          refine ⟨.indexDecl { name := d.name, kind := .morton3d n, span := spanJoin sp0 sp7 }, cov ||| covBit 3, ?_, by simp [WorldItem.eraseSpans, hk]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]
      | grid3d nx ny nz =>
          simp only [renderWorldItemToks, hk, worldItemWF] at hfl hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
          obtain ⟨sp9, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
          obtain ⟨sp10, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
          obtain ⟨sp11, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
          have hpNil := stripTokenSpans_eq_nil e12; subst hpNil
          refine ⟨.indexDecl { name := d.name, kind := .grid3d nx ny nz, span := spanJoin sp0 sp11 }, cov ||| covBit 3, ?_, by simp [WorldItem.eraseSpans, hk]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]
      | prod l r =>
          simp only [renderWorldItemToks, hk, worldItemWF] at hfl hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          have hpNil := stripTokenSpans_eq_nil e7; subst hpNil
          refine ⟨.indexDecl { name := d.name, kind := .prod l r, span := spanJoin sp0 sp6 }, cov ||| covBit 2, ?_, by simp [WorldItem.eraseSpans, hk]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, hwf.2.1, hwf.2.2, Bool.and_self, ↓reduceIte, Bind.bind, Except.bind, expectTok_self]
      | neighbors b rad bm =>
          simp only [renderWorldItemToks, hk, worldItemWF] at hfl hst hwf
          cases bm with
          | clamp =>
              obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
              obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
              obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
              obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
              obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
              obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
              obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
              obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
              obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
              obtain ⟨sp9, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
              obtain ⟨sp10, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
              obtain ⟨sp11, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
              obtain ⟨sp12, q13, rfl, e13⟩ := stripTokenSpans_eq_cons e12
              obtain ⟨sp13, q14, rfl, e14⟩ := stripTokenSpans_eq_cons e13
              obtain ⟨sp14, q15, rfl, e15⟩ := stripTokenSpans_eq_cons e14
              obtain ⟨sp15, q16, rfl, e16⟩ := stripTokenSpans_eq_cons e15
              have hpNil := stripTokenSpans_eq_nil e16; subst hpNil
              refine ⟨.indexDecl { name := d.name, kind := .neighbors b rad .clamp, span := spanJoin sp0 sp15 }, cov ||| covBit 4, ?_, by simp [WorldItem.eraseSpans, hk]⟩
              simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, hwf.2, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self, beq_self_eq_true]
          | wrap =>
              obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
              obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
              obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
              obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
              obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
              obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
              obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
              obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
              obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
              obtain ⟨sp9, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
              obtain ⟨sp10, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
              obtain ⟨sp11, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
              obtain ⟨sp12, q13, rfl, e13⟩ := stripTokenSpans_eq_cons e12
              obtain ⟨sp13, q14, rfl, e14⟩ := stripTokenSpans_eq_cons e13
              obtain ⟨sp14, q15, rfl, e15⟩ := stripTokenSpans_eq_cons e14
              obtain ⟨sp15, q16, rfl, e16⟩ := stripTokenSpans_eq_cons e15
              have hpNil := stripTokenSpans_eq_nil e16; subst hpNil
              refine ⟨.indexDecl { name := d.name, kind := .neighbors b rad .wrap, span := spanJoin sp0 sp15 }, cov ||| covBit 4, ?_, by simp [WorldItem.eraseSpans, hk]⟩
              simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, hwf.2, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]; rfl
          | zero =>
              obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
              obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
              obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
              obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
              obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
              obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
              obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
              obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
              obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
              obtain ⟨sp9, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
              obtain ⟨sp10, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
              obtain ⟨sp11, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
              obtain ⟨sp12, q13, rfl, e13⟩ := stripTokenSpans_eq_cons e12
              obtain ⟨sp13, q14, rfl, e14⟩ := stripTokenSpans_eq_cons e13
              obtain ⟨sp14, q15, rfl, e15⟩ := stripTokenSpans_eq_cons e14
              obtain ⟨sp15, q16, rfl, e16⟩ := stripTokenSpans_eq_cons e15
              have hpNil := stripTokenSpans_eq_nil e16; subst hpNil
              refine ⟨.indexDecl { name := d.name, kind := .neighbors b rad .zero, span := spanJoin sp0 sp15 }, cov ||| covBit 4, ?_, by simp [WorldItem.eraseSpans, hk]⟩
              simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, hwf.2, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]; rfl
  | poolDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
      obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
      obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
      obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
      obtain ⟨sp9, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
      have hpNil := stripTokenSpans_eq_nil e10; subst hpNil
      refine ⟨.poolDecl { d with span := spanJoin sp0 sp9 }, cov ||| covBit 5, ?_, by simp [WorldItem.eraseSpans]⟩
      simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectKw_self, expectClose_self]
  | clockDecl d =>
      cases hr : d.rate with
      | rate1x =>
          simp only [renderWorldItemToks, hr, worldItemWF] at hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          have hpNil := stripTokenSpans_eq_nil e7; subst hpNil
          refine ⟨.clockDecl { name := d.name, rate := .rate1x, span := spanJoin sp0 sp6 }, cov ||| covBit 6, ?_, by simp [WorldItem.eraseSpans, hr]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self]
      | rate4x =>
          simp only [renderWorldItemToks, hr, worldItemWF] at hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          have hpNil := stripTokenSpans_eq_nil e7; subst hpNil
          refine ⟨.clockDecl { name := d.name, rate := .rate4x, span := spanJoin sp0 sp6 }, cov ||| covBit 7, ?_, by simp [WorldItem.eraseSpans, hr]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self]
      | rate16x =>
          simp only [renderWorldItemToks, hr, worldItemWF] at hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          have hpNil := stripTokenSpans_eq_nil e7; subst hpNil
          refine ⟨.clockDecl { name := d.name, rate := .rate16x, span := spanJoin sp0 sp6 }, cov ||| covBit 8, ?_, by simp [WorldItem.eraseSpans, hr]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self]
      | rate64x =>
          simp only [renderWorldItemToks, hr, worldItemWF] at hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          have hpNil := stripTokenSpans_eq_nil e7; subst hpNil
          refine ⟨.clockDecl { name := d.name, rate := .rate64x, span := spanJoin sp0 sp6 }, cov ||| covBit 9, ?_, by simp [WorldItem.eraseSpans, hr]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self]
      | whenClock c =>
          simp only [renderWorldItemToks, hr, worldItemWF] at hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          have hpNil := stripTokenSpans_eq_nil e8; subst hpNil
          refine ⟨.clockDecl { name := d.name, rate := .whenClock c, span := spanJoin sp0 sp7 }, cov ||| covBit 10, ?_, by simp [WorldItem.eraseSpans, hr]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, hwf.2, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]
      | delayClock k =>
          simp only [renderWorldItemToks, hr, worldItemWF] at hst hwf
          obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
          obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
          obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          have hpNil := stripTokenSpans_eq_nil e8; subst hpNil
          refine ⟨.clockDecl { name := d.name, rate := .delayClock k, span := spanJoin sp0 sp7 }, cov ||| covBit 11, ?_, by simp [WorldItem.eraseSpans, hr]⟩
          simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, hwf.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]
  | fieldDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
      obtain ⟨pTy, q7, rfl, hpTy, e7⟩ := stripTokenSpans_eq_append q6 (renderDeclTyToks d.ty)
        (.assign :: renderFieldInit d.initVal d.initAt d.initHex ++ renderStateAnnotToks d.clk d.blanket ++ [.semi])
        (by simpa [List.append_assoc] using e6)
      obtain ⟨spEq, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
      obtain ⟨pIv, q9, rfl, hpIv, e9⟩ := stripTokenSpans_eq_append q8
        (renderFieldInit d.initVal d.initAt d.initHex) (renderStateAnnotToks d.clk d.blanket ++ [.semi])
        (by simpa [List.append_assoc] using e8)
      obtain ⟨pAn, q10, rfl, hpAn, e10⟩ := stripTokenSpans_eq_append q9 (renderStateAnnotToks d.clk d.blanket) [.semi] (by simpa [List.append_assoc] using e9)
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e10
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      have hflTy : (renderDeclTyToks d.ty).length + 1 ≤ fuel := by
        simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨ct, hty⟩ := parseDeclTy_render d.ty fuel pTy
        (⟨.assign, spEq⟩ :: pIv ++ pAn ++ ⟨.semi, spS⟩ :: rem) cov hwf.2.2.1 trivial hflTy hpTy
      have hiv := parseFieldInit_render d.ty d.initVal d.initAt d.initHex hwf.2.2.2.2 pIv (pAn ++ ⟨.semi, spS⟩ :: rem) hpIv
      have han := parseStateAnnotations_render d.clk d.blanket pAn (⟨.semi, spS⟩ :: rem) hwf.2.2.2.1 trivial hpAn
      refine ⟨.fieldDecl { d with span := spanJoin sp0 spS }, ct ||| covBit 12, ?_, by simp [WorldItem.eraseSpans]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hty hiv han ⊢
      rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, hwf.2.1, ↓reduceIte, hty, hiv, han, Bind.bind, Except.bind, expectTok_self, expectClose_self]
  | channelDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
      obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
      obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
      obtain ⟨pTy, q9, rfl, hpTy, e9⟩ := stripTokenSpans_eq_append q8 (renderDeclTyToks d.ty) [.at, .ident (match d.dir with | .input => "input" | .output => "output"), .semi] (by simpa [List.append_assoc] using e8)
      obtain ⟨spAt, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
      obtain ⟨spDir, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e11
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      have hflTy : (renderDeclTyToks d.ty).length + 1 ≤ fuel := by
        simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨ct, hty⟩ := parseDeclTy_render d.ty fuel pTy (⟨.at, spAt⟩ :: ⟨.ident (match d.dir with | .input => "input" | .output => "output"), spDir⟩ :: ⟨.semi, spS⟩ :: rem) cov hwf.2 trivial hflTy hpTy
      cases hd : d.dir <;> (
        simp only [hd] at hty ⊢
        refine ⟨.channelDecl { d with span := spanJoin sp0 spS }, ct ||| covBit (match d.dir with | .input => 13 | .output => 14), ?_, by simp [WorldItem.eraseSpans]⟩
        simp only [hd, List.append_assoc, List.cons_append, List.nil_append] at hty ⊢
        rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, hty, Bind.bind, Except.bind, expectTok_self, expectKw_self, expectClose_self])
  | entityDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨pAn, q6, rfl, hpAn, e6⟩ := stripTokenSpans_eq_append q5 (renderStateAnnotToks d.clk d.blanket) (.lbrace :: renderRecordFieldsToks d.fields ++ [.rbrace]) (by simpa [List.append_assoc] using e5)
      obtain ⟨spLB, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
      obtain ⟨pFs, q8, rfl, hpFs, e8⟩ := stripTokenSpans_eq_append q7 (renderRecordFieldsToks d.fields) [.rbrace] (by simpa [List.append_assoc] using e7)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e8
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      have hflF : (renderRecordFieldsToks d.fields).length + 3 ≤ fuel := by
        simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have han := parseStateAnnotations_render d.clk d.blanket pAn (⟨.lbrace, spLB⟩ :: pFs ++ ⟨.rbrace, spRB⟩ :: rem) hwf.2.2.1 trivial hpAn
      obtain ⟨cf, hf'⟩ := parseRecordFieldsF_render d.fields fuel spLB pFs spRB rem cov hwf.2.2.2 hflF hpFs
      refine ⟨.entityDecl { d with span := spanJoin sp0 spRB }, cf ||| covBit 15, ?_, by simp [WorldItem.eraseSpans]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at han hf' ⊢
      rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, hwf.2.1, ↓reduceIte, han, hf', Bind.bind, Except.bind, expectTok_self, expectClose_self]
  | htableDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
      obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
      obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
      obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
      obtain ⟨sp9, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
      obtain ⟨sp10, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
      obtain ⟨sp11, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
      obtain ⟨pK, q13, rfl, hpK, e13⟩ := stripTokenSpans_eq_append q12 (renderDeclTyToks d.keyTy) (.arrow :: renderDeclTyToks d.valTy ++ renderStateAnnotToks d.clk d.blanket ++ [.semi]) (by simpa [List.append_assoc] using e12)
      obtain ⟨spAr, q14, rfl, e14⟩ := stripTokenSpans_eq_cons e13
      obtain ⟨pV, q15, rfl, hpV, e15⟩ := stripTokenSpans_eq_append q14 (renderDeclTyToks d.valTy) (renderStateAnnotToks d.clk d.blanket ++ [.semi]) (by simpa [List.append_assoc] using e14)
      obtain ⟨pAn, q16, rfl, hpAn, e16⟩ := stripTokenSpans_eq_append q15 (renderStateAnnotToks d.clk d.blanket) [.semi] (by simpa [List.append_assoc] using e15)
      obtain ⟨spS, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e16
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      have hflK : (renderDeclTyToks d.keyTy).length + 1 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflV : (renderDeclTyToks d.valTy).length + 1 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hndAn : notDotHead (pAn ++ ⟨.semi, spS⟩ :: rem) := by
        cases hc : d.clk with
        | some c =>
            simp only [renderStateAnnotToks, hc, List.cons_append] at hpAn
            obtain ⟨spA, _, rfl, _⟩ := stripTokenSpans_eq_cons hpAn; trivial
        | none =>
            cases hbk : d.blanket <;> simp only [renderStateAnnotToks, hc, hbk, List.nil_append] at hpAn
            · have h := stripTokenSpans_eq_nil hpAn; subst h; trivial
            · obtain ⟨spA, _, rfl, _⟩ := stripTokenSpans_eq_cons hpAn; trivial
            · obtain ⟨spA, _, rfl, _⟩ := stripTokenSpans_eq_cons hpAn; trivial
            · obtain ⟨spA, _, rfl, _⟩ := stripTokenSpans_eq_cons hpAn; trivial
            · obtain ⟨spA, _, rfl, _⟩ := stripTokenSpans_eq_cons hpAn; trivial
      obtain ⟨ck, hk'⟩ := parseDeclTy_render d.keyTy fuel pK (⟨.arrow, spAr⟩ :: pV ++ pAn ++ ⟨.semi, spS⟩ :: rem) cov hwf.2.1 trivial hflK hpK
      obtain ⟨cv, hv'⟩ := parseDeclTy_render d.valTy fuel pV (pAn ++ ⟨.semi, spS⟩ :: rem) ck hwf.2.2.1 hndAn hflV hpV
      have han := parseStateAnnotations_render d.clk d.blanket pAn (⟨.semi, spS⟩ :: rem) hwf.2.2.2 trivial hpAn
      refine ⟨.htableDecl { d with span := spanJoin sp0 spS }, cv ||| covBit 12, ?_, by simp [WorldItem.eraseSpans]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hk' hv' han ⊢
      rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, hk', hv', han, Bind.bind, Except.bind, expectTok_self, expectKw_self, expectClose_self]
  | shapeDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨spLP, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨spPn, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨spCl, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨pPT, q6, rfl, hpPT, e6⟩ := stripTokenSpans_eq_append q5 (renderDeclTyToks d.paramTy) (.rparen :: .arrow :: renderDeclTyToks d.retTy ++ [.lbrace] ++ renderShapeLetsToks d.lets seed ++ [.ident "eval", .lparen] ++ renderShapeToks d.body (seed + 1) ++ [.comma, .ident d.evalArg, .rparen, .semi, .rbrace]) (by simpa [List.append_assoc] using e5)
      obtain ⟨spRP, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
      obtain ⟨spAr, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
      obtain ⟨pRT, q9, rfl, hpRT, e9⟩ := stripTokenSpans_eq_append q8 (renderDeclTyToks d.retTy) (.lbrace :: renderShapeLetsToks d.lets seed ++ [.ident "eval", .lparen] ++ renderShapeToks d.body (seed + 1) ++ [.comma, .ident d.evalArg, .rparen, .semi, .rbrace]) (by simpa [List.append_assoc] using e8)
      obtain ⟨spLB, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
      obtain ⟨pLs, q11, rfl, hpLs, e11⟩ := stripTokenSpans_eq_append q10 (renderShapeLetsToks d.lets seed) (.ident "eval" :: .lparen :: renderShapeToks d.body (seed + 1) ++ [.comma, .ident d.evalArg, .rparen, .semi, .rbrace]) (by simpa [List.append_assoc] using e10)
      obtain ⟨spEv, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
      obtain ⟨spELP, q13, rfl, e13⟩ := stripTokenSpans_eq_cons e12
      obtain ⟨pBd, q14, rfl, hpBd, e14⟩ := stripTokenSpans_eq_append q13 (renderShapeToks d.body (seed + 1)) [.comma, .ident d.evalArg, .rparen, .semi, .rbrace] (by simpa [List.append_assoc] using e13)
      obtain ⟨spCm, q15, rfl, e15⟩ := stripTokenSpans_eq_cons e14
      obtain ⟨spEA, q16, rfl, e16⟩ := stripTokenSpans_eq_cons e15
      obtain ⟨spERP, q17, rfl, e17⟩ := stripTokenSpans_eq_cons e16
      obtain ⟨spSm, q18, rfl, e18⟩ := stripTokenSpans_eq_cons e17
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e18
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      have hflPT : (renderDeclTyToks d.paramTy).length + 1 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflRT : (renderDeclTyToks d.retTy).length + 1 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflLs : (renderShapeLetsToks d.lets seed).length * 6 + 18 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflBd : (renderShapeToks d.body (seed + 1)).length * 6 + 7 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨c1, hpt⟩ := parseDeclTy_render d.paramTy fuel pPT (⟨.rparen, spRP⟩ :: ⟨.arrow, spAr⟩ :: pRT ++ ⟨.lbrace, spLB⟩ :: pLs ++ ⟨.ident "eval", spEv⟩ :: ⟨.lparen, spELP⟩ :: pBd ++ ⟨.comma, spCm⟩ :: ⟨.ident d.evalArg, spEA⟩ :: ⟨.rparen, spERP⟩ :: ⟨.semi, spSm⟩ :: ⟨.rbrace, spRB⟩ :: rem) cov hwf.2.2.1 trivial hflPT hpPT
      obtain ⟨c2, hrt⟩ := parseDeclTy_render d.retTy fuel pRT (⟨.lbrace, spLB⟩ :: pLs ++ ⟨.ident "eval", spEv⟩ :: ⟨.lparen, spELP⟩ :: pBd ++ ⟨.comma, spCm⟩ :: ⟨.ident d.evalArg, spEA⟩ :: ⟨.rparen, spERP⟩ :: ⟨.semi, spSm⟩ :: ⟨.rbrace, spRB⟩ :: rem) c1 hwf.2.2.2.1 trivial hflRT hpRT
      obtain ⟨ls', c3, hls, hlse⟩ := parseShapeLetsF_render d.lets seed fuel pLs spEv (⟨.lparen, spELP⟩ :: pBd ++ ⟨.comma, spCm⟩ :: ⟨.ident d.evalArg, spEA⟩ :: ⟨.rparen, spERP⟩ :: ⟨.semi, spSm⟩ :: ⟨.rbrace, spRB⟩ :: rem) c2 hwf.2.2.2.2.1 hflLs hpLs
      have hns : notShapeCont (⟨.comma, spCm⟩ :: ⟨.ident d.evalArg, spEA⟩ :: ⟨.rparen, spERP⟩ :: ⟨.semi, spSm⟩ :: ⟨.rbrace, spRB⟩ :: rem) :=
        ⟨DeclToken.noConfusion, DeclToken.noConfusion, DeclToken.noConfusion, DeclToken.noConfusion⟩
      obtain ⟨bd', c4, hbd, hbde⟩ := parseShapeExprF_render d.body (seed + 1) fuel 0 pBd (⟨.comma, spCm⟩ :: ⟨.ident d.evalArg, spEA⟩ :: ⟨.rparen, spERP⟩ :: ⟨.semi, spSm⟩ :: ⟨.rbrace, spRB⟩ :: rem) c3 hwf.2.2.2.2.2.1 hns hflBd hpBd
      refine ⟨.shapeDecl { d with lets := ls', body := bd', span := spanJoin sp0 spRB }, c4 ||| covBit 16, ?_, by simp [WorldItem.eraseSpans, hlse, hbde]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at hpt hrt hls hbd ⊢
      rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, hwf.2.1, hwf.2.2.2.2.2.2, ↓reduceIte, hpt, hrt, hls, hbd, Bind.bind, Except.bind, expectTok_self, expectKw_self, expectClose_self]
  | cortexDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
      obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
      obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
      obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
      obtain ⟨spLB, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
      obtain ⟨pEs, q11, rfl, hpEs, e11⟩ := stripTokenSpans_eq_append q10 (d.entries.flatMap renderCortexEntryToks) [.rbrace] (by simpa [List.append_assoc] using e10)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e11
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      have hflE : (d.entries.flatMap renderCortexEntryToks).length + 4 ≤ fuel := by
        simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨ce, he⟩ := parseCortexEntriesF_render d.entries fuel spLB pEs spRB rem cov hwf.2 hflE hpEs
      refine ⟨.cortexDecl { d with span := spanJoin sp0 spRB }, ce ||| covBit 17, ?_, by simp [WorldItem.eraseSpans]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at he ⊢
      rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, he, Bind.bind, Except.bind, expectTok_self, expectKw_self, expectClose_self]
  | stepDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      simp only [List.append_assoc,List.cons_append,List.nil_append] at hst
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, mode, e2⟩ := parseStepAccess_render d.snapshot d.name q1 rem _ e1
      obtain ⟨spLP, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨pPs, q4, rfl, hpPs, e4⟩ := stripTokenSpans_eq_append q3 (renderStepParamsToks d.params) (.rparen :: .arrow :: renderDeclTyToks d.retTy ++ [.lbrace] ++ renderExprToks d.body seed ++ [.rbrace]) (by simpa [List.append_assoc] using e3)
      obtain ⟨spRP, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨spAr, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
      obtain ⟨pRT, q7, rfl, hpRT, e7⟩ := stripTokenSpans_eq_append q6 (renderDeclTyToks d.retTy) (.lbrace :: renderExprToks d.body seed ++ [.rbrace]) (by simpa [List.append_assoc] using e6)
      obtain ⟨spLB, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
      obtain ⟨pBd, q9, rfl, hpBd, e9⟩ := stripTokenSpans_eq_append q8 (renderExprToks d.body seed) [.rbrace] (by simpa [List.append_assoc] using e8)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e9
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      have hflP : (renderStepParamsToks d.params).length + 3 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflRT : (renderDeclTyToks d.retTy).length + 1 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      have hflBd : (renderExprToks d.body seed).length * 7 + 17 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨c1, hps⟩ := parseStepParamsF_render d.params fuel spLP pPs spRP (⟨.arrow, spAr⟩ :: pRT ++ ⟨.lbrace, spLB⟩ :: pBd ++ ⟨.rbrace, spRB⟩ :: rem) cov hwf.2.1 hflP hpPs
      obtain ⟨c2, hrt⟩ := parseDeclTy_render d.retTy fuel pRT (⟨.lbrace, spLB⟩ :: pBd ++ ⟨.rbrace, spRB⟩ :: rem) c1 hwf.2.2.1 trivial hflRT hpRT
      obtain ⟨bd', c3, hbd, hbde⟩ := parseDeclExprF_render_core d.body seed fuel 0 pBd (⟨.rbrace, spRB⟩ :: rem) c2 hwf.2.2.2 (notExprCont_rbrace _ _) hflBd hpBd
      refine ⟨.stepDecl { d with body := bd', span := spanJoin sp0 spRB }, c3 ||| covBit 18, ?_, by simp [WorldItem.eraseSpans, hbde]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at mode hps hrt hbd ⊢
      rw [parseWorldItemF]; simp only [mode, parseUserIdent, hwf.1, ↓reduceIte, hps, hrt, hbd, Bind.bind, Except.bind, expectTok_self, expectClose_self]
  | dynamicsDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      have htail : ∀ (bk : Option String) (pRest : List (Spanned DeclToken)) (c0 : BitVec 64),
          stripTokenSpans pRest =
            [.lparen, .ident "locality", .colon, .num d.locality, .comma, .ident "rewind", .colon,
             .ident (match d.rewind with | .landauer => "landauer" | .none => "none"), .rparen, .lbrace] ++
            renderDynStmtListToks d.body seed ++ [.rbrace] →
          (renderDynStmtListToks d.body seed).length * 7 + 21 ≤ fuel →
          ∃ b' c' spRB, ((do
              let (lp, r3) ← expectTok .lparen "`(`" (pRest ++ rem)
              let (_, r3') ← expectKw "locality" r3
              let (_, r4) ← expectTok .colon "`:`" r3'
              match r4 with
              | ⟨.num loc, _⟩ :: ⟨.comma, _⟩ :: ⟨.ident "rewind", _⟩ :: ⟨.colon, _⟩ :: r5 => do
                  let (rwMode, r6, c6) ← match r5 with
                    | ⟨.ident "landauer", _⟩ :: ra => .ok (RewindMode.landauer, ra, c0 ||| covBit 32)
                    | ⟨.ident "none", _⟩ :: ra => .ok (RewindMode.none, ra, c0 ||| covBit 33)
                    | _ => failUnexpected r5 "`landauer` or `none`"
                  let (blanket2, r6') ← match r6 with
                    | ⟨.comma, _⟩ :: ⟨.ident "blanket", _⟩ :: ⟨.colon, _⟩ :: restB => do
                        let ((av, _), rb1, _) ← parseUserIdent restB c6
                        .ok (some av, rb1)
                    | _ => .ok (bk, r6)
                  let (_, r7) ← expectClose lp .rparen ")" r6'
                  let (lb, r7') ← expectTok .lbrace "`{`" r7
                  let (body, r8, c8) ← parseDynStmtListF fuel lb r7' c6
                  let (rb, r9) ← expectClose lb .rbrace "}" r8
                  let res : DynamicsDecl :=
                    { name := d.name, clk := d.clk, locality := loc, rewind := rwMode,
                      blanket := blanket2, body := body, span := spanJoin sp0 rb }
                  .ok (WorldItem.dynamicsDecl res, r9, c8 ||| covBit 19)
              | _ => failUnexpected r4 "locality and rewind attributes") : CheckM (POut WorldItem)) =
            .ok (WorldItem.dynamicsDecl { d with blanket := bk, body := b', span := spanJoin sp0 spRB }, rem, c') ∧
              eraseStmtList b' = eraseStmtList d.body := by
        intro bk pRest c0 hpRest hflB
        obtain ⟨spLP, r1, rfl, g1⟩ := stripTokenSpans_eq_cons hpRest
        obtain ⟨spLc, r2, rfl, g2⟩ := stripTokenSpans_eq_cons g1
        obtain ⟨spC1, r3, rfl, g3⟩ := stripTokenSpans_eq_cons g2
        obtain ⟨spLv, r4, rfl, g4⟩ := stripTokenSpans_eq_cons g3
        obtain ⟨spCm, r5, rfl, g5⟩ := stripTokenSpans_eq_cons g4
        obtain ⟨spRw, r6, rfl, g6⟩ := stripTokenSpans_eq_cons g5
        obtain ⟨spC2, r7, rfl, g7⟩ := stripTokenSpans_eq_cons g6
        obtain ⟨spRm, r8, rfl, g8⟩ := stripTokenSpans_eq_cons g7
        obtain ⟨spRP, r9, rfl, g9⟩ := stripTokenSpans_eq_cons g8
        obtain ⟨spLB, r10, rfl, g10⟩ := stripTokenSpans_eq_cons g9
        obtain ⟨pB, r11, rfl, hpB, g11⟩ := stripTokenSpans_eq_append r10 (renderDynStmtListToks d.body seed) [.rbrace] (by simpa [List.append_assoc] using g10)
        obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons g11
        have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
        cases hrw : d.rewind <;> (
          simp only [hrw] at hpB ⊢
          obtain ⟨b', cb, hb', hbe⟩ := parseDynStmtListF_render d.body seed fuel spLB pB spRB rem (c0 ||| covBit (match d.rewind with | .landauer => 32 | .none => 33)) hwf.2.2.2 hflB hpB
          refine ⟨b', cb ||| covBit 19, spRB, ?_, hbe⟩
          simp only [hrw, List.append_assoc, List.cons_append, List.nil_append] at hb' ⊢
          simp only [expectTok_self, expectKw_self, expectClose_self, hb', Bind.bind, Except.bind])
      cases hbk : d.blanket with
      | none =>
          simp only [hbk, List.nil_append] at hfl e4
          have hflB : (renderDynStmtListToks d.body seed).length * 7 + 21 ≤ fuel := by
            simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨b', c', spRB, h2, hbe⟩ := htail none q4 cov e4 hflB
          obtain ⟨spLP, q4t, rfl, _⟩ := stripTokenSpans_eq_cons e4
          refine ⟨.dynamicsDecl { d with body := b', span := spanJoin sp0 spRB }, c', ?_, by simp [WorldItem.eraseSpans, hbe]⟩
          simp only [List.cons_append] at h2 ⊢
          have hdEq : ({ d with blanket := none, body := b', span := spanJoin sp0 spRB } : DynamicsDecl) =
              { d with body := b', span := spanJoin sp0 spRB } := by cases d; simp only at hbk; subst hbk; rfl
          rw [hdEq] at h2
          rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, hwf.2.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self]
          exact h2
      | some a =>
          simp only [hbk, List.cons_append, List.nil_append] at hfl hwf e4
          obtain ⟨spBk, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨spBLP, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
          obtain ⟨spA, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨spBRP, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
          have hflB : (renderDynStmtListToks d.body seed).length * 7 + 21 ≤ fuel := by
            simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨b', c', spRB, h2, hbe⟩ := htail (some a) q8 cov e8 hflB
          refine ⟨.dynamicsDecl { d with body := b', span := spanJoin sp0 spRB }, c', ?_, by simp [WorldItem.eraseSpans, hbe]⟩
          simp only [List.cons_append] at h2 ⊢
          have hdEq : ({ d with blanket := some a, body := b', span := spanJoin sp0 spRB } : DynamicsDecl) =
              { d with body := b', span := spanJoin sp0 spRB } := by cases d; simp only at hbk; subst hbk; rfl
          rw [hdEq] at h2
          rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, hwf.2.1, hwf.2.2.1, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectClose_self]
          exact h2
  | lawDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      cases hc : d.clk with
      | none =>
          simp only [hc, List.nil_append] at hfl e2
          obtain ⟨spLB, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨pE, q4, rfl, hpE, e4⟩ := stripTokenSpans_eq_append q3 (renderExprToks d.expr seed) [.semi, .rbrace] (by simpa [List.append_assoc] using e3)
          obtain ⟨spS, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e5
          have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
          have hflE : (renderExprToks d.expr seed).length * 7 + 17 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core d.expr seed fuel 0 pE (⟨.semi, spS⟩ :: ⟨.rbrace, spRB⟩ :: rem) cov hwf.2.2 (notExprCont_semi _ _) hflE hpE
          refine ⟨.lawDecl { d with expr := e', span := spanJoin sp0 spRB }, ce ||| covBit 20, ?_, by simp [WorldItem.eraseSpans, hee]⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at he' ⊢
          rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, he', Bind.bind, Except.bind, expectTok_self, expectClose_self]
          cases d; simp only at hc; subst hc; rfl
      | some c =>
          simp only [hc, List.cons_append, List.nil_append] at hfl hwf e2
          obtain ⟨spAt, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨spC, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨spLB, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨pE, q6, rfl, hpE, e6⟩ := stripTokenSpans_eq_append q5 (renderExprToks d.expr seed) [.semi, .rbrace] (by simpa [List.append_assoc] using e5)
          obtain ⟨spS, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e7
          have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
          have hflE : (renderExprToks d.expr seed).length * 7 + 17 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core d.expr seed fuel 0 pE (⟨.semi, spS⟩ :: ⟨.rbrace, spRB⟩ :: rem) cov hwf.2.2 (notExprCont_semi _ _) hflE hpE
          refine ⟨.lawDecl { d with expr := e', span := spanJoin sp0 spRB }, ce ||| covBit 20, ?_, by simp [WorldItem.eraseSpans, hee]⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at he' ⊢
          rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, hwf.2.1, ↓reduceIte, he', Bind.bind, Except.bind, expectTok_self, expectClose_self]
          cases d; simp only at hc; subst hc; rfl
  | probeDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      cases hc : d.clk with
      | none =>
          simp only [hc, List.nil_append] at hfl e2
          obtain ⟨spLB, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨pE, q4, rfl, hpE, e4⟩ := stripTokenSpans_eq_append q3 (renderExprToks d.expr seed) [.semi, .rbrace] (by simpa [List.append_assoc] using e3)
          obtain ⟨spS, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e5
          have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
          have hflE : (renderExprToks d.expr seed).length * 7 + 17 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core d.expr seed fuel 0 pE (⟨.semi, spS⟩ :: ⟨.rbrace, spRB⟩ :: rem) cov hwf.2.2 (notExprCont_semi _ _) hflE hpE
          refine ⟨.probeDecl { d with expr := e', span := spanJoin sp0 spRB }, ce ||| covBit 21, ?_, by simp [WorldItem.eraseSpans, hee]⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at he' ⊢
          rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, he', Bind.bind, Except.bind, expectTok_self, expectClose_self]
          cases d; simp only at hc; subst hc; rfl
      | some c =>
          simp only [hc, List.cons_append, List.nil_append] at hfl hwf e2
          obtain ⟨spAt, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
          obtain ⟨spC, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
          obtain ⟨spLB, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
          obtain ⟨pE, q6, rfl, hpE, e6⟩ := stripTokenSpans_eq_append q5 (renderExprToks d.expr seed) [.semi, .rbrace] (by simpa [List.append_assoc] using e5)
          obtain ⟨spS, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
          obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e7
          have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
          have hflE : (renderExprToks d.expr seed).length * 7 + 17 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
          obtain ⟨e', ce, he', hee⟩ := parseDeclExprF_render_core d.expr seed fuel 0 pE (⟨.semi, spS⟩ :: ⟨.rbrace, spRB⟩ :: rem) cov hwf.2.2 (notExprCont_semi _ _) hflE hpE
          refine ⟨.probeDecl { d with expr := e', span := spanJoin sp0 spRB }, ce ||| covBit 21, ?_, by simp [WorldItem.eraseSpans, hee]⟩
          simp only [List.append_assoc, List.cons_append, List.nil_append] at he' ⊢
          rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, hwf.2.1, ↓reduceIte, he', Bind.bind, Except.bind, expectTok_self, expectClose_self]
          cases d; simp only at hc; subst hc; rfl
  | tuneDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨spLB, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨pEs, q4, rfl, hpEs, e4⟩ := stripTokenSpans_eq_append q3 (renderTuneEntriesToks d.entries) [.rbrace] (by simpa [List.append_assoc] using e3)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e4
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      have hflE : (renderTuneEntriesToks d.entries).length + 4 ≤ fuel := by simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨ce, he⟩ := parseTuneEntriesF_render d.entries fuel spLB pEs spRB rem cov hwf.2 hflE hpEs
      refine ⟨.tuneDecl { d with span := spanJoin sp0 spRB }, ce ||| covBit 22, ?_, by simp [WorldItem.eraseSpans]⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at he ⊢
      rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, he, Bind.bind, Except.bind, expectTok_self, expectClose_self]
  | bundleDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨sp2, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
      obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
      obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
      obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
      obtain ⟨sp9, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
      obtain ⟨sp10, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
      obtain ⟨sp11, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
      obtain ⟨sp12, q13, rfl, e13⟩ := stripTokenSpans_eq_cons e12
      obtain ⟨sp13, q14, rfl, e14⟩ := stripTokenSpans_eq_cons e13
      obtain ⟨sp14, q15, rfl, e15⟩ := stripTokenSpans_eq_cons e14
      obtain ⟨sp15, q16, rfl, e16⟩ := stripTokenSpans_eq_cons e15
      obtain ⟨sp16, q17, rfl, e17⟩ := stripTokenSpans_eq_cons e16
      obtain ⟨sp17, q18, rfl, e18⟩ := stripTokenSpans_eq_cons e17
      obtain ⟨sp18, q19, rfl, e19⟩ := stripTokenSpans_eq_cons e18
      obtain ⟨sp19, q20, rfl, e20⟩ := stripTokenSpans_eq_cons e19
      obtain ⟨sp20, q21, rfl, e21⟩ := stripTokenSpans_eq_cons e20
      obtain ⟨sp21, q22, rfl, e22⟩ := stripTokenSpans_eq_cons e21
      obtain ⟨sp22, q23, rfl, e23⟩ := stripTokenSpans_eq_cons e22
      obtain ⟨sp23, q24, rfl, e24⟩ := stripTokenSpans_eq_cons e23
      obtain ⟨sp24, q25, rfl, e25⟩ := stripTokenSpans_eq_cons e24
      obtain ⟨sp25, q26, rfl, e26⟩ := stripTokenSpans_eq_cons e25
      obtain ⟨sp26, q27, rfl, e27⟩ := stripTokenSpans_eq_cons e26
      obtain ⟨sp27, q28, rfl, e28⟩ := stripTokenSpans_eq_cons e27
      obtain ⟨sp28, q29, rfl, e29⟩ := stripTokenSpans_eq_cons e28
      obtain ⟨sp29, q30, rfl, e30⟩ := stripTokenSpans_eq_cons e29
      obtain ⟨sp30, q31, rfl, e31⟩ := stripTokenSpans_eq_cons e30
      obtain ⟨sp31, q32, rfl, e32⟩ := stripTokenSpans_eq_cons e31
      obtain ⟨sp32, q33, rfl, e33⟩ := stripTokenSpans_eq_cons e32
      have hpNil := stripTokenSpans_eq_nil e33; subst hpNil
      refine ⟨.bundleDecl { d with span := spanJoin sp0 sp32 }, cov ||| covBit 23, ?_, by simp [WorldItem.eraseSpans]⟩
      simp only [List.cons_append, List.nil_append, parseWorldItemF, parseUserIdent, parseByteSize,
        hwf.1, hwf.2.1, hwf.2.2.2, ↓reduceIte, Bind.bind, Except.bind, expectTok_self, expectKw_self, expectClose_self]
  | testDecl d =>
      simp only [renderWorldItemToks, worldItemWF] at hfl hst hwf
      obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
      obtain ⟨sp1, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
      obtain ⟨spLP, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
      obtain ⟨sp3, q4, rfl, e4⟩ := stripTokenSpans_eq_cons e3
      obtain ⟨sp4, q5, rfl, e5⟩ := stripTokenSpans_eq_cons e4
      obtain ⟨sp5, q6, rfl, e6⟩ := stripTokenSpans_eq_cons e5
      obtain ⟨sp6, q7, rfl, e7⟩ := stripTokenSpans_eq_cons e6
      obtain ⟨sp7, q8, rfl, e8⟩ := stripTokenSpans_eq_cons e7
      obtain ⟨sp8, q9, rfl, e9⟩ := stripTokenSpans_eq_cons e8
      obtain ⟨sp9, q10, rfl, e10⟩ := stripTokenSpans_eq_cons e9
      obtain ⟨spRP, q11, rfl, e11⟩ := stripTokenSpans_eq_cons e10
      obtain ⟨spLB, q12, rfl, e12⟩ := stripTokenSpans_eq_cons e11
      obtain ⟨pAs, q13, rfl, hpAs, e13⟩ := stripTokenSpans_eq_append q12 (renderTestAssertsToks d.assertions seed) [.rbrace] (by simpa [List.append_assoc] using e12)
      obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e13
      have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
      have hflA : (renderTestAssertsToks d.assertions seed).length * 7 + 20 ≤ fuel := by
        simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
      obtain ⟨as', ca, ha', hae⟩ := parseTestAssertsF_render d.assertions seed fuel spLB pAs spRB rem cov hwf.2 hflA hpAs
      refine ⟨.testDecl { d with assertions := as', span := spanJoin sp0 spRB }, ca, ?_, by simp [WorldItem.eraseSpans]; exact hae⟩
      simp only [List.append_assoc, List.cons_append, List.nil_append] at ha' ⊢
      rw [parseWorldItemF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, ha', Bind.bind, Except.bind, expectTok_self, expectKw_self, expectClose_self]

private theorem parseWorldItemsF_render : ∀ (its : List WorldItem) (seed fuel : Nat)
    (lb : Span) (pre : List (Spanned DeclToken)) (spRB : Span) (rem : List (Spanned DeclToken)) (cov : BitVec 64),
    (∀ it ∈ its, worldItemWF it) →
    (renderWorldItemsToks its seed).length * 7 + 23 ≤ fuel →
    stripTokenSpans pre = renderWorldItemsToks its seed →
    ∃ its' cov', parseWorldItemsF fuel lb (pre ++ ⟨.rbrace, spRB⟩ :: rem) cov =
        .ok (its', ⟨.rbrace, spRB⟩ :: rem, cov') ∧
      its'.map WorldItem.eraseSpans = its.map WorldItem.eraseSpans := by
  intro its
  induction its with
  | nil =>
      intro seed fuel lb pre spRB rem cov _ hfl hst
      have hpNil := stripTokenSpans_eq_nil hst; subst hpNil
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      exact ⟨[], cov, rfl, rfl⟩
  | cons it rest ih =>
      intro seed fuel lb pre spRB rem cov hall hfl hst
      have hit0 := hall it (by simp)
      have hrest : ∀ x ∈ rest, _ := fun x hx => hall x (List.mem_cons_of_mem _ hx)
      obtain ⟨pIt, pRest, rfl, hpIt, hpRest⟩ := stripTokenSpans_eq_append pre (renderWorldItemToks it seed) (renderWorldItemsToks rest (seed + 1)) hst
      obtain ⟨kw, tailIt, hheadIt⟩ := renderWorldItemToks_head_ident it seed
      obtain ⟨spKw, pItTail, rfl, _⟩ := stripTokenSpans_eq_cons (hheadIt ▸ hpIt)
      obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
      have hItLen : 1 ≤ (renderWorldItemToks it seed).length := by rw [hheadIt]; simp
      have hflIt : (renderWorldItemToks it seed).length * 7 + 22 ≤ f := by
        simp only [renderWorldItemsToks, List.length_append] at hfl; omega
      have hflR : (renderWorldItemsToks rest (seed + 1)).length * 7 + 23 ≤ f := by
        simp only [renderWorldItemsToks, List.length_append] at hfl; omega
      obtain ⟨it', ci, hi', hie⟩ := parseWorldItemF_render it seed f (⟨.ident kw, spKw⟩ :: pItTail) (pRest ++ ⟨.rbrace, spRB⟩ :: rem) cov hit0 hflIt hpIt
      obtain ⟨rest', cr, hr', hre⟩ := ih (seed + 1) f lb pRest spRB rem ci hrest hflR hpRest
      refine ⟨it' :: rest', cr, ?_, by simp [hie, hre]⟩
      simp only [List.append_assoc, List.cons_append] at hi' hr' ⊢
      conv => lhs; unfold parseWorldItemsF
      simp only [hi', hr', Bind.bind, Except.bind]

private theorem parseDeclProgF_render (p : DeclProg) (seed fuel : Nat)
    (toks : List (Spanned DeclToken)) (cov : BitVec 64)
    (hwf : DeclProgWF p)
    (hfl : (renderProgToks p seed).length * 7 + 23 ≤ fuel)
    (hst : stripTokenSpans toks = renderProgToks p seed) :
    ∃ p' cov', parseDeclProgF fuel toks cov = .ok (p', [], cov') ∧
      p'.eraseSpans = p.eraseSpans := by
  simp only [renderProgToks] at hfl hst
  obtain ⟨sp0, q1, rfl, e1⟩ := stripTokenSpans_eq_cons hst
  obtain ⟨spN, q2, rfl, e2⟩ := stripTokenSpans_eq_cons e1
  obtain ⟨spLB, q3, rfl, e3⟩ := stripTokenSpans_eq_cons e2
  obtain ⟨pIts, q4, rfl, hpIts, e4⟩ := stripTokenSpans_eq_append q3 (renderWorldItemsToks p.items seed) [.rbrace] (by simpa [List.append_assoc] using e3)
  obtain ⟨spRB, pEnd, rfl, hpEnd⟩ := stripTokenSpans_eq_cons e4
  have hpNil := stripTokenSpans_eq_nil hpEnd; subst hpNil
  have hflI : (renderWorldItemsToks p.items seed).length * 7 + 23 ≤ fuel := by
    simp only [List.length_append, List.length_cons, List.length_nil] at hfl; omega
  obtain ⟨its', ci, hi', hie⟩ := parseWorldItemsF_render p.items seed fuel spLB pIts spRB [] cov hwf.2 hflI hpIts
  refine ⟨{ name := p.name, items := its', span := spanJoin sp0 spRB }, ci, ?_, by simp [DeclProg.eraseSpans, hie]⟩
  rw [parseDeclProgF]; simp only [parseUserIdent, hwf.1, ↓reduceIte, hi', Bind.bind, Except.bind, expectTok_self, expectClose_self]

/-- **Universal Hostile Round-Trip Theorem for `.Wrela 2.0` Spanned Lexer + Parser (Phase 34):**
    For every well-formed `DeclProg` and every hostile randomization seed `seed : Nat`
    (exercising randomized whitespace, comments, hex/binary literals, doubled parens, and
    token elision), `declSpanParse (declRenderBytes p seed)` succeeds and recovers `p`
    up to span erasure (`p.eraseSpans`). -/
theorem decl_roundtrip_sound (p : DeclProg) (seed : Nat) (h : DeclProgWF p) :
    (declSpanParse (declRenderBytes p seed)).toOption.map (fun r => r.1.eraseSpans) =
      some p.eraseSpans := by
  have hvalid := renderProgToks_valid p seed h
  have hlex := declSpanLex_joinBytes (renderProgToks p seed) seed hvalid
  unfold declSpanParse declRenderBytes
  cases hlexRes : declSpanLex (ofBytesList (declJoinBytes (renderProgToks p seed) seed)) with
  | error e =>
      rw [hlexRes] at hlex; simp [CheckM.toOption] at hlex
  | ok toks =>
      rw [hlexRes] at hlex
      simp only [CheckM.toOption, Option.map_some, Option.some.injEq] at hlex
      have hlen : toks.length = (renderProgToks p seed).length := by
        rw [← hlex, stripTokenSpans_length]
      have hfl : (renderProgToks p seed).length * 7 + 23 ≤ toks.length * 8 + 64 := by omega
      obtain ⟨p', cov', hp', hpe⟩ := parseDeclProgF_render p seed (toks.length * 8 + 64) toks 0#64 h hfl hlex
      simp only [Bind.bind, Except.bind, hp', CheckM.toOption, Option.map_some, hpe]

end WrelaLang
