/-
  WrelaLang.DeclSpanParse — Spanned LL(1) Declaration & 10-Level Pratt Expression Parser
  for `.Wrela 2.0` (Phase 34).

  Features:
  - Parses spanned token streams (`List (Spanned DeclToken)`) produced by `declSpanLex`.
  - Attaches exact byte spans (`WrelaCore.Span`) to every expression, shape, statement,
    declaration, module, and world node.
  - Returns `CheckM (DeclProg × BitVec 64)` and `CheckM (SourceUnit × BitVec 64)` with
    exact diagnostic codes (`E1001` lexer, `E1002` unexpected token, `E1003` unclosed delimiter).
  - Supports `module`, `import`, `htable`, `grid3d`, product domains (`Agent * Col`),
    `idx<Dom>`, `sat8..sat64`, `+|`/`-|`/`*|`, `fix16`/`q15`/`q12`/`bam16`, `blanket(a)`,
    `@sensorium`/`@mind`/`@actuator`, and 2D product indexing (`base[i, j]`).

  Strict 3-axiom TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`,
  `Float`, `unsafe`, `partial`, `opaque`, `extern`.
-/
import WrelaCore
import WrelaLang.DeclAST
import WrelaLang.DeclSpanLex
import WrelaLang.DeclModule

namespace WrelaLang

open WrelaCore

/-- Reserved `.Wrela 2.0` keywords (cannot be used as user identifiers). -/
def declKeywords : List String :=
  [ "world", "module", "import", "as", "type", "enum", "record", "index", "fin",
    "morton2d", "grid2d", "morton3d", "grid3d", "neighbors", "radius", "pool", "active", "max", "clock",
    "when", "delay", "field", "channel", "cap", "input", "output", "entity", "htable",
    "shape", "box", "sphere", "move", "rep", "eval", "cortex", "hot_state", "weights",
    "dendrites", "transform", "memory", "cold_bank", "flash_slab", "formula_slab",
    "basis", "meta", "lru", "plasticity", "hebbian", "rate", "homeostasis",
    "target_bps", "neurogenesis", "on", "bundle_hv", "consolidate", "step", "let",
    "if", "else", "match", "repeat", "fold", "for", "map", "reduce", "scan",
    "scatter", "prev", "hold", "true", "false", "dynamics", "locality", "rewind",
    "landauer", "none", "blanket", "shear", "store", "flux", "spawn", "retire", "push", "pop",
    "law", "probe", "tune", "bundle", "budget", "grow", "primer", "lineage_proof",
    "ivc_hypernova", "every", "seed_url", "test", "seeds", "ticks", "assert",
    "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
    "sat8", "sat16", "sat32", "sat64", "fix16", "q15", "q12", "bam16",
    "bool", "hv4k", "vec3", "fiber8", "leech24", "htable8", "idx", "B", "KB", "MB", "s", "_" ]

def validUserIdent (s : String) : Bool :=
  validDeclIdent s && !(declKeywords.contains s)

def validPlasticityTarget (s : String) : Bool :=
  s == "memory" || s == "cold_bank" || validUserIdent s

def covBit (k : Nat) : BitVec 64 :=
  1#64 <<< k

def declAllGrammarBits : BitVec 64 :=
  (1#64 <<< 56) - 1#64

/-- Spanned parser output payload (wrapped in `CheckM`). -/
abbrev POut (α : Type) := α × List (Spanned DeclToken) × BitVec 64

def peekSpan : List (Spanned DeclToken) → Span
  | t :: _ => t.span
  | [] => Span.empty

def spanJoin (a b : Span) : Span :=
  { byteStart := a.byteStart, byteEnd := max a.byteEnd b.byteEnd }

def failUnexpected (ts : List (Spanned DeclToken)) (expected : String) : CheckM α :=
  match ts with
  | t :: _ =>
      CheckM.fail "E1002" t.span s!"unexpected token {repr t.val}; expected {expected}"
  | [] =>
      CheckM.fail "E1002" Span.empty s!"unexpected end of input; expected {expected}"

def failUnclosed (openSpan : Span) (ts : List (Spanned DeclToken)) (delim : String) : CheckM α :=
  let endSpan := match ts with
    | t :: _ => spanJoin openSpan t.span
    | [] => openSpan
  CheckM.fail "E1003" endSpan s!"unclosed delimiter; expected `{delim}`"
    (some s!"add matching `{delim}`")

def expectTok (tok : DeclToken) (expected : String) (ts : List (Spanned DeclToken)) :
    CheckM (Span × List (Spanned DeclToken)) :=
  match ts with
  | t :: rest =>
      if t.val == tok then .ok (t.span, rest)
      else CheckM.fail "E1002" t.span s!"unexpected token {repr t.val}; expected {expected}"
  | [] =>
      CheckM.fail "E1002" Span.empty s!"unexpected end of input; expected {expected}"

def expectClose (openSpan : Span) (tok : DeclToken) (delim : String)
    (ts : List (Spanned DeclToken)) : CheckM (Span × List (Spanned DeclToken)) :=
  match ts with
  | t :: rest =>
      if t.val == tok then .ok (t.span, rest)
      else failUnclosed openSpan (t :: rest) delim
  | [] => failUnclosed openSpan [] delim

/-- Close an angle-bracket generic/import argument list (`>`), splitting a lexed `>>` (`.shr`)
    token into one consumed `>` plus a residual `>` so nested generics like `vec3<vec3<i32>>`
    and `import "m.Wrela" as M<vec3<i32>>;` parse without requiring whitespace. -/
def expectCloseGt (openSpan : Span) (ts : List (Spanned DeclToken)) :
    CheckM (Span × List (Spanned DeclToken)) :=
  match ts with
  | ⟨.gt, sp⟩ :: rest => .ok (sp, rest)
  | ⟨.shr, sp⟩ :: rest =>
      let sp1 : Span := { byteStart := sp.byteStart, byteEnd := sp.byteStart + 1 }
      let sp2 : Span := { byteStart := sp.byteStart + 1, byteEnd := sp.byteEnd }
      .ok (sp1, ⟨.gt, sp2⟩ :: rest)
  | _ => failUnclosed openSpan ts ">"

def expectKw (kw : String) (ts : List (Spanned DeclToken)) :
    CheckM (Span × List (Spanned DeclToken)) :=
  expectTok (.ident kw) s!"keyword `{kw}`" ts

def parseUserIdent (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut (String × Span)) :=
  match ts with
  | ⟨.ident s, sp⟩ :: rest =>
      if validUserIdent s then .ok ((s, sp), rest, cov)
      else CheckM.fail "E1002" sp s!"`{s}` is a reserved keyword and cannot be used as an identifier"
  | _ => failUnexpected ts "identifier"

def parseSignedInt (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut Int) :=
  match ts with
  | ⟨.num n, _⟩ :: rest => .ok (Int.ofNat n, rest, cov)
  | ⟨.minus, _⟩ :: ⟨.num n, _⟩ :: rest => .ok (-Int.ofNat n, rest, cov)
  | _ => failUnexpected ts "signed integer"

def parseByteSize (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut Nat) :=
  match ts with
  | ⟨.num n, _⟩ :: ⟨.ident "B", _⟩ :: rest => .ok (n, rest, cov)
  | ⟨.num n, _⟩ :: ⟨.ident "KB", _⟩ :: rest => .ok (n * 1024, rest, cov)
  | ⟨.num n, _⟩ :: ⟨.ident "MB", _⟩ :: rest => .ok (n * 1048576, rest, cov)
  | ⟨.num n, _⟩ :: rest => .ok (n, rest, cov)
  | _ => failUnexpected ts "byte size"

def tokToBinOp : DeclToken → Option (DeclBinOp × Nat)
  | .oror => some (.or, 48)
  | .andand => some (.and, 48)
  | .eqeq => some (.eq, 48)
  | .neq => some (.ne, 48)
  | .lt => some (.lt, 48)
  | .le => some (.le, 48)
  | .gt => some (.gt, 48)
  | .ge => some (.ge, 48)
  | .pipe => some (.bitOr, 48)
  | .caret => some (.bitXor, 48)
  | .amp => some (.bitAnd, 48)
  | .backslash => some (.diff, 48)
  | .shl => some (.shl, 48)
  | .shr => some (.shr, 48)
  | .plus => some (.add, 48)
  | .minus => some (.sub, 48)
  | .plusPipe => some (.addSat, 48)
  | .minusPipe => some (.subSat, 48)
  | .star => some (.mul, 48)
  | .starPipe => some (.mulSat, 48)
  | .slash => some (.div, 48)
  | .percent => some (.mod, 48)
  | .at => some (.at, 48)
  | _ => none

/-- Parse a declarative type (`DeclTy`). -/
def parseDeclTy : Nat → List (Spanned DeclToken) → BitVec 64 → CheckM (POut DeclTy)
  | 0, ts, _ => failUnexpected ts "type (parser fuel exhausted)"
  | fuel + 1, ts, cov =>
      match ts with
      | ⟨.ident s, sp⟩ :: rest =>
          match s with
          | "i8" => .ok (.i8, rest, cov)
          | "i16" => .ok (.i16, rest, cov)
          | "i32" => .ok (.i32, rest, cov)
          | "i64" => .ok (.i64, rest, cov)
          | "u8" => .ok (.u8, rest, cov)
          | "u16" => .ok (.u16, rest, cov)
          | "u32" => .ok (.u32, rest, cov)
          | "u64" => .ok (.u64, rest, cov)
          | "sat8" => .ok (.sat8, rest, cov)
          | "sat16" => .ok (.sat16, rest, cov)
          | "sat32" => .ok (.sat32, rest, cov)
          | "sat64" => .ok (.sat64, rest, cov)
          | "fix16" => .ok (.fix16, rest, cov)
          | "q15" => .ok (.q15, rest, cov)
          | "q12" => .ok (.q12, rest, cov)
          | "bam16" => .ok (.bam16, rest, cov)
          | "bool" => .ok (.bool, rest, cov)
          | "hv4k" => .ok (.hv4k, rest, cov)
          | "leech24" => .ok (.leech24, rest, cov)
          | "htable8" => .ok (.htable8, rest, cov)
          | "vec3" =>
              match rest with
              | ⟨.lt, _⟩ :: r => do
                  let (inner, rest1, cov1) ← parseDeclTy fuel r cov
                  let (_, rest2) ← expectCloseGt sp rest1
                  .ok (.vec3 inner, rest2, cov1)
              | _ => failUnexpected rest "`<` after `vec3`"
          | "fiber8" =>
              match rest with
              | ⟨.lt, _⟩ :: r => do
                  let (inner, rest1, cov1) ← parseDeclTy fuel r cov
                  let (_, rest2) ← expectCloseGt sp rest1
                  .ok (.fiber8 inner, rest2, cov1)
              | _ => failUnexpected rest "`<` after `fiber8`"
          | "idx" =>
              match rest with
              | ⟨.lt, _⟩ :: ⟨.ident dom, domSp⟩ :: r =>
                  if validUserIdent dom then do
                    let (_, rest2) ← expectCloseGt sp r
                    .ok (.idx dom, rest2, cov)
                  else CheckM.fail "E1002" domSp s!"invalid index domain `{dom}` in `idx<...>`"
              | _ => failUnexpected rest "`<Domain>` after `idx`"
          | _ =>
              match rest with
              | ⟨.dot, _⟩ :: ⟨.ident nm, _⟩ :: r =>
                  if validUserIdent s && validUserIdent nm then
                    .ok (.named (s ++ "__" ++ nm), r, cov)
                  else failUnexpected ts "type name"
              | _ =>
                  if validUserIdent s then .ok (.named s, rest, cov)
                  else CheckM.fail "E1002" sp s!"unexpected keyword `{s}` where type was expected"
      | _ => failUnexpected ts "type"

def parseSoacOp (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut SoacOp) :=
  match ts with
  | ⟨.plus, _⟩ :: rest => .ok (.add, rest, cov)
  | ⟨.caret, _⟩ :: rest => .ok (.xor, rest, cov)
  | ⟨.amp, _⟩ :: rest => .ok (.bitAnd, rest, cov)
  | ⟨.pipe, _⟩ :: rest => .ok (.bitOr, rest, cov)
  | ⟨.ident "min", _⟩ :: rest => .ok (.min, rest, cov)
  | ⟨.ident "max", _⟩ :: rest => .ok (.max, rest, cov)
  | ⟨.minus, _⟩ :: rest => .ok (.sub, rest, cov)
  | _ => failUnexpected ts "SOAC operator (`+`, `^`, `&`, `|`, `min`, `max`)"

def parseDeclPat (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut DeclPat) :=
  match ts with
  | ⟨.num n, _⟩ :: rest => .ok (.lit n, rest, cov)
  | ⟨.ident "true", _⟩ :: rest => .ok (.boolLit true, rest, cov)
  | ⟨.ident "false", _⟩ :: rest => .ok (.boolLit false, rest, cov)
  | ⟨.ident "_", _⟩ :: rest => .ok (.wild, rest, cov)
  | ⟨.ident s, sp⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident b, _⟩ :: rest =>
      if validUserIdent s && validUserIdent b then do
        let (_, rest2) ← expectClose lSp .rparen ")" rest
        .ok (.variant s (some b), rest2, cov)
      else CheckM.fail "E1002" sp "invalid variant pattern"
  | ⟨.ident s, sp⟩ :: rest =>
      if validUserIdent s then .ok (.variant s none, rest, cov)
      else CheckM.fail "E1002" sp s!"invalid pattern `{s}`"
  | _ => failUnexpected ts "match pattern"

/-! ## 1. Pure 3D SDF `ShapeExpr` Pratt Parser -/

mutual
def parseShapeExprF : Nat → Nat → List (Spanned DeclToken) → BitVec 64 → CheckM (POut ShapeExpr)
  | 0, _, ts, _ => failUnexpected ts "shape expression (fuel exhausted)"
  | fuel + 1, minPrec, ts, cov => do
      let (lhs, rest, cov1) ← parseShapeAtomF fuel ts cov
      parseShapeLoopF fuel minPrec lhs rest cov1

def parseShapeAtomF : Nat → List (Spanned DeclToken) → BitVec 64 → CheckM (POut ShapeExpr)
  | 0, ts, _ => failUnexpected ts "shape atom (fuel exhausted)"
  | fuel + 1, ts, cov =>
      match ts with
      | ⟨.ident "box", sp0⟩ :: ⟨.lparen, lSp⟩ :: ⟨.num w, _⟩ :: ⟨.comma, _⟩ ::
        ⟨.num h, _⟩ :: ⟨.comma, _⟩ :: ⟨.num d, _⟩ :: rest => do
          let (rSp, rest2) ← expectClose lSp .rparen ")" rest
          .ok (.boxS (spanJoin sp0 rSp) w h d, rest2, cov ||| covBit 24)
      | ⟨.ident "sphere", sp0⟩ :: ⟨.lparen, lSp⟩ :: ⟨.num r, _⟩ :: rest => do
          let (rSp, rest2) ← expectClose lSp .rparen ")" rest
          .ok (.sphereS (spanJoin sp0 rSp) r, rest2, cov ||| covBit 25)
      | ⟨.lparen, lSp⟩ :: rest => do
          let (s, rest1, cov1) ← parseShapeExprF fuel 0 rest cov
          let (_, rest2) ← expectClose lSp .rparen ")" rest1
          .ok (s, rest2, cov1)
      | ⟨.ident s, sp⟩ :: rest =>
          if validUserIdent s then .ok (.varS sp s, rest, cov ||| covBit 31)
          else CheckM.fail "E1002" sp s!"unexpected keyword `{s}` in shape expression"
      | _ => failUnexpected ts "shape expression (`box`, `sphere`, or identifier)"

def parseShapeLoopF : Nat → Nat → ShapeExpr → List (Spanned DeclToken) → BitVec 64 → CheckM (POut ShapeExpr)
  | 0, _, _, ts, _ => failUnexpected ts "shape operator (fuel exhausted)"
  | fuel + 1, minPrec, lhs, ts, cov =>
      match ts with
      | ⟨.at, _⟩ :: ⟨.ident "move", _⟩ :: ⟨.lparen, lSp⟩ :: rest =>
          if 9 < minPrec then .ok (lhs, ts, cov)
          else do
            let (dx, r1, c1) ← parseSignedInt rest cov
            let (_, r1') ← expectTok .comma "`,`" r1
            let (dy, r2, c2) ← parseSignedInt r1' c1
            let (_, r2') ← expectTok .comma "`,`" r2
            let (dz, r3, c3) ← parseSignedInt r2' c2
            let (rSp, r4) ← expectClose lSp .rparen ")" r3
            parseShapeLoopF fuel minPrec (.moveS (spanJoin lhs.span rSp) lhs dx dy dz) r4 (c3 ||| covBit 29)
      | ⟨.at, _⟩ :: ⟨.ident "rotor", _⟩ :: ⟨.lparen, lSp⟩ :: rest =>
          if 9 < minPrec then .ok (lhs, ts, cov)
          else do
            let (rx, r1, c1) ← parseSignedInt rest cov
            let (_, r1') ← expectTok .comma "`,`" r1
            let (ry, r2, c2) ← parseSignedInt r1' c1
            let (_, r2') ← expectTok .comma "`,`" r2
            let (rz, r3, c3) ← parseSignedInt r2' c2
            let (_, r3') ← expectTok .comma "`,`" r3
            let (rw, r4, c4) ← parseSignedInt r3' c3
            let (rSp, r5) ← expectClose lSp .rparen ")" r4
            parseShapeLoopF fuel minPrec (.rotorS (spanJoin lhs.span rSp) lhs rx ry rz rw) r5 (c4 ||| covBit 29)
      | ⟨.at, _⟩ :: ⟨.ident "rep", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.num rx, _⟩ :: ⟨.comma, _⟩ ::
        ⟨.num ry, _⟩ :: ⟨.comma, _⟩ :: ⟨.num rz, _⟩ :: rest =>
          if 9 < minPrec then .ok (lhs, ts, cov)
          else do
            let (rSp, rest2) ← expectClose lSp .rparen ")" rest
            parseShapeLoopF fuel minPrec (.repS (spanJoin lhs.span rSp) lhs rx ry rz) rest2 (cov ||| covBit 30)
      | ⟨.pipe, _⟩ :: rest =>
          if 4 < minPrec then .ok (lhs, ts, cov)
          else do
            let (rhs, rest2, cov2) ← parseShapeExprF fuel 5 rest (cov ||| covBit 26)
            parseShapeLoopF fuel minPrec (.unionS (spanJoin lhs.span rhs.span) lhs rhs) rest2 cov2
      | ⟨.amp, _⟩ :: rest =>
          if 6 < minPrec then .ok (lhs, ts, cov)
          else do
            let (rhs, rest2, cov2) ← parseShapeExprF fuel 7 rest (cov ||| covBit 27)
            parseShapeLoopF fuel minPrec (.interS (spanJoin lhs.span rhs.span) lhs rhs) rest2 cov2
      | ⟨.backslash, _⟩ :: rest =>
          if 6 < minPrec then .ok (lhs, ts, cov)
          else do
            let (rhs, rest2, cov2) ← parseShapeExprF fuel 7 rest (cov ||| covBit 28)
            parseShapeLoopF fuel minPrec (.diffS (spanJoin lhs.span rhs.span) lhs rhs) rest2 cov2
      | _ => .ok (lhs, ts, cov)
end

/-! ## 2. 10-Level Spanned Pratt `DeclExpr` Parser -/

mutual
def parseDeclExprF : Nat → Nat → List (Spanned DeclToken) → BitVec 64 → CheckM (POut DeclExpr)
  | 0, _, ts, _ => failUnexpected ts "expression (fuel exhausted)"
  | fuel + 1, minPrec, ts, cov => do
      let (lhs, rest, cov1) ← parseDeclAtomF fuel ts cov
      parsePrattLoopF fuel minPrec false lhs rest cov1

def parseDeclAtomF : Nat → List (Spanned DeclToken) → BitVec 64 → CheckM (POut DeclExpr)
  | 0, ts, _ => failUnexpected ts "expression atom (fuel exhausted)"
  | fuel + 1, ts, cov =>
      match ts with
      | ⟨.num n, sp⟩ :: rest => .ok (.lit sp n, rest, cov)
      | ⟨.str s, sp⟩ :: rest => .ok (.strLit sp s, rest, cov)
      | ⟨.lparen, lSp⟩ :: rest => do
          let (e, rest1, cov1) ← parseDeclExprF fuel 0 rest cov
          let (_, rest2) ← expectClose lSp .rparen ")" rest1
          parsePostfixF fuel e rest2 cov1
      | ⟨.bang, sp⟩ :: rest => do
          let (e, rest2, cov2) ← parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49)
          .ok (.unop (spanJoin sp e.span) .not e, rest2, cov2)
      | ⟨.tilde, sp⟩ :: rest => do
          let (e, rest2, cov2) ← parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49)
          .ok (.unop (spanJoin sp e.span) .bitNot e, rest2, cov2)
      | ⟨.minus, sp⟩ :: rest => do
          let (e, rest2, cov2) ← parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49)
          .ok (.unop (spanJoin sp e.span) .neg e, rest2, cov2)
      | ⟨.ident s, sp0⟩ :: rest =>
          match s with
          | "true" => .ok (.boolLit sp0 true, rest, cov)
          | "false" => .ok (.boolLit sp0 false, rest, cov)
          | "prev" => do
              let (e, rest2, cov2) ← parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49)
              .ok (.unop (spanJoin sp0 e.span) .prev e, rest2, cov2)
          | "hold" => do
              let (e, rest2, cov2) ← parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49)
              .ok (.unop (spanJoin sp0 e.span) .hold e, rest2, cov2)
          | "vec3" =>
              match rest with
              | ⟨.lparen, lSp⟩ :: r => do
                  let (x, r1, c1) ← parseDeclExprF fuel 0 r cov
                  let (_, r1') ← expectTok .comma "`,`" r1
                  let (y, r2, c2) ← parseDeclExprF fuel 0 r1' c1
                  let (_, r2') ← expectTok .comma "`,`" r2
                  let (z, r3, c3) ← parseDeclExprF fuel 0 r2' c2
                  let (rSp, r4) ← expectClose lSp .rparen ")" r3
                  parsePostfixF fuel (.vec3Lit (spanJoin sp0 rSp) x y z) r4 (c3 ||| covBit 50)
              | _ => failUnexpected rest "`(` after `vec3`"
          | "let" =>
              match rest with
              | ⟨.ident x, xSp⟩ :: ⟨.assign, _⟩ :: r =>
                  if validUserIdent x then do
                    let (v, r1, c1) ← parseDeclExprF fuel 0 r cov
                    let (_, r1') ← expectTok .semi "`;`" r1
                    let (b, r2, c2) ← parseDeclExprF fuel 0 r1' c1
                    .ok (.letE (spanJoin sp0 b.span) x v b, r2, c2 ||| covBit 51)
                  else CheckM.fail "E1002" xSp s!"invalid `let` binding name `{x}`"
              | _ => failUnexpected rest "`<ident> = ...` after `let`"
          | "if" => do
              let (cond, r1, c1) ← parseDeclExprF fuel 0 rest cov
              let (lb1, r1') ← expectTok .lbrace "`{`" r1
              let (thn, r2, c2) ← parseDeclExprF fuel 0 r1' c1
              let (_, r2') ← expectClose lb1 .rbrace "}" r2
              let (_, r3) ← expectKw "else" r2'
              let (lb2, r3') ← expectTok .lbrace "`{`" r3
              let (els, r4, c4) ← parseDeclExprF fuel 0 r3' c2
              let (rb2, r5) ← expectClose lb2 .rbrace "}" r4
              .ok (.ifE (spanJoin sp0 rb2) cond thn els, r5, c4 ||| covBit 52)
          | "match" => do
              let (scrut, r1, c1) ← parseDeclExprF fuel 0 rest cov
              let (lb, r1') ← expectTok .lbrace "`{`" r1
              let (arms, r2, c2) ← parseMatchArmsF fuel lb r1' c1
              let (rb, r3) ← expectClose lb .rbrace "}" r2
              .ok (.matchE (spanJoin sp0 rb) scrut arms, r3, c2 ||| covBit 53)
          | "repeat" =>
              match rest with
              | ⟨.lparen, lSp⟩ :: ⟨.ident "max", _⟩ :: ⟨.colon, _⟩ ::
                ⟨.num k, _⟩ :: ⟨.comma, _⟩ :: ⟨.ident acc, accSp⟩ :: ⟨.assign, _⟩ :: r =>
                  if validUserIdent acc then do
                    let (init, r1, c1) ← parseDeclExprF fuel 0 r cov
                    let (_, r1') ← expectClose lSp .rparen ")" r1
                    let (lb, r2) ← expectTok .lbrace "`{`" r1'
                    let (body, r3, c3) ← parseDeclExprF fuel 0 r2 c1
                    let (rb, r4) ← expectClose lb .rbrace "}" r3
                    .ok (.repeatE (spanJoin sp0 rb) k acc init body, r4, c3 ||| covBit 54)
                  else CheckM.fail "E1002" accSp s!"invalid accumulator name `{acc}`"
              | _ => failUnexpected rest "`(max: K, acc = init) { ... }`"
          | "fold" =>
              match rest with
              | ⟨.lparen, lSp⟩ :: ⟨.ident v, vSp⟩ :: ⟨.colon, _⟩ ::
                ⟨.ident dom, dSp⟩ :: ⟨.comma, _⟩ :: ⟨.ident acc, aSp⟩ :: ⟨.assign, _⟩ :: r =>
                  if validUserIdent v && validUserIdent dom && validUserIdent acc then do
                    let (init, r1, c1) ← parseDeclExprF fuel 0 r cov
                    let (_, r1') ← expectClose lSp .rparen ")" r1
                    let (lb, r2) ← expectTok .lbrace "`{`" r1'
                    let (body, r3, c3) ← parseDeclExprF fuel 0 r2 c1
                    let (rb, r4) ← expectClose lb .rbrace "}" r3
                    .ok (.foldE (spanJoin sp0 rb) v dom acc init body, r4, c3 ||| covBit 55)
                  else CheckM.fail "E1002" (spanJoin vSp (spanJoin dSp aSp)) "invalid identifier in `fold`"
              | _ => failUnexpected rest "`(v: Dom, acc = init) { ... }`"
          | "for" =>
              match rest with
              | ⟨.ident v, vSp⟩ :: ⟨.colon, _⟩ :: ⟨.ident dom, dSp⟩ :: ⟨.fatArrow, _⟩ :: r =>
                  if validUserIdent v && validUserIdent dom then do
                    let (body, r1, c1) ← parseDeclExprF fuel 0 r cov
                    .ok (.forExpr (spanJoin sp0 body.span) v dom body, r1, c1 ||| covBit 47)
                  else CheckM.fail "E1002" (spanJoin vSp dSp) "invalid identifier in `for` expression"
              | _ => failUnexpected rest "`v: Dom => expr`"
          | "map" =>
              match rest with
              | ⟨.lparen, lSp⟩ :: ⟨.ident v, vSp⟩ :: ⟨.colon, _⟩ ::
                ⟨.ident dom, dSp⟩ :: ⟨.fatArrow, _⟩ :: r =>
                  if validUserIdent v && validUserIdent dom then do
                    let (body, r1, c1) ← parseDeclExprF fuel 0 r cov
                    let (rSp, r2) ← expectClose lSp .rparen ")" r1
                    .ok (.soacMap (spanJoin sp0 rSp) v dom body, r2, c1 ||| covBit 43)
                  else CheckM.fail "E1002" (spanJoin vSp dSp) "invalid identifier in `map`"
              | _ => failUnexpected rest "`(v: Dom => expr)`"
          | "reduce" =>
              match rest with
              | ⟨.lparen, lSp⟩ :: r => do
                  let (op, r1, c1) ← parseSoacOp r cov
                  let (_, r1') ← expectTok .comma "`,`" r1
                  let (init, r2, c2) ← parseDeclExprF fuel 0 r1' c1
                  let (_, r2') ← expectTok .comma "`,`" r2
                  let (src, r3, c3) ← parseDeclExprF fuel 0 r2' c2
                  let (rSp, r4) ← expectClose lSp .rparen ")" r3
                  .ok (.soacReduce (spanJoin sp0 rSp) op init src, r4, c3 ||| covBit 44)
              | _ => failUnexpected rest "`(` after `reduce`"
          | "scan" =>
              match rest with
              | ⟨.lparen, lSp⟩ :: r => do
                  let (op, r1, c1) ← parseSoacOp r cov
                  let (_, r1') ← expectTok .comma "`,`" r1
                  let (init, r2, c2) ← parseDeclExprF fuel 0 r1' c1
                  let (_, r2') ← expectTok .comma "`,`" r2
                  let (src, r3, c3) ← parseDeclExprF fuel 0 r2' c2
                  let (rSp, r4) ← expectClose lSp .rparen ")" r3
                  .ok (.soacScan (spanJoin sp0 rSp) op init src, r4, c3 ||| covBit 45)
              | _ => failUnexpected rest "`(` after `scan`"
          | "scatter" =>
              match rest with
              | ⟨.lparen, lSp⟩ :: r => do
                  let (op, r1, c1) ← parseSoacOp r cov
                  let (_, r1') ← expectTok .comma "`,`" r1
                  let ((dst, _), r2, c2) ← parseUserIdent r1' c1
                  let (_, r2') ← expectTok .comma "`,`" r2
                  let (idxE, r3, c3) ← parseDeclExprF fuel 0 r2' c2
                  let (_, r3') ← expectTok .comma "`,`" r3
                  let (src, r4, c4) ← parseDeclExprF fuel 0 r3' c3
                  let (rSp, r5) ← expectClose lSp .rparen ")" r4
                  .ok (.soacScatter (spanJoin sp0 rSp) op dst idxE src, r5, c4 ||| covBit 46)
              | _ => failUnexpected rest "`(` after `scatter`"
          | _ =>
              match rest with
              | ⟨.dot, _⟩ :: ⟨.ident fn, _⟩ :: ⟨.lparen, lSp⟩ :: r =>
                  if validUserIdent s && validUserIdent fn then do
                    let (args, r1, c1) ← parseExprArgsF fuel lSp r cov
                    let (rSp, r2) ← expectClose lSp .rparen ")" r1
                    parsePostfixF fuel (.call (spanJoin sp0 rSp) (s ++ "__" ++ fn) args) r2 c1
                  else failUnexpected ts "qualified call"
              | ⟨.lparen, lSp⟩ :: r =>
                  -- The pool-capacity keyword is also the numeric max intrinsic.
                  if validUserIdent s || s == "max" then do
                    let (args, r1, c1) ← parseExprArgsF fuel lSp r cov
                    let (rSp, r2) ← expectClose lSp .rparen ")" r1
                    parsePostfixF fuel (.call (spanJoin sp0 rSp) s args) r2 c1
                  else CheckM.fail "E1002" sp0 s!"unexpected keyword `{s}` in call"
              | ⟨.lbracket, lSp⟩ :: r =>
                  match r with
                  | ⟨.star, _⟩ :: ⟨.rbracket, _⟩ :: ⟨.dot, _⟩ :: ⟨.ident fld, fSp⟩ :: r' =>
                      if validUserIdent s && validUserIdent fld then
                        parsePostfixF fuel (.sliceAll (spanJoin sp0 fSp) s fld) r' cov
                      else CheckM.fail "E1002" sp0 "invalid slice expression"
                  | _ =>
                      if validUserIdent s then do
                        let (idx1, r1, c1) ← parseDeclExprF fuel 0 r cov
                        match r1 with
                        | ⟨.comma, _⟩ :: r1' => do
                            let (idx2, r2, c2) ← parseDeclExprF fuel 0 r1' c1
                            let (rSp, r3) ← expectClose lSp .rbracket "]" r2
                            match r3 with
                            | ⟨.dot, _⟩ :: ⟨.ident fld, fSp⟩ :: r4 =>
                                if validUserIdent fld then
                                  parsePostfixF fuel (.entityField2 (spanJoin sp0 fSp) s idx1 idx2 fld) r4 c2
                                else CheckM.fail "E1002" fSp s!"invalid field name `{fld}`"
                            | _ =>
                                parsePostfixF fuel (.indexGet2 (spanJoin sp0 rSp) s idx1 idx2) r3 c2
                        | _ => do
                            let (rSp, r2) ← expectClose lSp .rbracket "]" r1
                            match r2 with
                            | ⟨.dot, _⟩ :: ⟨.ident fld, fSp⟩ :: r3 =>
                                if validUserIdent fld then
                                  parsePostfixF fuel (.entityField (spanJoin sp0 fSp) s idx1 fld) r3 c1
                                else CheckM.fail "E1002" fSp s!"invalid field name `{fld}`"
                            | _ =>
                                parsePostfixF fuel (.indexGet (spanJoin sp0 rSp) s idx1) r2 c1
                      else CheckM.fail "E1002" sp0 s!"invalid indexed identifier `{s}`"
              | _ =>
                  if validUserIdent s then parsePostfixF fuel (.var sp0 s) rest cov
                  else CheckM.fail "E1002" sp0 s!"unexpected keyword `{s}` in expression"
      | _ => failUnexpected ts "expression"

def parsePostfixF : Nat → DeclExpr → List (Spanned DeclToken) → BitVec 64 → CheckM (POut DeclExpr)
  | 0, _, ts, _ => failUnexpected ts "postfix expression (fuel exhausted)"
  | fuel + 1, lhs, ts, cov =>
      match ts with
      | ⟨.dot, _⟩ :: ⟨.ident fld, fSp⟩ :: rest =>
          if validUserIdent fld then
            parsePostfixF fuel (.fieldGet (spanJoin lhs.span fSp) lhs fld) rest cov
          else CheckM.fail "E1002" fSp s!"invalid field name `{fld}`"
      | _ => .ok (lhs, ts, cov)

def parseExprArgsF : Nat → Span → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List DeclExpr))
  | 0, _, ts, _ => failUnexpected ts "argument list (fuel exhausted)"
  | fuel + 1, lSp, ts, cov =>
      match ts with
      | ⟨.rparen, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lSp [] ")"
      | _ => do
          let (e, r1, c1) ← parseDeclExprF fuel 0 ts cov
          parseExprArgsTailF fuel lSp [e] r1 c1

def parseExprArgsTailF : Nat → Span → List DeclExpr → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List DeclExpr))
  | 0, _, _, ts, _ => failUnexpected ts "argument list (fuel exhausted)"
  | fuel + 1, lSp, acc, ts, cov =>
      match ts with
      | ⟨.comma, _⟩ :: rest => do
          let (e, r1, c1) ← parseDeclExprF fuel 0 rest cov
          parseExprArgsTailF fuel lSp (acc ++ [e]) r1 c1
      | _ => .ok (acc, ts, cov)

def parseMatchArmsF : Nat → Span → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List (DeclPat × DeclExpr)))
  | 0, _, ts, _ => failUnexpected ts "match arms (fuel exhausted)"
  | fuel + 1, lb, ts, cov =>
      match ts with
      | ⟨.rbrace, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lb [] "}"
      | _ => do
          let (pat, r1, c1) ← parseDeclPat ts cov
          let (_, r1') ← expectTok .fatArrow "`=>`" r1
          let (body, r2, c2) ← parseDeclExprF fuel 0 r1' c1
          let (_, r2') ← expectTok .semi "`;`" r2
          let (more, r3, c3) ← parseMatchArmsF fuel lb r2' c2
          .ok ((pat, body) :: more, r3, c3)

def parsePrattLoopF : Nat → Nat → Bool → DeclExpr → List (Spanned DeclToken) → BitVec 64 → CheckM (POut DeclExpr)
  | 0, _, _, _, ts, _ => failUnexpected ts "binary operator (fuel exhausted)"
  | fuel + 1, minPrec, seenNonAssoc, lhs, ts, cov =>
      match ts with
      | ⟨tok, tokSp⟩ :: rest =>
          match tokToBinOp tok with
          | none => .ok (lhs, ts, cov)
          | some (op, bit) =>
              let prec := op.prec
              if prec < minPrec then .ok (lhs, ts, cov)
              else if op.isNonAssoc && seenNonAssoc then
                CheckM.fail "E1002" tokSp "comparison operators are non-associative; add explicit parentheses"
              else do
                let (rhs, rest2, cov2) ← parseDeclExprF fuel (prec + 1) rest (cov ||| covBit bit)
                let nextNA := seenNonAssoc || op.isNonAssoc
                parsePrattLoopF fuel minPrec nextNA (.binop (spanJoin lhs.span rhs.span) op lhs rhs) rest2 cov2
      | [] => .ok (lhs, [], cov)
end

/-! ## 3. Spanned `DynStmt` Parser -/

def parseShearTarget (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut (ShearTarget × Span)) :=
  match ts with
  | ⟨.ident en, sp0⟩ :: ⟨.lbracket, lSp⟩ :: ⟨.ident i1, _⟩ :: ⟨.comma, _⟩ :: ⟨.ident i2, _⟩ :: rest =>
      if validUserIdent en && validUserIdent i1 && validUserIdent i2 then do
        let (rSp, r1) ← expectClose lSp .rbracket "]" rest
        match r1 with
        | ⟨.dot, _⟩ :: ⟨.ident fld, fSp⟩ :: r2 =>
            if validUserIdent fld then
              .ok ((.entity2T en i1 i2 fld, spanJoin sp0 fSp), r2, cov)
            else CheckM.fail "E1002" fSp s!"invalid entity field `{fld}`"
        | _ => .ok ((.field2T en i1 i2, spanJoin sp0 rSp), r1, cov)
      else failUnexpected ts "shear target"
  | ⟨.ident en, sp0⟩ :: ⟨.lbracket, lSp⟩ :: ⟨.ident idx, _⟩ :: rest =>
      if validUserIdent en && validUserIdent idx then do
        let (rSp, r1) ← expectClose lSp .rbracket "]" rest
        match r1 with
        | ⟨.dot, _⟩ :: ⟨.ident fld, fSp⟩ :: r2 =>
            if validUserIdent fld then
              .ok ((.entityT en idx fld, spanJoin sp0 fSp), r2, cov)
            else CheckM.fail "E1002" fSp s!"invalid entity field `{fld}`"
        | _ => .ok ((.fieldT en idx, spanJoin sp0 rSp), r1, cov)
      else failUnexpected ts "shear target"
  | ⟨.ident nm, sp⟩ :: rest =>
      if validUserIdent nm then .ok ((.varT nm, sp), rest, cov)
      else CheckM.fail "E1002" sp s!"invalid shear target `{nm}`"
  | _ => failUnexpected ts "shear target"

def parseShearOp (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut ShearOp) :=
  match ts with
  | ⟨.plusEq, _⟩ :: rest => .ok (.addEq, rest, cov)
  | ⟨.caretEq, _⟩ :: rest => .ok (.xorEq, rest, cov)
  | _ => failUnexpected ts "`+=` or `^=`"

mutual
def parseDynStmtF : Nat → List (Spanned DeclToken) → BitVec 64 → CheckM (POut DynStmt)
  | 0, ts, _ => failUnexpected ts "dynamics statement (fuel exhausted)"
  | fuel + 1, ts, cov =>
      match ts with
      | ⟨.ident "let", sp0⟩ :: ⟨.ident x, xSp⟩ :: ⟨.assign, _⟩ :: rest =>
          if validUserIdent x then do
            let (e, r1, c1) ← parseDeclExprF fuel 0 rest cov
            let (sSp, r2) ← expectTok .semi "`;`" r1
            .ok (.letS (spanJoin sp0 sSp) x e, r2, c1 ||| covBit 34)
          else CheckM.fail "E1002" xSp s!"invalid variable name `{x}`"
      | ⟨.ident "shear", sp0⟩ :: rest => do
          let ((tgt, _), r1, c1) ← parseShearTarget rest cov
          let (op, r2, c2) ← parseShearOp r1 c1
          let (rhs, r3, c3) ← parseDeclExprF fuel 0 r2 c2
          let (sSp, r4) ← expectTok .semi "`;`" r3
          .ok (.shear (spanJoin sp0 sSp) tgt op rhs, r4, c3 ||| covBit 35)
      | ⟨.ident "store", sp0⟩ :: ⟨.ident f, fSp⟩ :: ⟨.lbracket, lSp⟩ :: ⟨.ident u, _⟩ :: rest =>
          if validUserIdent f && validUserIdent u then do
            let (_, r1) ← expectClose lSp .rbracket "]" rest
            let (_, r1') ← expectTok .assign "`=`" r1
            let (q, r2, c2) ← parseDeclExprF fuel 0 r1' cov
            let (sSp, r3) ← expectTok .semi "`;`" r2
            .ok (.store (spanJoin sp0 sSp) f u q, r3, c2 ||| covBit 56)
          else CheckM.fail "E1002" fSp "invalid identifier in `store`"
      | ⟨.ident "flux", sp0⟩ :: ⟨.ident f, fSp⟩ :: ⟨.lbracket, lSp⟩ :: ⟨.ident u, _⟩ ::
        ⟨.arrow, _⟩ :: ⟨.ident v, _⟩ :: rest =>
          if validUserIdent f && validUserIdent u && validUserIdent v then do
            let (_, r1) ← expectClose lSp .rbracket "]" rest
            let (_, r1') ← expectTok .assign "`=`" r1
            let (q, r2, c2) ← parseDeclExprF fuel 0 r1' cov
            let (sSp, r3) ← expectTok .semi "`;`" r2
            .ok (.flux (spanJoin sp0 sSp) f u v q, r3, c2 ||| covBit 36)
          else CheckM.fail "E1002" fSp "invalid identifier in `flux`"
      | ⟨.ident "for", sp0⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident u, uSp⟩ :: ⟨.comma, _⟩ ::
        ⟨.ident v, vSp⟩ :: rest =>
          if validUserIdent u && validUserIdent v then do
            let (_, r1) ← expectClose lSp .rparen ")" rest
            let (_, r1') ← expectTok .colon "`:`" r1
            let ((dom, _), r2, c2) ← parseUserIdent r1' cov
            let (lb, r2') ← expectTok .lbrace "`{`" r2
            let (body, r3, c3) ← parseDynStmtListF fuel lb r2' c2
            let (rb, r4) ← expectClose lb .rbrace "}" r3
            .ok (.forEdge (spanJoin sp0 rb) u v dom body, r4, c3 ||| covBit 38)
          else CheckM.fail "E1002" (spanJoin uSp vSp) "invalid edge binding in `for`"
      | ⟨.ident "for", sp0⟩ :: ⟨.ident v, vSp⟩ :: ⟨.colon, _⟩ :: rest =>
          if validUserIdent v then do
            let ((dom, _), r1, c1) ← parseUserIdent rest cov
            let (lb, r1') ← expectTok .lbrace "`{`" r1
            let (body, r2, c2) ← parseDynStmtListF fuel lb r1' c1
            let (rb, r3) ← expectClose lb .rbrace "}" r2
            .ok (.forEach (spanJoin sp0 rb) v dom body, r3, c2 ||| covBit 37)
          else CheckM.fail "E1002" vSp s!"invalid loop variable `{v}`"
      | ⟨.ident "spawn", sp0⟩ :: ⟨.ident p, pSp⟩ :: ⟨.lparen, lSp⟩ :: rest =>
          if validUserIdent p then do
            let (init, r1, c1) ← parseDeclExprF fuel 0 rest cov
            let (_, r1') ← expectClose lSp .rparen ")" r1
            let (sSp, r2) ← expectTok .semi "`;`" r1'
            .ok (.spawn (spanJoin sp0 sSp) p init, r2, c1 ||| covBit 39)
          else CheckM.fail "E1002" pSp s!"invalid pool name `{p}`"
      | ⟨.ident "retire", sp0⟩ :: ⟨.ident p, pSp⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident idx, iSp⟩ :: rest =>
          if validUserIdent p && validUserIdent idx then do
            let (_, r1) ← expectClose lSp .rparen ")" rest
            let (sSp, r2) ← expectTok .semi "`;`" r1
            .ok (.retire (spanJoin sp0 sSp) p idx, r2, cov ||| covBit 40)
          else CheckM.fail "E1002" (spanJoin pSp iSp) "invalid `retire` arguments"
      | ⟨.ident "push", sp0⟩ :: ⟨.ident ch, chSp⟩ :: ⟨.lparen, lSp⟩ :: rest =>
          if validUserIdent ch then do
            let (val, r1, c1) ← parseDeclExprF fuel 0 rest cov
            let (_, r1') ← expectClose lSp .rparen ")" r1
            let (sSp, r2) ← expectTok .semi "`;`" r1'
            .ok (.pushChan (spanJoin sp0 sSp) ch val, r2, c1 ||| covBit 41)
          else CheckM.fail "E1002" chSp s!"invalid channel name `{ch}`"
      | ⟨.ident "pop", sp0⟩ :: ⟨.ident b, bSp⟩ :: ⟨.lt, _⟩ :: ⟨.minus, _⟩ :: ⟨.ident ch, chSp⟩ :: rest =>
          if validUserIdent b && validUserIdent ch then do
            let (sSp, r1) ← expectTok .semi "`;`" rest
            .ok (.popChan (spanJoin sp0 sSp) b ch, r1, cov ||| covBit 42)
          else CheckM.fail "E1002" (spanJoin bSp chSp) "invalid `pop` statement"
      | ⟨.ident "pop", sp0⟩ :: ⟨.ident b, bSp⟩ :: ⟨.assign, _⟩ :: ⟨.ident ch, chSp⟩ :: rest =>
          if validUserIdent b && validUserIdent ch then do
            let (sSp, r1) ← expectTok .semi "`;`" rest
            .ok (.popChan (spanJoin sp0 sSp) b ch, r1, cov ||| covBit 42)
          else CheckM.fail "E1002" (spanJoin bSp chSp) "invalid `pop` statement"
      | _ => failUnexpected ts "dynamics statement"

def parseDynStmtListF : Nat → Span → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List DynStmt))
  | 0, _, ts, _ => failUnexpected ts "dynamics statement list (fuel exhausted)"
  | fuel + 1, lb, ts, cov =>
      match ts with
      | ⟨.rbrace, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lb [] "}"
      | _ => do
          let (s, r1, c1) ← parseDynStmtF fuel ts cov
          let (ss, r2, c2) ← parseDynStmtListF fuel lb r1 c1
          .ok (s :: ss, r2, c2)
end

/-! ## 4. Top-Level World & Module Item Parsers -/

def parseEnumVariantsF : Nat → Span → List (Spanned DeclToken) → BitVec 64 →
    CheckM (POut (List (String × Option DeclTy)))
  | 0, _, ts, _ => failUnexpected ts "enum variants (fuel exhausted)"
  | fuel + 1, lb, ts, cov =>
      match ts with
      | ⟨.rbrace, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lb [] "}"
      | _ => do
          let ((vnm, _), r1, c1) ← parseUserIdent ts cov
          let (mty, r2, c2) ← match r1 with
            | ⟨.lparen, lSp⟩ :: r1' => do
                let (ty, ra, ca) ← parseDeclTy fuel r1' c1
                let (_, rb) ← expectClose lSp .rparen ")" ra
                .ok (some ty, rb, ca)
            | _ => .ok (none, r1, c1)
          match r2 with
          | ⟨.comma, _⟩ :: r3 => do
              let (more, r4, c4) ← parseEnumVariantsF fuel lb r3 c2
              .ok ((vnm, mty) :: more, r4, c4)
          | _ => .ok ([(vnm, mty)], r2, c2)

def parseRecordFieldsF : Nat → Span → List (Spanned DeclToken) → BitVec 64 →
    CheckM (POut (List (String × DeclTy)))
  | 0, _, ts, _ => failUnexpected ts "record fields (fuel exhausted)"
  | fuel + 1, lb, ts, cov =>
      match ts with
      | ⟨.rbrace, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lb [] "}"
      | _ => do
          let ((fnm, _), r1, c1) ← parseUserIdent ts cov
          let (_, r1') ← expectTok .colon "`:`" r1
          let (ty, r2, c2) ← parseDeclTy fuel r1' c1
          let (_, r2') ← expectTok .semi "`;`" r2
          let (more, r3, c3) ← parseRecordFieldsF fuel lb r2' c2
          .ok ((fnm, ty) :: more, r3, c3)

def parseStepParamsF : Nat → Span → List (Spanned DeclToken) → BitVec 64 →
    CheckM (POut (List (String × DeclTy)))
  | 0, _, ts, _ => failUnexpected ts "step parameters (fuel exhausted)"
  | fuel + 1, lp, ts, cov =>
      match ts with
      | ⟨.rparen, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lp [] ")"
      | _ => do
          let ((pnm, _), r1, c1) ← parseUserIdent ts cov
          let (_, r1') ← expectTok .colon "`:`" r1
          let (ty, r2, c2) ← parseDeclTy fuel r1' c1
          match r2 with
          | ⟨.comma, _⟩ :: r3 => do
              let (more, r4, c4) ← parseStepParamsF fuel lp r3 c2
              .ok ((pnm, ty) :: more, r4, c4)
          | _ => .ok ([(pnm, ty)], r2, c2)

def parseShapeLetsF : Nat → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List (String × ShapeExpr)))
  | 0, ts, _ => failUnexpected ts "shape let bindings (fuel exhausted)"
  | fuel + 1, ts, cov =>
      match ts with
      | ⟨.ident "let", _⟩ :: ⟨.ident nm, nmSp⟩ :: ⟨.assign, _⟩ :: rest =>
          if validUserIdent nm then do
            let (se, r1, c1) ← parseShapeExprF fuel 0 rest cov
            let (_, r1') ← expectTok .semi "`;`" r1
            let (more, r2, c2) ← parseShapeLetsF fuel r1' c1
            .ok ((nm, se) :: more, r2, c2)
          else CheckM.fail "E1002" nmSp s!"invalid shape binding `{nm}`"
      | _ => .ok ([], ts, cov)

def parsePlasticityRulesF : Nat → Span → List (Spanned DeclToken) → BitVec 64 →
    CheckM (POut (List PlasticityRule))
  | 0, _, ts, _ => failUnexpected ts "plasticity rules (fuel exhausted)"
  | fuel + 1, lb, ts, cov =>
      match ts with
      | ⟨.rbrace, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lb [] "}"
      | ⟨.ident "hebbian", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident "rate", _⟩ :: ⟨.colon, _⟩ ::
        ⟨.num r, _⟩ :: rest => do
          let (_, r1) ← expectClose lSp .rparen ")" rest
          let (_, r1') ← expectTok .at "`@`" r1
          let ((clk, _), r2, c2) ← parseUserIdent r1' cov
          let (_, r2') ← expectTok .semi "`;`" r2
          let (more, r3, c3) ← parsePlasticityRulesF fuel lb r2' c2
          .ok (.hebbian r clk :: more, r3, c3)
      | ⟨.ident "homeostasis", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident "target_bps", _⟩ :: ⟨.colon, _⟩ ::
        ⟨.num bps, _⟩ :: rest => do
          let (_, r1) ← expectClose lSp .rparen ")" rest
          let (_, r1') ← expectTok .at "`@`" r1
          let ((clk, _), r2, c2) ← parseUserIdent r1' cov
          let (_, r2') ← expectTok .semi "`;`" r2
          let (more, r3, c3) ← parsePlasticityRulesF fuel lb r2' c2
          .ok (.homeostasis bps clk :: more, r3, c3)
      | ⟨.ident "neurogenesis", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident "on", _⟩ :: ⟨.colon, _⟩ ::
        ⟨.ident trig, tSp⟩ :: ⟨.gt, _⟩ :: ⟨.num thr, _⟩ :: rest =>
          if validUserIdent trig then do
            let (_, r1) ← expectClose lSp .rparen ")" rest
            let (_, r1') ← expectTok .at "`@`" r1
            let ((clk, _), r2, c2) ← parseUserIdent r1' cov
            let (_, r2') ← expectTok .semi "`;`" r2
            let (more, r3, c3) ← parsePlasticityRulesF fuel lb r2' c2
            .ok (.neurogenesis trig thr clk :: more, r3, c3)
          else CheckM.fail "E1002" tSp s!"invalid trigger `{trig}`"
      | ⟨.ident "bundle_hv", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident tgt, tSp⟩ :: rest =>
          if validPlasticityTarget tgt then do
            let (_, r1) ← expectClose lSp .rparen ")" rest
            let (_, r1') ← expectTok .at "`@`" r1
            let ((clk, _), r2, c2) ← parseUserIdent r1' cov
            let (_, r2') ← expectTok .semi "`;`" r2
            let (more, r3, c3) ← parsePlasticityRulesF fuel lb r2' c2
            .ok (.bundleHv tgt clk :: more, r3, c3)
          else CheckM.fail "E1002" tSp s!"invalid plasticity target `{tgt}`"
      | ⟨.ident "consolidate", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident tgt, tSp⟩ :: rest =>
          if validPlasticityTarget tgt then do
            let (_, r1) ← expectClose lSp .rparen ")" rest
            let (_, r1') ← expectTok .at "`@`" r1
            let ((clk, _), r2, c2) ← parseUserIdent r1' cov
            let (_, r2') ← expectTok .semi "`;`" r2
            let (more, r3, c3) ← parsePlasticityRulesF fuel lb r2' c2
            .ok (.consolidate tgt clk :: more, r3, c3)
          else CheckM.fail "E1002" tSp s!"invalid plasticity target `{tgt}`"
      | _ => failUnexpected ts "plasticity rule"

def parseCortexEntriesF : Nat → Span → List (Spanned DeclToken) → BitVec 64 →
    CheckM (POut (List CortexEntry))
  | 0, _, ts, _ => failUnexpected ts "cortex entries (fuel exhausted)"
  | fuel + 1, lb, ts, cov =>
      match ts with
      | ⟨.rbrace, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lb [] "}"
      | ⟨.ident "hot_state", _⟩ :: ⟨.colon, _⟩ :: rest => do
          let (sz, r1, c1) ← parseByteSize rest cov
          let (_, r1') ← expectTok .semi "`;`" r1
          let (more, r2, c2) ← parseCortexEntriesF fuel lb r1' c1
          .ok (.hotState sz :: more, r2, c2)
      | ⟨.ident "weights", _⟩ :: ⟨.colon, _⟩ :: ⟨.ident kind, kSp⟩ :: ⟨.lparen, lSp⟩ ::
        ⟨.num p, _⟩ :: rest =>
          if validUserIdent kind then do
            let (_, r1) ← expectClose lSp .rparen ")" rest
            let (_, r1') ← expectTok .at "`@`" r1
            let ((clk, _), r2, c2) ← parseUserIdent r1' cov
            let (_, r2') ← expectTok .semi "`;`" r2
            let (more, r3, c3) ← parseCortexEntriesF fuel lb r2' c2
            .ok (.weights kind p clk :: more, r3, c3)
          else CheckM.fail "E1002" kSp s!"invalid weights kind `{kind}`"
      | ⟨.ident "dendrites", _⟩ :: ⟨.colon, _⟩ :: ⟨.ident kind, kSp⟩ :: ⟨.at, _⟩ :: rest =>
          if validUserIdent kind then do
            let ((clk, _), r1, c1) ← parseUserIdent rest cov
            let (_, r1') ← expectTok .semi "`;`" r1
            let (more, r2, c2) ← parseCortexEntriesF fuel lb r1' c1
            .ok (.dendrites kind clk :: more, r2, c2)
          else CheckM.fail "E1002" kSp s!"invalid dendrites kind `{kind}`"
      | ⟨.ident "transform", _⟩ :: ⟨.colon, _⟩ :: ⟨.ident kind, kSp⟩ :: rest =>
          if validUserIdent kind then do
            let (_, r1) ← expectTok .semi "`;`" rest
            let (more, r2, c2) ← parseCortexEntriesF fuel lb r1 cov
            .ok (.transform kind :: more, r2, c2)
          else CheckM.fail "E1002" kSp s!"invalid transform kind `{kind}`"
      | ⟨.ident "memory", _⟩ :: ⟨.colon, _⟩ :: ⟨.ident kind, kSp⟩ :: ⟨.lparen, lSp⟩ ::
        ⟨.num bits, _⟩ :: rest =>
          if validUserIdent kind then do
            let (_, r1) ← expectClose lSp .rparen ")" rest
            let (_, r1') ← expectTok .at "`@`" r1
            let ((clk, _), r2, c2) ← parseUserIdent r1' cov
            let (_, r2') ← expectTok .semi "`;`" r2
            let (more, r3, c3) ← parseCortexEntriesF fuel lb r2' c2
            .ok (.memory kind bits clk :: more, r3, c3)
          else CheckM.fail "E1002" kSp s!"invalid memory kind `{kind}`"
      | ⟨.ident "cold_bank", _⟩ :: ⟨.colon, _⟩ :: ⟨.ident "flash_slab", _⟩ :: ⟨.lparen, lSp⟩ :: rest => do
          let (slab, r1, c1) ← parseByteSize rest cov
          let (_, r1') ← expectTok .comma "`,`" r1
          let (_, r2) ← expectKw "lru" r1'
          let (_, r2') ← expectTok .colon "`:`" r2
          let (lru, r3, c3) ← parseByteSize r2' c1
          let (_, r3') ← expectTok .comma "`,`" r3
          let (_, r4) ← expectKw "delay" r3'
          let (_, r4') ← expectTok .colon "`:`" r4
          match r4' with
          | ⟨.num del, _⟩ :: r5 => do
              let (_, r5') ← expectClose lSp .rparen ")" r5
              let (_, r6) ← expectTok .at "`@`" r5'
              let ((clk, _), r7, c7) ← parseUserIdent r6 c3
              let (_, r7') ← expectTok .semi "`;`" r7
              let (more, r8, c8) ← parseCortexEntriesF fuel lb r7' c7
              .ok (.coldBank slab lru del clk :: more, r8, c8)
          | _ => failUnexpected r4' "delay integer"
      | ⟨.ident "cold_bank", _⟩ :: ⟨.colon, _⟩ :: ⟨.ident "formula_slab", _⟩ :: ⟨.lparen, lSp⟩ ::
        ⟨.ident "basis", _⟩ :: ⟨.colon, _⟩ :: ⟨.ident basis, bSp⟩ :: ⟨.comma, _⟩ ::
        ⟨.ident "meta", _⟩ :: ⟨.colon, _⟩ :: ⟨.ident metaK, mSp⟩ :: ⟨.comma, _⟩ ::
        ⟨.ident "lru", _⟩ :: ⟨.colon, _⟩ :: rest =>
          if validUserIdent basis && validUserIdent metaK then do
            let (lru, r1, c1) ← parseByteSize rest cov
            let (_, r1') ← expectTok .comma "`,`" r1
            let (_, r2) ← expectKw "delay" r1'
            let (_, r2') ← expectTok .colon "`:`" r2
            match r2' with
            | ⟨.num del, _⟩ :: r3 => do
                let (_, r3') ← expectClose lSp .rparen ")" r3
                let (_, r4) ← expectTok .at "`@`" r3'
                let ((clk, _), r5, c5) ← parseUserIdent r4 c1
                let (_, r5') ← expectTok .semi "`;`" r5
                let (more, r6, c6) ← parseCortexEntriesF fuel lb r5' c5
                .ok (.formulaSlab basis metaK lru del clk :: more, r6, c6)
            | _ => failUnexpected r2' "delay integer"
          else CheckM.fail "E1002" (spanJoin bSp mSp) "invalid `formula_slab` basis/meta"
      | ⟨.ident "plasticity", _⟩ :: ⟨.lbrace, plb⟩ :: rest => do
          let (rules, r1, c1) ← parsePlasticityRulesF fuel plb rest cov
          let (_, r2) ← expectClose plb .rbrace "}" r1
          let (more, r3, c3) ← parseCortexEntriesF fuel lb r2 c1
          .ok (.plasticity rules :: more, r3, c3)
      | _ => failUnexpected ts "cortex entry"

def parseTunePassesF : Nat → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List TunePass))
  | 0, ts, _ => failUnexpected ts "tune passes (fuel exhausted)"
  | fuel + 1, ts, cov => do
      let ((pnm, _), r1, c1) ← parseUserIdent ts cov
      let (marg, r2) ← match r1 with
        | ⟨.lparen, lSp⟩ :: ⟨.num n, _⟩ :: r1' => do
            let (_, rb) ← expectClose lSp .rparen ")" r1'
            .ok (some n, rb)
        | _ => .ok (none, r1)
      let pass : TunePass := { name := pnm, arg := marg }
      match r2 with
      | ⟨.plus, _⟩ :: r3 => do
          let (more, r4, c4) ← parseTunePassesF fuel r3 c1
          .ok (pass :: more, r4, c4)
      | _ => .ok ([pass], r2, c1)

def parseTuneEntriesF : Nat → Span → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List TuneEntry))
  | 0, _, ts, _ => failUnexpected ts "tune entries (fuel exhausted)"
  | fuel + 1, lb, ts, cov =>
      match ts with
      | ⟨.rbrace, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lb [] "}"
      | _ => do
          let ((tgt, _), r1, c1) ← parseUserIdent ts cov
          let (_, r1') ← expectTok .colon "`:`" r1
          let (passes, r2, c2) ← parseTunePassesF fuel r1' c1
          let (_, r2') ← expectTok .semi "`;`" r2
          let (more, r3, c3) ← parseTuneEntriesF fuel lb r2' c2
          .ok ({ target := tgt, passes := passes } :: more, r3, c3)

def parseTestAssertsF : Nat → Span → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List DeclExpr))
  | 0, _, ts, _ => failUnexpected ts "test assertions (fuel exhausted)"
  | fuel + 1, lb, ts, cov =>
      match ts with
      | ⟨.rbrace, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lb [] "}"
      | ⟨.ident "assert", _⟩ :: rest => do
          let (e, r1, c1) ← parseDeclExprF fuel 0 rest cov
          let (_, r1') ← expectTok .semi "`;`" r1
          let (more, r2, c2) ← parseTestAssertsF fuel lb r1' c1
          .ok (e :: more, r2, c2)
      | _ => failUnexpected ts "`assert` statement"

/-- An integer fills the field. A point initializer addresses the declared
    storage domain, so a Morton index always means a Morton cell. -/
def parseFieldInit (ty : DeclTy) (ts : List (Spanned DeclToken)) :
    CheckM (Nat × Option Nat × Option String × List (Spanned DeclToken)) :=
  match ts with
  | ⟨.num n,_⟩ :: rest => .ok (n,none,none,rest)
  | ⟨.ident "packed",_⟩ :: ⟨.lparen,s⟩ :: ⟨.str hex,_⟩ :: rest => do
    let (_,tail) ← expectClose s .rparen ")" rest
    return (0,none,some hex,tail)
  | ⟨.ident "at",_⟩ :: ⟨.lparen,s⟩ :: ⟨.num i,_⟩ :: ⟨.comma,_⟩ :: ⟨.num n,_⟩ :: rest => do
    let (_,tail) ← expectClose s .rparen ")" rest
    return (n,some i,none,tail)
  | ⟨.minus,_⟩ :: ⟨.num n,_⟩ :: rest =>
    if ty == .i32 && n ≤ 2147483648 then .ok ((4294967296 - n) % 4294967296,none,none,rest)
    else failUnexpected ts "a negative i32 initializer in -2147483648..0"
  | _ => failUnexpected ts "an integer, `at(index, value)` or `packed(hex-string)`"

/-- Parse optional `@sensorium` / `@mind` / `@actuator` / `@world` / `@clk` suffix tags,
    rejecting duplicate clock or duplicate blanket tags with `E1002`. -/
def parseStateAnnotations (ts : List (Spanned DeclToken)) :
    CheckM (Option String × BlanketKind × List (Spanned DeclToken)) :=
  let rec go (clk : Option String) (bk : BlanketKind) (fuel : Nat)
      (cur : List (Spanned DeclToken)) : CheckM (Option String × BlanketKind × List (Spanned DeclToken)) :=
    match fuel, cur with
    | 0, _ => .ok (clk, bk, cur)
    | fuel + 1, ⟨.at, atSp⟩ :: ⟨.ident tag, tagSp⟩ :: rest =>
        if tag == "sensorium" then
          if bk != .implicit then CheckM.fail "E1002" (spanJoin atSp tagSp) "duplicate blanket annotation"
          else go clk .sensorium fuel rest
        else if tag == "mind" then
          if bk != .implicit then CheckM.fail "E1002" (spanJoin atSp tagSp) "duplicate blanket annotation"
          else go clk .mind fuel rest
        else if tag == "actuator" then
          if bk != .implicit then CheckM.fail "E1002" (spanJoin atSp tagSp) "duplicate blanket annotation"
          else go clk .actuator fuel rest
        else if tag == "world" then
          if bk != .implicit then CheckM.fail "E1002" (spanJoin atSp tagSp) "duplicate blanket annotation"
          else go clk .world fuel rest
        else if validUserIdent tag then
          if clk.isSome then CheckM.fail "E1002" (spanJoin atSp tagSp) "duplicate clock annotation"
          else go (some tag) bk fuel rest
        else .ok (clk, bk, cur)
    | _, _ => .ok (clk, bk, cur)
  go none .implicit 4 ts

/-- Parse optional `<ModuleArg, ...>` instantiation arguments on `import`. -/
def parseModuleArgsF : Nat → Span → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List ModuleArg))
  | 0, _, ts, _ => failUnexpected ts "module arguments (fuel exhausted)"
  | fuel + 1, ltSp, ts, cov =>
      match ts with
      | ⟨.gt, _⟩ :: _ => .ok ([], ts, cov)
      | ⟨.shr, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed ltSp [] ">"
      | ⟨.num n, _⟩ :: rest => do
          let (more, r2, c2) ← match rest with
            | ⟨.comma, _⟩ :: r1 => parseModuleArgsF fuel ltSp r1 cov
            | _ => .ok ([], rest, cov)
          .ok (.natArg n :: more, r2, c2)
      | _ => do
          -- Check if it's a built-in scalar/vec3/idx type or an identifier
          match ts with
          | ⟨.ident s, _⟩ :: rest =>
              if validUserIdent s then do
                let (more, r2, c2) ← match rest with
                  | ⟨.comma, _⟩ :: r1 => parseModuleArgsF fuel ltSp r1 cov
                  | _ => .ok ([], rest, cov)
                .ok (.identArg s :: more, r2, c2)
              else do
                let (ty, r1, c1) ← parseDeclTy fuel ts cov
                let (more, r2, c2) ← match r1 with
                  | ⟨.comma, _⟩ :: r1' => parseModuleArgsF fuel ltSp r1' c1
                  | _ => .ok ([], r1, c1)
                .ok (.tyArg ty :: more, r2, c2)
          | _ => failUnexpected ts "module argument"

/-- Parse `import "path.Wrela" as Alias;` or `import "path.Wrela" as Alias<args>;`. -/
def parseImportDeclF (fuel : Nat) (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut ImportDecl) :=
  match ts with
  | ⟨.ident "import", sp0⟩ :: ⟨.str path, _⟩ :: ⟨.ident "as", _⟩ :: rest => do
      let ((al, _), r1, c1) ← parseUserIdent rest cov
      let (args, r2, c2) ← match r1 with
        | ⟨.lt, ltSp⟩ :: r1' => do
            let (as', ra, ca) ← parseModuleArgsF fuel ltSp r1' c1
            let (_, rb) ← expectCloseGt ltSp ra
            .ok (as', rb, ca)
        | _ => .ok ([], r1, c1)
      let (sSp, r3) ← expectTok .semi "`;`" r2
      .ok ({ path := path, alias := al, args := args, span := spanJoin sp0 sSp }, r3, c2)
  | _ => failUnexpected ts "`import \"...\" as Alias;`"

/-- A snapshot function can read committed public fields but may only
    be called from another snapshot function or the observer. -/
def stepAccess : List (Spanned DeclToken) → Bool × List (Spanned DeclToken)
  | ⟨.at, _⟩ :: ⟨.ident "snapshot", _⟩ :: tail => (true,tail)
  | rest => (false,rest)

/-- Parse one top-level `WorldItem`. -/
def parseWorldItemF (fuel : Nat) (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut WorldItem) :=
  match ts with
  | ⟨.ident "import", _⟩ :: _ => do
      let (d, r1, c1) ← parseImportDeclF fuel ts cov
      .ok (.importDecl d, r1, c1)
  | ⟨.ident "type", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (_, r1') ← expectTok .assign "`=`" r1
      match r1' with
      | ⟨.ident "enum", _⟩ :: ⟨.lbrace, lb⟩ :: r2 => do
          let (vs, r3, c3) ← parseEnumVariantsF fuel lb r2 c1
          let (_, r3') ← expectClose lb .rbrace "}" r3
          let (sSp, r4) ← expectTok .semi "`;`" r3'
          .ok (.typeDecl { name := nm, body := .enumT vs, span := spanJoin sp0 sSp }, r4, c3 ||| covBit 0)
      | ⟨.ident "record", _⟩ :: ⟨.lbrace, lb⟩ :: r2 => do
          let (fs, r3, c3) ← parseRecordFieldsF fuel lb r2 c1
          let (_, r3') ← expectClose lb .rbrace "}" r3
          let (sSp, r4) ← expectTok .semi "`;`" r3'
          .ok (.typeDecl { name := nm, body := .recordT fs, span := spanJoin sp0 sSp }, r4, c3 ||| covBit 1)
      | _ => failUnexpected r1' "`enum` or `record`"
  | ⟨.ident "index", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (_, r1') ← expectTok .assign "`=`" r1
      match r1' with
      | ⟨.ident "fin", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.num n, _⟩ :: r2 => do
          let (_, r2') ← expectClose lSp .rparen ")" r2
          let (sSp, r3) ← expectTok .semi "`;`" r2'
          .ok (.indexDecl { name := nm, kind := .fin n, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 2)
      | ⟨.ident "morton2d", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.num n, _⟩ :: r2 => do
          let (_, r2') ← expectClose lSp .rparen ")" r2
          let (sSp, r3) ← expectTok .semi "`;`" r2'
          .ok (.indexDecl { name := nm, kind := .morton2d n, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 3)
      | ⟨.ident "grid2d", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.num nx, _⟩ :: ⟨.comma, _⟩ :: ⟨.num ny, _⟩ :: r2 => do
          let (_, r2') ← expectClose lSp .rparen ")" r2
          let (sSp, r3) ← expectTok .semi "`;`" r2'
          .ok (.indexDecl { name := nm, kind := .grid2d nx ny, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 3)
      | ⟨.ident "morton3d", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.num n, _⟩ :: r2 => do
          let (_, r2') ← expectClose lSp .rparen ")" r2
          let (sSp, r3) ← expectTok .semi "`;`" r2'
          .ok (.indexDecl { name := nm, kind := .morton3d n, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 3)
      | ⟨.ident "grid3d", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.num nx, _⟩ :: ⟨.comma, _⟩ ::
        ⟨.num ny, _⟩ :: ⟨.comma, _⟩ :: ⟨.num nz, _⟩ :: r2 => do
          let (_, r2') ← expectClose lSp .rparen ")" r2
          let (sSp, r3) ← expectTok .semi "`;`" r2'
          .ok (.indexDecl { name := nm, kind := .grid3d nx ny nz, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 3)
      | ⟨.ident "neighbors", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident base, bSp⟩ :: ⟨.comma, _⟩ ::
        ⟨.ident "radius", _⟩ :: ⟨.colon, _⟩ :: ⟨.num rad, _⟩ :: r2 =>
          if validUserIdent base then do
            let (bmode, r2') ← match r2 with
              | ⟨.comma, _⟩ :: ⟨.ident "boundary", _⟩ :: ⟨.colon, _⟩ :: ⟨.ident m, mSp⟩ :: r2a =>
                  if m == "clamp" then .ok (BoundaryMode.clamp, r2a)
                  else if m == "wrap" then .ok (BoundaryMode.wrap, r2a)
                  else if m == "zero" then .ok (BoundaryMode.zero, r2a)
                  else CheckM.fail "E1002" mSp s!"invalid boundary mode `{m}` (expected `clamp`, `wrap`, or `zero`)"
              | _ => .ok (BoundaryMode.clamp, r2)
            let (_, r3) ← expectClose lSp .rparen ")" r2'
            let (sSp, r4) ← expectTok .semi "`;`" r3
            .ok (.indexDecl { name := nm, kind := .neighbors base rad bmode, span := spanJoin sp0 sSp }, r4, c1 ||| covBit 4)
          else CheckM.fail "E1002" bSp s!"invalid base domain `{base}`"
      | ⟨.ident lhs, lSp⟩ :: ⟨.star, _⟩ :: ⟨.ident rhs, rSp⟩ :: r2 =>
          if validUserIdent lhs && validUserIdent rhs then do
            let (sSp, r3) ← expectTok .semi "`;`" r2
            .ok (.indexDecl { name := nm, kind := .prod lhs rhs, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 2)
          else CheckM.fail "E1002" (spanJoin lSp rSp) "invalid product index domains"
      | _ => failUnexpected r1' "index domain (`fin`, `morton3d`, `grid3d`, `neighbors`, or `A * B`)"
  | ⟨.ident "pool", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (_, r1') ← expectTok .assign "`=`" r1
      let (_, r2) ← expectKw "active" r1'
      let (lSp, r2') ← expectTok .lparen "`(`" r2
      let (_, r3) ← expectKw "max" r2'
      let (_, r3') ← expectTok .colon "`:`" r3
      match r3' with
      | ⟨.num cap, _⟩ :: r4 => do
          let (_, r4') ← expectClose lSp .rparen ")" r4
          let (sSp, r5) ← expectTok .semi "`;`" r4'
          .ok (.poolDecl { name := nm, maxCap := cap, span := spanJoin sp0 sSp }, r5, c1 ||| covBit 5)
      | _ => failUnexpected r3' "pool capacity integer"
  | ⟨.ident "clock", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (_, r1') ← expectTok .assign "`=`" r1
      match r1' with
      | ⟨.at, _⟩ :: ⟨.num 1, _⟩ :: ⟨.ident "x", _⟩ :: r2 => do
          let (sSp, r3) ← expectTok .semi "`;`" r2
          .ok (.clockDecl { name := nm, rate := .rate1x, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 6)
      | ⟨.at, _⟩ :: ⟨.num 4, _⟩ :: ⟨.ident "x", _⟩ :: r2 => do
          let (sSp, r3) ← expectTok .semi "`;`" r2
          .ok (.clockDecl { name := nm, rate := .rate4x, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 7)
      | ⟨.at, _⟩ :: ⟨.num 16, _⟩ :: ⟨.ident "x", _⟩ :: r2 => do
          let (sSp, r3) ← expectTok .semi "`;`" r2
          .ok (.clockDecl { name := nm, rate := .rate16x, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 8)
      | ⟨.at, _⟩ :: ⟨.num 64, _⟩ :: ⟨.ident "x", _⟩ :: r2 => do
          let (sSp, r3) ← expectTok .semi "`;`" r2
          .ok (.clockDecl { name := nm, rate := .rate64x, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 9)
      | ⟨.ident "when", _⟩ :: ⟨.lparen, lSp⟩ :: r2 => do
          let ((cond, _), r3, c3) ← parseUserIdent r2 c1
          let (_, r3') ← expectClose lSp .rparen ")" r3
          let (sSp, r4) ← expectTok .semi "`;`" r3'
          .ok (.clockDecl { name := nm, rate := .whenClock cond, span := spanJoin sp0 sSp }, r4, c3 ||| covBit 10)
      | ⟨.ident "delay", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.num k, _⟩ :: r2 => do
          let (_, r2') ← expectClose lSp .rparen ")" r2
          let (sSp, r3) ← expectTok .semi "`;`" r2'
          .ok (.clockDecl { name := nm, rate := .delayClock k, span := spanJoin sp0 sSp }, r3, c1 ||| covBit 11)
      | _ => failUnexpected r1' "clock rate (`@1x`, `@4x`, `@16x`, `@64x`, `when(...)`, `delay(...)`)"
  | ⟨.ident "field", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lSp, r1') ← expectTok .lbracket "`[`" r1
      let ((dom, _), r2, c2) ← parseUserIdent r1' c1
      let (_, r2') ← expectClose lSp .rbracket "]" r2
      let (_, r3) ← expectTok .colon "`:`" r2'
      let (ty, r4, c4) ← parseDeclTy fuel r3 c2
      let (_, r4') ← expectTok .assign "`=`" r4
      let (initVal, site, hex, r5) ← parseFieldInit ty r4'
      let (clkOpt, bk, r5') ← parseStateAnnotations r5
      let (sSp, r6) ← expectTok .semi "`;`" r5'
      .ok (.fieldDecl { name := nm, indexSet := dom, ty := ty, initVal := initVal, initAt := site, initHex := hex,
                        clk := clkOpt, blanket := bk, span := spanJoin sp0 sSp },
           r6, c4 ||| covBit 12)
  | ⟨.ident "channel", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lSp, r1') ← expectTok .lbracket "`[`" r1
      let (_, r2) ← expectKw "cap" r1'
      let (_, r2') ← expectTok .colon "`:`" r2
      match r2' with
      | ⟨.num cap, _⟩ :: r3 => do
          let (_, r3') ← expectClose lSp .rbracket "]" r3
          let (_, r4) ← expectTok .colon "`:`" r3'
          let (ty, r5, c5) ← parseDeclTy fuel r4 c1
          let (_, r5') ← expectTok .at "`@`" r5
          match r5' with
          | ⟨.ident "input", _⟩ :: r6 => do
              let (sSp, r7) ← expectTok .semi "`;`" r6
              .ok (.channelDecl { name := nm, cap := cap, ty := ty, dir := .input, span := spanJoin sp0 sSp },
                   r7, c5 ||| covBit 13)
          | ⟨.ident "output", _⟩ :: r6 => do
              let (sSp, r7) ← expectTok .semi "`;`" r6
              .ok (.channelDecl { name := nm, cap := cap, ty := ty, dir := .output, span := spanJoin sp0 sSp },
                   r7, c5 ||| covBit 14)
          | _ => failUnexpected r5' "`input` or `output`"
      | _ => failUnexpected r2' "channel capacity integer"
  | ⟨.ident "entity", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lSp, r1') ← expectTok .lbracket "`[`" r1
      let ((dom, _), r2, c2) ← parseUserIdent r1' c1
      let (_, r2') ← expectClose lSp .rbracket "]" r2
      let (clkOpt, bk, r2'') ← parseStateAnnotations r2'
      let (lb, r3) ← expectTok .lbrace "`{`" r2''
      let (fs, r4, c4) ← parseRecordFieldsF fuel lb r3 c2
      let (rb, r5) ← expectClose lb .rbrace "}" r4
      .ok (.entityDecl { name := nm, indexSet := dom, fields := fs, clk := clkOpt,
                         blanket := bk, span := spanJoin sp0 rb },
           r5, c4 ||| covBit 15)
  | ⟨.ident "htable", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lSp, r1') ← expectTok .lbracket "`[`" r1
      let (_, r2) ← expectKw "cap" r1'
      let (_, r2') ← expectTok .colon "`:`" r2
      match r2' with
      | ⟨.num cap, _⟩ :: ⟨.comma, _⟩ :: ⟨.ident "probe", _⟩ :: ⟨.colon, _⟩ :: ⟨.num pr, _⟩ :: r3 => do
          let (_, r3') ← expectClose lSp .rbracket "]" r3
          let (_, r4) ← expectTok .colon "`:`" r3'
          let (kty, r5, c5) ← parseDeclTy fuel r4 c1
          let (_, r5') ← expectTok .arrow "`->`" r5
          let (vty, r6, c6) ← parseDeclTy fuel r5' c5
          let (clkOpt, bk, r6') ← parseStateAnnotations r6
          let (sSp, r7) ← expectTok .semi "`;`" r6'
          .ok (.htableDecl { name := nm, cap := cap, probe := pr, keyTy := kty, valTy := vty,
                             clk := clkOpt, blanket := bk, span := spanJoin sp0 sSp },
               r7, c6 ||| covBit 12)
      | _ => failUnexpected r2' "`cap: N, probe: P`"
  | ⟨.ident "shape", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lp, r1') ← expectTok .lparen "`(`" r1
      let ((pnm, _), r2, c2) ← parseUserIdent r1' c1
      let (_, r2') ← expectTok .colon "`:`" r2
      let (pty, r3, c3) ← parseDeclTy fuel r2' c2
      let (_, r3') ← expectClose lp .rparen ")" r3
      let (_, r4) ← expectTok .arrow "`->`" r3'
      let (rty, r5, c5) ← parseDeclTy fuel r4 c3
      let (lb, r5') ← expectTok .lbrace "`{`" r5
      let (lets, r6, c6) ← parseShapeLetsF fuel r5' c5
      let (_, r6') ← expectKw "eval" r6
      let (elp, r7) ← expectTok .lparen "`(`" r6'
      let (body, r8, c8) ← parseShapeExprF fuel 0 r7 c6
      let (_, r8') ← expectTok .comma "`,`" r8
      let ((evArg, _), r9, c9) ← parseUserIdent r8' c8
      let (_, r9') ← expectClose elp .rparen ")" r9
      let (_, r10) ← expectTok .semi "`;`" r9'
      let (rb, r11) ← expectClose lb .rbrace "}" r10
      .ok (.shapeDecl { name := nm, paramName := pnm, paramTy := pty, retTy := rty,
                        lets := lets, body := body, evalArg := evArg, span := spanJoin sp0 rb },
           r11, c9 ||| covBit 16)
  | ⟨.ident "cortex", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lSp, r1') ← expectTok .lbracket "`[`" r1
      let (_, r2) ← expectKw "active" r1'
      let (_, r2') ← expectTok .colon "`:`" r2
      match r2' with
      | ⟨.num mn, _⟩ :: ⟨.dotdot, _⟩ :: ⟨.num mx, _⟩ :: r3 => do
          let (_, r3') ← expectClose lSp .rbracket "]" r3
          let (lb, r4) ← expectTok .lbrace "`{`" r3'
          let (entries, r5, c5) ← parseCortexEntriesF fuel lb r4 c1
          let (rb, r6) ← expectClose lb .rbrace "}" r5
          .ok (.cortexDecl { name := nm, minActive := mn, maxActive := mx, entries := entries,
                             span := spanJoin sp0 rb },
               r6, c5 ||| covBit 17)
      | _ => failUnexpected r2' "active range `min .. max`"
  | ⟨.ident "step", sp0⟩ :: rest => do
      let mode := stepAccess rest
      let ((nm, _), r1, c1) ← parseUserIdent mode.2 cov
      let (lp, r1') ← expectTok .lparen "`(`" r1
      let (ps, r2, c2) ← parseStepParamsF fuel lp r1' c1
      let (_, r2') ← expectClose lp .rparen ")" r2
      let (_, r3) ← expectTok .arrow "`->`" r2'
      let (rty, r4, c4) ← parseDeclTy fuel r3 c2
      let (lb, r4') ← expectTok .lbrace "`{`" r4
      let (body, r5, c5) ← parseDeclExprF fuel 0 r4' c4
      let (rb, r6) ← expectClose lb .rbrace "}" r5
      .ok (.stepDecl { name := nm, snapshot := mode.1, params := ps, retTy := rty, body := body, span := spanJoin sp0 rb },
           r6, c5 ||| covBit 18)
  | ⟨.ident "dynamics", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (_, r1') ← expectTok .at "`@`" r1
      let ((clk, _), r2, c2) ← parseUserIdent r1' c1
      -- Optional prefix `blanket(a)`
      let (blanket1, r2') ← match r2 with
        | ⟨.ident "blanket", _⟩ :: ⟨.lparen, bLp⟩ :: restB => do
            let ((av, _), rb1, _) ← parseUserIdent restB c2
            let (_, rb2) ← expectClose bLp .rparen ")" rb1
            .ok (some av, rb2)
        | _ => .ok (none, r2)
      let (lp, r3) ← expectTok .lparen "`(`" r2'
      let (_, r3') ← expectKw "locality" r3
      let (_, r4) ← expectTok .colon "`:`" r3'
      match r4 with
      | ⟨.num loc, _⟩ :: ⟨.comma, _⟩ :: ⟨.ident "rewind", _⟩ :: ⟨.colon, _⟩ :: r5 => do
          let (rwMode, r6, c6) ← match r5 with
            | ⟨.ident "landauer", _⟩ :: ra => .ok (RewindMode.landauer, ra, c2 ||| covBit 32)
            | ⟨.ident "none", _⟩ :: ra => .ok (RewindMode.none, ra, c2 ||| covBit 33)
            | _ => failUnexpected r5 "`landauer` or `none`"
          -- Optional `, blanket: a` inside parens
          let (blanket2, r6') ← match r6 with
            | ⟨.comma, _⟩ :: ⟨.ident "blanket", _⟩ :: ⟨.colon, _⟩ :: restB => do
                let ((av, _), rb1, _) ← parseUserIdent restB c6
                .ok (some av, rb1)
            | _ => .ok (blanket1, r6)
          let (_, r7) ← expectClose lp .rparen ")" r6'
          let (lb, r7') ← expectTok .lbrace "`{`" r7
          let (body, r8, c8) ← parseDynStmtListF fuel lb r7' c6
          let (rb, r9) ← expectClose lb .rbrace "}" r8
          .ok (.dynamicsDecl { name := nm, clk := clk, locality := loc, rewind := rwMode,
                               blanket := blanket2, body := body, span := spanJoin sp0 rb },
               r9, c8 ||| covBit 19)
      | _ => failUnexpected r4 "locality and rewind attributes"
  | ⟨.ident "law", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (clkOpt, r2) ← match r1 with
        | ⟨.at, _⟩ :: ra => do
            let ((c, _), rb, _) ← parseUserIdent ra c1
            .ok (some c, rb)
        | _ => .ok (none, r1)
      let (lb, r2') ← expectTok .lbrace "`{`" r2
      let (e, r3, c3) ← parseDeclExprF fuel 0 r2' c1
      let (_, r3') ← expectTok .semi "`;`" r3
      let (rb, r4) ← expectClose lb .rbrace "}" r3'
      .ok (.lawDecl { name := nm, clk := clkOpt, expr := e, span := spanJoin sp0 rb },
           r4, c3 ||| covBit 20)
  | ⟨.ident "probe", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (clkOpt, r2) ← match r1 with
        | ⟨.at, _⟩ :: ra => do
            let ((c, _), rb, _) ← parseUserIdent ra c1
            .ok (some c, rb)
        | _ => .ok (none, r1)
      let (lb, r2') ← expectTok .lbrace "`{`" r2
      let (e, r3, c3) ← parseDeclExprF fuel 0 r2' c1
      let (_, r3') ← expectTok .semi "`;`" r3
      let (rb, r4) ← expectClose lb .rbrace "}" r3'
      .ok (.probeDecl { name := nm, clk := clkOpt, expr := e, span := spanJoin sp0 rb },
           r4, c3 ||| covBit 21)
  | ⟨.ident "tune", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lb, r1') ← expectTok .lbrace "`{`" r1
      let (entries, r2, c2) ← parseTuneEntriesF fuel lb r1' c1
      let (rb, r3) ← expectClose lb .rbrace "}" r2
      .ok (.tuneDecl { name := nm, entries := entries, span := spanJoin sp0 rb },
           r3, c2 ||| covBit 22)
  | ⟨.ident "bundle", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lb, r1') ← expectTok .lbrace "`{`" r1
      let (_, r2) ← expectKw "budget" r1'
      let (_, r2') ← expectTok .colon "`:`" r2
      let (budget, r3, c3) ← parseByteSize r2' c1
      let (_, r3') ← expectTok .semi "`;`" r3
      let (_, r4) ← expectKw "grow" r3'
      let (_, r4') ← expectTok .colon "`:`" r4
      match r4' with
      | ⟨.num secs, _⟩ :: ⟨.ident "s", _⟩ :: ⟨.at, _⟩ :: r5 => do
          let ((gclk, _), r6, c6) ← parseUserIdent r5 c3
          let (_, r6') ← expectTok .semi "`;`" r6
          let (_, r7) ← expectKw "primer" r6'
          let (_, r7') ← expectTok .colon "`:`" r7
          match r7' with
          | ⟨.str primer, _⟩ :: ⟨.semi, _⟩ :: ⟨.ident "lineage_proof", _⟩ :: ⟨.colon, _⟩ ::
            ⟨.ident "ivc_hypernova", _⟩ :: ⟨.lparen, lSp⟩ :: ⟨.ident "every", _⟩ ::
            ⟨.colon, _⟩ :: ⟨.num ev, _⟩ :: r8 => do
              let (_, r8') ← expectClose lSp .rparen ")" r8
              let (_, r9) ← expectTok .semi "`;`" r8'
              let (_, r9') ← expectKw "seed_url" r9
              let (_, r10) ← expectTok .colon "`:`" r9'
              let ((sfmt, _), r11, c11) ← parseUserIdent r10 c6
              let (_, r11') ← expectTok .semi "`;`" r11
              let (rb, r12) ← expectClose lb .rbrace "}" r11'
              .ok (.bundleDecl { name := nm, budgetBytes := budget, growSecs := secs,
                                 growClock := gclk, primerPath := primer,
                                 lineageEvery := ev, seedUrlFormat := sfmt,
                                 span := spanJoin sp0 rb },
                   r12, c11 ||| covBit 23)
          | _ => failUnexpected r7' "bundle primer and `lineage_proof`"
      | _ => failUnexpected r4' "grow duration `<N>s @<clock>`"
  | ⟨.ident "test", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lp, r1') ← expectTok .lparen "`(`" r1
      let (_, r2) ← expectKw "seeds" r1'
      let (_, r2') ← expectTok .colon "`:`" r2
      match r2' with
      | ⟨.num seeds, _⟩ :: ⟨.comma, _⟩ :: ⟨.ident "ticks", _⟩ :: ⟨.colon, _⟩ :: ⟨.num ticks, _⟩ :: r3 => do
          let (_, r3') ← expectClose lp .rparen ")" r3
          let (lb, r4) ← expectTok .lbrace "`{`" r3'
          let (asserts, r5, c5) ← parseTestAssertsF fuel lb r4 c1
          let (rb, r6) ← expectClose lb .rbrace "}" r5
          .ok (.testDecl { name := nm, seeds := seeds, ticks := ticks, assertions := asserts,
                           span := spanJoin sp0 rb },
               r6, c5)
      | _ => failUnexpected r2' "`seeds: N, ticks: T`"
  | _ => failUnexpected ts "world item declaration"

def parseWorldItemsF : Nat → Span → List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List WorldItem))
  | 0, _, ts, _ => failUnexpected ts "world items (fuel exhausted)"
  | fuel + 1, lb, ts, cov =>
      match ts with
      | ⟨.rbrace, _⟩ :: _ => .ok ([], ts, cov)
      | [] => failUnclosed lb [] "}"
      | _ => do
          let (it, r1, c1) ← parseWorldItemF fuel ts cov
          let (its, r2, c2) ← parseWorldItemsF fuel lb r1 c1
          .ok (it :: its, r2, c2)

/-- Parse `world Name { items }`. -/
def parseDeclProgF (fuel : Nat) (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut DeclProg) :=
  match ts with
  | ⟨.ident "world", sp0⟩ :: rest => do
      let ((nm, _), r1, c1) ← parseUserIdent rest cov
      let (lb, r1') ← expectTok .lbrace "`{`" r1
      let (its, r2, c2) ← parseWorldItemsF fuel lb r1' c1
      let (rb, r3) ← expectClose lb .rbrace "}" r2
      .ok ({ name := nm, items := its, span := spanJoin sp0 rb }, r3, c2)
  | _ => failUnexpected ts "`world`"

/-- Parse normal module arguments or a runnable module world's defaulted
    compile-time values. A world has no invocation site, so every parameter
    in that view must have a literal default. -/
def parseModuleParamsF (worldDefaults : Bool) : Nat → Span →
    List (Spanned DeclToken) → BitVec 64 → CheckM (POut (List ModuleParam))
  | 0, _, ts, _ => failUnexpected ts "module parameters (fuel exhausted)"
  | fuel + 1, ltSp, ts, cov =>
      match ts with
      | ⟨.gt, sp⟩ :: _ =>
          if worldDefaults then CheckM.fail "E2003" sp "expected another defaulted world constant"
          else .ok ([], ts, cov)
      | [] => failUnclosed ltSp [] ">"
      | _ => do
          let (kind, sp0, r0) ← match ts with
            | ⟨.ident "type", s⟩ :: r => .ok (ModuleParamKind.typeParam, s, r)
            | ⟨.ident "index", s⟩ :: r => .ok (ModuleParamKind.indexParam, s, r)
            | ⟨.ident "const", s⟩ :: r => .ok (ModuleParamKind.constParam, s, r)
            | _ => .ok (ModuleParamKind.typeParam, peekSpan ts, ts)
          let ((nm, nmSp), r1, c1) ← parseUserIdent r0 cov
          let defaults : CheckM (Option Nat × Span × List (Spanned DeclToken)) :=
            if worldDefaults then
              match kind, r1 with
              | .constParam, ⟨.assign, _⟩ :: ⟨.num n, nSp⟩ :: tail =>
                  .ok (some n, nSp, tail)
              | _, _ => CheckM.fail "E2003" (spanJoin sp0 nmSp) "module world parameters need `const Name = natural` defaults"
            else .ok (none, nmSp, r1)
          let (defVal, paramEnd, rest) ← defaults
          let param : ModuleParam := { kind, name := nm, span := spanJoin sp0 paramEnd, defaultNat := defVal }
          match rest with
          | ⟨.comma, _⟩ :: tail => do
              let (more, r3, c3) ← parseModuleParamsF worldDefaults fuel ltSp tail c1
              if worldDefaults && more.any (fun p => p.name == nm) then
                CheckM.fail "E2003" nmSp s!"duplicate module world parameter `{nm}`"
              else .ok (param :: more, r3, c3)
          | _ => .ok ([param], rest, c1)

def parseModuleTailF (worldDefaults : Bool) (fuel : Nat) (sp0 : Span)
    (rest : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut ModuleDecl) := do
  let ((nm, _), r1, c1) ← parseUserIdent rest cov
  let (params, r2, c2) ← match r1 with
    | ⟨.lt, ltSp⟩ :: r1' => do
        let (ps, ra, ca) ← parseModuleParamsF worldDefaults fuel ltSp r1' c1
        let (_, rb) ← expectClose ltSp .gt ">" ra
        .ok (ps, rb, ca)
    | _ => .ok ([], r1, c1)
  let (lb, r2') ← expectTok .lbrace "`{`" r2
  let (its, r3, c3) ← parseWorldItemsF fuel lb r2' c2
  let (rb, r4) ← expectClose lb .rbrace "`}`" r3
  .ok ({ name := nm, params := params, items := its, span := spanJoin sp0 rb }, r4, c3)

/-- Parse `module Name<params> { items }`. -/
def parseModuleDeclF (fuel : Nat) (ts : List (Spanned DeclToken)) (cov : BitVec 64) : CheckM (POut ModuleDecl) :=
  match ts with
  | ⟨.ident "module", sp0⟩ :: rest => parseModuleTailF false fuel sp0 rest cov
  | _ => failUnexpected ts "`module`"

/-- Parse a complete `SourceUnit` (top-level `import`s, `module`s, and optional `world`). -/
def parseSourceUnitF : Nat → SourceUnit → List (Spanned DeclToken) → BitVec 64 → CheckM (POut SourceUnit)
  | 0, _, ts, _ => failUnexpected ts "source unit (fuel exhausted)"
  | fuel + 1, acc, ts, cov =>
      match ts with
      | [] => .ok (acc, [], cov)
      | ⟨.ident "import", _⟩ :: _ => do
          let (imp, r1, c1) ← parseImportDeclF fuel ts cov
          parseSourceUnitF fuel { acc with imports := acc.imports ++ [imp] } r1 c1
      -- Explicitly opt a runnable world into normal, namespaced imports.
      -- Both views use exactly the same item list and source spans. A plain
      -- world remains non-importable. In particular, there is no implicit
      -- visibility change for a private experiment or a held-out world.
      | ⟨.ident "module", _⟩ :: ⟨.ident "world", sp0⟩ :: tail =>
          if acc.world.isSome then
            CheckM.fail "E1002" sp0 "at most one `world` declaration is allowed per source unit"
          else do
            let (md, r1, c1) ← parseModuleTailF true fuel sp0 tail cov
            let w ← if md.params.isEmpty then
              .ok { name := md.name, items := md.items, span := md.span }
            else standaloneDeclWorld md
            parseSourceUnitF fuel {acc with world := some w, modules := acc.modules ++ [md]} r1 c1
      | ⟨.ident "module", _⟩ :: _ => do
          let (md, r1, c1) ← parseModuleDeclF fuel ts cov
          parseSourceUnitF fuel { acc with modules := acc.modules ++ [md] } r1 c1
      | ⟨.ident "world", sp0⟩ :: _ =>
          if acc.world.isSome then
            CheckM.fail "E1002" sp0 "at most one `world` declaration is allowed per source unit"
          else do
            let (w, r1, c1) ← parseDeclProgF fuel ts cov
            parseSourceUnitF fuel { acc with world := some w } r1 c1
      | _ => failUnexpected ts "`import`, `module`, or `world`"

/-- End-to-end spanned parser from raw ASCII bytes to `(DeclProg × BitVec 64)`. -/
def declSpanParse (bs : ByteArray) : CheckM (DeclProg × BitVec 64) := do
  let toks ← declSpanLex bs
  let fuel := toks.length * 8 + 64
  let (prog, rem, cov) ← parseDeclProgF fuel toks 0#64
  match rem with
  | [] => .ok (prog, cov)
  | t :: _ => CheckM.fail "E1002" t.span s!"unexpected trailing token {repr t.val} after `world`"

/-- Assign disjoint byte intervals when linking multiple source units.
    By default offsets refer to the start of the given file. -/
def declSpanParseUnit (path : String) (bs : ByteArray) (base : Nat := 0) :
    CheckM (SourceUnit × BitVec 64) := do
  let input := byteList bs
  let toks ← declSpanLexListF input.length base input
  let fuel := toks.length * 8 + 64
  let (unit, rem, cov) ← parseSourceUnitF fuel { path := path } toks 0#64
  match rem with
  | [] =>
    -- Instance parameters are local to a module world body. File-scope
    -- imports must have the same meaning in both standalone and import
    -- views; put a forwarding import in the body to bind its argument.
    let names := unit.modules.flatMap fun m =>
      m.params.filterMap fun p => if p.defaultNat.isSome then some p.name else none
    if let some imp := unit.imports.find? fun imp => imp.args.any fun
        | .identArg n => names.contains n
        | _ => false then
      CheckM.fail "E2003" imp.span "module world parameter in file-scope import; place the import inside its body"
    else .ok (unit, cov)
  | t :: _ => CheckM.fail "E1002" t.span s!"unexpected trailing token {repr t.val}"

end WrelaLang
