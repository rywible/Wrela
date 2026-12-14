/-
  WrelaSpec.DeclParse — Unambiguous LL(1) declaration parser + 10-level Pratt
  expression parser for `.Wrela 2.0` (Phase 22).

  Emits a 64-bit grammar-rule coverage mask (`BitVec 64`) covering all 56
  declarative grammar productions (`bits 0..55`), strictly enforces non-associativity
  of level-3 comparisons, and uses fuel-bounded structural recursion (zero `partial`).
-/
import WrelaSpec.DeclAST
import WrelaSpec.DeclLex

namespace WrelaSpec

/-- Reserved `.Wrela 2.0` keywords (cannot be used as user identifiers). -/
def declKeywords : List String :=
  [ "world", "type", "enum", "record", "index", "fin", "morton3d", "neighbors",
    "radius", "pool", "active", "max", "clock", "when", "delay", "field",
    "channel", "cap", "input", "output", "entity", "shape", "box", "sphere",
    "move", "rep", "eval", "cortex", "hot_state", "weights", "dendrites",
    "transform", "memory", "cold_bank", "flash_slab", "formula_slab", "basis",
    "meta", "lru", "plasticity", "hebbian", "rate", "homeostasis", "target_bps",
    "neurogenesis", "on", "bundle_hv", "consolidate", "step", "let", "if",
    "else", "match", "repeat", "fold", "for", "map", "reduce", "scan",
    "scatter", "prev", "hold", "true", "false", "dynamics", "locality",
    "rewind", "landauer", "none", "shear", "flux", "spawn", "retire", "push",
    "pop", "law", "probe", "tune", "bundle", "budget", "grow", "primer",
    "lineage_proof", "ivc_hypernova", "every", "seed_url", "test", "seeds",
    "ticks", "assert", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
    "fix16", "bool", "hv4k", "vec3", "B", "KB", "MB", "s", "_" ]

/-- Valid non-keyword ASCII user identifier. -/
def validUserIdent (s : String) : Bool :=
  validDeclIdent s && !(declKeywords.contains s)

/-- Coverage mask helper: set bit `k` in a 64-bit grammar coverage mask. -/
def covBit (k : Nat) : BitVec 64 :=
  1#64 <<< k

/-- Complete 56-bit target mask covering every `.Wrela 2.0` grammar production (`0..55`). -/
def declAllGrammarBits : BitVec 64 :=
  (1#64 <<< 56) - 1#64

/-- Parser result: parsed value, remaining tokens, and accumulated 64-bit coverage mask. -/
abbrev PRes (α : Type) := Option (α × List DeclToken × BitVec 64)

/-- Map a binary operator token to `(DeclBinOp, coverageBit)`. -/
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
  | .star => some (.mul, 48)
  | .slash => some (.div, 48)
  | .percent => some (.mod, 48)
  | .at => some (.at, 48)
  | _ => none

/-- Parse a user identifier (not a reserved keyword). -/
def parseUserIdent (ts : List DeclToken) (cov : BitVec 64) : PRes String :=
  match ts with
  | .ident s :: rest =>
      if validUserIdent s then some (s, rest, cov) else none
  | _ => none

/-- Parse a signed integer literal (`n` or `-n`). -/
def parseSignedInt (ts : List DeclToken) (cov : BitVec 64) : PRes Int :=
  match ts with
  | .num n :: rest => some (Int.ofNat n, rest, cov)
  | .minus :: .num n :: rest => some (-Int.ofNat n, rest, cov)
  | _ => none

/-- Parse a byte size with optional unit suffix (`B`, `KB`, `MB`). -/
def parseByteSize (ts : List DeclToken) (cov : BitVec 64) : PRes Nat :=
  match ts with
  | .num n :: .ident "B" :: rest => some (n, rest, cov)
  | .num n :: .ident "KB" :: rest => some (n * 1024, rest, cov)
  | .num n :: .ident "MB" :: rest => some (n * 1048576, rest, cov)
  | .num n :: rest => some (n, rest, cov)
  | _ => none

/-- Parse a declarative type (`DeclTy`). -/
def parseDeclTy : Nat → List DeclToken → BitVec 64 → PRes DeclTy
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .ident "i8" :: rest => some (.i8, rest, cov)
      | .ident "i16" :: rest => some (.i16, rest, cov)
      | .ident "i32" :: rest => some (.i32, rest, cov)
      | .ident "i64" :: rest => some (.i64, rest, cov)
      | .ident "u8" :: rest => some (.u8, rest, cov)
      | .ident "u16" :: rest => some (.u16, rest, cov)
      | .ident "u32" :: rest => some (.u32, rest, cov)
      | .ident "u64" :: rest => some (.u64, rest, cov)
      | .ident "fix16" :: rest => some (.fix16, rest, cov)
      | .ident "bool" :: rest => some (.bool, rest, cov)
      | .ident "hv4k" :: rest => some (.hv4k, rest, cov)
      | .ident "vec3" :: .lt :: rest =>
          match parseDeclTy fuel rest cov with
          | some (inner, .gt :: rest2, cov2) => some (.vec3 inner, rest2, cov2)
          | _ => none
      | .ident s :: rest =>
          if validUserIdent s then some (.named s, rest, cov) else none
      | _ => none

/-- Parse a SOAC operator (`+`, `^`, `&`, `|`, `min`, `max`, `-`). -/
def parseSoacOp (ts : List DeclToken) (cov : BitVec 64) : PRes SoacOp :=
  match ts with
  | .plus :: rest => some (.add, rest, cov)
  | .caret :: rest => some (.xor, rest, cov)
  | .amp :: rest => some (.bitAnd, rest, cov)
  | .pipe :: rest => some (.bitOr, rest, cov)
  | .ident "min" :: rest => some (.min, rest, cov)
  | .ident "max" :: rest => some (.max, rest, cov)
  | .minus :: rest => some (.sub, rest, cov)
  | _ => none

/-- Parse a `match` arm pattern (`DeclPat`). -/
def parseDeclPat (ts : List DeclToken) (cov : BitVec 64) : PRes DeclPat :=
  match ts with
  | .num n :: rest => some (.lit n, rest, cov)
  | .ident "true" :: rest => some (.boolLit true, rest, cov)
  | .ident "false" :: rest => some (.boolLit false, rest, cov)
  | .ident "_" :: rest => some (.wild, rest, cov)
  | .ident s :: .lparen :: .ident b :: .rparen :: rest =>
      if validUserIdent s && validUserIdent b then
        some (.variant s (some b), rest, cov)
      else none
  | .ident s :: rest =>
      if validUserIdent s then some (.variant s none, rest, cov) else none
  | _ => none

/-! ## Pure 3D SDF `ShapeExpr` Pratt Parser (`|` prec 4, `&`/`\` prec 6, `@` prec 9) -/

mutual
def parseShapeExprF : Nat → Nat → List DeclToken → BitVec 64 → PRes ShapeExpr
  | 0, _, _, _ => none
  | fuel + 1, minPrec, ts, cov =>
      match parseShapeAtomF fuel ts cov with
      | none => none
      | some (lhs, rest, cov1) => parseShapeLoopF fuel minPrec lhs rest cov1

def parseShapeAtomF : Nat → List DeclToken → BitVec 64 → PRes ShapeExpr
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .ident "box" :: .lparen :: .num w :: .comma :: .num h :: .comma :: .num d :: .rparen :: rest =>
          some (.boxS w h d, rest, cov ||| covBit 24)
      | .ident "sphere" :: .lparen :: .num r :: .rparen :: rest =>
          some (.sphereS r, rest, cov ||| covBit 25)
      | .lparen :: rest =>
          match parseShapeExprF fuel 0 rest cov with
          | some (s, .rparen :: rest2, cov2) => some (s, rest2, cov2)
          | _ => none
      | .ident s :: rest =>
          if validUserIdent s then some (.varS s, rest, cov ||| covBit 31) else none
      | _ => none

def parseShapeLoopF : Nat → Nat → ShapeExpr → List DeclToken → BitVec 64 → PRes ShapeExpr
  | 0, _, _, _, _ => none
  | fuel + 1, minPrec, lhs, ts, cov =>
      match ts with
      | .at :: .ident "move" :: .lparen :: rest =>
          if 9 < minPrec then some (lhs, ts, cov)
          else
            match parseSignedInt rest cov with
            | some (dx, .comma :: r1, c1) =>
                match parseSignedInt r1 c1 with
                | some (dy, .comma :: r2, c2) =>
                    match parseSignedInt r2 c2 with
                    | some (dz, .rparen :: r3, c3) =>
                        parseShapeLoopF fuel minPrec (.moveS lhs dx dy dz) r3 (c3 ||| covBit 29)
                    | _ => none
                | _ => none
            | _ => none
      | .at :: .ident "rep" :: .lparen :: .num rx :: .comma :: .num ry :: .comma :: .num rz :: .rparen :: rest =>
          if 9 < minPrec then some (lhs, ts, cov)
          else parseShapeLoopF fuel minPrec (.repS lhs rx ry rz) rest (cov ||| covBit 30)
      | .pipe :: rest =>
          if 4 < minPrec then some (lhs, ts, cov)
          else
            match parseShapeExprF fuel 5 rest (cov ||| covBit 26) with
            | some (rhs, rest2, cov2) => parseShapeLoopF fuel minPrec (.unionS lhs rhs) rest2 cov2
            | none => none
      | .amp :: rest =>
          if 6 < minPrec then some (lhs, ts, cov)
          else
            match parseShapeExprF fuel 7 rest (cov ||| covBit 27) with
            | some (rhs, rest2, cov2) => parseShapeLoopF fuel minPrec (.interS lhs rhs) rest2 cov2
            | none => none
      | .backslash :: rest =>
          if 6 < minPrec then some (lhs, ts, cov)
          else
            match parseShapeExprF fuel 7 rest (cov ||| covBit 28) with
            | some (rhs, rest2, cov2) => parseShapeLoopF fuel minPrec (.diffS lhs rhs) rest2 cov2
            | none => none
      | _ => some (lhs, ts, cov)
end

/-! ## 10-Level Pratt `DeclExpr` Parser -/

mutual
def parseDeclExprF : Nat → Nat → List DeclToken → BitVec 64 → PRes DeclExpr
  | 0, _, _, _ => none
  | fuel + 1, minPrec, ts, cov =>
      match parseDeclAtomF fuel ts cov with
      | none => none
      | some (lhs, rest, cov1) => parsePrattLoopF fuel minPrec false lhs rest cov1

def parseDeclAtomF : Nat → List DeclToken → BitVec 64 → PRes DeclExpr
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .num n :: rest => some (.lit n, rest, cov)
      | .ident "true" :: rest => some (.boolLit true, rest, cov)
      | .ident "false" :: rest => some (.boolLit false, rest, cov)
      | .str s :: rest => some (.strLit s, rest, cov)
      | .lparen :: rest =>
          match parseDeclExprF fuel 0 rest cov with
          | some (e, .rparen :: rest2, cov2) => parsePostfixF fuel e rest2 cov2
          | _ => none
      | .bang :: rest =>
          match parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49) with
          | some (e, rest2, cov2) => some (.unop .not e, rest2, cov2)
          | none => none
      | .tilde :: rest =>
          match parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49) with
          | some (e, rest2, cov2) => some (.unop .bitNot e, rest2, cov2)
          | none => none
      | .minus :: rest =>
          match parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49) with
          | some (e, rest2, cov2) => some (.unop .neg e, rest2, cov2)
          | none => none
      | .ident "prev" :: rest =>
          match parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49) with
          | some (e, rest2, cov2) => some (.unop .prev e, rest2, cov2)
          | none => none
      | .ident "hold" :: rest =>
          match parseDeclExprF fuel declPrefixPrec rest (cov ||| covBit 49) with
          | some (e, rest2, cov2) => some (.unop .hold e, rest2, cov2)
          | none => none
      | .ident "let" :: .ident x :: .assign :: rest =>
          if !validUserIdent x then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 50) with
            | some (v, .semi :: rest2, cov2) =>
                match parseDeclExprF fuel 0 rest2 cov2 with
                | some (b, rest3, cov3) => some (.letE x v b, rest3, cov3)
                | none => none
            | _ => none
      | .ident "if" :: rest =>
          match parseDeclExprF fuel 0 rest (cov ||| covBit 50) with
          | some (c, .lbrace :: r1, c1) =>
              match parseDeclExprF fuel 0 r1 c1 with
              | some (t, .rbrace :: .ident "else" :: .lbrace :: r2, c2) =>
                  match parseDeclExprF fuel 0 r2 c2 with
                  | some (e, .rbrace :: r3, c3) => some (.ifE c t e, r3, c3)
                  | _ => none
              | _ => none
          | _ => none
      | .ident "match" :: rest =>
          match parseDeclExprF fuel 0 rest (cov ||| covBit 50) with
          | some (scrut, .lbrace :: r1, c1) =>
              match parseDeclMatchArmsF fuel r1 c1 with
              | some (arms, .rbrace :: r2, c2) => some (.matchE scrut arms, r2, c2)
              | _ => none
          | _ => none
      | .ident "repeat" :: .lparen :: .ident "max" :: .colon :: .num k :: .comma :: .ident acc :: .assign :: rest =>
          if !validUserIdent acc then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 51) with
            | some (init, .rparen :: .lbrace :: r1, c1) =>
                match parseDeclExprF fuel 0 r1 c1 with
                | some (body, .rbrace :: r2, c2) => some (.repeatE k acc init body, r2, c2)
                | _ => none
            | _ => none
      | .ident "fold" :: .lparen :: .ident v :: .colon :: .ident dom :: .comma :: .ident acc :: .assign :: rest =>
          if !(validUserIdent v && validUserIdent dom && validUserIdent acc) then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 51) with
            | some (init, .rparen :: .lbrace :: r1, c1) =>
                match parseDeclExprF fuel 0 r1 c1 with
                | some (body, .rbrace :: r2, c2) => some (.foldE v dom acc init body, r2, c2)
                | _ => none
            | _ => none
      | .ident "for" :: .ident v :: .colon :: .ident dom :: .fatArrow :: rest =>
          if !(validUserIdent v && validUserIdent dom) then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 52) with
            | some (body, r1, c1) => some (.forExpr v dom body, r1, c1)
            | none => none
      | .ident "map" :: .lparen :: .ident "for" :: .ident v :: .colon :: .ident dom :: .fatArrow :: rest =>
          if !(validUserIdent v && validUserIdent dom) then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 53) with
            | some (body, .rparen :: r1, c1) => some (.soacMap v dom body, r1, c1)
            | _ => none
      | .ident "reduce" :: .lparen :: rest =>
          match parseSoacOp rest (cov ||| covBit 54) with
          | some (op, .comma :: r1, c1) =>
              match parseDeclExprF fuel 0 r1 c1 with
              | some (init, .comma :: r2, c2) =>
                  match parseDeclExprF fuel 0 r2 c2 with
                  | some (src, .rparen :: r3, c3) => some (.soacReduce op init src, r3, c3)
                  | _ => none
              | _ => none
          | _ => none
      | .ident "scan" :: .lparen :: rest =>
          match parseSoacOp rest (cov ||| covBit 54) with
          | some (op, .comma :: r1, c1) =>
              match parseDeclExprF fuel 0 r1 c1 with
              | some (init, .comma :: r2, c2) =>
                  match parseDeclExprF fuel 0 r2 c2 with
                  | some (src, .rparen :: r3, c3) => some (.soacScan op init src, r3, c3)
                  | _ => none
              | _ => none
          | _ => none
      | .ident "scatter" :: .lparen :: rest =>
          match parseSoacOp rest (cov ||| covBit 55) with
          | some (op, .comma :: .ident dst :: .comma :: r1, c1) =>
              if !validUserIdent dst then none
              else
                match parseDeclExprF fuel 0 r1 c1 with
                | some (idx, .comma :: r2, c2) =>
                    match parseDeclExprF fuel 0 r2 c2 with
                    | some (src, .rparen :: r3, c3) => some (.soacScatter op dst idx src, r3, c3)
                    | _ => none
                | _ => none
          | _ => none
      | .ident "vec3" :: .lparen :: rest =>
          match parseDeclExprF fuel 0 rest (cov ||| covBit 55) with
          | some (x, .comma :: r1, c1) =>
              match parseDeclExprF fuel 0 r1 c1 with
              | some (y, .comma :: r2, c2) =>
                  match parseDeclExprF fuel 0 r2 c2 with
                  | some (z, .rparen :: r3, c3) => some (.vec3Lit x y z, r3, c3)
                  | _ => none
              | _ => none
          | _ => none
      | .ident x :: .lparen :: rest =>
          if !validUserIdent x then none
          else
            match parseExprArgsF fuel rest cov with
            | some (args, .rparen :: r1, c1) => parsePostfixF fuel (.call x args) r1 c1
            | _ => none
      | .ident x :: .lbracket :: .star :: .rbracket :: .dot :: .ident fld :: rest =>
          if !(validUserIdent x && validUserIdent fld) then none
          else parsePostfixF fuel (.sliceAll x fld) rest (cov ||| covBit 55)
      | .ident x :: .lbracket :: rest =>
          if !validUserIdent x then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 55) with
            | some (idx, .rbracket :: .dot :: .ident fld :: r1, c1) =>
                if !validUserIdent fld then none
                else parsePostfixF fuel (.entityField x idx fld) r1 c1
            | some (idx, .rbracket :: r1, c1) =>
                some (.indexGet x idx, r1, c1)
            | _ => none
      | .ident x :: rest =>
          if !validUserIdent x then none
          else parsePostfixF fuel (.var x) rest cov
      | _ => none

def parsePostfixF : Nat → DeclExpr → List DeclToken → BitVec 64 → PRes DeclExpr
  | 0, _, _, _ => none
  | fuel + 1, base, ts, cov =>
      match ts with
      | .dot :: .ident fld :: rest =>
          if !validUserIdent fld then none
          else parsePostfixF fuel (.fieldGet base fld) rest (cov ||| covBit 55)
      | _ => some (base, ts, cov)

def parseExprArgsF : Nat → List DeclToken → BitVec 64 → PRes (List DeclExpr)
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rparen :: _ => some ([], ts, cov)
      | _ =>
          match parseDeclExprF fuel 0 ts cov with
          | none => none
          | some (e, rest, cov1) => parseExprArgsTailF fuel [e] rest cov1

def parseExprArgsTailF : Nat → List DeclExpr → List DeclToken → BitVec 64 → PRes (List DeclExpr)
  | 0, _, _, _ => none
  | fuel + 1, acc, ts, cov =>
      match ts with
      | .comma :: rest =>
          match parseDeclExprF fuel 0 rest cov with
          | none => none
          | some (e, rest2, cov2) => parseExprArgsTailF fuel (acc ++ [e]) rest2 cov2
      | _ => some (acc, ts, cov)

def parseDeclMatchArmsF : Nat → List DeclToken → BitVec 64 → PRes (List (DeclPat × DeclExpr))
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rbrace :: _ => some ([], ts, cov)
      | _ =>
          match parseDeclPat ts cov with
          | some (pat, .fatArrow :: r1, c1) =>
              match parseDeclExprF fuel 0 r1 c1 with
              | some (rhs, .semi :: r2, c2) =>
                  match parseDeclMatchArmsF fuel r2 c2 with
                  | some (more, r3, c3) => some ((pat, rhs) :: more, r3, c3)
                  | none => none
              | _ => none
          | _ => none

def parsePrattLoopF : Nat → Nat → Bool → DeclExpr → List DeclToken → BitVec 64 → PRes DeclExpr
  | 0, _, _, _, _, _ => none
  | fuel + 1, minPrec, lastCmp, lhs, ts, cov =>
      match ts with
      | [] => some (lhs, [], cov)
      | tok :: rest =>
          match tokToBinOp tok with
          | none => some (lhs, ts, cov)
          | some (op, bit) =>
              if op.prec < minPrec then some (lhs, ts, cov)
              else if lastCmp && op.isNonAssoc then none
              else
                match parseDeclExprF fuel (op.prec + 1) rest (cov ||| covBit bit) with
                | none => none
                | some (rhs, rest2, cov2) =>
                    parsePrattLoopF fuel minPrec op.isNonAssoc (.binop op lhs rhs) rest2 cov2
end

/-! ## LL(1) Declaration Parsers (16 `WorldItem` forms) -/

def parseEnumVariantsF : Nat → List DeclToken → BitVec 64 → PRes (List (String × Option DeclTy))
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rbrace :: _ => some ([], ts, cov)
      | .ident v :: .lparen :: rest =>
          if !validUserIdent v then none
          else
            match parseDeclTy fuel rest cov with
            | some (ty, .rparen :: .comma :: r1, c1) =>
                match parseEnumVariantsF fuel r1 c1 with
                | some (more, r2, c2) => some ((v, some ty) :: more, r2, c2)
                | none => none
            | some (ty, .rparen :: r1, c1) => some ([(v, some ty)], r1, c1)
            | _ => none
      | .ident v :: .comma :: rest =>
          if !validUserIdent v then none
          else
            match parseEnumVariantsF fuel rest cov with
            | some (more, r1, c1) => some ((v, none) :: more, r1, c1)
            | none => none
      | .ident v :: rest =>
          if !validUserIdent v then none
          else some ([(v, none)], rest, cov)
      | _ => none

def parseTypedFieldsSemiF : Nat → List DeclToken → BitVec 64 → PRes (List (String × DeclTy))
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rbrace :: _ => some ([], ts, cov)
      | .ident f :: .colon :: rest =>
          if !validUserIdent f then none
          else
            match parseDeclTy fuel rest cov with
            | some (ty, .semi :: r1, c1) =>
                match parseTypedFieldsSemiF fuel r1 c1 with
                | some (more, r2, c2) => some ((f, ty) :: more, r2, c2)
                | none => none
            | _ => none
      | _ => none

def parseShapeLetsF : Nat → List DeclToken → BitVec 64 → PRes (List (String × ShapeExpr))
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .ident "let" :: .ident nm :: .assign :: rest =>
          if !validUserIdent nm then none
          else
            match parseShapeExprF fuel 0 rest cov with
            | some (s, .semi :: r1, c1) =>
                match parseShapeLetsF fuel r1 c1 with
                | some (more, r2, c2) => some ((nm, s) :: more, r2, c2)
                | none => none
            | _ => none
      | _ => some ([], ts, cov)

/-- Valid plasticity rule target: either a user identifier or a built-in cortex
    section keyword (`memory`, `cold_bank`, `hot_state`, `weights`, `dendrites`). -/
def validPlasticityTarget (s : String) : Bool :=
  validUserIdent s || s == "memory" || s == "cold_bank" ||
    s == "hot_state" || s == "weights" || s == "dendrites"

def parsePlasticityRulesF : Nat → List DeclToken → BitVec 64 → PRes (List PlasticityRule)
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rbrace :: _ => some ([], ts, cov)
      | .ident "hebbian" :: .lparen :: .ident "rate" :: .colon :: .num r :: .rparen :: .at :: .ident clk :: .semi :: rest =>
          if !validUserIdent clk then none
          else
            match parsePlasticityRulesF fuel rest cov with
            | some (more, r1, c1) => some (.hebbian r clk :: more, r1, c1)
            | none => none
      | .ident "homeostasis" :: .lparen :: .ident "target_bps" :: .colon :: .num bps :: .rparen :: .at :: .ident clk :: .semi :: rest =>
          if !validUserIdent clk then none
          else
            match parsePlasticityRulesF fuel rest cov with
            | some (more, r1, c1) => some (.homeostasis bps clk :: more, r1, c1)
            | none => none
      | .ident "neurogenesis" :: .lparen :: .ident "on" :: .colon :: .ident trig :: .gt :: .num thr :: .rparen :: .at :: .ident clk :: .semi :: rest =>
          if !(validUserIdent trig && validUserIdent clk) then none
          else
            match parsePlasticityRulesF fuel rest cov with
            | some (more, r1, c1) => some (.neurogenesis trig thr clk :: more, r1, c1)
            | none => none
      | .ident "bundle_hv" :: .lparen :: .ident tgt :: .rparen :: .at :: .ident clk :: .semi :: rest =>
          if !(validPlasticityTarget tgt && validUserIdent clk) then none
          else
            match parsePlasticityRulesF fuel rest cov with
            | some (more, r1, c1) => some (.bundleHv tgt clk :: more, r1, c1)
            | none => none
      | .ident "consolidate" :: .lparen :: .ident tgt :: .rparen :: .at :: .ident clk :: .semi :: rest =>
          if !(validPlasticityTarget tgt && validUserIdent clk) then none
          else
            match parsePlasticityRulesF fuel rest cov with
            | some (more, r1, c1) => some (.consolidate tgt clk :: more, r1, c1)
            | none => none
      | _ => none

def parseCortexEntriesF : Nat → List DeclToken → BitVec 64 → PRes (List CortexEntry)
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rbrace :: _ => some ([], ts, cov)
      | .ident "hot_state" :: .colon :: rest =>
          match parseByteSize rest (cov ||| covBit 32) with
          | some (sz, .semi :: r1, c1) =>
              match parseCortexEntriesF fuel r1 c1 with
              | some (more, r2, c2) => some (.hotState sz :: more, r2, c2)
              | none => none
          | _ => none
      | .ident "weights" :: .colon :: .ident kind :: .lparen :: .num p :: .rparen :: .at :: .ident clk :: .semi :: rest =>
          if !(validUserIdent kind && validUserIdent clk) then none
          else
            match parseCortexEntriesF fuel rest (cov ||| covBit 33) with
            | some (more, r1, c1) => some (.weights kind p clk :: more, r1, c1)
            | none => none
      | .ident "dendrites" :: .colon :: .ident kind :: .at :: .ident clk :: .semi :: rest =>
          if !(validUserIdent kind && validUserIdent clk) then none
          else
            match parseCortexEntriesF fuel rest (cov ||| covBit 34) with
            | some (more, r1, c1) => some (.dendrites kind clk :: more, r1, c1)
            | none => none
      | .ident "transform" :: .colon :: .ident kind :: .semi :: rest =>
          if !validUserIdent kind then none
          else
            match parseCortexEntriesF fuel rest (cov ||| covBit 35) with
            | some (more, r1, c1) => some (.transform kind :: more, r1, c1)
            | none => none
      | .ident "memory" :: .colon :: .ident kind :: .lparen :: .num bits :: .rparen :: .at :: .ident clk :: .semi :: rest =>
          if !(validUserIdent kind && validUserIdent clk) then none
          else
            match parseCortexEntriesF fuel rest (cov ||| covBit 36) with
            | some (more, r1, c1) => some (.memory kind bits clk :: more, r1, c1)
            | none => none
      | .ident "cold_bank" :: .colon :: .ident "flash_slab" :: .lparen :: rest =>
          match parseByteSize rest (cov ||| covBit 37) with
          | some (slabSz, .comma :: .ident "lru" :: .colon :: r1, c1) =>
              match parseByteSize r1 c1 with
              | some (lruSz, .comma :: .ident "delay" :: .colon :: .num del :: .rparen :: .at :: .ident clk :: .semi :: r2, c2) =>
                  if !validUserIdent clk then none
                  else
                    match parseCortexEntriesF fuel r2 c2 with
                    | some (more, r3, c3) => some (.coldBank slabSz lruSz del clk :: more, r3, c3)
                    | none => none
              | _ => none
          | _ => none
      | .ident "cold_bank" :: .colon :: .ident "formula_slab" :: .lparen ::
          .ident "basis" :: .colon :: .ident basis :: .comma ::
          .ident "meta" :: .colon :: .ident metaK :: .comma ::
          .ident "lru" :: .colon :: rest =>
          if !(validUserIdent basis && validUserIdent metaK) then none
          else
            match parseByteSize rest (cov ||| covBit 38) with
            | some (lruSz, .comma :: .ident "delay" :: .colon :: .num del :: .rparen :: .at :: .ident clk :: .semi :: r2, c2) =>
                if !validUserIdent clk then none
                else
                  match parseCortexEntriesF fuel r2 c2 with
                  | some (more, r3, c3) => some (.formulaSlab basis metaK lruSz del clk :: more, r3, c3)
                  | none => none
            | _ => none
      | .ident "plasticity" :: .lbrace :: rest =>
          match parsePlasticityRulesF fuel rest (cov ||| covBit 39) with
          | some (rules, .rbrace :: r1, c1) =>
              match parseCortexEntriesF fuel r1 c1 with
              | some (more, r2, c2) => some (.plasticity rules :: more, r2, c2)
              | none => none
          | _ => none
      | _ => none

def parseParamsF : Nat → List DeclToken → BitVec 64 → PRes (List (String × DeclTy))
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rparen :: _ => some ([], ts, cov)
      | .ident p :: .colon :: rest =>
          if !validUserIdent p then none
          else
            match parseDeclTy fuel rest cov with
            | some (ty, .comma :: r1, c1) =>
                match parseParamsF fuel r1 c1 with
                | some (more, r2, c2) => some ((p, ty) :: more, r2, c2)
                | none => none
            | some (ty, r1, c1) => some ([(p, ty)], r1, c1)
            | none => none
      | _ => none

def parseShearTarget (ts : List DeclToken) (cov : BitVec 64) : PRes ShearTarget :=
  match ts with
  | .ident e :: .lbracket :: .ident idx :: .rbracket :: .dot :: .ident fld :: rest =>
      if validUserIdent e && validUserIdent idx && validUserIdent fld then
        some (.entityT e idx fld, rest, cov)
      else none
  | .ident f :: .lbracket :: .ident idx :: .rbracket :: rest =>
      if validUserIdent f && validUserIdent idx then
        some (.fieldT f idx, rest, cov)
      else none
  | .ident v :: rest =>
      if validUserIdent v then some (.varT v, rest, cov) else none
  | _ => none

def parseDynStmtsF : Nat → List DeclToken → BitVec 64 → PRes (List DynStmt)
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rbrace :: _ => some ([], ts, cov)
      | .ident "let" :: .ident x :: .assign :: rest =>
          if !validUserIdent x then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 40) with
            | some (e, .semi :: r1, c1) =>
                match parseDynStmtsF fuel r1 c1 with
                | some (more, r2, c2) => some (.letS x e :: more, r2, c2)
                | none => none
            | _ => none
      | .ident "shear" :: rest =>
          match parseShearTarget rest (cov ||| covBit 41) with
          | some (tgt, .plusEq :: r1, c1) =>
              match parseDeclExprF fuel 0 r1 c1 with
              | some (rhs, .semi :: r2, c2) =>
                  match parseDynStmtsF fuel r2 c2 with
                  | some (more, r3, c3) => some (.shear tgt .addEq rhs :: more, r3, c3)
                  | none => none
              | _ => none
          | some (tgt, .caretEq :: r1, c1) =>
              match parseDeclExprF fuel 0 r1 c1 with
              | some (rhs, .semi :: r2, c2) =>
                  match parseDynStmtsF fuel r2 c2 with
                  | some (more, r3, c3) => some (.shear tgt .xorEq rhs :: more, r3, c3)
                  | none => none
              | _ => none
          | _ => none
      | .ident "flux" :: .ident f :: .lbracket :: .ident u :: .arrow :: .ident v :: .rbracket :: .assign :: rest =>
          if !(validUserIdent f && validUserIdent u && validUserIdent v) then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 42) with
            | some (q, .semi :: r1, c1) =>
                match parseDynStmtsF fuel r1 c1 with
                | some (more, r2, c2) => some (.flux f u v q :: more, r2, c2)
                | none => none
            | _ => none
      | .ident "for" :: .lparen :: .ident u :: .comma :: .ident v :: .rparen :: .colon :: .ident dom :: .lbrace :: rest =>
          if !(validUserIdent u && validUserIdent v && validUserIdent dom) then none
          else
            match parseDynStmtsF fuel rest (cov ||| covBit 44) with
            | some (body, .rbrace :: r1, c1) =>
                match parseDynStmtsF fuel r1 c1 with
                | some (more, r2, c2) => some (.forEdge u v dom body :: more, r2, c2)
                | none => none
            | _ => none
      | .ident "for" :: .ident v :: .colon :: .ident dom :: .lbrace :: rest =>
          if !(validUserIdent v && validUserIdent dom) then none
          else
            match parseDynStmtsF fuel rest (cov ||| covBit 43) with
            | some (body, .rbrace :: r1, c1) =>
                match parseDynStmtsF fuel r1 c1 with
                | some (more, r2, c2) => some (.forEach v dom body :: more, r2, c2)
                | none => none
            | _ => none
      | .ident "spawn" :: .ident poolNm :: .lparen :: rest =>
          if !validUserIdent poolNm then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 45) with
            | some (init, .rparen :: .semi :: r1, c1) =>
                match parseDynStmtsF fuel r1 c1 with
                | some (more, r2, c2) => some (.spawn poolNm init :: more, r2, c2)
                | none => none
            | _ => none
      | .ident "retire" :: .ident poolNm :: .lparen :: .ident idx :: .rparen :: .semi :: rest =>
          if !(validUserIdent poolNm && validUserIdent idx) then none
          else
            match parseDynStmtsF fuel rest (cov ||| covBit 46) with
            | some (more, r1, c1) => some (.retire poolNm idx :: more, r1, c1)
            | none => none
      | .ident "push" :: .ident ch :: .lparen :: rest =>
          if !validUserIdent ch then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 47) with
            | some (v, .rparen :: .semi :: r1, c1) =>
                match parseDynStmtsF fuel r1 c1 with
                | some (more, r2, c2) => some (.pushChan ch v :: more, r2, c2)
                | none => none
            | _ => none
      | .ident "pop" :: .ident b :: .assign :: .ident ch :: .semi :: rest =>
          if !(validUserIdent b && validUserIdent ch) then none
          else
            match parseDynStmtsF fuel rest (cov ||| covBit 47) with
            | some (more, r1, c1) => some (.popChan b ch :: more, r1, c1)
            | none => none
      | _ => none

def parseTunePassesF : Nat → List DeclToken → BitVec 64 → PRes (List TunePass)
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .ident nm :: .lparen :: .num k :: .rparen :: rest =>
          if !validUserIdent nm then none
          else
            match rest with
            | .plus :: r1 =>
                match parseTunePassesF fuel r1 cov with
                | some (more, r2, c2) => some ({ name := nm, arg := some k } :: more, r2, c2)
                | none => none
            | _ => some ([{ name := nm, arg := some k }], rest, cov)
      | .ident nm :: rest =>
          if !validUserIdent nm then none
          else
            match rest with
            | .plus :: r1 =>
                match parseTunePassesF fuel r1 cov with
                | some (more, r2, c2) => some ({ name := nm, arg := none } :: more, r2, c2)
                | none => none
            | _ => some ([{ name := nm, arg := none }], rest, cov)
      | _ => none

def parseTuneEntriesF : Nat → List DeclToken → BitVec 64 → PRes (List TuneEntry)
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rbrace :: _ => some ([], ts, cov)
      | .ident tgt :: .colon :: rest =>
          if !validUserIdent tgt then none
          else
            match parseTunePassesF fuel rest cov with
            | some (ps, .semi :: r1, c1) =>
                match parseTuneEntriesF fuel r1 c1 with
                | some (more, r2, c2) => some ({ target := tgt, passes := ps } :: more, r2, c2)
                | none => none
            | _ => none
      | _ => none

def parseTestAssertsF : Nat → List DeclToken → BitVec 64 → PRes (List DeclExpr)
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rbrace :: _ => some ([], ts, cov)
      | .ident "assert" :: rest =>
          match parseDeclExprF fuel 0 rest cov with
          | some (e, .semi :: r1, c1) =>
              match parseTestAssertsF fuel r1 c1 with
              | some (more, r2, c2) => some (e :: more, r2, c2)
              | none => none
          | _ => none
      | _ => none

/-- Parse one LL(1) top-level `WorldItem` (unique leading keyword for all 16 forms). -/
def parseWorldItemF : Nat → List DeclToken → BitVec 64 → PRes WorldItem
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      -- 0: type
      | .ident "type" :: .ident nm :: .assign :: .ident "enum" :: .lbrace :: rest =>
          if !validUserIdent nm then none
          else
            match parseEnumVariantsF fuel rest (cov ||| covBit 0 ||| covBit 16) with
            | some (vs, .rbrace :: .semi :: r1, c1) =>
                some (.typeDecl { name := nm, body := .enumT vs }, r1, c1)
            | _ => none
      | .ident "type" :: .ident nm :: .assign :: .ident "record" :: .lbrace :: rest =>
          if !validUserIdent nm then none
          else
            match parseTypedFieldsSemiF fuel rest (cov ||| covBit 0 ||| covBit 17) with
            | some (fs, .rbrace :: .semi :: r1, c1) =>
                some (.typeDecl { name := nm, body := .recordT fs }, r1, c1)
            | _ => none
      -- 1: index
      | .ident "index" :: .ident nm :: .assign :: .ident "fin" :: .lparen :: .num n :: .rparen :: .semi :: rest =>
          if !validUserIdent nm then none
          else some (.indexDecl { name := nm, kind := .fin n }, rest, cov ||| covBit 1 ||| covBit 18)
      | .ident "index" :: .ident nm :: .assign :: .ident "morton3d" :: .lparen :: .num n :: .rparen :: .semi :: rest =>
          if !validUserIdent nm then none
          else some (.indexDecl { name := nm, kind := .morton3d n }, rest, cov ||| covBit 1 ||| covBit 19)
      | .ident "index" :: .ident nm :: .assign :: .ident "neighbors" :: .lparen :: .ident base :: .comma :: .ident "radius" :: .colon :: .num r :: .rparen :: .semi :: rest =>
          if !(validUserIdent nm && validUserIdent base) then none
          else some (.indexDecl { name := nm, kind := .neighbors base r }, rest, cov ||| covBit 1 ||| covBit 20)
      -- 2: pool
      | .ident "pool" :: .ident nm :: .assign :: .ident "active" :: .lparen :: .ident "max" :: .colon :: .num m :: .rparen :: .semi :: rest =>
          if !validUserIdent nm then none
          else some (.poolDecl { name := nm, maxCap := m }, rest, cov ||| covBit 2)
      -- 3: clock
      | .ident "clock" :: .ident nm :: .assign :: .at :: .num n :: .ident "x" :: .semi :: rest =>
          if !validUserIdent nm then none
          else
            match n with
            | 1 => some (.clockDecl { name := nm, rate := .rate1x }, rest, cov ||| covBit 3 ||| covBit 21)
            | 4 => some (.clockDecl { name := nm, rate := .rate4x }, rest, cov ||| covBit 3 ||| covBit 21)
            | 16 => some (.clockDecl { name := nm, rate := .rate16x }, rest, cov ||| covBit 3 ||| covBit 21)
            | 64 => some (.clockDecl { name := nm, rate := .rate64x }, rest, cov ||| covBit 3 ||| covBit 21)
            | _ => none
      | .ident "clock" :: .ident nm :: .assign :: .ident "when" :: .ident cond :: .semi :: rest =>
          if !(validUserIdent nm && validUserIdent cond) then none
          else some (.clockDecl { name := nm, rate := .whenClock cond }, rest, cov ||| covBit 3 ||| covBit 22)
      | .ident "clock" :: .ident nm :: .assign :: .ident "delay" :: .num k :: .semi :: rest =>
          if !validUserIdent nm then none
          else some (.clockDecl { name := nm, rate := .delayClock k }, rest, cov ||| covBit 3 ||| covBit 23)
      -- 4: field
      | .ident "field" :: .ident nm :: .lbracket :: .ident idx :: .rbracket :: .colon :: rest =>
          if !(validUserIdent nm && validUserIdent idx) then none
          else
            match parseDeclTy fuel rest (cov ||| covBit 4) with
            | some (ty, .assign :: .num init :: .semi :: r1, c1) =>
                some (.fieldDecl { name := nm, indexSet := idx, ty := ty, initVal := init }, r1, c1)
            | _ => none
      -- 5: channel
      | .ident "channel" :: .ident nm :: .lbracket :: .ident "cap" :: .colon :: .num cap :: .rbracket :: .colon :: rest =>
          if !validUserIdent nm then none
          else
            match parseDeclTy fuel rest (cov ||| covBit 5) with
            | some (ty, .at :: .ident "input" :: .semi :: r1, c1) =>
                some (.channelDecl { name := nm, cap := cap, ty := ty, dir := .input }, r1, c1)
            | some (ty, .at :: .ident "output" :: .semi :: r1, c1) =>
                some (.channelDecl { name := nm, cap := cap, ty := ty, dir := .output }, r1, c1)
            | _ => none
      -- 6: entity
      | .ident "entity" :: .ident nm :: .lbracket :: .ident idx :: .rbracket :: .lbrace :: rest =>
          if !(validUserIdent nm && validUserIdent idx) then none
          else
            match parseTypedFieldsSemiF fuel rest (cov ||| covBit 6) with
            | some (fs, .rbrace :: r1, c1) =>
                some (.entityDecl { name := nm, indexSet := idx, fields := fs }, r1, c1)
            | _ => none
      -- 7: shape
      | .ident "shape" :: .ident nm :: .lparen :: .ident p :: .colon :: rest =>
          if !(validUserIdent nm && validUserIdent p) then none
          else
            match parseDeclTy fuel rest (cov ||| covBit 7) with
            | some (pty, .rparen :: .arrow :: r1, c1) =>
                match parseDeclTy fuel r1 c1 with
                | some (rty, .lbrace :: r2, c2) =>
                    match parseShapeLetsF fuel r2 c2 with
                    | some (lets, .ident "eval" :: .lparen :: r3, c3) =>
                        match parseShapeExprF fuel 0 r3 c3 with
                        | some (body, .comma :: .ident arg :: .rparen :: .semi :: .rbrace :: r4, c4) =>
                            if !validUserIdent arg then none
                            else some (.shapeDecl {
                              name := nm, paramName := p, paramTy := pty, retTy := rty,
                              lets := lets, body := body, evalArg := arg
                            }, r4, c4)
                        | _ => none
                    | _ => none
                | _ => none
            | _ => none
      -- 8: cortex
      | .ident "cortex" :: .ident nm :: .lbracket :: .ident "active" :: .colon ::
          .num lo :: .dotdot :: .num hi :: .rbracket :: .lbrace :: rest =>
          if !validUserIdent nm then none
          else
            match parseCortexEntriesF fuel rest (cov ||| covBit 8) with
            | some (es, .rbrace :: r1, c1) =>
                some (.cortexDecl { name := nm, minActive := lo, maxActive := hi, entries := es }, r1, c1)
            | _ => none
      -- 9: step
      | .ident "step" :: .ident nm :: .lparen :: rest =>
          if !validUserIdent nm then none
          else
            match parseParamsF fuel rest (cov ||| covBit 9) with
            | some (ps, .rparen :: .arrow :: r1, c1) =>
                match parseDeclTy fuel r1 c1 with
                | some (rty, .lbrace :: r2, c2) =>
                    match parseDeclExprF fuel 0 r2 c2 with
                    | some (body, .rbrace :: r3, c3) =>
                        some (.stepDecl { name := nm, params := ps, retTy := rty, body := body }, r3, c3)
                    | _ => none
                | _ => none
            | _ => none
      -- 10: dynamics
      | .ident "dynamics" :: .ident nm :: .at :: .ident clk ::
          .lparen :: .ident "locality" :: .colon :: .num loc :: .comma ::
          .ident "rewind" :: .colon :: .ident rw :: .rparen :: .lbrace :: rest =>
          if !(validUserIdent nm && validUserIdent clk) then none
          else
            let rwOpt : Option RewindMode :=
              if rw == "landauer" then some .landauer
              else if rw == "none" then some .none
              else none
            match rwOpt with
            | none => none
            | some rwMode =>
                match parseDynStmtsF fuel rest (cov ||| covBit 10) with
                | some (stmts, .rbrace :: r1, c1) =>
                    some (.dynamicsDecl {
                      name := nm, clk := clk, locality := loc, rewind := rwMode, body := stmts
                    }, r1, c1)
                | _ => none
      -- 11: law
      | .ident "law" :: .ident nm :: .at :: .ident clk :: .lbrace :: rest =>
          if !(validUserIdent nm && validUserIdent clk) then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 11) with
            | some (e, .semi :: .rbrace :: r1, c1) =>
                some (.lawDecl { name := nm, clk := some clk, expr := e }, r1, c1)
            | _ => none
      | .ident "law" :: .ident nm :: .lbrace :: rest =>
          if !validUserIdent nm then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 11) with
            | some (e, .semi :: .rbrace :: r1, c1) =>
                some (.lawDecl { name := nm, clk := none, expr := e }, r1, c1)
            | _ => none
      -- 12: probe
      | .ident "probe" :: .ident nm :: .at :: .ident clk :: .lbrace :: rest =>
          if !(validUserIdent nm && validUserIdent clk) then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 12) with
            | some (e, .semi :: .rbrace :: r1, c1) =>
                some (.probeDecl { name := nm, clk := some clk, expr := e }, r1, c1)
            | _ => none
      | .ident "probe" :: .ident nm :: .lbrace :: rest =>
          if !validUserIdent nm then none
          else
            match parseDeclExprF fuel 0 rest (cov ||| covBit 12) with
            | some (e, .semi :: .rbrace :: r1, c1) =>
                some (.probeDecl { name := nm, clk := none, expr := e }, r1, c1)
            | _ => none
      -- 13: tune
      | .ident "tune" :: .ident nm :: .lbrace :: rest =>
          if !validUserIdent nm then none
          else
            match parseTuneEntriesF fuel rest (cov ||| covBit 13) with
            | some (es, .rbrace :: r1, c1) =>
                some (.tuneDecl { name := nm, entries := es }, r1, c1)
            | _ => none
      -- 14: bundle (Option B non-vitalist keyword, replaces `egg` / `proof_of_life`)
      | .ident "bundle" :: .ident nm :: .lbrace ::
          .ident "budget" :: .colon :: rest =>
          if !validUserIdent nm then none
          else
            match parseByteSize rest (cov ||| covBit 14) with
            | some (bud, .semi ::
                .ident "grow" :: .colon :: .num gSecs :: .ident "s" :: .at :: .ident gClk :: .semi ::
                .ident "primer" :: .colon :: .str pPath :: .semi ::
                .ident "lineage_proof" :: .colon :: .ident "ivc_hypernova" :: .lparen :: .ident "every" :: .colon :: .num ev :: .rparen :: .semi ::
                .ident "seed_url" :: .colon :: .ident sFmt :: .semi :: .rbrace :: r1, c1) =>
                if !(validUserIdent gClk && validUserIdent sFmt) then none
                else some (.bundleDecl {
                  name := nm, budgetBytes := bud, growSecs := gSecs, growClock := gClk,
                  primerPath := pPath, lineageEvery := ev, seedUrlFormat := sFmt
                }, r1, c1)
            | _ => none
      -- 15: test
      | .ident "test" :: .ident nm :: .lparen :: .ident "seeds" :: .colon :: .num seeds ::
          .comma :: .ident "ticks" :: .colon :: .num ticks :: .rparen :: .lbrace :: rest =>
          if !validUserIdent nm then none
          else
            match parseTestAssertsF fuel rest (cov ||| covBit 15) with
            | some (asrt, .rbrace :: r1, c1) =>
                some (.testDecl { name := nm, seeds := seeds, ticks := ticks, assertions := asrt }, r1, c1)
            | _ => none
      | _ => none

def parseWorldItemsF : Nat → List DeclToken → BitVec 64 → PRes (List WorldItem)
  | 0, _, _ => none
  | fuel + 1, ts, cov =>
      match ts with
      | .rbrace :: _ => some ([], ts, cov)
      | _ =>
          match parseWorldItemF fuel ts cov with
          | none => none
          | some (it, rest, cov1) =>
              match parseWorldItemsF fuel rest cov1 with
              | none => none
              | some (more, rest2, cov2) => some (it :: more, rest2, cov2)

/-- Top-level `.Wrela 2.0` LL(1) + 10-level Pratt parser returning `(DeclProg, BitVec 64)`
    (with 64-bit grammar production coverage mask). Rejects trailing tokens or syntax errors. -/
def declParse (ts : List DeclToken) : Option (DeclProg × BitVec 64) :=
  let fuel := ts.length * 4 + 64
  match ts with
  | .ident "world" :: .ident nm :: .lbrace :: rest =>
      if !validUserIdent nm then none
      else
        match parseWorldItemsF fuel rest 0#64 with
        | some (items, [.rbrace], cov) => some ({ name := nm, items := items }, cov)
        | _ => none
  | _ => none

/-- Full front-end pipeline: lex ASCII bytes then parse into `(DeclProg, coverageMask)`. -/
def declLexAndParse (bs : ByteArray) : Option (DeclProg × BitVec 64) :=
  (declLex bs).bind declParse

/-! ## Concrete Precedence & Non-Associativity Sanity Lemmas -/

theorem pratt_mul_binds_tighter_than_add :
    parseDeclExprF 32 0 [.num 1, .plus, .num 2, .star, .num 3] 0#64 =
      some (.binop .add (.lit 1) (.binop .mul (.lit 2) (.lit 3)), [], covBit 48) :=
  rfl

theorem pratt_cmp_non_assoc_rejects_chain :
    parseDeclExprF 32 0 [.num 1, .eqeq, .num 2, .eqeq, .num 3] 0#64 = none :=
  rfl

theorem pratt_cmp_parens_accepted :
    parseDeclExprF 32 0 [.lparen, .num 1, .eqeq, .num 2, .rparen, .eqeq, .ident "true"] 0#64 =
      some (.binop .eq (.binop .eq (.lit 1) (.lit 2)) (.boolLit true), [], covBit 48) :=
  rfl

theorem pratt_prefix_prev_binds_tighter_than_sub :
    parseDeclExprF 32 0 [.ident "prev", .ident "a", .minus, .ident "prev", .ident "b", .shr, .num 4] 0#64 =
      some (.binop .shr (.binop .sub (.unop .prev (.var "a")) (.unop .prev (.var "b"))) (.lit 4),
            [], covBit 48 ||| covBit 49) :=
  rfl

theorem pratt_shape_prec_move_diff_union :
    parseShapeExprF 32 0
      [.ident "hall", .backslash, .ident "sphere", .lparen, .num 1, .rparen,
       .at, .ident "move", .lparen, .num 0, .comma, .num 2, .comma, .num 0, .rparen,
       .pipe, .ident "desk"] 0#64 =
      some (.unionS (.diffS (.varS "hall") (.moveS (.sphereS 1) 0 2 0)) (.varS "desk"),
            [], covBit 31 ||| covBit 28 ||| covBit 25 ||| covBit 29 ||| covBit 26) :=
  rfl

end WrelaSpec
