/-
  WrelaSpec.Parse — unambiguous recursive-descent parser with a flat
  Pratt precedence table for expressions. All parsers are
  fuel-bounded (fuel = remaining token count) and return `none` on
  the first syntax error (minimal error codes only, per TCB rules).
-/
import WrelaSpec.SurfaceAST
import WrelaSpec.Lex

namespace WrelaSpec

/-- Flat Pratt precedence table (higher binds tighter). -/
def binopTokPrec : Token → Option (BinOp × Nat)
  | .oror => some (.bor, 1)
  | .andand => some (.band, 2)
  | .pipe => some (.bor, 3)
  | .caret => some (.bxor, 4)
  | .amp => some (.band, 5)
  | .eqeq => some (.eq, 6)
  | .neq => some (.ne, 6)
  | .lt => some (.lt, 7)
  | .gt => some (.gt, 7)
  | .le => some (.le, 7)
  | .ge => some (.ge, 7)
  | .plus => some (.add, 9)
  | .minus => some (.sub, 9)
  | .star => some (.mul, 10)
  | .slash => some (.div, 10)
  | .percent => some (.rem, 10)
  | _ => none

/-- Lookahead for a binary operator at the token head, handling the
    two-token shifts `<<`/`>>` before single `<`/`>`. -/
def binopOfTok : List Token → Option (BinOp × Nat × List Token)
  | .lt :: .lt :: rest => some (.shl, 8, rest)
  | .gt :: .gt :: rest => some (.shr, 8, rest)
  | tok :: rest =>
      (binopTokPrec tok).map (fun (op, p) => (op, p, rest))
  | [] => none

def typeName : String → Option Ty
  | "i8" => some .i8 | "i16" => some .i16
  | "u8" => some .u8 | "u16" => some .u16
  | "i32" => some .i32 | "i64" => some .i64
  | "fix16" => some .fix16 | "q15" => some .q15
  | "q12" => some .q12 | "bam16" => some .bam16
  | "v128" => some .v128 | "void" => some .void
  | _ => none

def litSuffixTy (s : String) : Option Ty :=
  match s.toList with
  | '_' :: rest => typeName (String.ofList rest)
  | _ => none

mutual
def parseTyF : Nat → List Token → Option (Ty × List Token)
  | 0, _ => none
  | fuel + 1, .ident name :: rest =>
      match name with
      | "&" => none
      | _ =>
          (typeName name).map (fun ty => (ty, rest))
  | fuel + 1, .amp :: rest =>
      let mutTok : Bool × List Token :=
        match rest with
        | .ident "mut" :: r => (true, r)
        | _ => (false, rest)
      match mutTok.2 with
      | .lbracket :: r2 =>
          (parseTyF fuel r2).bind (fun (elem, r3) =>
            match r3 with
            | .rbracket :: r4 =>
                some (.sliceTy elem mutTok.1, r4)
            | _ => none)
      | _ => none
  | _, _ => none

def parseExprListF : Nat → List Token →
    Option (SurfExprList × List Token)
  | 0, _ => none
  | _, toks@(.rparen :: _) => some (.nil, toks)
  | fuel + 1, toks =>
      (parseExprF fuel 0 toks).bind (fun (e, rest) =>
        match rest with
        | .comma :: rest2 =>
            (parseExprListF fuel rest2).map (fun (es, rest3) =>
              (.cons e es, rest3))
        | _ => some (.cons e .nil, rest))

def parseExprF : Nat → Nat → List Token →
    Option (SurfExpr × List Token)
  | 0, _, _ => none
  | fuel + 1, mp, toks =>
      (parseAtomF fuel toks).bind (fun (a, rest) =>
        parseLoopF fuel mp a rest)

def parseLoopF : Nat → Nat → SurfExpr → List Token →
    Option (SurfExpr × List Token)
  | 0, _, _, _ => none
  | _, mp, lhs, [] => some (lhs, [])
  | fuel + 1, mp, lhs, toks =>
      match binopOfTok toks with
      | none => some (lhs, toks)
      | some (op, prec, rest) =>
          if prec < mp then some (lhs, toks)
          else
            (parseExprF fuel (prec + 1) rest).bind
              (fun (rhs, rest2) =>
                parseLoopF fuel mp (.binop op lhs rhs) rest2)

def parsePrimaryF : Nat → List Token → Option (SurfExpr × List Token)
  | 0, _ => none
  | fuel + 1, [] => none
  | fuel + 1, tok :: rest =>
      match tok with
      | .num n =>
          match rest with
          | .ident s :: r2 =>
              (match litSuffixTy s with
               | some ty => some (.lit ty n, r2)
               | none => some (.lit .i32 n, rest))
          | _ => some (.lit .i32 n, rest)
      | .ident name =>
          if name == "size_of" || name == "align_of" then
            match rest with
            | .lparen :: r2 =>
                (parseTyF fuel r2).bind (fun (ty, r3) =>
                  match r3 with
                  | .rparen :: r4 =>
                      some (.sizeQuery (name == "size_of") ty, r4)
                  | _ => none)
            | _ => some (.var name, rest)
          else
            match rest with
            | .lparen :: r2 =>
                (parseExprListF fuel r2).bind (fun (args, r3) =>
                  match r3 with
                  | .rparen :: r4 =>
                      some (.call name args, r4)
                  | _ => none)
            | .lbracket :: r2 =>
                (parseExprF fuel 0 r2).bind (fun (idx, r3) =>
                  match r3 with
                  | .rbracket :: r4 =>
                      some (.load name idx, r4)
                  | _ => none)
            | _ => some (.var name, rest)
      | .lparen =>
          (parseExprF fuel 0 rest).bind (fun (e, r3) =>
            match r3 with
            | .rparen :: r4 => some (e, r4)
            | _ => none)
      | .minus =>
          (parsePrimaryF fuel rest).map (fun (e, r2) =>
            (.unop .neg e, r2))
      | .bang =>
          (parsePrimaryF fuel rest).map (fun (e, r2) =>
            (.unop .lnot e, r2))
      | .tilde =>
          (parsePrimaryF fuel rest).map (fun (e, r2) =>
            (.unop .bnot e, r2))
      | _ => none

def parseAtomF : Nat → List Token → Option (SurfExpr × List Token)
  | 0, _ => none
  | fuel + 1, toks =>
      (parsePrimaryF fuel toks).bind (fun (e, rest) =>
        parseCastF fuel e rest)

def parseCastF : Nat → SurfExpr → List Token →
    Option (SurfExpr × List Token)
  | 0, e, toks => some (e, toks)
  | fuel + 1, e, .ident "as" :: rest =>
      (parseTyF fuel rest).bind (fun (ty, r2) =>
        parseCastF fuel (.cast ty e) r2)
  | _, e, toks => some (e, toks)
end

def armAppend : SurfArmList → SurfArmList → SurfArmList
  | .nil, ys => ys
  | .cons t b rest, ys => .cons t b (armAppend rest ys)

def reverseArms : SurfArmList → SurfArmList
  | .nil => .nil
  | .cons t b rest => armAppend (reverseArms rest) (.cons t b .nil)

mutual
def parseStmtListF : Nat → List Token →
    Option (SurfStmtList × List Token)
  | 0, _ => none
  | _, .rbrace :: rest => some (.nil, rest)
  | fuel + 1, [] => none
  | fuel + 1, toks =>
      (parseStmtF fuel toks).bind (fun (s, rest) =>
        (parseStmtListF fuel rest).map (fun (ss, rest2) =>
          (.cons s ss, rest2)))

def parseMatchArmsF : Nat → SurfArmList → List Token →
    Option (SurfArmList × Option SurfStmt × List Token)
  | 0, _, _ => none
  | _, acc, .rbrace :: rest => some (reverseArms acc, none, rest)
  | fuel + 1, acc, .num tag :: .arrow :: rest =>
      (parseStmtF fuel rest).bind (fun (body, rest2) =>
        parseMatchArmsF fuel (.cons tag body acc) rest2)
  | fuel + 1, acc, .ident "_" :: .arrow :: rest =>
      (parseStmtF fuel rest).bind (fun (body, rest2) =>
        match rest2 with
        | .rbrace :: rest3 =>
            some (reverseArms acc, some body, rest3)
        | _ => none)
  | _, _, _ => none

def parseStmtF : Nat → List Token → Option (SurfStmt × List Token)
  | 0, _ => none
  | fuel + 1, [] => none
  | fuel + 1, .lbrace :: rest =>
      (parseStmtListF fuel rest).map (fun (ss, rest2) =>
        (.block ss, rest2))
  | fuel + 1, .semi :: rest => some (.skip, rest)
  | fuel + 1, .at :: .ident "comptime" :: .ident name ::
      .assign :: .ident fn :: .lparen :: rest =>
      (parseExprListF fuel rest).bind (fun (args, r2) =>
        match r2 with
        | .rparen :: .semi :: r3 =>
            some (.assignComptime name fn args, r3)
        | _ => none)
  | fuel + 1, .ident name :: rest =>
      match name with
      | "let" =>
          match rest with
          | .ident vname :: .colon :: r2 =>
              (parseTyF fuel r2).bind (fun (ty, r3) =>
                match r3 with
                | .assign :: r4 =>
                    (parseExprF fuel 0 r4).bind (fun (e, r5) =>
                      match r5 with
                      | .semi :: r6 =>
                          some (.decl vname ty (some e), r6)
                      | _ => none)
                | .semi :: r4 => some (.decl vname ty none, r4)
                | _ => none)
          | _ => none
      | "if" =>
          (parseExprF fuel 0 rest).bind (fun (cond, r2) =>
            (parseStmtF fuel r2).bind (fun (thenS, r3) =>
              match r3 with
              | .ident "else" :: r4 =>
                  (parseStmtF fuel r4).map (fun (elseS, r5) =>
                    (.ifStmt cond thenS elseS, r5))
              | _ => some (.ifStmt cond thenS .skip, r3)))
      | "while" =>
          (parseExprF fuel 0 rest).bind (fun (cond, r2) =>
            (parseStmtF fuel r2).map (fun (body, r3) =>
              (.whileStmt cond body, r3)))
      | "for" =>
          match rest with
          | .ident var :: .ident "in" :: r2 =>
              (parseExprF fuel 0 r2).bind (fun (lo, r3) =>
                match r3 with
                | .dotdot :: r4 =>
                    (parseExprF fuel 0 r4).bind (fun (hi, r5) =>
                      (parseStmtF fuel r5).map (fun (body, r6) =>
                        (.forLoop var lo hi body, r6)))
                | _ => none)
          | _ => none
      | "comptime_for" =>
          match rest with
          | .ident var :: .ident "in" :: r2 =>
              (parseExprF fuel 0 r2).bind (fun (lo, r3) =>
                match r3 with
                | .dotdot :: r4 =>
                    (parseExprF fuel 0 r4).bind (fun (hi, r5) =>
                      (parseStmtF fuel r5).map (fun (body, r6) =>
                        (.comptimeFor var lo hi body, r6)))
                | _ => none)
          | _ => none
      | "match" =>
          (parseExprF fuel 0 rest).bind (fun (scrut, r2) =>
            match r2 with
            | .lbrace :: r3 =>
                (parseMatchArmsF fuel .nil r3).map
                  (fun (arms, dflt, r4) =>
                    (.matchStmt scrut arms dflt, r4))
            | _ => none)
      | "return" =>
          match rest with
          | .semi :: r2 => some (.returnStmt none, r2)
          | _ =>
              (parseExprF fuel 0 rest).bind (fun (e, r2) =>
                match r2 with
                | .semi :: r3 => some (.returnStmt (some e), r3)
                | _ => none)
      | "break" =>
          match rest with
          | .semi :: r2 => some (.breakStmt, r2)
          | _ => none
      | _ =>
          match rest with
          | .lbracket :: r2 =>
              (parseExprF fuel 0 r2).bind (fun (idx, r3) =>
                match r3 with
                | .rbracket :: .assign :: r4 =>
                    (parseExprF fuel 0 r4).bind (fun (e, r5) =>
                      match r5 with
                      | .semi :: r6 =>
                          some (.store name idx e, r6)
                      | _ => none)
                | _ => none)
          | .assign :: r2 =>
              (parseExprF fuel 0 r2).bind (fun (e, r3) =>
                match r3 with
                | .semi :: r4 => some (.assign name e, r4)
                | _ => none)
          | .lparen :: r2 =>
              (parseExprListF fuel r2).bind (fun (args, r3) =>
                match r3 with
                | .rparen :: .semi :: r4 =>
                    if name == "bake_lut4" then
                      match args with
                      | .cons off vals =>
                          some (.bakeLut off vals, r4)
                      | .nil => none
                    else some (.callStmt name args, r4)
                | _ => none)
          | _ => none
  | _, _ => none
end

def parseParamListF : Nat → List Token →
    Option (List (String × Ty) × List Token)
  | 0, _ => none
  | _, toks@(.rparen :: _) => some ([], toks)
  | fuel + 1, .ident name :: .colon :: rest =>
      (parseTyF fuel rest).bind (fun (ty, r2) =>
        match r2 with
        | .comma :: r3 =>
            (parseParamListF fuel r3).map (fun (ps, r4) =>
              ((name, ty) :: ps, r4))
        | .rparen :: _ => some ([(name, ty)], r2)
        | _ => none)
  | _, _ => none

/-- Allowed surface attributes: function kinds (`pure`, `step`,
    `observe`, `eval`, `init`) and observable API/ABI/staging
    constructs (`comptime`, `reversible`, `bounds_fn`, `bake_lut4`,
    `morton`). Manual tuning hints (`@unroll`, `@slice`, `@bitslice`,
    `@incremental`, `@fuse_ticks`) are rejected at parse time. -/
def allowedSurfaceAttr : String → Bool
  | "pure" | "step" | "observe" | "eval" | "init"
  | "comptime" | "reversible" | "bounds_fn" | "bake_lut4" | "morton" => true
  | _ => false

def parseAttrsF : Nat → List Token → Option (List String × List Token)
  | 0, toks => some ([], toks)
  | fuel + 1, .at :: .ident name :: rest =>
      if allowedSurfaceAttr name then
        (parseAttrsF fuel rest).map (fun (as, r2) => (name :: as, r2))
      else none
  | _, toks => some ([], toks)

def parseFnF : Nat → List Token → Option (SurfFn × List Token)
  | 0, _ => none
  | fuel + 1, toks =>
      (parseAttrsF fuel toks).bind (fun (attrs, r1) =>
        match r1 with
        | .ident "fn" :: .ident name :: .lparen :: r2 =>
            (parseParamListF fuel r2).bind (fun (params, r3) =>
              match r3 with
              | .rparen :: r4 =>
                  (match r4 with
                   | .arrow :: r5 =>
                       (parseTyF fuel r5).bind (fun (ty, r6) =>
                         (parseStmtF fuel r6).map (fun (body, r7) =>
                           (⟨name, attrs, params, some ty, body⟩,
                             r7)))
                   | _ =>
                       (parseStmtF fuel r4).map (fun (body, r5) =>
                         (⟨name, attrs, params, none, body⟩, r5)))
              | _ => none)
        | _ => none)

def parseFnListF : Nat → List Token →
    Option (List SurfFn × List Token)
  | _, [] => some ([], [])
  | 0, _ => none
  | fuel + 1, toks =>
      (parseFnF fuel toks).bind (fun (f, rest) =>
        (parseFnListF fuel rest).map (fun (fs, rest2) =>
          (f :: fs, rest2)))

/-- Parse a whole program (all tokens must be consumed). -/
def parse (toks : List Token) : Option SurfProg :=
  match parseFnListF (3 * toks.length + 1000) toks with
  | some (fns, []) => some ⟨fns⟩
  | _ => none

def parseExpr (toks : List Token) : Option (SurfExpr × List Token) :=
  parseExprF (3 * toks.length + 1000) 0 toks

mutual
/-- Grammar-rule coverage bitmask of a parsed program: one bit per
    production kind present (DST detects untouched productions). -/
def surfCovMask (p : SurfProg) : BitVec 64 :=
  p.fns.foldl (fun acc f => acc ||| surfFnCov f) 0

def surfFnCov (f : SurfFn) : BitVec 64 :=
  1 ||| surfStmtCov f.body

def surfExprCov : SurfExpr → BitVec 64
  | .lit _ _ => 131072
  | .var _ => 262144
  | .binop _ a b => 32768 ||| surfExprCov a ||| surfExprCov b
  | .unop _ a => 65536 ||| surfExprCov a
  | .load _ idx => 524288 ||| surfExprCov idx
  | .call _ args => 1048576 ||| surfExprListCov args
  | .sizeQuery _ _ => 2097152
  | .cast _ e => 4194304 ||| surfExprCov e

def surfExprListCov : SurfExprList → BitVec 64
  | .nil => 0
  | .cons e rest => surfExprCov e ||| surfExprListCov rest

def surfStmtCov : SurfStmt → BitVec 64
  | .skip => 0
  | .block ss => 16384 ||| surfStmtListCov ss
  | .decl _ _ (some e) => 2 ||| surfExprCov e
  | .decl _ _ none => 2
  | .assign _ e => 4 ||| surfExprCov e
  | .store _ idx e => 8 ||| surfExprCov idx ||| surfExprCov e
  | .callStmt _ args => 2048 ||| surfExprListCov args
  | .assignComptime _ _ args => 8192 ||| surfExprListCov args
  | .bakeLut off vals => 4096 ||| surfExprCov off |||
      surfExprListCov vals
  | .ifStmt c t e => 16 ||| surfExprCov c ||| surfStmtCov t |||
      surfStmtCov e
  | .whileStmt c b => 32 ||| surfExprCov c ||| surfStmtCov b
  | .forLoop _ lo hi b => 64 ||| surfExprCov lo ||| surfExprCov hi |||
      surfStmtCov b
  | .comptimeFor _ lo hi b => 128 ||| surfExprCov lo |||
      surfExprCov hi ||| surfStmtCov b
  | .matchStmt s arms (some d) => 256 ||| surfExprCov s |||
      surfArmCov arms ||| surfStmtCov d
  | .matchStmt s arms none => 256 ||| surfExprCov s ||| surfArmCov arms
  | .breakStmt => 1024
  | .returnStmt (some e) => 512 ||| surfExprCov e
  | .returnStmt none => 512

def surfStmtListCov : SurfStmtList → BitVec 64
  | .nil => 0
  | .cons s rest => surfStmtCov s ||| surfStmtListCov rest

def surfArmCov : SurfArmList → BitVec 64
  | .nil => 0
  | .cons _ b rest => surfStmtCov b ||| surfArmCov rest
end


/-- Instrumented parser entry point: parses and emits the
    grammar-rule coverage bitmask of the resulting program
    (`surfCovMask`) alongside it. -/
def parseWithCov (toks : List Token) :
    Option (SurfProg × BitVec 64) :=
  (parse toks).map (fun p => (p, surfCovMask p))

theorem parseWithCov_eq_some {toks : List Token} {p : SurfProg}
    {m : BitVec 64} :
    parseWithCov toks = some (p, m) ↔
      parse toks = some p ∧ m = surfCovMask p := by
  unfold parseWithCov
  cases hp : parse toks with
  | none => simp
  | some p' =>
      simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq]
      constructor
      · intro h
        obtain ⟨rfl, h2⟩ := h
        exact ⟨rfl, h2.symm⟩
      · intro ⟨h1, h2⟩
        subst h1
        exact ⟨rfl, h2.symm⟩

/-- Phase 1 surface-syntax lock: manual tuning hints are rejected at
    parse time while observable API/ABI attributes are accepted. -/
theorem parse_rejects_tuning_hints :
    parse [.at, .ident "unroll", .at, .ident "pure", .ident "fn",
           .ident "f", .lparen, .rparen, .lbrace, .rbrace] = none ∧
    parse [.at, .ident "slice", .at, .ident "pure", .ident "fn",
           .ident "f", .lparen, .rparen, .lbrace, .rbrace] = none ∧
    parse [.at, .ident "bitslice", .at, .ident "pure", .ident "fn",
           .ident "f", .lparen, .rparen, .lbrace, .rbrace] = none ∧
    parse [.at, .ident "incremental", .at, .ident "pure", .ident "fn",
           .ident "f", .lparen, .rparen, .lbrace, .rbrace] = none ∧
    parse [.at, .ident "fuse_ticks", .at, .ident "pure", .ident "fn",
           .ident "f", .lparen, .rparen, .lbrace, .rbrace] = none ∧
    (parse [.at, .ident "reversible", .at, .ident "bounds_fn",
            .at, .ident "morton", .at, .ident "comptime",
            .at, .ident "bake_lut4", .at, .ident "pure", .ident "fn",
            .ident "f", .lparen, .rparen, .lbrace, .rbrace]).isSome = true := by
  decide

end WrelaSpec

