/-
  WrelaSpec.Render — hostile randomized unparser: CoreProg/SurfExpr
  to token lists (fully parenthesized, optional extra parens by
  seed), joined with seed-driven separators (omitted spaces when
  maximal munch separates cleanly, comments, tabs, mixed bases).
  Also hosts the surfaceTyped fragment predicate and the
  core-to-surface conversion used by the round-trip theorems.
-/
import WrelaSpec.Desugar
import WrelaSpec.Lex

namespace WrelaSpec

/-- Inverse of `typeName` for scalar types. -/
def tyNameOf : Ty → String
  | .i8 => "i8" | .i16 => "i16"
  | .u8 => "u8" | .u16 => "u16"
  | .i32 => "i32" | .i64 => "i64"
  | .fix16 => "fix16" | .q15 => "q15"
  | .q12 => "q12" | .bam16 => "bam16"
  | .v128 => "v128" | .void => "void"
  | _ => ""

/-- Surface-representable types (scalars and slices thereof). -/
def surfaceTypable : Ty → Bool
  | .sliceTy e _ => surfaceTypable e
  | .structTy _ => false
  | .enumTy _ _ => false
  | _ => true

/-- Tokens spelling a type. -/
def toksOfTy : Ty → List Token
  | .sliceTy e ismut =>
      .amp :: ((if ismut then [.ident "mut"] else []) ++
        .lbracket :: toksOfTy e ++ [.rbracket])
  | ty => [.ident (tyNameOf ty)]

/-- Variant byte spelling of a token (numerals by seed: decimal,
    hex, binary). -/
def variantBytes (t : Token) (seed : Nat) : List UInt8 :=
  match t with
  | .num n =>
      if seed % 3 == 0 then tokenBytes t
      else if seed % 3 == 1 then hexBytes n
      else binBytes n
  | _ => tokenBytes t

/-- Variant pair safety: the two variant spellings lex back to
    exactly the pair (computed by the lexer itself). -/
def pairOkVar (t1 t2 : Token) (s1 s2 : Nat) : Bool :=
  decide (lex (ofBytesList
    (variantBytes t1 s1 ++ variantBytes t2 s2)) = some [t1, t2])

def needsSepVar (t1 t2 : Token) (s1 s2 : Nat) : Bool :=
  !pairOkVar t1 t2 s1 s2

/-- Scan-level safety of eliding the separator before a byte:
    `scanToken` on `variantBytes t1 s1 ++ b :: bs` stops exactly at
    the end of `t1`'s variant spelling. -/
def elideSafe (t1 : Token) (s1 : Nat) (b : UInt8) : Bool :=
  match t1 with
  | .ident _ => !(isWordB b)
  | .num _ =>
      if s1 % 3 == 0 then !(isDigitB b) && !(b == 120) && !(b == 98)
      else if s1 % 3 == 1 then (hexVal b).isNone
      else (binVal b).isNone
  | .lt => !(b == 60) && !(b == 61)
  | .gt => !(b == 62) && !(b == 61)
  | .assign => !(b == 61)
  | .amp => !(b == 38)
  | .pipe => !(b == 124)
  | .bang => !(b == 61)
  | .minus => !(b == 62)
  | .dot => !(b == 46)
  | _ => true

/-- Whether the separator space before `t2` may be elided: the next
    byte cannot extend `t1`, and (for `/`) cannot start a comment
    that would swallow `t2` at the `lexListF` level. -/
def elideOk (t1 t2 : Token) (s1 s2 : Nat) : Bool :=
  match variantBytes t2 s2 with
  | [] => false
  | b :: _ =>
      (match t1 with
       | .slash => !(b == 47) && !(b == 42)
       | _ => elideSafe t1 s1 b)

/-- Hostile separator bytes between adjacent tokens: the separator
    space (elided when maximal munch separates cleanly, and always
    present before a comment following `/`), an optional comment
    (block by even seed, line by odd), and optional tab/CRLF
    whitespace, all seed-driven. -/
def sepBytes (t1 t2 : Token) (s1 s2 seed : Nat) : List UInt8 :=
  (if elideOk t1 t2 s1 s2 && !(t1 == .slash && seed % 5 == 0) then []
   else [32]) ++
  (if seed % 5 == 0 then
    (if seed % 2 == 0 then [47, 42, 120, 42, 47]
     else [47, 47, 120, 10])
   else []) ++
  (if seed % 7 == 0 then (if seed % 2 == 0 then [13, 10] else [9]) else [])

/-- Join tokens with hostile separators (seed-threaded). -/
def joinBytes : List Token → Nat → List UInt8
  | [], _ => []
  | [t], seed => variantBytes t seed
  | t1 :: t2 :: rest, seed =>
      variantBytes t1 seed ++ sepBytes t1 t2 seed (seed + 1) seed ++
        joinBytes (t2 :: rest) (seed + 1)

mutual
/-- Core expression to surface expression (partial: returns `none`
    for forms with no surface syntax). -/
def surfOfCore : CoreExpr → Option SurfExpr
  | .lit ty bits => some (.lit ty bits.toNat)
  | .var name => some (.var name)
  | .binop _ op a b =>
      (surfOfCore a).bind (fun a' =>
        (surfOfCore b).map (fun b' => .binop op a' b'))
  | .unop _ op a =>
      (surfOfCore a).map (fun a' => .unop op a')
  | .loadE seg idx ty => (surfOfCore idx).map (fun idx' =>
      .load (segmentName seg) idx')
  | .sizeOfE ty => some (.sizeQuery true ty)
  | .alignOfE ty => some (.sizeQuery false ty)
  | .offsetOfE _ _ => none
  | .laneE op a b =>
      (surfOfCore a).bind (fun a' =>
        match op with
        | .extract8 i =>
            some (.call "extract8"
              (.cons a' (.cons (.lit .i32 i) .nil)))
        | .extract16 i =>
            some (.call "extract16"
              (.cons a' (.cons (.lit .i32 i) .nil)))
        | .insert8 i =>
            (surfOfCore b).map (fun b' =>
              .call "insert8"
                (.cons a' (.cons b' (.cons (.lit .i32 i) .nil))))
        | .insert16 i =>
            (surfOfCore b).map (fun b' =>
              .call "insert16"
                (.cons a' (.cons b' (.cons (.lit .i32 i) .nil))))
        | .popcnt8 => some (.call "popcnt" (.cons a' .nil))
        | .splat8 => some (.call "splat8" (.cons a' .nil))
        | .splat16 => some (.call "splat16" (.cons a' .nil))
        | .satAdd8 => (surfOfCore b).map (fun b' =>
            .call "sadd8" (.cons a' (.cons b' .nil)))
        | .satSub8 => (surfOfCore b).map (fun b' =>
            .call "ssub8" (.cons a' (.cons b' .nil)))
        | .satAdd16 => (surfOfCore b).map (fun b' =>
            .call "sadd16" (.cons a' (.cons b' .nil)))
        | .satSub16 => (surfOfCore b).map (fun b' =>
            .call "ssub16" (.cons a' (.cons b' .nil)))
        | .satUAdd8 => (surfOfCore b).map (fun b' =>
            .call "usadd8" (.cons a' (.cons b' .nil)))
        | .satUSub8 => (surfOfCore b).map (fun b' =>
            .call "ussub8" (.cons a' (.cons b' .nil)))
        | .satUAdd16 => (surfOfCore b).map (fun b' =>
            .call "usadd16" (.cons a' (.cons b' .nil)))
        | .satUSub16 => (surfOfCore b).map (fun b' =>
            .call "ussub16" (.cons a' (.cons b' .nil)))
        | .swizzle => (surfOfCore b).map (fun b' =>
            .call "swizzle" (.cons a' (.cons b' .nil)))
        | .dotI16 => (surfOfCore b).map (fun b' =>
            .call "dot" (.cons a' (.cons b' .nil)))
        | .shl8 => (surfOfCore b).map (fun b' =>
            .call "shl8" (.cons a' (.cons b' .nil)))
        | .shr8 => (surfOfCore b).map (fun b' =>
            .call "shr8" (.cons a' (.cons b' .nil)))
        | .shl16 => (surfOfCore b).map (fun b' =>
            .call "shl16" (.cons a' (.cons b' .nil)))
        | .shr16 => (surfOfCore b).map (fun b' =>
            .call "shr16" (.cons a' (.cons b' .nil)))
        | .shrS8 => (surfOfCore b).map (fun b' =>
            .call "shrs8" (.cons a' (.cons b' .nil)))
        | .shrS16 => (surfOfCore b).map (fun b' =>
            .call "shrs16" (.cons a' (.cons b' .nil))))
  | .castE ty a => (surfOfCore a).map (fun a' => .cast ty a')
  | .enumMk _ _ _ => none
  | .structMk _ _ => none

def surfOfCoreList : ExprList → Option SurfExprList
  | .nil => some .nil
  | .cons e rest =>
      (surfOfCore e).bind (fun e' =>
        (surfOfCoreList rest).map (fun rest' => .cons e' rest'))
end

mutual
/-- The round-trippable fragment predicate: literals normalized,
    operands typed, surface-representable types. -/
def exprTyped (scope : Scope) : CoreExpr → Bool
  | .lit ty bits =>
      (ty.isScalar || decide (ty = .v128) || decide (ty = .void)) &&
        surfaceTypable ty &&
        ((Val.maskToWidth ty.scalarWidth bits).toNat == bits.toNat)
  | .var name => (scopeTy scope name).isSome
  | .binop ty _ a b =>
      exprTyped scope a && exprTyped scope b &&
        (typeOfExpr scope a == some ty) &&
        (typeOfExpr scope b == some ty)
  | .unop ty _ a =>
      exprTyped scope a && (typeOfExpr scope a == some ty)
  | .loadE _ idx ty =>
      exprTyped scope idx && decide (ty = .i32)
  | .laneE op a b =>
      match op with
      | .extract8 i =>
          exprTyped scope a && isLitZero b && decide (i < 2 ^ Ty.i32.scalarWidth)
      | .extract16 i =>
          exprTyped scope a && isLitZero b && decide (i < 2 ^ Ty.i32.scalarWidth)
      | .insert8 i =>
          exprTyped scope a && exprTyped scope b && decide (i < 2 ^ Ty.i32.scalarWidth)
      | .insert16 i =>
          exprTyped scope a && exprTyped scope b && decide (i < 2 ^ Ty.i32.scalarWidth)
      | .splat8 => exprTyped scope a && isLitZero b
      | .splat16 => exprTyped scope a && isLitZero b
      | .popcnt8 => exprTyped scope a && isLitZero b
      | _ => exprTyped scope a && exprTyped scope b
  | .castE ty a =>
      exprTyped scope a && surfaceTypable ty && ty.isScalar
  | .sizeOfE ty => surfaceTypable ty
  | .alignOfE ty => surfaceTypable ty
  | _ => false

def isLitZero : CoreExpr → Bool
  | .lit ty bits => (ty == .i32) && (bits.toNat == 0)
  | _ => false
end

def opTokS (op : BinOp) : List Token :=
  match op with
  | .add => [.plus] | .sub => [.minus] | .mul => [.star]
  | .div => [.slash] | .rem => [.percent]
  | .band => [.amp] | .bor => [.pipe] | .bxor => [.caret]
  | .shl => [.lt, .lt] | .shr => [.gt, .gt]
  | .eq => [.eqeq] | .ne => [.neq]
  | .lt => [.lt] | .gt => [.gt] | .le => [.le] | .ge => [.ge]

def extraParen (seed : Nat) : List Token :=
  if seed % 2 == 0 then [.lparen] else []

def extraCloseParen (seed : Nat) : List Token :=
  if seed % 2 == 0 then [.rparen] else []

mutual
/-- Fully-parenthesized tokenization of a surface expression, with
    seed-driven redundant outer parentheses. -/
def toksParen (e : SurfExpr) (seed : Nat) : List Token :=
  extraParen seed ++ toksCore e seed ++ extraCloseParen seed

def toksCore (e : SurfExpr) (seed : Nat) : List Token :=
  match e with
  | .lit ty n =>
      if ty == .i32 then [.num n]
      else [.num n, .ident ("_" ++ tyNameOf ty)]
  | .var name => [.ident name]
  | .binop op a b =>
      .lparen :: (toksCore a (seed + 1) ++ opTokS op ++
        toksCore b (seed + 2) ++ [.rparen])
  | .unop op a =>
      (match op with
       | .neg => [.minus]
       | .lnot => [.bang]
       | .bnot => [.tilde]) ++ toksCore a (seed + 1)
  | .load seg idx =>
      .ident seg :: .lbracket :: (toksCore idx (seed + 1) ++
        [.rbracket])
  | .call fn args =>
      .ident fn :: .lparen :: (toksCoreList args (seed + 1) ++
        [.rparen])
  | .sizeQuery isSize ty =>
      .ident (if isSize then "size_of" else "align_of") ::
        .lparen :: (toksOfTy ty ++ [.rparen])
  | .cast ty e =>
      .lparen :: (toksCore e (seed + 1) ++
        .ident "as" :: (toksOfTy ty ++ [.rparen]))

def toksCoreList : SurfExprList → Nat → List Token
  | .nil, _ => []
  | .cons e .nil, seed => toksCore e seed
  | .cons e rest, seed =>
      toksCore e seed ++ .comma :: toksCoreList rest (seed + 1)
end

mutual
/-- Core statement to surface statement (partial). `catchBreak` is
    rendered as `while (1) { body; break; } onBreak`, which has the
    same break/return semantics. -/
def surfStmtOfCore : CoreStmt → Option SurfStmt
  | .skip => some .skip
  | .seq a b =>
      (surfStmtOfCore a).bind (fun a' =>
        (surfStmtOfCore b).map (fun b' =>
          .block (.cons a' (.cons b' .nil))))
  | .assign name e => (surfOfCore e).map (.assign name)
  | .store slice idx _ e =>
      (surfOfCore idx).bind (fun idx' =>
        (surfOfCore e).map (fun e' =>
          .store (segmentName slice.seg) idx' e'))
  | .callStmt fn args _ =>
      (surfOfCoreList args).map (.callStmt fn)
  | .assignComptime name fn args =>
      (surfOfCoreList args).map (.assignComptime name fn)
  | .comptimeFor var lo hi body =>
      (surfStmtOfCore body).map (fun b' =>
        .comptimeFor var (.lit .i64 lo) (.lit .i64 hi) b')
  | .bakeLut off vals =>
      (surfOfCoreList vals).map (fun vs =>
        .bakeLut (.lit .i32 off) vs)
  | .ifStmt c t e =>
      (surfOfCore c).bind (fun c' =>
        (surfStmtOfCore t).bind (fun t' =>
          (surfStmtOfCore e).map (fun e' => .ifStmt c' t' e')))
  | .whileStmt c b =>
      (surfOfCore c).bind (fun c' =>
        (surfStmtOfCore b).map (fun b' => .whileStmt c' b'))
  | .matchStmt s arms d =>
      (surfOfCore s).bind (fun s' =>
        (surfArmOfCore arms).bind (fun arms' =>
          (surfStmtOfCore d).map (fun d' =>
            .matchStmt s' arms' (some d'))))
  | .breakStmt => some .breakStmt
  | .catchBreak b ob =>
      (surfStmtOfCore b).bind (fun b' =>
        (surfStmtOfCore ob).map (fun ob' =>
          .block (.cons
            (.whileStmt (.lit .i32 1)
              (.block (.cons b' (.cons .breakStmt .nil))))
            (.cons ob' .nil))))
  | .returnStmt e =>
      (surfOfCore e).map (fun e' => .returnStmt (some e'))

def surfArmOfCore : ArmList → Option SurfArmList
  | .nil => some .nil
  | .cons tag body rest =>
      (surfStmtOfCore body).bind (fun b' =>
        (surfArmOfCore rest).map (fun rest' => .cons tag b' rest'))
end

mutual
/-- Surface statement to tokens (fully parenthesized expressions). -/
def stmtToks (s : SurfStmt) (seed : Nat) : List Token :=
  match s with
  | .skip => [.semi]
  | .block ss => .lbrace :: (stmtListToks ss (seed + 1) ++ [.rbrace])
  | .decl name ty none =>
      .ident "let" :: .ident name :: .colon ::
        (toksOfTy ty ++ [.semi])
  | .decl name ty (some e) =>
      .ident "let" :: .ident name :: .colon ::
        (toksOfTy ty ++ .assign :: (toksParen e seed ++ [.semi]))
  | .assign name e =>
      .ident name :: .assign :: (toksParen e seed ++ [.semi])
  | .store seg idx e =>
      .ident seg :: .lbracket ::
        (toksParen idx seed ++ .rbracket :: .assign ::
          (toksParen e (seed + 1) ++ [.semi]))
  | .callStmt fn args =>
      .ident fn :: .lparen ::
        (toksCoreList args seed ++ [.rparen, .semi])
  | .assignComptime name fn args =>
      .at :: .ident "comptime" :: .ident name :: .assign ::
        .ident fn :: .lparen ::
        (toksCoreList args seed ++ [.rparen, .semi])
  | .bakeLut off vals =>
      .ident "bake_lut4" :: .lparen ::
        (toksCoreList (.cons off vals) seed ++ [.rparen, .semi])
  | .ifStmt cond t e =>
      .ident "if" :: (toksParen cond seed ++ stmtToks t (seed + 1) ++
        .ident "else" :: stmtToks e (seed + 2))
  | .whileStmt cond body =>
      .ident "while" :: (toksParen cond seed ++
        stmtToks body (seed + 1))
  | .forLoop var lo hi body =>
      .ident "for" :: .ident var :: .ident "in" ::
        (toksParen lo seed ++ .dotdot ::
          (toksParen hi (seed + 1) ++ stmtToks body (seed + 2)))
  | .comptimeFor var lo hi body =>
      .ident "comptime_for" :: .ident var :: .ident "in" ::
        (toksParen lo seed ++ .dotdot ::
          (toksParen hi (seed + 1) ++ stmtToks body (seed + 2)))
  | .matchStmt scrut arms (some d) =>
      .ident "match" :: (toksParen scrut seed ++ .lbrace ::
        (armToks arms (seed + 1) ++
          .ident "_" :: .arrow :: (stmtToks d (seed + 2) ++
            [.rbrace])))
  | .matchStmt scrut arms none =>
      .ident "match" :: (toksParen scrut seed ++ .lbrace ::
        (armToks arms (seed + 1) ++ [.rbrace]))
  | .breakStmt => [.ident "break", .semi]
  | .returnStmt (some e) =>
      .ident "return" :: (toksParen e seed ++ [.semi])
  | .returnStmt none => [.ident "return", .semi]

def stmtListToks : SurfStmtList → Nat → List Token
  | .nil, _ => []
  | .cons s rest, seed =>
      stmtToks s seed ++ stmtListToks rest (seed + 1)

def armToks : SurfArmList → Nat → List Token
  | .nil, _ => []
  | .cons tag body rest, seed =>
      .num tag :: .arrow :: (stmtToks body seed ++
        armToks rest (seed + 1))
end

def paramToks : List (String × Ty) → List Token
  | [] => []
  | [(n, ty)] => .ident n :: .colon :: toksOfTy ty
  | (n, ty) :: rest =>
      .ident n :: .colon :: (toksOfTy ty ++
        .comma :: paramToks rest)

def kindAttrName : FnKind → String
  | .pure => "pure" | .step => "step" | .observe => "observe"
  | .evalFn => "eval" | .init => "init"

def fnToks (f : CoreFn) (seed : Nat) : List Token :=
  .at :: .ident (kindAttrName f.kind) ::
    ((if f.isComptime then [.at, .ident "comptime"] else []) ++
      .ident "fn" :: .ident f.name :: .lparen ::
      (paramToks f.params ++ .rparen ::
        ((match f.retTy with
          | .void => []
          | ty => .arrow :: toksOfTy ty) ++
          (match surfStmtOfCore f.body with
           | some s => stmtToks s seed
           | none => [.ident "invalid", .semi]))))

def progToks (p : CoreProg) (seed : Nat) : List Token :=
  p.fns.flatMap (fun f => fnToks f seed)

/-- Hostile rendering of a whole core program to source text. -/
def render (p : CoreProg) (seed : Nat) : String :=
  String.ofList ((joinBytes (progToks p seed) seed).map
    (fun b => Char.ofNat b.toNat))

theorem needsSepVar_iff (t1 t2 : Token) (s1 s2 : Nat) :
    needsSepVar t1 t2 s1 s2 = true ↔
      lex (ofBytesList (variantBytes t1 s1 ++ variantBytes t2 s2)) !=
        some [t1, t2] := by
  simp [needsSepVar, pairOkVar]

theorem hexVal_byte_ofNat (d : Nat) (hd : d < 16) :
    hexVal (UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) = some d := by
  by_cases hd10 : d < 10
  · have hbyte : (UInt8.ofNat (48 + d)).toNat = 48 + d :=
      UInt8.toNat_ofNat.trans (Nat.mod_eq_of_lt (by omega))
    have hdig : isDigitB (UInt8.ofNat (48 + d)) = true := by
      simp only [isDigitB, hbyte, Bool.and_eq_true, decide_eq_true_eq]
      omega
    unfold hexVal
    rw [ite_eq_left hd10, ite_eq_left hdig, hbyte]
    exact congrArg some (by omega)
  · have hge : 10 ≤ d := by omega
    have hbyte : (UInt8.ofNat (87 + d)).toNat = 87 + d :=
      UInt8.toNat_ofNat.trans (Nat.mod_eq_of_lt (by omega))
    have hndig : isDigitB (UInt8.ofNat (87 + d)) = false := by
      cases hdig : isDigitB (UInt8.ofNat (87 + d)) with
      | false => rfl
      | true =>
          exfalso
          simp only [isDigitB, hbyte, Bool.and_eq_true,
            decide_eq_true_eq] at hdig
          omega
    have ha1 : (97 ≤ (UInt8.ofNat (87 + d)).toNat ∧
        (UInt8.ofNat (87 + d)).toNat ≤ 102) := by
      rw [hbyte]
      omega
    unfold hexVal
    rw [if_neg (by simpa using hd10 : ¬(d < 10))]
    rw [ite_eq_right (by rw [hndig]; simp :
      ¬(isDigitB (UInt8.ofNat (87 + d)) = true))]
    rw [ite_eq_left (show ((97 ≤ (UInt8.ofNat (87 + d)).toNat &&
        (UInt8.ofNat (87 + d)).toNat ≤ 102) = true) by
      simp only [Bool.and_eq_true, decide_eq_true_eq]
      exact ha1)]
    rw [hbyte]
    exact congrArg some (by omega)

theorem binVal_byte_ofNat (d : Nat) (hd : d < 2) :
    binVal (UInt8.ofNat (48 + d)) = some d := by
  have hcases : d = 0 ∨ d = 1 := by omega
  rcases hcases with rfl | rfl <;> decide

theorem variantBytes_ne_nil (t : Token) (hv : validToken t = true)
    (seed : Nat) : ∃ b bs, variantBytes t seed = b :: bs := by
  cases t with
  | ident s =>
      obtain ⟨b, bs, hb⟩ := tokenBytes_ne_nil_of_valid (.ident s) hv
      exact ⟨b, bs, hb⟩
  | num n =>
      rcases (show seed % 3 = 0 ∨ seed % 3 = 1 ∨ seed % 3 = 2 by omega)
        with h | h | h
      · obtain ⟨b, bs, hb⟩ := tokenBytes_ne_nil_of_valid (.num n) hv
        exact ⟨b, bs, by simp [variantBytes, h, hb]⟩
      · exact ⟨48, 120 :: (genDigits 16 n).map
          (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)),
          by simp [variantBytes, h, hexBytes]⟩
      · exact ⟨48, 98 :: (genDigits 2 n).map
          (fun d => UInt8.ofNat (48 + d)),
          by simp [variantBytes, h, binBytes]⟩
  | _ =>
      obtain ⟨b, bs, hb⟩ := tokenBytes_ne_nil_of_valid _ hv
      exact ⟨b, bs, hb⟩

theorem variantBytes_head_not_ws (t : Token) (hv : validToken t = true)
    (seed : Nat) (b : UInt8) (bs : List UInt8)
    (hb : variantBytes t seed = b :: bs) : isWs b = false := by
  cases t with
  | ident s =>
      exact tokenBytes_head_not_ws (.ident s) hv b bs hb
  | num n =>
      rcases (show seed % 3 = 0 ∨ seed % 3 = 1 ∨ seed % 3 = 2 by omega)
        with h | h | h
      · exact tokenBytes_head_not_ws (.num n) hv b bs (by
          simpa [variantBytes, h] using hb)
      · have hb48 : b = 48 := by
          simp [variantBytes, h, hexBytes] at hb
          exact hb.1.symm
        subst hb48
        decide
      · have hb48 : b = 48 := by
          simp [variantBytes, h, binBytes] at hb
          exact hb.1.symm
        subst hb48
        decide
  | _ => exact tokenBytes_head_not_ws _ hv b bs hb

theorem variantBytes_head47_rest_nil (t : Token) (hv : validToken t = true)
    (seed : Nat) (b : UInt8) (bs : List UInt8)
    (hb : variantBytes t seed = b :: bs) (h47 : (b == 47) = true) :
    bs = [] := by
  cases t with
  | ident s =>
      exact tokenBytes_head47_rest_nil (.ident s) hv b bs hb h47
  | num n =>
      rcases (show seed % 3 = 0 ∨ seed % 3 = 1 ∨ seed % 3 = 2 by omega)
        with h | h | h
      · exact tokenBytes_head47_rest_nil (.num n) hv b bs (by
          simpa [variantBytes, h] using hb) h47
      · have hb48 : b = 48 := by
          simp [variantBytes, h, hexBytes] at hb
          exact hb.1.symm
        subst hb48
        simp at h47
      · have hb48 : b = 48 := by
          simp [variantBytes, h, binBytes] at hb
          exact hb.1.symm
        subst hb48
        simp at h47
  | _ => exact tokenBytes_head47_rest_nil _ hv b bs hb h47

theorem scanToken_hexBytes (n : Nat) :
    scanToken (hexBytes n) = some (.num n, []) := by
  have hdmem : ∀ d ∈ genDigits 16 n, d < 16 :=
    genDigits_lt 16 n (by decide)
  have htake : ((genDigits 16 n).map
      (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).takeWhile
      (fun x => (hexVal x).isSome) =
      (genDigits 16 n).map
        (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) := by
    simpa using takeWhile_append_all (fun x => (hexVal x).isSome) _ []
      (by
        intro b hb
        simp only [List.mem_map] at hb
        obtain ⟨d, hdmem2, rfl⟩ := hb
        rw [hexVal_byte_ofNat d (hdmem d hdmem2)]
        rfl)
  have hval : digitsValue 16
      (((genDigits 16 n).map
        (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).map
        (fun x => (hexVal x).getD 0)) = n := by
    have hmap : ((genDigits 16 n).map
        (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).map
        (fun x => (hexVal x).getD 0) = genDigits 16 n := by
      rw [List.map_map]
      apply map_id_of_forall
      intro d hdmem2
      show (hexVal (UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).getD 0
        = d
      rw [hexVal_byte_ofNat d (hdmem d hdmem2)]
      rfl
    rw [hmap]
    exact genDigits_value 16 n (by decide)
  have hdigit0 : isDigitB (48 : UInt8) = true := by decide
  have hx : (((120 : UInt8) :: (genDigits 16 n).map
      (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).take 1 ==
      [120]) = true := by
    simp
  simp [hexBytes, scanToken, isAlphaB, hdigit0, hx, htake, hval]
  refine ⟨genDigits_ne_nil 16 n, ?_, by omega⟩
  rw [← List.map_map]
  exact hval

theorem scanToken_binBytes (n : Nat) :
    scanToken (binBytes n) = some (.num n, []) := by
  have hdmem : ∀ d ∈ genDigits 2 n, d < 2 :=
    genDigits_lt 2 n (by decide)
  have htake' : ((genDigits 2 n).map
      (fun d => 48 + UInt8.ofNat d)).takeWhile
      (fun x => (binVal x).isSome) =
      (genDigits 2 n).map (fun d => 48 + UInt8.ofNat d) := by
    simpa using takeWhile_append_all (fun x => (binVal x).isSome) _ []
      (by
        intro b hb
        simp only [List.mem_map] at hb
        obtain ⟨d, hdmem2, rfl⟩ := hb
        have hcases : d = 0 ∨ d = 1 := by
          have := hdmem d hdmem2
          omega
        rcases hcases with rfl | rfl <;> decide)
  have hval' : digitsValue 2
      (((genDigits 2 n).map (fun d => 48 + UInt8.ofNat d)).map
        (fun x => (binVal x).getD 0)) = n := by
    have hmap : ((genDigits 2 n).map
        (fun d => 48 + UInt8.ofNat d)).map
        (fun x => (binVal x).getD 0) = genDigits 2 n := by
      rw [List.map_map]
      apply map_id_of_forall
      intro d hdmem2
      show (binVal (48 + UInt8.ofNat d)).getD 0 = d
      have hcases : d = 0 ∨ d = 1 := by
        have := hdmem d hdmem2
        omega
      rcases hcases with rfl | rfl <;> decide
    rw [hmap]
    exact genDigits_value 2 n (by decide)
  have hdigit0 : isDigitB (48 : UInt8) = true := by decide
  have hb : (((98 : UInt8) :: (genDigits 2 n).map
      (fun d => 48 + UInt8.ofNat d)).take 1 == [98]) = true := by
    simp
  simp [binBytes, scanToken, isAlphaB, hdigit0, hb, htake', hval']
  refine ⟨genDigits_ne_nil 2 n, ?_, by omega⟩
  rw [← List.map_map]
  exact hval'

theorem lex_variantBytes (t : Token) (seed : Nat)
    (hv : validToken t = true) :
    lex (ofBytesList (variantBytes t seed)) = some [t] := by
  cases t with
  | ident s => exact lex_tokenBytes (.ident s) hv
  | num n =>
      rcases (show seed % 3 = 0 ∨ seed % 3 = 1 ∨ seed % 3 = 2 by omega)
        with h | h | h
      · have hvb : variantBytes (.num n) seed = tokenBytes (.num n) := by
          simp [variantBytes, h]
        rw [hvb]
        exact lex_tokenBytes (.num n) hv
      · unfold lex
        rw [byteList_ofBytesList]
        have hvb : variantBytes (.num n) seed = hexBytes n := by
          simp [variantBytes, h]
        rw [hvb]
        show lexListF ((120 :: (genDigits 16 n).map
            (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).length + 1)
          (48 :: 120 :: (genDigits 16 n).map
            (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))) =
          some [.num n]
        simp only [lexListF, show isWs (48 : UInt8) = false from by decide,
          show ((48 : UInt8) == 47) = false from by decide, ite_false]
        have hscan : scanToken (hexBytes n) = some (.num n, []) :=
          scanToken_hexBytes n
        simp [hexBytes] at hscan
        simp [hscan, lexListF]
      · unfold lex
        rw [byteList_ofBytesList]
        have hvb : variantBytes (.num n) seed = binBytes n := by
          simp [variantBytes, h]
        rw [hvb]
        show lexListF ((98 :: (genDigits 2 n).map
            (fun d => UInt8.ofNat (48 + d))).length + 1)
          (48 :: 98 :: (genDigits 2 n).map
            (fun d => UInt8.ofNat (48 + d))) = some [.num n]
        simp only [lexListF, show isWs (48 : UInt8) = false from by decide,
          show ((48 : UInt8) == 47) = false from by decide, ite_false]
        have hscan : scanToken (binBytes n) = some (.num n, []) :=
          scanToken_binBytes n
        simp [binBytes] at hscan
        simp [hscan, lexListF]
  | _ => exact lex_tokenBytes _ hv

theorem scanToken_variantBytes_space (t : Token) (seed : Nat)
    (hv : validToken t = true) (bs : List UInt8) :
    scanToken (variantBytes t seed ++ 32 :: bs) =
      some (t, 32 :: bs) := by
  cases t with
  | ident s => exact scanToken_tokenBytes_space (.ident s) hv bs
  | num n =>
      rcases (show seed % 3 = 0 ∨ seed % 3 = 1 ∨ seed % 3 = 2 by omega)
        with h | h | h
      · have hvb : variantBytes (.num n) seed = tokenBytes (.num n) := by
          simp [variantBytes, h]
        rw [hvb]
        exact scanToken_tokenBytes_space (.num n) hv bs
      · have hdmem : ∀ d ∈ genDigits 16 n, d < 16 :=
          genDigits_lt 16 n (by decide)
        have htake : ((genDigits 16 n).map
            (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) ++
            32 :: bs).takeWhile (fun x => (hexVal x).isSome) =
            (genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) := by
          rw [takeWhile_append_all (fun x => (hexVal x).isSome) _ _
            (by
              intro b hb
              simp only [List.mem_map] at hb
              obtain ⟨d, hdmem2, rfl⟩ := hb
              rw [hexVal_byte_ofNat d (hdmem d hdmem2)]
              rfl)]
          simp [show (hexVal (32 : UInt8)).isSome = false from by decide]
        have hval : digitsValue 16
            (((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).map
              (fun x => (hexVal x).getD 0)) = n := by
          have hmap : ((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).map
              (fun x => (hexVal x).getD 0) = genDigits 16 n := by
            rw [List.map_map]
            apply map_id_of_forall
            intro d hdmem2
            show (hexVal (UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).getD 0
              = d
            rw [hexVal_byte_ofNat d (hdmem d hdmem2)]
            rfl
          rw [hmap]
          exact genDigits_value 16 n (by decide)
        have hdigit0 : isDigitB (48 : UInt8) = true := by decide
        have hx : (((120 : UInt8) ::
            ((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) ++
              32 :: bs)).take 1 == [120]) = true := by
          simp
        have hvb : variantBytes (.num n) seed = hexBytes n := by
          simp [variantBytes, h]
        rw [hvb]
        have hdrop : ((120 : UInt8) :: ((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) ++
              32 :: bs)).drop
            (((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).length + 1) =
            32 :: bs := by
          simp only [List.drop]
          exact drop_append_length_left _ _
        simp [hexBytes, scanToken, isAlphaB, hdigit0, hx, htake, hval,
          hdrop]
        refine ⟨genDigits_ne_nil 16 n, ?_, ?_⟩
        · rw [← List.map_map]
          exact hval
        · simpa [List.length_map, Nat.add_comm] using hdrop
      · have hdmem : ∀ d ∈ genDigits 2 n, d < 2 :=
          genDigits_lt 2 n (by decide)
        have htake : ((genDigits 2 n).map
            (fun d => 48 + UInt8.ofNat d) ++ 32 :: bs).takeWhile
            (fun x => (binVal x).isSome) =
            (genDigits 2 n).map (fun d => 48 + UInt8.ofNat d) := by
          rw [takeWhile_append_all (fun x => (binVal x).isSome) _ _
            (by
              intro b hb
              simp only [List.mem_map] at hb
              obtain ⟨d, hdmem2, rfl⟩ := hb
              have hbin : binVal (48 + UInt8.ofNat d) = some d := by
                have hcases : d = 0 ∨ d = 1 := by
                  have := hdmem d hdmem2
                  omega
                rcases hcases with rfl | rfl <;> decide
              rw [hbin]
              rfl)]
          have h32 : (binVal (32 : UInt8)).isSome = false := by decide
          simp [h32]
        have hval : digitsValue 2
            (((genDigits 2 n).map (fun d => 48 + UInt8.ofNat d)).map
              (fun x => (binVal x).getD 0)) = n := by
          have hmap : ((genDigits 2 n).map
              (fun d => 48 + UInt8.ofNat d)).map
              (fun x => (binVal x).getD 0) = genDigits 2 n := by
            rw [List.map_map]
            apply map_id_of_forall
            intro d hdmem2
            show (binVal (48 + UInt8.ofNat d)).getD 0 = d
            have hbin : binVal (48 + UInt8.ofNat d) = some d := by
              have hcases : d = 0 ∨ d = 1 := by
                have := hdmem d hdmem2
                omega
              rcases hcases with rfl | rfl <;> decide
            rw [hbin]
            rfl
          rw [hmap]
          exact genDigits_value 2 n (by decide)
        have hdigit0 : isDigitB (48 : UInt8) = true := by decide
        have hb : (((98 : UInt8) ::
            ((genDigits 2 n).map (fun d => 48 + UInt8.ofNat d) ++
              32 :: bs)).take 1 == [98]) = true := by
          simp
        have hvb : variantBytes (.num n) seed = binBytes n := by
          simp [variantBytes, h]
        rw [hvb]
        have hdrop : ((98 : UInt8) :: ((genDigits 2 n).map
              (fun d => 48 + UInt8.ofNat d) ++ 32 :: bs)).drop
            (((genDigits 2 n).map (fun d => 48 + UInt8.ofNat d)).length + 1) =
            32 :: bs := by
          simp only [List.drop]
          exact drop_append_length_left _ _
        simp [binBytes, scanToken, isAlphaB, hdigit0, hb, htake, hval,
          hdrop]
        refine ⟨genDigits_ne_nil 2 n, ?_, ?_⟩
        · rw [← List.map_map]
          exact hval
        · simpa [List.length_map, Nat.add_comm] using hdrop
  | _ => exact scanToken_tokenBytes_space _ hv bs

theorem lex_pair_space_variant (t1 t2 : Token) (s1 s2 : Nat)
    (h1 : validToken t1 = true) (h2 : validToken t2 = true) :
    lex (ofBytesList
      (variantBytes t1 s1 ++ [32] ++ variantBytes t2 s2)) =
      some [t1, t2] := by
  unfold lex
  rw [byteList_ofBytesList]
  have hscan := scanToken_variantBytes_space t1 s1 h1 (variantBytes t2 s2)
  have hlex2 : lexListF (variantBytes t2 s2).length (variantBytes t2 s2) =
      some [t2] := by
    have hh := lex_variantBytes t2 s2 h2
    unfold lex at hh
    rwa [byteList_ofBytesList] at hh
  obtain ⟨b0, rest1, hL⟩ := variantBytes_ne_nil t1 h1 s1
  have hws : isWs b0 = false :=
    variantBytes_head_not_ws t1 h1 s1 b0 rest1 hL
  have hlen : (variantBytes t1 s1 ++ [32] ++ variantBytes t2 s2).length =
      (rest1 ++ variantBytes t2 s2).length + 2 := by
    rw [hL]
    simp only [List.length_append, List.length_cons, List.length_nil] <;>
      omega
  rw [hlen, hL]
  show lexListF ((rest1 ++ variantBytes t2 s2).length + 2)
      (b0 :: (rest1 ++ [32] ++ variantBytes t2 s2)) = some [t1, t2]
  rw [hL] at hscan
  have hscan' : scanToken (b0 :: (rest1 ++ 32 :: variantBytes t2 s2)) =
      some (t1, 32 :: variantBytes t2 s2) := hscan
  by_cases hb47 : (b0 == 47) = true
  · have hrest : rest1 = [] :=
      variantBytes_head47_rest_nil t1 h1 s1 b0 rest1 hL hb47
    subst hrest
    simp only [lexListF, hws, hb47, ite_true, ite_false,
      Bool.false_eq_true, List.nil_append, List.cons_append]
    have hscan'' : scanToken (b0 :: 32 :: variantBytes t2 s2) =
        some (t1, 32 :: variantBytes t2 s2) := hscan'
    rw [hscan'']
    show (t1 :: ·) <$> lexListF ((variantBytes t2 s2).length + 1)
        (32 :: variantBytes t2 s2) = some [t1, t2]
    simp only [lexListF, show isWs (32 : UInt8) = true from by decide,
      ite_true]
    simp [hlex2]
  · show lexListF (((rest1 ++ variantBytes t2 s2).length + 1) + 1)
      (b0 :: (rest1 ++ [32] ++ variantBytes t2 s2)) = some [t1, t2]
    simp only [lexListF, hws, hb47, ite_true, ite_false,
      Bool.false_eq_true, List.cons_append, List.append_assoc,
      List.nil_append]
    rw [hscan']
    dsimp only
    simp only [lexListF, show isWs (32 : UInt8) = true from by decide,
      ite_true]
    rw [lexListF_fuel_mono ((rest1 ++ variantBytes t2 s2).length)
      (variantBytes t2 s2).length (variantBytes t2 s2)
      (by simp [List.length_append]) (by simp [List.length_append])]
    simp [hlex2]

theorem lexListF_ws_skip (w : List UInt8) : ∀ (f : Nat) (bs : List UInt8),
    (∀ b ∈ w, isWs b = true) → w.length ≤ f →
    lexListF f (w ++ bs) = lexListF (f - w.length) bs := by
  induction w with
  | nil =>
      intro f bs _ _
      simp
  | cons b w ih =>
      intro f bs hw hf
      cases f with
      | zero =>
          simp only [List.length_cons] at hf
          omega
      | succ f =>
          have hb : isWs b = true := hw b (by simp)
          have hw' : ∀ x ∈ w, isWs x = true :=
            fun x hx => hw x (by simp [hx])
          have hf' : w.length ≤ f := by
            simp only [List.length_cons] at hf
            omega
          show lexListF (f + 1) (b :: (w ++ bs)) =
            lexListF (f + 1 - (w.length + 1)) bs
          simp only [lexListF, hb, ite_true]
          rw [ih f bs hw' hf']
          congr 1
          omega


theorem lexListF_lineComment (f : Nat) (bs : List UInt8) :
    lexListF (f + 3) (47 :: 47 :: 120 :: 10 :: bs) = lexListF f bs := by
  simp [lexListF, skipLineCommentF, isWs]

theorem lexListF_blockComment (f : Nat) (bs : List UInt8) :
    lexListF (f + 3) (47 :: 42 :: 120 :: 42 :: 47 :: bs) =
      lexListF f bs := by
  simp [lexListF, skipBlockCommentF, isWs]

theorem scanToken_prefix_variant (t1 : Token) (s1 : Nat)
    (hv : validToken t1 = true) (bs : List UInt8)
    (hhead : ∃ b bs', bs = b :: bs' ∧ elideSafe t1 s1 b = true) :
    scanToken (variantBytes t1 s1 ++ bs) = some (t1, bs) := by
  obtain ⟨b, bs', rfl, hb⟩ := hhead
  cases t1 with
  | ident s =>
      have hbword : isWordB b = false := by
        have h1 : elideSafe (.ident s) s1 b = true := hb
        simpa [elideSafe] using h1
      show scanToken (tokenBytes (.ident s) ++ b :: bs') =
        some (.ident s, b :: bs')
      have hv1 := hv
      simp only [validToken, Bool.and_eq_true, Bool.not_eq_true,
        List.isEmpty_iff] at hv1
      have hall : ∀ c ∈ s.toList, isWordB (UInt8.ofNat c.toNat) = true :=
        fun c hc => List.all_eq_true.mp hv1.1.1.2 c hc
      have h128 : ∀ c ∈ s.toList, c.toNat < 128 :=
        fun c hc => by simpa using List.all_eq_true.mp hv1.1.2 c hc
      have hne : s.toList ≠ [] := by
        intro hcon
        have h1 := hv1.1.1.1
        rw [hcon] at h1
        exact absurd h1 (by decide)
      obtain ⟨c, cs, hs⟩ := List.exists_cons_of_ne_nil hne
      have hL : tokenBytes (.ident s) =
          (UInt8.ofNat c.toNat) ::
            (cs.map (fun c => UInt8.ofNat c.toNat)) := by
        simp [tokenBytes, hs]
      have hword : ∀ b ∈ tokenBytes (.ident s), isWordB b = true := by
        intro b hb
        simp only [tokenBytes, List.mem_map] at hb
        obtain ⟨c', hc', rfl⟩ := hb
        exact hall c' hc'
      have htake : (tokenBytes (.ident s) ++ b :: bs').takeWhile
          isWordB = tokenBytes (.ident s) := by
        rw [takeWhile_append_all isWordB _ _ hword]
        simp [hbword]
      have hident : identOfBytes (tokenBytes (.ident s)) = s :=
        identOfBytes_tokenBytes s h128
      have hhead' : isAlphaB (UInt8.ofNat c.toNat) = true ∨
          ((UInt8.ofNat c.toNat) == 95) = true := by
        have hh := hv1.2
        rw [hs] at hh
        simpa using hh
      have hdrop : (tokenBytes (.ident s) ++ b :: bs').drop
          (tokenBytes (.ident s)).length = b :: bs' :=
        drop_append_length_left _ _
      rw [hL] at htake hident hdrop ⊢
      have htake' : ((UInt8.ofNat c.toNat) ::
          (cs.map (fun c => UInt8.ofNat c.toNat) ++ b :: bs')).takeWhile
          isWordB =
          (UInt8.ofNat c.toNat) :: (cs.map (fun c => UInt8.ofNat c.toNat)) :=
        htake
      have hdrop' : ((UInt8.ofNat c.toNat) ::
          (cs.map (fun c => UInt8.ofNat c.toNat) ++ b :: bs')).drop
          ((UInt8.ofNat c.toNat) ::
            (cs.map (fun c => UInt8.ofNat c.toNat))).length = b :: bs' :=
        hdrop
      by_cases ha : isAlphaB (UInt8.ofNat c.toNat) = true
      · simp [scanToken, ha, htake', hident, hdrop']
      · have h95 : ((UInt8.ofNat c.toNat) == 95) = true := by
          rcases hhead' with h | h
          · exact absurd h ha
          · exact h
        simp [scanToken, ha, h95, htake', hident, hdrop']
  | num n =>
      rcases (show s1 % 3 = 0 ∨ s1 % 3 = 1 ∨ s1 % 3 = 2 by omega)
        with h | h | h
      · have hbdigit : isDigitB b = false := by
          have h1 : (!(isDigitB b) && !(b == 120) && !(b == 98)) = true := by
            simpa [elideSafe, h] using hb
          simp only [Bool.and_eq_true] at h1
          simpa using h1.1.1
        have hb120 : (b == 120) = false := by
          have h1 : (!(isDigitB b) && !(b == 120) && !(b == 98)) = true := by
            simpa [elideSafe, h] using hb
          simp only [Bool.and_eq_true] at h1
          simpa using h1.1.2
        have hb98 : (b == 98) = false := by
          have h1 : (!(isDigitB b) && !(b == 120) && !(b == 98)) = true := by
            simpa [elideSafe, h] using hb
          simp only [Bool.and_eq_true] at h1
          simpa using h1.2
        have hvb : variantBytes (.num n) s1 = tokenBytes (.num n) := by
          simp [variantBytes, h]
        rw [hvb]
        obtain ⟨d0, ds, hd⟩ : ∃ d0 ds, genDigits 10 n = d0 :: ds := by
          cases hg : genDigits 10 n with
          | nil => exact absurd hg (genDigits_ne_nil 10 n)
          | cons d ds => exact ⟨d, ds, rfl⟩
        have hdmem : ∀ d ∈ genDigits 10 n, d < 10 :=
          genDigits_lt 10 n (by decide)
        have hbyte : ∀ d : Nat, d < 10 →
            (UInt8.ofNat (48 + d)).toNat = 48 + d :=
          fun d hd10 =>
            UInt8.toNat_ofNat.trans (Nat.mod_eq_of_lt (by omega))
        have hL : tokenBytes (.num n) =
            (UInt8.ofNat (48 + d0)) ::
              (ds.map (fun d => UInt8.ofNat (48 + d))) := by
          simp [tokenBytes, hd]
        have hd0 : d0 < 10 := hdmem d0 (by rw [hd]; simp)
        have hdigit0 : isDigitB (UInt8.ofNat (48 + d0)) = true := by
          simp only [isDigitB, hbyte d0 hd0, Bool.and_eq_true,
            decide_eq_true_eq]
          omega
        have hallb : ∀ b ∈ tokenBytes (.num n), isDigitB b = true := by
          intro b hb
          simp only [tokenBytes, List.mem_map] at hb
          obtain ⟨d, hdmem2, rfl⟩ := hb
          have hd10 : d < 10 := hdmem d hdmem2
          simp only [isDigitB, hbyte d hd10, Bool.and_eq_true,
            decide_eq_true_eq]
          omega
        have htake : (tokenBytes (.num n) ++ b :: bs').takeWhile
            isDigitB = tokenBytes (.num n) := by
          rw [takeWhile_append_all isDigitB _ _ hallb]
          simp [hbdigit]
        have hval : digitsValue 10
            ((tokenBytes (.num n)).map (fun x => x.toNat - 48)) = n := by
          have hmap : (tokenBytes (.num n)).map
              (fun x => x.toNat - 48) = genDigits 10 n := by
            have h1 : (tokenBytes (.num n)).map (fun x => x.toNat - 48) =
                (genDigits 10 n).map
                  ((fun x => x.toNat - 48) ∘
                    (fun d => UInt8.ofNat (48 + d))) := by
              simp [tokenBytes, List.map_map]
            rw [h1]
            apply map_id_of_forall
            intro d hdmem2
            show (UInt8.ofNat (48 + d)).toNat - 48 = d
            rw [hbyte d (hdmem d hdmem2)]
            omega
          rw [hmap]
          exact genDigits_value 10 n (by decide)
        have hne120 : ((ds.map (fun d => UInt8.ofNat (48 + d)) ++
            b :: bs').take 1 == [120]) = false := by
          cases ds with
          | nil => simp [hb120]
          | cons d1 ds' =>
              have hd1 : d1 < 10 := by
                have hmem : d1 ∈ genDigits 10 n := by
                  rw [hd]
                  exact List.mem_cons_of_mem d0 (by simp)
                exact hdmem d1 hmem
              have hne : (UInt8.ofNat (48 + d1)) ≠ 120 := by
                intro he
                have h2 := congrArg UInt8.toNat he
                simp only [hbyte d1 hd1] at h2
                simp at h2
                omega
              have hbeq : ((UInt8.ofNat (48 + d1)) == 120) = false :=
                Bool.eq_false_iff.mpr (fun hh => hne (beq_iff_eq.mp hh))
              show (((UInt8.ofNat (48 + d1)) == 120) && true) = false
              simp [hbeq]
              intro heq
              have h2 := congrArg UInt8.toNat heq
              simp [UInt8.toNat_add, UInt8.toNat_ofNat] at h2
              omega
        have hne98 : ((ds.map (fun d => UInt8.ofNat (48 + d)) ++
            b :: bs').take 1 == [98]) = false := by
          cases ds with
          | nil => simp [hb98]
          | cons d1 ds' =>
              have hd1 : d1 < 10 := by
                have hmem : d1 ∈ genDigits 10 n := by
                  rw [hd]
                  exact List.mem_cons_of_mem d0 (by simp)
                exact hdmem d1 hmem
              have hne : (UInt8.ofNat (48 + d1)) ≠ 98 := by
                intro he
                have h2 := congrArg UInt8.toNat he
                simp only [hbyte d1 hd1] at h2
                simp at h2
                omega
              have hbeq : ((UInt8.ofNat (48 + d1)) == 98) = false :=
                Bool.eq_false_iff.mpr (fun hh => hne (beq_iff_eq.mp hh))
              show (((UInt8.ofNat (48 + d1)) == 98) && true) = false
              simp [hbeq]
              intro heq
              have h2 := congrArg UInt8.toNat heq
              simp [UInt8.toNat_add, UInt8.toNat_ofNat] at h2
              omega
        have halpha0 : isAlphaB (UInt8.ofNat (48 + d0)) = false := by
          simp only [isAlphaB, hbyte d0 hd0, Bool.or_eq_false_iff,
            Bool.and_eq_false_iff]
          refine ⟨Or.inl ?_, Or.inl ?_⟩ <;> simp <;> omega
        have hne95 : (UInt8.ofNat (48 + d0)) ≠ 95 := by
          intro he
          have h2 := congrArg UInt8.toNat he
          simp [hbyte d0 hd0] at h2
          omega
        have h95 : ((UInt8.ofNat (48 + d0)) == 95) = false := by
          simp only [beq_iff_eq, Bool.eq_false_iff, hne95,
            not_false_eq_true]
          intro heqBool
          have heq : (UInt8.ofNat (48 + d0)) = 95 := beq_iff_eq.mp heqBool
          have h2 := congrArg UInt8.toNat heq
          simp [UInt8.toNat_add, UInt8.toNat_ofNat] at h2
          omega
        have hdrop : (tokenBytes (.num n) ++ b :: bs').drop
            (tokenBytes (.num n)).length = b :: bs' :=
          drop_append_length_left _ _
        rw [hL] at htake hval hdrop ⊢
        have htake' : ((UInt8.ofNat (48 + d0)) ::
            ((ds.map (fun d => UInt8.ofNat (48 + d))) ++ b :: bs')).takeWhile
            isDigitB =
            (UInt8.ofNat (48 + d0)) ::
              (ds.map (fun d => UInt8.ofNat (48 + d))) :=
          htake
        have hdrop' : ((UInt8.ofNat (48 + d0)) ::
            ((ds.map (fun d => UInt8.ofNat (48 + d))) ++ b :: bs')).drop
            ((UInt8.ofNat (48 + d0)) ::
              (ds.map (fun d => UInt8.ofNat (48 + d)))).length =
            b :: bs' :=
          hdrop
        simp only [List.cons_append, scanToken, halpha0, h95, hdigit0,
          hne120, hne98, htake', hval, hdrop', Bool.false_or,
          Bool.false_eq_true, ite_true, ite_false]
      · have hbhex : (hexVal b).isSome = false := by
          have h1 : (hexVal b).isNone = true := by
            simpa [elideSafe, h] using hb
          cases h2 : hexVal b with
          | none => rfl
          | some v => simp [h2] at h1
        have hdmem : ∀ d ∈ genDigits 16 n, d < 16 :=
          genDigits_lt 16 n (by decide)
        have htake : ((genDigits 16 n).map
            (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) ++
            b :: bs').takeWhile (fun x => (hexVal x).isSome) =
            (genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) := by
          rw [takeWhile_append_all (fun x => (hexVal x).isSome) _ _
            (by
              intro b hb
              simp only [List.mem_map] at hb
              obtain ⟨d, hdmem2, rfl⟩ := hb
              rw [hexVal_byte_ofNat d (hdmem d hdmem2)]
              rfl)]
          simp [hbhex]
        have hval : digitsValue 16
            (((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).map
              (fun x => (hexVal x).getD 0)) = n := by
          have hmap : ((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).map
              (fun x => (hexVal x).getD 0) = genDigits 16 n := by
            rw [List.map_map]
            apply map_id_of_forall
            intro d hdmem2
            show (hexVal (UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).getD 0
              = d
            rw [hexVal_byte_ofNat d (hdmem d hdmem2)]
            rfl
          rw [hmap]
          exact genDigits_value 16 n (by decide)
        have hdigit0 : isDigitB (48 : UInt8) = true := by decide
        have hx : (((120 : UInt8) ::
            ((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) ++
              b :: bs')).take 1 == [120]) = true := by
          simp
        have hvb : variantBytes (.num n) s1 = hexBytes n := by
          simp [variantBytes, h]
        rw [hvb]
        have hdrop : ((120 : UInt8) :: ((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) ++
              b :: bs')).drop
            (((genDigits 16 n).map
              (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).length + 1) =
            b :: bs' := by
          simp only [List.drop]
          exact drop_append_length_left _ _
        simp [hexBytes, scanToken, isAlphaB, hdigit0, hx, htake, hval,
          hdrop]
        refine ⟨genDigits_ne_nil 16 n, ?_, ?_⟩
        · rw [← List.map_map]
          exact hval
        · simpa [List.length_map, Nat.add_comm] using hdrop
      · have hbbin : (binVal b).isSome = false := by
          have h1 : (binVal b).isNone = true := by
            simpa [elideSafe, h] using hb
          cases h2 : binVal b with
          | none => rfl
          | some v => simp [h2] at h1
        have hdmem : ∀ d ∈ genDigits 2 n, d < 2 :=
          genDigits_lt 2 n (by decide)
        have htake : ((genDigits 2 n).map
            (fun d => 48 + UInt8.ofNat d) ++ b :: bs').takeWhile
            (fun x => (binVal x).isSome) =
            (genDigits 2 n).map (fun d => 48 + UInt8.ofNat d) := by
          rw [takeWhile_append_all (fun x => (binVal x).isSome) _ _
            (by
              intro b hb
              simp only [List.mem_map] at hb
              obtain ⟨d, hdmem2, rfl⟩ := hb
              have hbin : binVal (48 + UInt8.ofNat d) = some d := by
                have hcases : d = 0 ∨ d = 1 := by
                  have := hdmem d hdmem2
                  omega
                rcases hcases with rfl | rfl <;> decide
              rw [hbin]
              rfl)]
          have h32 : (binVal b).isSome = false := hbbin
          simp [h32]
        have hval : digitsValue 2
            (((genDigits 2 n).map (fun d => 48 + UInt8.ofNat d)).map
              (fun x => (binVal x).getD 0)) = n := by
          have hmap : ((genDigits 2 n).map
              (fun d => 48 + UInt8.ofNat d)).map
              (fun x => (binVal x).getD 0) = genDigits 2 n := by
            rw [List.map_map]
            apply map_id_of_forall
            intro d hdmem2
            show (binVal (48 + UInt8.ofNat d)).getD 0 = d
            have hbin : binVal (48 + UInt8.ofNat d) = some d := by
              have hcases : d = 0 ∨ d = 1 := by
                have := hdmem d hdmem2
                omega
              rcases hcases with rfl | rfl <;> decide
            rw [hbin]
            rfl
          rw [hmap]
          exact genDigits_value 2 n (by decide)
        have hdigit0 : isDigitB (48 : UInt8) = true := by decide
        have hb : (((98 : UInt8) ::
            ((genDigits 2 n).map (fun d => 48 + UInt8.ofNat d) ++
              b :: bs')).take 1 == [98]) = true := by
          simp
        have hvb : variantBytes (.num n) s1 = binBytes n := by
          simp [variantBytes, h]
        rw [hvb]
        have hdrop : ((98 : UInt8) :: ((genDigits 2 n).map
              (fun d => 48 + UInt8.ofNat d) ++ b :: bs')).drop
            (((genDigits 2 n).map (fun d => 48 + UInt8.ofNat d)).length + 1) =
            b :: bs' := by
          simp only [List.drop]
          exact drop_append_length_left _ _
        simp [binBytes, scanToken, isAlphaB, hdigit0, hb, htake, hval,
          hdrop]
        refine ⟨genDigits_ne_nil 2 n, ?_, ?_⟩
        · rw [← List.map_map]
          exact hval
        · simpa [List.length_map, Nat.add_comm] using hdrop
  | _ =>
      cases bs' <;>
        simp only [variantBytes, tokenBytes, List.cons_append] <;>
        simp_all [scanToken, elideSafe, isAlphaB, isDigitB] <;>
        split <;> simp_all


theorem lexListF_sep_skip (f : Nat) (bs : List UInt8)
    (w1 c w2 : List UInt8)
    (hw1 : ∀ b ∈ w1, isWs b = true) (hw2 : ∀ b ∈ w2, isWs b = true)
    (hc : c = [] ∨ c = [47, 47, 120, 10] ∨ c = [47, 42, 120, 42, 47])
    (hf : w1.length + w2.length + (if c = [] then 0 else 3) ≤ f) :
    lexListF f (w1 ++ c ++ w2 ++ bs) =
      lexListF (f - (w1.length + w2.length + (if c = [] then 0 else 3))) bs := by
  rcases hc with rfl | rfl | rfl
  · simp at hf ⊢
    rw [lexListF_ws_skip w1 f (w2 ++ bs) hw1 (by omega),
      lexListF_ws_skip w2 (f - w1.length) bs hw2 (by omega)]
    congr 1
    omega
  · simp at hf
    have hne : ¬ ([47, 47, 120, 10] : List UInt8) = [] := by decide
    simp only [List.append_assoc, List.cons_append, List.nil_append, hne,
      if_false]
    rw [lexListF_ws_skip w1 f (47 :: 47 :: 120 :: 10 :: (w2 ++ bs)) hw1 (by omega)]
    rw [show f - w1.length = (f - w1.length - 3) + 3 from by omega]
    rw [lexListF_lineComment]
    rw [lexListF_ws_skip w2 (f - w1.length - 3) bs hw2 (by omega)]
    congr 1
    omega
  · simp at hf
    have hne : ¬ ([47, 42, 120, 42, 47] : List UInt8) = [] := by decide
    simp only [List.append_assoc, List.cons_append, List.nil_append, hne,
      if_false]
    rw [lexListF_ws_skip w1 f (47 :: 42 :: 120 :: 42 :: 47 :: (w2 ++ bs)) hw1 (by omega)]
    rw [show f - w1.length = (f - w1.length - 3) + 3 from by omega]
    rw [lexListF_blockComment]
    rw [lexListF_ws_skip w2 (f - w1.length - 3) bs hw2 (by omega)]
    congr 1
    omega

theorem lexListF_cons47_scan {f : Nat} {bs : List UInt8} {t : Token}
    (hhead : ∀ r, bs ≠ 47 :: r) (hhead2 : ∀ r, bs ≠ 42 :: r)
    (hscan : scanToken (47 :: bs) = some (t, bs)) :
    lexListF (f + 1) (47 :: bs) = (t :: ·) <$> lexListF f bs := by
  have hws47 : isWs (47 : UInt8) = false := by decide
  cases bs with
  | nil => simp [lexListF, hscan, hws47]
  | cons b bs' =>
      have hb47 : b ≠ 47 := fun h => hhead bs' (by rw [h])
      have hb42 : b ≠ 42 := fun h => hhead2 bs' (by rw [h])
      simp [lexListF, hscan, hws47, hb47, hb42]

theorem variantBytes_eq_cons47_slash (t : Token) (hv : validToken t = true)
    (seed : Nat) {b : UInt8} {bs : List UInt8}
    (h : variantBytes t seed = b :: bs) (h47 : b = 47) : t = Token.slash := by
  cases t with
  | ident s =>
      have hv1 := hv
      simp only [validToken, Bool.and_eq_true, Bool.not_eq_true,
        List.isEmpty_iff] at hv1
      have hall : ∀ c ∈ s.toList, isWordB (UInt8.ofNat c.toNat) = true :=
        fun c hc => List.all_eq_true.mp hv1.1.1.2 c hc
      have hne : s.toList ≠ [] := by
        intro hcon
        have h1 := hv1.1.1.1
        rw [hcon] at h1
        exact absurd h1 (by decide)
      obtain ⟨c, cs, hs⟩ := List.exists_cons_of_ne_nil hne
      have hb_eq : b = UInt8.ofNat c.toNat := by
        simp [variantBytes, tokenBytes, hs] at h
        exact h.1.symm
      have hword := hall c (by rw [hs]; simp)
      rw [← hb_eq, h47] at hword
      exact absurd hword (by decide)
  | num n =>
      rcases (show seed % 3 = 0 ∨ seed % 3 = 1 ∨ seed % 3 = 2 by omega)
        with hh | hh | hh
      · obtain ⟨d0, ds, hd⟩ : ∃ d0 ds, genDigits 10 n = d0 :: ds := by
          cases hg : genDigits 10 n with
          | nil => exact absurd hg (genDigits_ne_nil 10 n)
          | cons d ds => exact ⟨d, ds, rfl⟩
        have hd0 : d0 < 10 := genDigits_lt 10 n (by decide) d0 (by rw [hd]; simp)
        have hb_eq : b = 48 + UInt8.ofNat d0 := by
          simp [variantBytes, hh, tokenBytes, hd] at h
          exact h.1.symm
        rw [h47] at hb_eq
        have hbyte : ((48 : UInt8) + UInt8.ofNat d0).toNat = 48 + d0 := by
          simp [UInt8.toNat_add, UInt8.toNat_ofNat]
          omega
        have h2 : (47 : UInt8).toNat = ((48 : UInt8) + UInt8.ofNat d0).toNat := by
          rw [hb_eq]
        rw [hbyte] at h2
        simp at h2
        omega
      · simp [variantBytes, hh, hexBytes] at h
        obtain ⟨rfl, -⟩ := h
        simp at h47
      · simp [variantBytes, hh, binBytes] at h
        obtain ⟨rfl, -⟩ := h
        simp at h47
  | slash => rfl
  | _ =>
      all_goals simp [variantBytes, tokenBytes] at h
      all_goals (
        obtain ⟨rfl, -⟩ := h
        simp at h47)

theorem lex_joinBytes_aux : ∀ (ts : List Token) (seed f : Nat),
    (∀ t ∈ ts, validToken t = true) → (joinBytes ts seed).length ≤ f →
    lexListF f (joinBytes ts seed) = some ts := by
  intro ts
  induction ts with
  | nil =>
      intro seed f _ _
      simp [joinBytes, lexListF]
  | cons t1 ts ih =>
      intro seed f hv hf
      cases ts with
      | nil =>
          have hh := lex_variantBytes t1 seed (hv t1 (by simp))
          unfold lex at hh
          rw [byteList_ofBytesList] at hh
          have hform : joinBytes [t1] seed = variantBytes t1 seed := rfl
          rw [hform] at hf ⊢
          rw [lexListF_fuel_mono f (variantBytes t1 seed).length _
            (by omega) hf]
          exact hh
      | cons t2 rest =>
          have hv1 : validToken t1 = true := hv t1 (by simp)
          have hv2 : ∀ t ∈ t2 :: rest, validToken t = true :=
            fun t ht => hv t (List.mem_cons_of_mem t1 ht)
          have hform : joinBytes (t1 :: t2 :: rest) seed =
              variantBytes t1 seed ++ sepBytes t1 t2 seed (seed + 1) seed ++
                joinBytes (t2 :: rest) (seed + 1) := by
            simp [joinBytes]
          obtain ⟨b0, rest1, hL⟩ := variantBytes_ne_nil t1 hv1 seed
          have hws : isWs b0 = false :=
            variantBytes_head_not_ws t1 hv1 seed b0 rest1 hL
          have hlenV1 : 1 ≤ (variantBytes t1 seed).length := by
            rw [hL]
            simp
          have hhead : ∃ b bs', (sepBytes t1 t2 seed (seed + 1) seed ++
                joinBytes (t2 :: rest) (seed + 1)) = b :: bs' ∧
              elideSafe t1 seed b = true := by
            obtain ⟨b2, bs2, hb2⟩ := variantBytes_ne_nil t2 (hv2 t2 (by simp)) (seed + 1)
            obtain ⟨y, ys, hy⟩ : ∃ y ys, (sepBytes t1 t2 seed (seed + 1) seed ++
                joinBytes (t2 :: rest) (seed + 1)) = y :: ys := by
              apply List.exists_cons_of_ne_nil
              intro hnil
              cases rest with
              | nil =>
                  simp [joinBytes, hb2] at hnil
              | cons t3 rest2 =>
                  simp [joinBytes, hb2] at hnil
            refine ⟨y, ys, hy, ?_⟩
            by_cases hSpace : elideOk t1 t2 seed (seed + 1) &&
                !(t1 == .slash && seed % 5 == 0) <;>
            by_cases hCom : seed % 5 == 0 <;>
            by_cases hWs : seed % 7 == 0 <;>
            by_cases hc2 : seed % 2 == 0 <;>
            cases rest <;>
            simp only [sepBytes, hSpace, ite_true, ite_false, reduceCtorEq] at hy <;>
            simp only [joinBytes, hb2, hCom, hWs, hc2, ite_true, ite_false,
              reduceCtorEq, List.cons_append, List.nil_append,
              List.append_assoc] at hy <;>
            (try simp only [List.cons.injEq] at hy) <;>
            obtain ⟨rfl, -⟩ := hy <;>
            by_cases hEl : elideOk t1 t2 seed (seed + 1) = true <;>
            cases t1 <;> simp only [elideSafe] <;> (try split) <;>
              (try split) <;> (try decide) <;>
                (try simp_all [elideOk, hb2, elideSafe, isWordB])
          have hscan : scanToken (variantBytes t1 seed ++
              (sepBytes t1 t2 seed (seed + 1) seed ++
                joinBytes (t2 :: rest) (seed + 1))) =
              some (t1, sepBytes t1 t2 seed (seed + 1) seed ++
                joinBytes (t2 :: rest) (seed + 1)) :=
            scanToken_prefix_variant t1 seed hv1 _ hhead
          rw [hL] at hscan
          have hscan' : scanToken (b0 :: (rest1 ++
                (sepBytes t1 t2 seed (seed + 1) seed ++
                  joinBytes (t2 :: rest) (seed + 1)))) =
              some (t1, sepBytes t1 t2 seed (seed + 1) seed ++
                joinBytes (t2 :: rest) (seed + 1)) := hscan
          cases f with
          | zero =>
              rw [hform, hL] at hf
              simp at hf
          | succ F =>
              rw [hform, hL] at hf
              have hlenRest1 : rest1.length + 1 =
                  (variantBytes t1 seed).length := by
                rw [hL]
                simp
              have hw1 : ∀ b ∈ (if elideOk t1 t2 seed (seed + 1) &&
                    !(t1 == .slash && seed % 5 == 0) then [] else [32]),
                  isWs b = true := by
                intro b hb
                by_cases hSpace : (elideOk t1 t2 seed (seed + 1) &&
                    !(t1 == .slash && seed % 5 == 0)) = true
                · rw [ite_eq_left hSpace] at hb
                  simp at hb
                · rw [ite_eq_right hSpace] at hb
                  have hb32 : b = 32 := by simpa using hb
                  subst hb32
                  decide
              have hw2 : ∀ b ∈ (if seed % 7 == 0 then
                    (if seed % 2 == 0 then [13, 10] else [9]) else []),
                  isWs b = true := by
                intro b hb
                by_cases hWs : (seed % 7 == 0) = true
                · rw [ite_eq_left hWs] at hb
                  by_cases hc2 : (seed % 2 == 0) = true
                  · rw [ite_eq_left hc2] at hb
                    have hb1310 : b = 13 ∨ b = 10 := by simpa using hb
                    rcases hb1310 with rfl | rfl <;> decide
                  · rw [ite_eq_right hc2] at hb
                    have hb9 : b = 9 := by simpa using hb
                    subst hb9
                    decide
                · rw [ite_eq_right hWs] at hb
                  simp at hb
              have hcForm : (if seed % 5 == 0 then
                    (if seed % 2 == 0 then ([47, 42, 120, 42, 47] : List UInt8)
                     else ([47, 47, 120, 10] : List UInt8)) else []) = ([] : List UInt8) ∨
                  (if seed % 5 == 0 then
                    (if seed % 2 == 0 then ([47, 42, 120, 42, 47] : List UInt8)
                     else ([47, 47, 120, 10] : List UInt8)) else []) = ([47, 47, 120, 10] : List UInt8) ∨
                  (if seed % 5 == 0 then
                    (if seed % 2 == 0 then ([47, 42, 120, 42, 47] : List UInt8)
                     else ([47, 47, 120, 10] : List UInt8)) else []) =
                    ([47, 42, 120, 42, 47] : List UInt8) := by
                by_cases h5 : seed % 5 == 0 <;>
                by_cases hc2 : seed % 2 == 0 <;> simp [h5, hc2]
              have hfSep : (if elideOk t1 t2 seed (seed + 1) &&
                    !(t1 == .slash && seed % 5 == 0) then ([] : List UInt8) else ([32] : List UInt8)).length +
                  (if seed % 7 == 0 then
                    (if seed % 2 == 0 then ([13, 10] : List UInt8) else ([9] : List UInt8)) else []).length +
                  (if (if seed % 5 == 0 then
                    (if seed % 2 == 0 then ([47, 42, 120, 42, 47] : List UInt8)
                     else ([47, 47, 120, 10] : List UInt8)) else []) = [] then 0 else 3) ≤
                  F := by
                by_cases h5 : seed % 5 == 0 <;>
                by_cases hc2 : seed % 2 == 0 <;>
                by_cases hSpace : elideOk t1 t2 seed (seed + 1) &&
                    !(t1 == .slash && seed % 5 == 0) <;>
                by_cases hWs : seed % 7 == 0 <;>
                simp [sepBytes, hSpace, h5, hc2, hWs] at hf ⊢ <;> omega
              have hjoinlen : (joinBytes (t2 :: rest) (seed + 1)).length ≤
                  F - ((if elideOk t1 t2 seed (seed + 1) &&
                    !(t1 == .slash && seed % 5 == 0) then ([] : List UInt8) else ([32] : List UInt8)).length +
                  (if seed % 7 == 0 then
                    (if seed % 2 == 0 then ([13, 10] : List UInt8) else ([9] : List UInt8)) else []).length +
                  (if (if seed % 5 == 0 then
                    (if seed % 2 == 0 then ([47, 42, 120, 42, 47] : List UInt8)
                     else ([47, 47, 120, 10] : List UInt8)) else []) = [] then 0 else 3)) := by
                by_cases h5 : seed % 5 == 0 <;>
                by_cases hc2 : seed % 2 == 0 <;>
                by_cases hSpace : elideOk t1 t2 seed (seed + 1) &&
                    !(t1 == .slash && seed % 5 == 0) <;>
                by_cases hWs : seed % 7 == 0 <;>
                simp [sepBytes, hSpace, h5, hc2, hWs] at hf ⊢ <;> omega
              have hskip : lexListF F (sepBytes t1 t2 seed (seed + 1) seed ++
                    joinBytes (t2 :: rest) (seed + 1)) =
                  lexListF (F - ((if elideOk t1 t2 seed (seed + 1) &&
                      !(t1 == .slash && seed % 5 == 0) then ([] : List UInt8) else ([32] : List UInt8)).length +
                    (if seed % 7 == 0 then
                      (if seed % 2 == 0 then ([13, 10] : List UInt8) else ([9] : List UInt8)) else []).length +
                    (if (if seed % 5 == 0 then
                      (if seed % 2 == 0 then ([47, 42, 120, 42, 47] : List UInt8)
                       else ([47, 47, 120, 10] : List UInt8)) else []) = [] then 0 else 3)))
                    (joinBytes (t2 :: rest) (seed + 1)) := by
                have hsepForm : sepBytes t1 t2 seed (seed + 1) seed =
                    (if elideOk t1 t2 seed (seed + 1) &&
                      !(t1 == .slash && seed % 5 == 0) then ([] : List UInt8) else ([32] : List UInt8)) ++
                    ((if seed % 5 == 0 then
                      (if seed % 2 == 0 then ([47, 42, 120, 42, 47] : List UInt8)
                       else ([47, 47, 120, 10] : List UInt8)) else []) ++
                    (if seed % 7 == 0 then
                      (if seed % 2 == 0 then ([13, 10] : List UInt8) else ([9] : List UInt8)) else [])) := by
                  simp [sepBytes, List.append_assoc]
                rw [hsepForm]
                simp only [← List.append_assoc] at ⊢
                exact lexListF_sep_skip F _ _ _ _ hw1 hw2 hcForm hfSep
              have hih := ih (seed + 1)
                (F - ((if elideOk t1 t2 seed (seed + 1) &&
                  !(t1 == .slash && seed % 5 == 0) then ([] : List UInt8) else ([32] : List UInt8)).length +
                (if seed % 7 == 0 then
                  (if seed % 2 == 0 then ([13, 10] : List UInt8) else ([9] : List UInt8)) else []).length +
                (if (if seed % 5 == 0 then
                  (if seed % 2 == 0 then ([47, 42, 120, 42, 47] : List UInt8)
                   else ([47, 47, 120, 10] : List UInt8)) else []) = [] then 0 else 3)))
                hv2 hjoinlen
              rw [hform, hL] at ⊢
              rw [List.append_assoc]
              show lexListF (F + 1) (b0 :: (rest1 ++
                  (sepBytes t1 t2 seed (seed + 1) seed ++
                    joinBytes (t2 :: rest) (seed + 1)))) =
                some (t1 :: t2 :: rest)
              by_cases hb47 : (b0 == 47) = true
              · have hrest1 : rest1 = [] :=
                  variantBytes_head47_rest_nil t1 hv1 seed b0 rest1 hL hb47
                subst hrest1
                have hb47' : b0 = 47 := beq_iff_eq.mp hb47
                subst hb47'
                cases t1 with
                | slash =>
                    simp only [List.nil_append] at ⊢
                    obtain ⟨b2, bs2, hb2v⟩ :=
                      variantBytes_ne_nil t2 (hv2 t2 (by simp)) (seed + 1)
                    obtain ⟨b, bs', hbform, -⟩ := hhead
                    have hbne : b ≠ 47 ∧ b ≠ 42 := by
                      by_cases hSpace : elideOk Token.slash t2 seed (seed + 1) &&
                          !(Token.slash == Token.slash && seed % 5 == 0)
                      · have hEl : elideOk Token.slash t2 seed (seed + 1) = true := by
                          have h := hSpace
                          simp only [Bool.and_eq_true] at h
                          exact h.1
                        have hComF : ¬(seed % 5 == 0) = true := by
                          intro h5
                          have h := hSpace
                          simp only [Bool.and_eq_true] at h
                          simp [h5] at h
                        by_cases hWs : seed % 7 == 0
                        · by_cases hc2 : seed % 2 == 0 <;>
                          cases rest <;>
                          simp only [sepBytes, hSpace, hWs, hc2,
                            ite_true, ite_false, reduceCtorEq, List.cons_append,
                            List.nil_append, List.append_assoc] at hbform <;>
                          simp only [hComF, ite_true, ite_false, reduceCtorEq,
                            Bool.false_eq_true, List.cons_append, List.nil_append,
                            List.append_assoc] at hbform <;>
                          simp only [joinBytes, hb2v, hComF, hWs, hc2, ite_true,
                            ite_false, reduceCtorEq, List.cons_append,
                            List.nil_append, List.append_assoc] at hbform <;>
                          (try simp only [List.cons.injEq] at hbform) <;>
                          obtain ⟨rfl, -⟩ := hbform <;>
                          decide
                        · have hEl2 : (!(b2 == 47) && !(b2 == 42)) = true := by
                            simpa [elideOk, hb2v] using hEl
                          have e1 : b2 ≠ 47 := by
                            have h := hEl2
                            simp only [Bool.and_eq_true] at h
                            simpa using h.1
                          have e2 : b2 ≠ 42 := by
                            have h := hEl2
                            simp only [Bool.and_eq_true] at h
                            simpa using h.2
                          cases rest <;>
                          simp only [sepBytes, hSpace, hWs, ite_true,
                            ite_false, reduceCtorEq, List.cons_append,
                            List.nil_append, List.append_assoc] at hbform <;>
                          simp only [hComF, ite_true, ite_false, reduceCtorEq,
                            Bool.false_eq_true, List.cons_append, List.nil_append,
                            List.append_assoc] at hbform <;>
                          simp only [joinBytes, hb2v, hComF, hWs, ite_true,
                            ite_false, reduceCtorEq, List.cons_append,
                            List.nil_append, List.append_assoc] at hbform <;>
                          (try simp only [List.cons.injEq] at hbform) <;>
                          obtain ⟨rfl, -⟩ := hbform <;>
                          exact ⟨e1, e2⟩
                      · cases rest <;>
                        simp only [sepBytes, hSpace, ite_true, ite_false,
                          reduceCtorEq, List.cons_append, List.nil_append,
                          List.append_assoc] at hbform <;>
                        simp only [joinBytes, hb2v, ite_true, ite_false,
                          reduceCtorEq, List.cons_append, List.nil_append,
                          List.append_assoc] at hbform <;>
                        (try simp only [List.cons.injEq] at hbform) <;>
                        obtain ⟨rfl, -⟩ := hbform <;>
                        decide
                    have h47ne : ∀ r, (sepBytes Token.slash t2 seed (seed + 1) seed ++
                        joinBytes (t2 :: rest) (seed + 1)) ≠ 47 :: r := by
                      intro r hr
                      rw [hbform] at hr
                      simp only [List.cons.injEq] at hr
                      exact hbne.1 hr.1
                    have h42ne : ∀ r, (sepBytes Token.slash t2 seed (seed + 1) seed ++
                        joinBytes (t2 :: rest) (seed + 1)) ≠ 42 :: r := by
                      intro r hr
                      rw [hbform] at hr
                      simp only [List.cons.injEq] at hr
                      exact hbne.2 hr.1
                    rw [lexListF_cons47_scan h47ne h42ne hscan', hskip, hih]
                    rfl
                | _ =>
                    all_goals (
                      have ht := variantBytes_eq_cons47_slash _ hv1 seed hL rfl
                      simp at ht)
              · have hb47f : (b0 == 47) = false := by
                  cases hbv : (b0 == 47) with
                  | false => rfl
                  | true => exact absurd hbv hb47
                simp only [lexListF, hws, hb47f, ite_true, ite_false,
                  Bool.false_eq_true, List.cons_append]
                rw [hscan']
                dsimp only
                rw [hskip, hih]
                rfl
theorem lex_renderTokensJoin (ts : List Token) (seed : Nat)
    (hv : ∀ t ∈ ts, validToken t = true) :
    lex (ofBytesList (joinBytes ts seed)) = some ts := by
  unfold lex
  rw [byteList_ofBytesList]
  exact lex_joinBytes_aux ts seed _ hv (by omega)

/-- Token-pair table, safety direction: when the renderer elides
    the separator space, the concatenated variant spellings already
    lex back to exactly the pair. -/
theorem lex_pair_of_elideOk (t1 t2 : Token) (s1 s2 : Nat)
    (hv1 : validToken t1 = true) (hv2 : validToken t2 = true)
    (hel : elideOk t1 t2 s1 s2 = true) :
    lex (ofBytesList (variantBytes t1 s1 ++ variantBytes t2 s2)) =
      some [t1, t2] := by
  obtain ⟨b1, bs1, hb1⟩ := variantBytes_ne_nil t1 hv1 s1
  obtain ⟨b2, bs2, hb2⟩ := variantBytes_ne_nil t2 hv2 s2
  have hhead : ∃ b bs', variantBytes t2 s2 = b :: bs' ∧
      elideSafe t1 s1 b = true := by
    refine ⟨b2, bs2, hb2, ?_⟩
    cases t1 with
    | slash => rfl
    | _ =>
        have h := hel
        simp [elideOk, hb2] at h
        exact h
  have hscan : scanToken (variantBytes t1 s1 ++ variantBytes t2 s2) =
      some (t1, variantBytes t2 s2) :=
    scanToken_prefix_variant t1 s1 hv1 _ hhead
  have hlex2 : lexListF (variantBytes t2 s2).length (variantBytes t2 s2) =
      some [t2] := by
    have h := lex_variantBytes t2 s2 hv2
    unfold lex at h
    rwa [byteList_ofBytesList] at h
  have hws : isWs b1 = false := variantBytes_head_not_ws t1 hv1 s1 b1 bs1 hb1
  unfold lex
  rw [byteList_ofBytesList]
  by_cases ht1 : t1 = Token.slash
  · subst ht1
    have hb1eq : b1 = 47 := by
      simp [variantBytes, tokenBytes] at hb1
      exact hb1.1.symm
    have hbs1 : bs1 = [] := by
      simp [variantBytes, tokenBytes] at hb1
      exact hb1.2
    subst hb1eq
    subst hbs1
    have hEl2 : (!(b2 == 47) && !(b2 == 42)) = true := by
      simpa [elideOk, hb2] using hel
    have e1 : b2 ≠ 47 := by
      have h := hEl2
      simp only [Bool.and_eq_true] at h
      simpa using h.1
    have e2 : b2 ≠ 42 := by
      have h := hEl2
      simp only [Bool.and_eq_true] at h
      simpa using h.2
    have h47ne : ∀ r, variantBytes t2 s2 ≠ 47 :: r := by
      intro r hr
      rw [hb2] at hr
      simp only [List.cons.injEq] at hr
      exact e1 hr.1
    have h42ne : ∀ r, variantBytes t2 s2 ≠ 42 :: r := by
      intro r hr
      rw [hb2] at hr
      simp only [List.cons.injEq] at hr
      exact e2 hr.1
    have hscan' : scanToken (47 :: variantBytes t2 s2) =
        some (Token.slash, variantBytes t2 s2) := hscan
    show lexListF ((variantBytes t2 s2).length + 1)
        (47 :: variantBytes t2 s2) = some [Token.slash, t2]
    rw [lexListF_cons47_scan h47ne h42ne hscan', hlex2]
    rfl
  · have hb47 : (b1 == 47) = false := by
      cases hbv : (b1 == 47) with
      | false => rfl
      | true =>
          exact absurd (variantBytes_eq_cons47_slash t1 hv1 s1 hb1
            (beq_iff_eq.mp hbv)) ht1
    rw [hb1] at hscan ⊢
    have hscan' : scanToken (b1 :: (bs1 ++ variantBytes t2 s2)) =
        some (t1, variantBytes t2 s2) := hscan
    show lexListF ((bs1 ++ variantBytes t2 s2).length + 1)
        (b1 :: (bs1 ++ variantBytes t2 s2)) = some [t1, t2]
    simp only [lexListF, hws, hb47, ite_false, Bool.false_eq_true]
    rw [hscan']
    dsimp only
    rw [lexListF_fuel_mono ((bs1 ++ variantBytes t2 s2).length)
      (variantBytes t2 s2).length (variantBytes t2 s2) (Nat.le_refl _)
      (by simp only [List.length_append]; omega), hlex2]
    rfl

/-- The computed adjacency predicate agrees: elision is only used
    for token pairs whose concatenated spellings lex cleanly. -/
theorem pairOkVar_of_elideOk (t1 t2 : Token) (s1 s2 : Nat)
    (hv1 : validToken t1 = true) (hv2 : validToken t2 = true)
    (hel : elideOk t1 t2 s1 s2 = true) :
    pairOkVar t1 t2 s1 s2 = true := by
  unfold pairOkVar
  rw [lex_pair_of_elideOk t1 t2 s1 s2 hv1 hv2 hel]
  simp

/-- Token-pair table, completeness direction: whenever the pair
    does not lex cleanly without a separator, the renderer inserts
    one (the space component of `sepBytes` is present). -/
theorem elideOk_false_of_needsSepVar (t1 t2 : Token) (s1 s2 : Nat)
    (hv1 : validToken t1 = true) (hv2 : validToken t2 = true)
    (h : needsSepVar t1 t2 s1 s2 = true) :
    elideOk t1 t2 s1 s2 = false := by
  cases hel : elideOk t1 t2 s1 s2 with
  | false => rfl
  | true =>
      have hok := pairOkVar_of_elideOk t1 t2 s1 s2 hv1 hv2 hel
      simp [needsSepVar, hok] at h

/-- Every rendered token pair (with its separator) re-lexes to
    the pair, for all valid tokens and seeds. -/
theorem lex_pair_joinBytes (t1 t2 : Token) (seed : Nat)
    (hv1 : validToken t1 = true) (hv2 : validToken t2 = true) :
    lex (ofBytesList (joinBytes [t1, t2] seed)) = some [t1, t2] := by
  apply lex_renderTokensJoin
  intro t ht
  simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
  rcases ht with rfl | rfl
  · exact hv1
  · exact hv2

/-- Conditions on the tokens following a rendered expression so the
    parser stops exactly there: no pending `as` cast, no literal
    suffix capture, no call/load capture after a variable. -/
def restOk : List Token → Bool
  | .ident "as" :: _ => false
  | .ident s :: _ => (litSuffixTy s).isNone
  | .lparen :: _ => false
  | .lbracket :: _ => false
  | _ => true

theorem restOk_not_as {rest : List Token} (h : restOk rest = true) :
    ∀ r, rest ≠ .ident "as" :: r := by
  cases rest with
  | nil => intro r hc; simp at hc
  | cons tok rest =>
      cases tok with
      | ident s =>
          intro r hc
          cases hc
          simp [restOk] at h
      | _ => intro r hc; simp at hc

theorem restOk_lit {rest : List Token} (h : restOk rest = true)
    {s : String} {r : List Token} (hr : rest = .ident s :: r) :
    litSuffixTy s = none := by
  subst hr
  by_cases hs : s = "as"
  · subst hs
    simp [restOk] at h
  · cases hls : litSuffixTy s with
    | none => rfl
    | some ty =>
        have : restOk (Token.ident s :: r) = false := by
          simp only [restOk, hs]
          simp [hls]
        rw [this] at h
        simp at h

theorem restOk_not_lparen {rest : List Token} (h : restOk rest = true) :
    ∀ r, rest ≠ .lparen :: r := by
  cases rest with
  | nil => intro r hc; simp at hc
  | cons tok rest =>
      cases tok with
      | lparen => intro r hc; simp [restOk] at h
      | _ => intro r hc; simp at hc

theorem restOk_not_lbracket {rest : List Token} (h : restOk rest = true) :
    ∀ r, rest ≠ .lbracket :: r := by
  cases rest with
  | nil => intro r hc; simp at hc
  | cons tok rest =>
      cases tok with
      | lbracket => intro r hc; simp [restOk] at h
      | _ => intro r hc; simp at hc
theorem parseCastF_of_not_as (f : Nat) (e : SurfExpr) (rest : List Token)
    (h : ∀ r, rest ≠ .ident "as" :: r) :
    parseCastF f e rest = some (e, rest) := by
  cases f with
  | zero => rfl
  | succ f =>
      cases rest with
      | nil => rfl
      | cons tok rest =>
          cases tok with
          | ident s =>
              by_cases hs : s = "as"
              · subst hs
                exact absurd rfl (h rest)
              · simp [parseCastF, hs]
          | _ => rfl

theorem parseLoopF_stop (f mp : Nat) (e : SurfExpr) (rest : List Token)
    (hf : 1 ≤ f)
    (hstop : ∀ op prec r, binopOfTok rest = some (op, prec, r) →
      prec < mp) :
    parseLoopF f mp e rest = some (e, rest) := by
  cases f with
  | zero => omega
  | succ f =>
      cases rest with
      | nil => rfl
      | cons tok rest =>
          cases hbo : binopOfTok (tok :: rest) with
          | none => simp only [parseLoopF, hbo]
          | some x =>
              obtain ⟨op, prec, r⟩ := x
              have hlt := hstop op prec r hbo
              simp only [parseLoopF, hbo, if_pos hlt]

theorem typeName_tyNameOf (ty : Ty) (hscalar : ty.isScalar) :
    typeName (tyNameOf ty) = some ty := by
  cases ty with
  | i8 => rfl | i16 => rfl | u8 => rfl | u16 => rfl
  | i32 => rfl | i64 => rfl | fix16 => rfl | q15 => rfl
  | q12 => rfl | bam16 => rfl | v128 => rfl | void => rfl
  | sliceTy _ _ => simp [Ty.isScalar] at hscalar
  | structTy _ => simp [Ty.isScalar] at hscalar
  | enumTy _ _ => simp [Ty.isScalar] at hscalar

theorem parseTyF_toksOfTy (ty : Ty) : ∀ (rest : List Token) (f : Nat),
    surfaceTypable ty = true →
    (toksOfTy ty).length + rest.length + 2 ≤ f →
    parseTyF f (toksOfTy ty ++ rest) = some (ty, rest) := by
  refine Ty.rec (motive_2 := fun _ => True) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ty
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro rest f _ hf
    cases f with
    | zero => simp [toksOfTy] at hf
    | succ f => simp [toksOfTy, tyNameOf, parseTyF, typeName]
  · intro _ _ rest f hty _
    simp [surfaceTypable] at hty
  · intro _ _ _ rest f hty _
    simp [surfaceTypable] at hty
  · intro e ismut ih rest f hty hf
    have he : surfaceTypable e = true := by
      simpa [surfaceTypable] using hty
    cases f with
    | zero => simp at hf
    | succ f =>
      cases ismut with
      | true =>
        have hih := ih (.rbracket :: rest) f he (by
          simp only [toksOfTy, List.length_append, List.length_cons,
            List.length_nil] at hf ⊢
          omega)
        simp [toksOfTy, parseTyF, hih, List.append_assoc]
      | false =>
        have hih := ih (.rbracket :: rest) f he (by
          simp only [toksOfTy, List.length_append, List.length_cons,
            List.length_nil] at hf ⊢
          omega)
        simp [toksOfTy, parseTyF, hih, List.append_assoc]
  · trivial
  · intro _ _ _ _
    trivial

theorem binopOfTok_opTokS (op : BinOp) (X : List Token)
    (hlt : ∀ r, X ≠ .lt :: r) (hgt : ∀ r, X ≠ .gt :: r) :
    ∃ prec rest, binopOfTok (opTokS op ++ X) = some (op, prec, rest) ∧
      rest = X := by
  cases op with
  | add => exact ⟨9, X, rfl, rfl⟩
  | sub => exact ⟨9, X, rfl, rfl⟩
  | mul => exact ⟨10, X, rfl, rfl⟩
  | div => exact ⟨10, X, rfl, rfl⟩
  | rem => exact ⟨10, X, rfl, rfl⟩
  | band => exact ⟨5, X, rfl, rfl⟩
  | bor => exact ⟨3, X, rfl, rfl⟩
  | bxor => exact ⟨4, X, rfl, rfl⟩
  | shl => exact ⟨8, X, rfl, rfl⟩
  | shr => exact ⟨8, X, rfl, rfl⟩
  | eq => exact ⟨6, X, rfl, rfl⟩
  | ne => exact ⟨6, X, rfl, rfl⟩
  | lt =>
      refine ⟨7, X, ?_, rfl⟩
      cases X with
      | nil => rfl
      | cons tok X =>
          cases tok with
          | lt => exact absurd rfl (hlt X)
          | _ => rfl
  | gt =>
      refine ⟨7, X, ?_, rfl⟩
      cases X with
      | nil => rfl
      | cons tok X =>
          cases tok with
          | gt => exact absurd rfl (hgt X)
          | _ => rfl
  | le => exact ⟨7, X, rfl, rfl⟩
  | ge => exact ⟨7, X, rfl, rfl⟩

/-- Reserved words that rendered identifiers must avoid. -/
def reservedNames : List String :=
  ["let", "if", "else", "while", "for", "in", "match", "return",
   "break", "comptime_for", "bake_lut4", "as", "mut", "fn",
   "size_of", "align_of"]

/-- An identifier that survives rendering/parsing unchanged. -/
def renderIdentOk (s : String) : Bool :=
  validToken (.ident s) && (litSuffixTy s).isNone &&
    !(reservedNames.contains s)

mutual
/-- Well-formed surface expressions for the parse round-trip. -/
def exprOk : SurfExpr → Bool
  | .lit ty _ =>
      (ty == .i32) ||
        decide (litSuffixTy ("_" ++ tyNameOf ty) = some ty)
  | .var name => renderIdentOk name
  | .binop _ a b => exprOk a && exprOk b
  | .unop _ a => exprOk a
  | .load seg idx => renderIdentOk seg && exprOk idx
  | .call fn args => renderIdentOk fn && exprListOk args
  | .sizeQuery _ ty => surfaceTypable ty
  | .cast ty e => surfaceTypable ty && exprOk e

def exprListOk : SurfExprList → Bool
  | .nil => true
  | .cons e rest => exprOk e && exprListOk rest
end

theorem toksCore_head_ne_lt (e : SurfExpr) (seed : Nat) (r : List Token) :
    toksCore e seed ≠ .lt :: r := by
  cases e with
  | lit ty n =>
      by_cases h : ty == .i32 <;> simp [toksCore, h]
  | var name => simp [toksCore]
  | binop op a b => simp [toksCore]
  | unop op a => cases op <;> simp [toksCore]
  | load seg idx => simp [toksCore]
  | call fn args => simp [toksCore]
  | sizeQuery b ty => simp [toksCore]
  | cast ty e => simp [toksCore]

theorem toksCore_head_ne_gt (e : SurfExpr) (seed : Nat) (r : List Token) :
    toksCore e seed ≠ .gt :: r := by
  cases e with
  | lit ty n =>
      by_cases h : ty == .i32 <;> simp [toksCore, h]
  | var name => simp [toksCore]
  | binop op a b => simp [toksCore]
  | unop op a => cases op <;> simp [toksCore]
  | load seg idx => simp [toksCore]
  | call fn args => simp [toksCore]
  | sizeQuery b ty => simp [toksCore]
  | cast ty e => simp [toksCore]

theorem toksParen_ne_lt (e : SurfExpr) (seed : Nat) (r : List Token) :
    toksParen e seed ≠ .lt :: r := by
  by_cases hc : seed % 2 == 0
  · intro h
    simp [toksParen, extraParen, hc] at h
  · intro h
    simp [toksParen, extraParen, extraCloseParen, hc] at h
    exact toksCore_head_ne_lt e seed r h

theorem toksParen_ne_gt (e : SurfExpr) (seed : Nat) (r : List Token) :
    toksParen e seed ≠ .gt :: r := by
  by_cases hc : seed % 2 == 0
  · intro h
    simp [toksParen, extraParen, hc] at h
  · intro h
    simp [toksParen, extraParen, extraCloseParen, hc] at h
    exact toksCore_head_ne_gt e seed r h

theorem parseCastF_as (f : Nat) (e : SurfExpr) (ty : Ty)
    (rest : List Token) (hty : surfaceTypable ty = true)
    (hAs : ∀ r, rest ≠ .ident "as" :: r)
    (hf : (toksOfTy ty).length + rest.length + 3 ≤ f) :
    parseCastF f e (.ident "as" :: (toksOfTy ty ++ rest)) =
      some (.cast ty e, rest) := by
  cases f with
  | zero => omega
  | succ F =>
      have hty2 := parseTyF_toksOfTy ty rest F hty (by omega)
      simp [parseCastF, hty2,
        parseCastF_of_not_as F (.cast ty e) rest hAs]

theorem paren_of_core_le {e : SurfExpr} {f0 : Nat}
    (hPPc : ∀ (g : Nat), g ≤ f0 → ∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      3 * (toksCore e seed).length + rest.length + 2 + 20 ≤ g →
      parsePrimaryF g (toksCore e seed ++ rest) = some (e, rest))
    (hPAc : ∀ (g : Nat), g ≤ f0 → ∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      3 * (toksCore e seed).length + rest.length + 2 + 22 ≤ g →
      parseAtomF g (toksCore e seed ++ rest) = some (e, rest))
    (hPEc : ∀ (g : Nat), g ≤ f0 → ∀ (seed : Nat) (rest : List Token)
        (mp : Nat),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      (∀ op prec r, binopOfTok rest = some (op, prec, r) → prec < mp) →
      3 * (toksCore e seed).length + rest.length + 2 + 23 ≤ g →
      parseExprF g mp (toksCore e seed ++ rest) = some (e, rest))
    (hPEasc : ∀ (g : Nat), g ≤ f0 → ∀ (seed : Nat) (ty : Ty)
        (rest : List Token),
      exprOk e = true → surfaceTypable ty = true →
      (∀ r, rest ≠ .ident "as" :: r) → binopOfTok rest = none →
      3 * (toksCore e seed).length +
        (1 + (toksOfTy ty).length + rest.length) + 2 + 25 ≤ g →
      parseExprF g 0
        (toksCore e seed ++ .ident "as" :: (toksOfTy ty ++ rest)) =
        some (.cast ty e, rest)) :
    (∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      3 * (toksParen e seed).length + rest.length + 2 + 20 ≤ f0 →
      parsePrimaryF f0 (toksParen e seed ++ rest) = some (e, rest)) ∧
    (∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      3 * (toksParen e seed).length + rest.length + 2 + 22 ≤ f0 →
      parseAtomF f0 (toksParen e seed ++ rest) = some (e, rest)) ∧
    (∀ (seed : Nat) (rest : List Token) (mp : Nat),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      (∀ op prec r, binopOfTok rest = some (op, prec, r) → prec < mp) →
      3 * (toksParen e seed).length + rest.length + 2 + 23 ≤ f0 →
      parseExprF f0 mp (toksParen e seed ++ rest) = some (e, rest)) ∧
    (∀ (seed : Nat) (ty : Ty) (rest : List Token),
      exprOk e = true → surfaceTypable ty = true →
      (∀ r, rest ≠ .ident "as" :: r) → binopOfTok rest = none →
      3 * (toksParen e seed).length +
        (1 + (toksOfTy ty).length + rest.length) + 2 + 26 ≤ f0 →
      parseExprF f0 0
        (toksParen e seed ++ .ident "as" :: (toksOfTy ty ++ rest)) =
        some (.cast ty e, rest)) := by
  have hPPp : ∀ (g : Nat), g ≤ f0 → ∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      3 * (toksParen e seed).length + rest.length + 2 + 20 ≤ g →
      parsePrimaryF g (toksParen e seed ++ rest) = some (e, rest) := by
    intro g hg seed rest hok hLit hLP hLB hb
    cases g with
    | zero => omega
    | succ F =>
        by_cases hc : seed % 2 == 0
        · have hform : toksParen e seed ++ rest =
              .lparen :: (toksCore e seed ++ .rparen :: rest) := by
            simp [toksParen, extraParen, extraCloseParen, hc,
              List.append_assoc]
          have hlen : (toksParen e seed).length =
              (toksCore e seed).length + 2 := by
            simp [toksParen, extraParen, extraCloseParen, hc]
          have hPE := hPEc F (by omega) seed (.rparen :: rest) 0 hok
            (by intro s r h; cases h)
            (by intro r h; cases h)
            (by intro r h; cases h)
            (by intro r h; cases h)
            (by
              intro op prec r h
              simp [binopOfTok, binopTokPrec] at h)
            (by
              simp only [List.length_cons] at hb ⊢
              omega)
          rw [hform]
          simp [parsePrimaryF, hPE]
        · have hform : toksParen e seed ++ rest =
              toksCore e seed ++ rest := by
            simp [toksParen, extraParen, extraCloseParen, hc]
          have hlen : (toksParen e seed).length =
              (toksCore e seed).length := by
            simp [toksParen, extraParen, extraCloseParen, hc]
          rw [hform]
          exact hPPc (F + 1) (by omega) seed rest hok hLit hLP hLB
            (by omega)
  have hPAcp : ∀ (g : Nat), g ≤ f0 → ∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      3 * (toksParen e seed).length + rest.length + 2 + 22 ≤ g →
      parseAtomF g (toksParen e seed ++ rest) = some (e, rest) := by
    intro g hg seed rest hok hLit hLP hLB hAs hb
    cases g with
    | zero => omega
    | succ F =>
        have hPP := hPPp F (by omega) seed rest hok hLit hLP hLB (by omega)
        simp only [parseAtomF, hPP]
        exact parseCastF_of_not_as F e rest hAs
  have hPEp : ∀ (seed : Nat) (rest : List Token) (mp : Nat),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      (∀ op prec r, binopOfTok rest = some (op, prec, r) → prec < mp) →
      3 * (toksParen e seed).length + rest.length + 2 + 23 ≤ f0 →
      parseExprF f0 mp (toksParen e seed ++ rest) = some (e, rest) := by
    intro seed rest mp hok hLit hLP hLB hAs hStop hb
    cases f0 with
    | zero => omega
    | succ F =>
        have hPA := hPAcp F (by omega) seed rest hok hLit hLP hLB hAs
          (by omega)
        simp only [parseExprF, hPA]
        exact parseLoopF_stop F mp e rest (by omega) hStop
  refine ⟨hPPp f0 (by omega), hPAcp f0 (by omega), hPEp, ?_⟩
  intro seed ty rest hok hty hAsRest hStop0 hb
  cases f0 with
  | zero => omega
  | succ F =>
      cases F with
      | zero => omega
      | succ F' =>
          have hPP := hPPp F' (by omega) seed
            (.ident "as" :: (toksOfTy ty ++ rest)) hok
            (by
              intro s r h
              cases h
              decide)
            (by intro r h; cases h)
            (by intro r h; cases h)
            (by
              simp only [List.length_cons, List.length_append] at hb ⊢
              omega)
          have hcast := parseCastF_as F' e ty rest hty hAsRest (by omega)
          have hloop := parseLoopF_stop (F' + 1) 0 (.cast ty e) rest
            (by omega)
            (by
              intro op prec r h
              rw [hStop0] at h
              cases h)
          simp [parseExprF, parseAtomF, hPP, hcast, hloop]

theorem toksParen_length_pos (e : SurfExpr) (seed : Nat) :
    1 ≤ (toksParen e seed).length := by
  cases e with
  | lit ty n =>
      by_cases h : ty == .i32 <;>
        simp [toksParen, toksCore, extraParen, extraCloseParen, h] <;> omega
  | var name =>
      simp [toksParen, toksCore, extraParen, extraCloseParen] <;> omega
  | binop op a b =>
      simp [toksParen, toksCore, extraParen, extraCloseParen] <;> omega
  | unop op a =>
      cases op <;>
        simp [toksParen, toksCore, extraParen, extraCloseParen] <;> omega
  | load seg idx =>
      simp [toksParen, toksCore, extraParen, extraCloseParen] <;> omega
  | call fn args =>
      simp [toksParen, toksCore, extraParen, extraCloseParen] <;> omega
  | sizeQuery b ty =>
      simp [toksParen, toksCore, extraParen, extraCloseParen] <;> omega
  | cast ty e =>
      simp [toksParen, toksCore, extraParen, extraCloseParen] <;> omega

theorem opTokS_length_pos (op : BinOp) : 1 ≤ (opTokS op).length := by
  cases op <;> simp [opTokS]

theorem toksCore_ne_rparen (e : SurfExpr) (seed : Nat) (r : List Token) :
    toksCore e seed ≠ .rparen :: r := by
  cases e with
  | lit ty n =>
      by_cases h : ty == .i32 <;> simp [toksCore, h]
  | var name => simp [toksCore]
  | binop op a b => simp [toksCore]
  | unop op a => cases op <;> simp [toksCore]
  | load seg idx => simp [toksCore]
  | call fn args => simp [toksCore]
  | sizeQuery b ty => simp [toksCore]
  | cast ty e => simp [toksCore]

theorem toksParen_ne_rparen (e : SurfExpr) (seed : Nat) (r : List Token) :
    toksParen e seed ≠ .rparen :: r := by
  by_cases hc : seed % 2 == 0
  · intro h
    simp [toksParen, extraParen, hc] at h
  · intro h
    simp [toksParen, extraParen, extraCloseParen, hc] at h
    exact toksCore_ne_rparen e seed r h

theorem toksCore_length_pos (e : SurfExpr) (seed : Nat) :
    1 ≤ (toksCore e seed).length := by
  cases e with
  | lit ty n =>
      by_cases h : (ty == .i32) = true <;> simp [toksCore, h]
  | unop op a => cases op <;> simp [toksCore]
  | _ => simp [toksCore]

theorem toksParen_append_ne_rparen (e : SurfExpr) (seed : Nat)
    (r r' : List Token) :
    toksParen e seed ++ r ≠ .rparen :: r' := by
  intro h
  have hpos := toksParen_length_pos e seed
  cases ht : toksParen e seed with
  | nil => simp [ht] at hpos
  | cons tok tl =>
      rw [ht] at h
      simp only [List.cons_append] at h
      injection h with h1
      subst h1
      exact toksParen_ne_rparen e seed tl (by rw [ht])

theorem toksCore_append_ne_rparen (e : SurfExpr) (seed : Nat)
    (r r' : List Token) :
    toksCore e seed ++ r ≠ .rparen :: r' := by
  intro h
  have hpos := toksCore_length_pos e seed
  cases ht : toksCore e seed with
  | nil => simp [ht] at hpos
  | cons tok tl =>
      rw [ht] at h
      simp only [List.cons_append] at h
      injection h with h1 _
      subst h1
      exact toksCore_ne_rparen e seed tl ht

theorem renderIdentOk_ne_size_of {s : String}
    (h : renderIdentOk s = true) : s ≠ "size_of" := by
  intro hs
  subst hs
  have hd : renderIdentOk "size_of" = false := by decide
  rw [hd] at h
  cases h

theorem renderIdentOk_ne_align_of {s : String}
    (h : renderIdentOk s = true) : s ≠ "align_of" := by
  intro hs
  subst hs
  have hd : renderIdentOk "align_of" = false := by decide
  rw [hd] at h
  cases h

theorem parse_all : ∀ (f : Nat) (e : SurfExpr),
    (∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      3 * (toksCore e seed).length + rest.length + 2 + 20 ≤ f →
      parsePrimaryF f (toksCore e seed ++ rest) = some (e, rest)) ∧
    (∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      3 * (toksCore e seed).length + rest.length + 2 + 22 ≤ f →
      parseAtomF f (toksCore e seed ++ rest) = some (e, rest)) ∧
    (∀ (seed : Nat) (rest : List Token) (mp : Nat),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      (∀ op prec r, binopOfTok rest = some (op, prec, r) → prec < mp) →
      3 * (toksCore e seed).length + rest.length + 2 + 23 ≤ f →
      parseExprF f mp (toksCore e seed ++ rest) = some (e, rest)) ∧
    (∀ (seed : Nat) (ty : Ty) (rest : List Token),
      exprOk e = true → surfaceTypable ty = true →
      (∀ r, rest ≠ .ident "as" :: r) → binopOfTok rest = none →
      3 * (toksCore e seed).length +
        (1 + (toksOfTy ty).length + rest.length) + 2 + 25 ≤ f →
      parseExprF f 0
        (toksCore e seed ++ .ident "as" :: (toksOfTy ty ++ rest)) =
        some (.cast ty e, rest)) ∧
    (∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      3 * (toksParen e seed).length + rest.length + 2 + 20 ≤ f →
      parsePrimaryF f (toksParen e seed ++ rest) = some (e, rest)) ∧
    (∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      3 * (toksParen e seed).length + rest.length + 2 + 22 ≤ f →
      parseAtomF f (toksParen e seed ++ rest) = some (e, rest)) ∧
    (∀ (seed : Nat) (rest : List Token) (mp : Nat),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      (∀ op prec r, binopOfTok rest = some (op, prec, r) → prec < mp) →
      3 * (toksParen e seed).length + rest.length + 2 + 23 ≤ f →
      parseExprF f mp (toksParen e seed ++ rest) = some (e, rest)) ∧
    (∀ (seed : Nat) (ty : Ty) (rest : List Token),
      exprOk e = true → surfaceTypable ty = true →
      (∀ r, rest ≠ .ident "as" :: r) → binopOfTok rest = none →
      3 * (toksParen e seed).length +
        (1 + (toksOfTy ty).length + rest.length) + 2 + 26 ≤ f →
      parseExprF f 0
        (toksParen e seed ++ .ident "as" :: (toksOfTy ty ++ rest)) =
        some (.cast ty e, rest)) := by
  intro f
  refine Nat.strongRecOn f ?_
  intro f ih e
  have hPAc_f : ∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      3 * (toksCore e seed).length + rest.length + 2 + 22 ≤ f →
      parseAtomF f (toksCore e seed ++ rest) = some (e, rest) := by
    intro seed rest hok hLit hLP hLB hAs hb
    cases f with
    | zero => omega
    | succ F =>
        have hPP := (ih F (by omega) e).1 seed rest hok hLit hLP hLB
          (by omega)
        simp only [parseAtomF, hPP]
        exact parseCastF_of_not_as F e rest hAs
  have hPEc_f : ∀ (seed : Nat) (rest : List Token) (mp : Nat),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      (∀ op prec r, binopOfTok rest = some (op, prec, r) → prec < mp) →
      3 * (toksCore e seed).length + rest.length + 2 + 23 ≤ f →
      parseExprF f mp (toksCore e seed ++ rest) = some (e, rest) := by
    intro seed rest mp hok hLit hLP hLB hAs hStop hb
    cases f with
    | zero => omega
    | succ F =>
        have hPA := (ih F (by omega) e).2.1 seed rest hok hLit hLP hLB hAs
          (by omega)
        simp only [parseExprF, hPA]
        exact parseLoopF_stop F mp e rest (by omega) hStop
  have hPEasc_f : ∀ (seed : Nat) (ty : Ty) (rest : List Token),
      exprOk e = true → surfaceTypable ty = true →
      (∀ r, rest ≠ .ident "as" :: r) → binopOfTok rest = none →
      3 * (toksCore e seed).length +
        (1 + (toksOfTy ty).length + rest.length) + 2 + 25 ≤ f →
      parseExprF f 0
        (toksCore e seed ++ .ident "as" :: (toksOfTy ty ++ rest)) =
        some (.cast ty e, rest) := by
    intro seed ty rest hok hty hAsRest hStop0 hb
    cases f with
    | zero => omega
    | succ F =>
        cases F with
        | zero => omega
        | succ F' =>
            have hPP := (ih F' (by omega) e).1 seed
              (.ident "as" :: (toksOfTy ty ++ rest)) hok
              (by
                intro s r h
                cases h
                decide)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by
                simp only [List.length_cons, List.length_append] at hb ⊢
                omega)
            have hcast := parseCastF_as F' e ty rest hty hAsRest (by omega)
            have hloop := parseLoopF_stop (F' + 1) 0 (.cast ty e) rest
              (by omega)
              (by
                intro op prec r h
                rw [hStop0] at h
                cases h)
            simp [parseExprF, parseAtomF, hPP, hcast, hloop]
  have hPPc_f : ∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      3 * (toksCore e seed).length + rest.length + 2 + 20 ≤ f →
      parsePrimaryF f (toksCore e seed ++ rest) = some (e, rest) := by
    intro seed rest hok hLit hLP hLB hb
    cases f with
    | zero => omega
    | succ F =>
        cases e with
        | lit ty n =>
            by_cases h32 : (ty == .i32) = true
            · have ht : ty = .i32 := beq_iff_eq.mp h32
              subst ht
              have hform : toksCore (.lit .i32 n) seed ++ rest =
                  .num n :: rest := by
                simp [toksCore]
              rw [hform]
              cases rest with
              | nil => rfl
              | cons tok rest =>
                  cases tok with
                  | ident s =>
                      have hs : litSuffixTy s = none := hLit s rest rfl
                      simp [parsePrimaryF, hs]
                  | _ => rfl
            · have hsuf : litSuffixTy ("_" ++ tyNameOf ty) = some ty := by
                have h2 : decide (litSuffixTy ("_" ++ tyNameOf ty) =
                    some ty) = true := by
                  simpa [exprOk, h32] using hok
                exact of_decide_eq_true h2
              have hform : toksCore (.lit ty n) seed ++ rest =
                  .num n :: .ident ("_" ++ tyNameOf ty) :: rest := by
                simp [toksCore, h32]
              rw [hform]
              simp [parsePrimaryF, hsuf]
        | var name =>
            have hok' : renderIdentOk name = true := by
              simpa [exprOk] using hok
            have hne1 : name ≠ "size_of" :=
              renderIdentOk_ne_size_of hok'
            have hne2 : name ≠ "align_of" :=
              renderIdentOk_ne_align_of hok'
            have hb1 : (name == "size_of") = false :=
              Bool.eq_false_iff.mpr (fun h => hne1 (beq_iff_eq.mp h))
            have hb2 : (name == "align_of") = false :=
              Bool.eq_false_iff.mpr (fun h => hne2 (beq_iff_eq.mp h))
            have hform : toksCore (.var name) seed ++ rest =
                .ident name :: rest := by
              simp [toksCore]
            rw [hform]
            cases rest with
            | nil => simp [parsePrimaryF, hb1, hb2]
            | cons tok rest =>
                cases tok with
                | lparen => exact absurd rfl (hLP rest)
                | lbracket => exact absurd rfl (hLB rest)
                | _ => simp [parsePrimaryF, hb1, hb2]
        | binop op a b =>
            have hok2 : exprOk a = true ∧ exprOk b = true := by
              simpa [exprOk] using hok
            obtain ⟨hoka, hokb⟩ := hok2
            cases F with
            | zero => omega
            | succ F' =>
                cases F' with
                | zero => omega
                | succ F'' =>
                    have hlenA : 1 ≤ (toksCore a (seed + 1)).length :=
                      toksCore_length_pos a (seed + 1)
                    have hlenB : 1 ≤ (toksCore b (seed + 2)).length :=
                      toksCore_length_pos b (seed + 2)
                    have hlenOp : 1 ≤ (opTokS op).length :=
                      opTokS_length_pos op
                    have hlenCore : (toksCore (.binop op a b) seed).length =
                        (toksCore a (seed + 1)).length +
                          (opTokS op).length +
                          (toksCore b (seed + 2)).length + 2 := by
                      simp only [toksCore, List.length_cons,
                        List.length_append, List.length_nil]
                    have hform : toksCore (.binop op a b) seed ++ rest =
                        .lparen :: (toksCore a (seed + 1) ++
                          opTokS op ++ toksCore b (seed + 2) ++
                          .rparen :: rest) := by
                      simp [toksCore, List.append_assoc]
                    obtain ⟨_, ihPAc, _, _, _, _, _, _⟩ :=
                      ih (F'' + 1) (by omega) a
                    have hPA := ihPAc (seed + 1)
                      (opTokS op ++ (toksCore b (seed + 2) ++
                        .rparen :: rest)) hoka
                      (by intro s r h; cases op <;> simp [opTokS] at h)
                      (by intro r h; cases op <;> simp [opTokS] at h)
                      (by intro r h; cases op <;> simp [opTokS] at h)
                      (by intro r h; cases op <;> simp [opTokS] at h)
                      (by
                        simp only [List.length_append, List.length_cons]
                          at hb ⊢
                        omega)
                    obtain ⟨prec, r', hbo, hr'⟩ :=
                      binopOfTok_opTokS op
                        (toksCore b (seed + 2) ++ .rparen :: rest)
                        (by
                          intro r h
                          have hpos := toksCore_length_pos b (seed + 2)
                          cases ht : toksCore b (seed + 2) with
                          | nil => simp [ht] at hpos
                          | cons tok tl =>
                              rw [ht] at h
                              simp only [List.cons_append] at h
                              injection h with h1
                              subst h1
                              exact toksCore_head_ne_lt b (seed + 2) tl ht)
                        (by
                          intro r h
                          have hpos := toksCore_length_pos b (seed + 2)
                          cases ht : toksCore b (seed + 2) with
                          | nil => simp [ht] at hpos
                          | cons tok tl =>
                              rw [ht] at h
                              simp only [List.cons_append] at h
                              injection h with h1
                              subst h1
                              exact toksCore_head_ne_gt b (seed + 2) tl ht)
                    subst hr'
                    obtain ⟨_, _, ihPEc, _, _, _, _, _⟩ :=
                      ih F'' (by omega) b
                    have hPE := ihPEc (seed + 2) (.rparen :: rest)
                      (prec + 1) hokb
                      (by intro s r h; cases h)
                      (by intro r h; cases h)
                      (by intro r h; cases h)
                      (by intro r h; cases h)
                      (by
                        intro op2 prec2 r2 h
                        simp [binopOfTok, binopTokPrec] at h)
                      (by
                        simp only [List.length_cons] at hb ⊢
                        omega)
                    have hloop := parseLoopF_stop F'' 0 (.binop op a b)
                      (.rparen :: rest) (by omega)
                      (by
                        intro op2 prec2 r2 h
                        simp [binopOfTok, binopTokPrec] at h)
                    have hloop1 : parseLoopF (F'' + 1) 0 a
                        (opTokS op ++ (toksCore b (seed + 2) ++
                          .rparen :: rest)) =
                        some (.binop op a b, .rparen :: rest) := by
                      simp [parseLoopF, hbo, hPE, hloop,
                        show ¬ (prec < 0) from by omega]
                    rw [hform]
                    simp only [parsePrimaryF, parseExprF, List.append_assoc]
                    rw [hPA]
                    show (parseLoopF (F'' + 1) 0 a
                        (opTokS op ++ (toksCore b (seed + 2) ++
                          .rparen :: rest))).bind
                        (fun x => match x.snd with
                          | .rparen :: r4 => some (x.fst, r4)
                          | _ => none) =
                        some (.binop op a b, rest)
                    rw [hloop1]
                    rfl
        | unop op a =>
            have hoka : exprOk a = true := by
              simpa [exprOk] using hok
            obtain ⟨ihPPc, _, _, _, _, _, _, _⟩ := ih F (by omega) a
            cases op with
            | neg =>
                have hcore : toksCore (.unop .neg a) seed =
                    .minus :: toksCore a (seed + 1) := by simp [toksCore]
                have hform : toksCore (.unop .neg a) seed ++ rest =
                    .minus :: (toksCore a (seed + 1) ++ rest) := by
                  rw [hcore]
                  rfl
                have hPP := ihPPc (seed + 1) rest hoka hLit hLP hLB (by
                  have hlenA : 1 ≤ (toksCore a (seed + 1)).length :=
                    toksCore_length_pos a (seed + 1)
                  have hlenCore : (toksCore (.unop .neg a) seed).length =
                      (toksCore a (seed + 1)).length + 1 := by
                    rw [hcore]
                    simp
                  omega)
                rw [hform]
                simp [parsePrimaryF, hPP]
            | lnot =>
                have hcore : toksCore (.unop .lnot a) seed =
                    .bang :: toksCore a (seed + 1) := by simp [toksCore]
                have hform : toksCore (.unop .lnot a) seed ++ rest =
                    .bang :: (toksCore a (seed + 1) ++ rest) := by
                  rw [hcore]
                  rfl
                have hPP := ihPPc (seed + 1) rest hoka hLit hLP hLB (by
                  have hlenA : 1 ≤ (toksCore a (seed + 1)).length :=
                    toksCore_length_pos a (seed + 1)
                  have hlenCore : (toksCore (.unop .lnot a) seed).length =
                      (toksCore a (seed + 1)).length + 1 := by
                    rw [hcore]
                    simp
                  omega)
                rw [hform]
                simp [parsePrimaryF, hPP]
            | bnot =>
                have hcore : toksCore (.unop .bnot a) seed =
                    .tilde :: toksCore a (seed + 1) := by simp [toksCore]
                have hform : toksCore (.unop .bnot a) seed ++ rest =
                    .tilde :: (toksCore a (seed + 1) ++ rest) := by
                  rw [hcore]
                  rfl
                have hPP := ihPPc (seed + 1) rest hoka hLit hLP hLB (by
                  have hlenA : 1 ≤ (toksCore a (seed + 1)).length :=
                    toksCore_length_pos a (seed + 1)
                  have hlenCore : (toksCore (.unop .bnot a) seed).length =
                      (toksCore a (seed + 1)).length + 1 := by
                    rw [hcore]
                    simp
                  omega)
                rw [hform]
                simp [parsePrimaryF, hPP]
        | load seg idx =>
            have hok2 : renderIdentOk seg = true ∧ exprOk idx = true := by
              simpa [exprOk] using hok
            obtain ⟨hokseg, hokidx⟩ := hok2
            have hne1 : seg ≠ "size_of" :=
              renderIdentOk_ne_size_of hokseg
            have hne2 : seg ≠ "align_of" :=
              renderIdentOk_ne_align_of hokseg
            have hb1 : (seg == "size_of") = false :=
              Bool.eq_false_iff.mpr (fun h => hne1 (beq_iff_eq.mp h))
            have hb2 : (seg == "align_of") = false :=
              Bool.eq_false_iff.mpr (fun h => hne2 (beq_iff_eq.mp h))
            obtain ⟨_, _, ihPEc, _, _, _, _, _⟩ := ih F (by omega) idx
            have hPE := ihPEc (seed + 1) (.rbracket :: rest) 0 hokidx
              (by intro s r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by
                intro op prec r h
                simp [binopOfTok, binopTokPrec] at h)
              (by
                have hlenI : 1 ≤ (toksCore idx (seed + 1)).length :=
                  toksCore_length_pos idx (seed + 1)
                have hlenCore : (toksCore (.load seg idx) seed).length =
                    (toksCore idx (seed + 1)).length + 3 := by
                  simp [toksCore]
                simp only [List.length_cons] at hb ⊢
                omega)
            have hform : toksCore (.load seg idx) seed ++ rest =
                .ident seg :: .lbracket ::
                  (toksCore idx (seed + 1) ++ .rbracket :: rest) := by
              simp [toksCore, List.append_assoc]
            rw [hform]
            simp [parsePrimaryF, hb1, hb2, hPE]
        | call fn args =>
            have hok2 : renderIdentOk fn = true ∧
                exprListOk args = true := by
              simpa [exprOk] using hok
            obtain ⟨hokfn, hokargs⟩ := hok2
            have hne1 : fn ≠ "size_of" :=
              renderIdentOk_ne_size_of hokfn
            have hne2 : fn ≠ "align_of" :=
              renderIdentOk_ne_align_of hokfn
            have hb1 : (fn == "size_of") = false :=
              Bool.eq_false_iff.mpr (fun h => hne1 (beq_iff_eq.mp h))
            have hb2 : (fn == "align_of") = false :=
              Bool.eq_false_iff.mpr (fun h => hne2 (beq_iff_eq.mp h))
            have hPL : ∀ (l : SurfExprList) (g : Nat) (sd : Nat)
                (r : List Token),
                exprListOk l = true → g ≤ F →
                (∃ r2, r = .rparen :: r2) →
                3 * (toksCoreList l sd).length + r.length + 2 + 25 ≤ g →
                parseExprListF g (toksCoreList l sd ++ r) =
                  some (l, r) := by
              intro l
              refine SurfExprList.rec (motive_1 := fun _ => True)
                (fun _ _ => trivial) (fun _ => trivial)
                (fun _ _ _ _ _ => trivial) (fun _ _ _ => trivial)
                (fun _ _ _ => trivial) (fun _ _ _ => trivial)
                (fun _ _ => trivial) (fun _ _ _ => trivial) ?_ ?_ l
              · intro g sd r _ _ hrp hb
                obtain ⟨r2, rfl⟩ := hrp
                cases g with
                | zero => omega
                | succ G => simp [toksCoreList, parseExprListF]
              · intro e1 rest1 _ ihl g sd r hokL hg hrp hb
                have hok2 : exprOk e1 = true ∧
                    exprListOk rest1 = true := by
                  simpa [exprListOk] using hokL
                obtain ⟨hoke, hoktail⟩ := hok2
                cases rest1 with
                | nil =>
                    obtain ⟨r2, rfl⟩ := hrp
                    cases g with
                    | zero => omega
                    | succ G =>
                        obtain ⟨_, _, ihPEc, _, _, _, _, _⟩ :=
                          ih G (by omega) e1
                        have hlenL : (toksCoreList (.cons e1 .nil) sd).length =
                            (toksCore e1 sd).length := by
                          simp [toksCoreList]
                        have hPE := ihPEc sd (.rparen :: r2) 0 hoke
                          (by intro s r h; cases h)
                          (by intro r h; cases h)
                          (by intro r h; cases h)
                          (by intro r h; cases h)
                          (by
                            intro op prec r3 h
                            simp [binopOfTok, binopTokPrec] at h)
                          (by
                            simp only [List.length_cons] at hb ⊢
                            omega)
                        simp [toksCoreList, parseExprListF, hPE,
                          toksCore_append_ne_rparen]
                | cons e2 rest2 =>
                    cases g with
                    | zero => omega
                    | succ G =>
                        obtain ⟨_, _, ihPEc, _, _, _, _, _⟩ :=
                          ih G (by omega) e1
                        have hlenE : 1 ≤ (toksCore e1 sd).length :=
                          toksCore_length_pos e1 sd
                        have hlenL : (toksCoreList
                            (.cons e1 (.cons e2 rest2)) sd).length =
                            (toksCore e1 sd).length + 1 +
                              (toksCoreList (.cons e2 rest2)
                                (sd + 1)).length := by
                          simp only [toksCoreList, List.length_append,
                            List.length_cons]
                          omega
                        have hPE := ihPEc sd
                          (.comma :: (toksCoreList (.cons e2 rest2)
                            (sd + 1) ++ r)) 0 hoke
                          (by intro s r h; cases h)
                          (by intro r h; cases h)
                          (by intro r h; cases h)
                          (by intro r h; cases h)
                          (by
                            intro op prec r3 h
                            simp [binopOfTok, binopTokPrec] at h)
                          (by
                            simp only [List.length_cons, List.length_append]
                              at hb ⊢
                            omega)
                        have htail := ihl G (sd + 1) r hoktail
                          (by omega) hrp (by omega)
                        have hformL : toksCoreList
                            (.cons e1 (.cons e2 rest2)) sd =
                            toksCore e1 sd ++ .comma ::
                              toksCoreList (.cons e2 rest2) (sd + 1) := by
                          simp [toksCoreList]
                        rw [hformL]
                        simp [parseExprListF, hPE, htail,
                          toksCore_append_ne_rparen]
            have hform : toksCore (.call fn args) seed ++ rest =
                .ident fn :: .lparen ::
                  (toksCoreList args (seed + 1) ++ .rparen :: rest) := by
              simp [toksCore, List.append_assoc]
            have hPL' := hPL args F (seed + 1) (.rparen :: rest) hokargs
              (by omega) ⟨rest, rfl⟩ (by
                have hlenCore : (toksCore (.call fn args) seed).length =
                    (toksCoreList args (seed + 1)).length + 3 := by
                  simp [toksCore]
                simp only [List.length_cons] at hb ⊢
                omega)
            rw [hform]
            simp [parsePrimaryF, hb1, hb2, hPL']
        | sizeQuery isSize ty =>
            have hty : surfaceTypable ty = true := by
              simpa [exprOk] using hok
            cases isSize with
            | true =>
                have hform : toksCore (.sizeQuery true ty) seed ++ rest =
                    .ident "size_of" :: .lparen ::
                      (toksOfTy ty ++ .rparen :: rest) := by
                  simp [toksCore, List.append_assoc]
                have hty2 := parseTyF_toksOfTy ty (.rparen :: rest) F hty (by
                  simp only [toksCore, List.length_append, List.length_cons,
                    List.length_nil] at hb ⊢
                  omega)
                rw [hform]
                simp [parsePrimaryF, hty2]
            | false =>
                have hform : toksCore (.sizeQuery false ty) seed ++ rest =
                    .ident "align_of" :: .lparen ::
                      (toksOfTy ty ++ .rparen :: rest) := by
                  simp [toksCore, List.append_assoc]
                have hty2 := parseTyF_toksOfTy ty (.rparen :: rest) F hty (by
                  simp only [toksCore, List.length_append, List.length_cons,
                    List.length_nil] at hb ⊢
                  omega)
                rw [hform]
                simp [parsePrimaryF, hty2]
        | cast ty a =>
            have hok2 : surfaceTypable ty = true ∧ exprOk a = true := by
              simpa [exprOk] using hok
            obtain ⟨hty, hoka⟩ := hok2
            obtain ⟨_, _, _, ihPEasc, _, _, _, _⟩ := ih F (by omega) a
            have hPE := ihPEasc (seed + 1) ty (.rparen :: rest) hoka hty
              (by intro r h; cases h)
              (by simp [binopOfTok, binopTokPrec])
              (by
                have hlenA : 1 ≤ (toksCore a (seed + 1)).length :=
                  toksCore_length_pos a (seed + 1)
                have hlenCore : (toksCore (.cast ty a) seed).length =
                    (toksCore a (seed + 1)).length +
                      (toksOfTy ty).length + 3 := by
                  simp only [toksCore, List.length_cons,
                    List.length_append, List.length_nil]
                  omega
                simp only [List.length_cons, List.length_append] at hb ⊢
                omega)
            have hform : toksCore (.cast ty a) seed ++ rest =
                .lparen :: (toksCore a (seed + 1) ++
                  .ident "as" :: (toksOfTy ty ++ .rparen :: rest)) := by
              simp [toksCore, List.append_assoc]
            rw [hform]
            simp only [parsePrimaryF]
            rw [hPE]
            rfl
  have hPPc_le : ∀ (g : Nat), g ≤ f → ∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      3 * (toksCore e seed).length + rest.length + 2 + 20 ≤ g →
      parsePrimaryF g (toksCore e seed ++ rest) = some (e, rest) := by
    intro g hg seed rest hok hLit hLP hLB hb
    by_cases hgf : g = f
    · subst hgf
      exact hPPc_f seed rest hok hLit hLP hLB hb
    · exact (ih g (by omega) e).1 seed rest hok hLit hLP hLB hb
  have hPAc_le : ∀ (g : Nat), g ≤ f → ∀ (seed : Nat) (rest : List Token),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      3 * (toksCore e seed).length + rest.length + 2 + 22 ≤ g →
      parseAtomF g (toksCore e seed ++ rest) = some (e, rest) := by
    intro g hg seed rest hok hLit hLP hLB hAs hb
    by_cases hgf : g = f
    · subst hgf
      exact hPAc_f seed rest hok hLit hLP hLB hAs hb
    · exact (ih g (by omega) e).2.1 seed rest hok hLit hLP hLB hAs hb
  have hPEc_le : ∀ (g : Nat), g ≤ f → ∀ (seed : Nat) (rest : List Token)
      (mp : Nat),
      exprOk e = true →
      (∀ s r, rest = .ident s :: r → litSuffixTy s = none) →
      (∀ r, rest ≠ .lparen :: r) → (∀ r, rest ≠ .lbracket :: r) →
      (∀ r, rest ≠ .ident "as" :: r) →
      (∀ op prec r, binopOfTok rest = some (op, prec, r) → prec < mp) →
      3 * (toksCore e seed).length + rest.length + 2 + 23 ≤ g →
      parseExprF g mp (toksCore e seed ++ rest) = some (e, rest) := by
    intro g hg seed rest mp hok hLit hLP hLB hAs hStop hb
    by_cases hgf : g = f
    · subst hgf
      exact hPEc_f seed rest mp hok hLit hLP hLB hAs hStop hb
    · exact (ih g (by omega) e).2.2.1 seed rest mp hok hLit hLP hLB hAs
        hStop hb
  have hPEasc_le : ∀ (g : Nat), g ≤ f → ∀ (seed : Nat) (ty : Ty)
      (rest : List Token),
      exprOk e = true → surfaceTypable ty = true →
      (∀ r, rest ≠ .ident "as" :: r) → binopOfTok rest = none →
      3 * (toksCore e seed).length +
        (1 + (toksOfTy ty).length + rest.length) + 2 + 25 ≤ g →
      parseExprF g 0
        (toksCore e seed ++ .ident "as" :: (toksOfTy ty ++ rest)) =
        some (.cast ty e, rest) := by
    intro g hg seed ty rest hok hty hAsRest hStop0 hb
    by_cases hgf : g = f
    · subst hgf
      exact hPEasc_f seed ty rest hok hty hAsRest hStop0 hb
    · exact (ih g (by omega) e).2.2.2.1 seed ty rest hok hty hAsRest
        hStop0 hb
  obtain ⟨hPPp, hPAp, hPEp, hPEasp⟩ :=
    paren_of_core_le hPPc_le hPAc_le hPEc_le hPEasc_le
  exact ⟨hPPc_f, hPAc_f, hPEc_f, hPEasc_f, hPPp, hPAp, hPEp, hPEasp⟩


/-- Typedness of a core expression list (for `desugar_surfOfCore`). -/
def exprListTyped (scope : Scope) : ExprList → Bool
  | .nil => true
  | .cons e rest => exprTyped scope e && exprListTyped scope rest

theorem parseExpr_toksParen (e : SurfExpr) (seed : Nat)
    (hok : exprOk e = true) :
    parseExpr (toksParen e seed) = some (e, []) := by
  have h := (parse_all (3 * (toksParen e seed).length + 1000) e).2.2.2.2.2.2.1
    seed [] 0 hok
    (by intro s r h; cases h)
    (by intro r h; cases h)
    (by intro r h; cases h)
    (by intro r h; cases h)
    (by intro op prec r h; simp [binopOfTok] at h)
    (by simp)
  unfold parseExpr
  simpa using h

theorem typeOfSurf_desugar_surfOfCore (scope : Scope) :
    ∀ (e : CoreExpr) (e' : SurfExpr), surfOfCore e = some e' →
      exprTyped scope e = true →
      typeOfSurf scope e' = typeOfExpr scope e ∧
        desugarExpr scope e' = some e := by
  intro e
  refine CoreExpr.rec (motive_2 := fun l => ∀ (l' : SurfExprList),
    surfOfCoreList l = some l' → exprListTyped scope l = true →
    desugarExprList scope l' = some l) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ e
  · intro ty bits e' hs hty
    simp [surfOfCore] at hs
    subst hs
    have hb : BitVec.ofNat 128 bits.toNat = bits := by
      apply BitVec.eq_of_toNat_eq
      rw [BitVec.toNat_ofNat]
      exact Nat.mod_eq_of_lt bits.isLt
    have hw : ty.scalarWidth ≤ 128 := by
      cases ty <;> simp [Ty.scalarWidth]
    have hpos : 0 < 2 ^ ty.scalarWidth := Nat.pow_pos (by decide)
    have hmaskEq : (Val.maskToWidth ty.scalarWidth bits).toNat =
        bits.toNat % 2 ^ ty.scalarWidth := by
      have h1 : bits.toNat % 2 ^ ty.scalarWidth < 2 ^ 128 := by
        have hm := Nat.mod_lt bits.toNat hpos
        have hle : 2 ^ ty.scalarWidth ≤ 2 ^ 128 :=
          Nat.pow_le_pow_right (by decide) hw
        omega
      simp [Val.maskToWidth, BitVec.toNat_ofNat, Nat.mod_eq_of_lt h1]
    have hty2 : (Val.maskToWidth ty.scalarWidth bits).toNat = bits.toNat := by
      have h := hty
      simp only [exprTyped, Bool.and_eq_true, beq_iff_eq] at h
      exact h.2
    rw [hmaskEq] at hty2
    have hlt : bits.toNat < 2 ^ ty.scalarWidth := by
      by_cases hlt : bits.toNat < 2 ^ ty.scalarWidth
      · exact hlt
      · have hmodlt : bits.toNat % 2 ^ ty.scalarWidth < 2 ^ ty.scalarWidth :=
          Nat.mod_lt _ hpos
        omega
    constructor
    · rfl
    · simp [desugarExpr, hb, hlt]
  · intro name e' hs _
    simp [surfOfCore] at hs
    subst hs
    exact ⟨rfl, rfl⟩
  · intro ty op a b iha ihb e' hs hty
    have hty2 : ((exprTyped scope a = true ∧ exprTyped scope b = true) ∧
        typeOfExpr scope a = some ty) ∧ typeOfExpr scope b = some ty := by
      simpa [exprTyped, beq_iff_eq] using hty
    have htya : exprTyped scope a = true := hty2.1.1.1
    have htyb : exprTyped scope b = true := hty2.1.1.2
    have htA : typeOfExpr scope a = some ty := hty2.1.2
    have htB : typeOfExpr scope b = some ty := hty2.2
    cases ha : surfOfCore a with
    | none => simp [surfOfCore, ha] at hs
    | some a' =>
        cases hb : surfOfCore b with
        | none => simp [surfOfCore, ha, hb] at hs
        | some b' =>
            simp [surfOfCore, ha, hb] at hs
            subst hs
            obtain ⟨hta, hda⟩ := iha a' ha htya
            obtain ⟨htb, hdb⟩ := ihb b' hb htyb
            constructor
            · rw [show typeOfSurf scope (.binop op a' b') =
                  typeOfSurf scope a' from rfl, hta, htA]
              rfl
            · simp [desugarExpr, hta, htb, htA, htB, hda, hdb, beq_iff_eq]
  · intro ty op a iha e' hs hty
    have hty2 : exprTyped scope a = true ∧
        typeOfExpr scope a = some ty := by
      simpa [exprTyped, beq_iff_eq] using hty
    have htya : exprTyped scope a = true := hty2.1
    have htA : typeOfExpr scope a = some ty := hty2.2
    cases ha : surfOfCore a with
    | none => simp [surfOfCore, ha] at hs
    | some a' =>
        simp [surfOfCore, ha] at hs
        subst hs
        obtain ⟨hta, hda⟩ := iha a' ha htya
        constructor
        · rw [show typeOfSurf scope (.unop op a') =
              typeOfSurf scope a' from rfl, hta, htA]
          rfl
        · simp [desugarExpr, hta, htA, hda]
  · intro seg idx ty ihidx e' hs hty
    have hty2 : exprTyped scope idx = true ∧ ty = .i32 := by
      simpa [exprTyped] using hty
    have htyidx : exprTyped scope idx = true := hty2.1
    have hty32 : ty = .i32 := hty2.2
    subst hty32
    cases ha : surfOfCore idx with
    | none => simp [surfOfCore, ha] at hs
    | some a' =>
        simp [surfOfCore, ha] at hs
        subst hs
        have hseg : segmentOfName (segmentName seg) = some seg := by
          cases seg <;> rfl
        obtain ⟨-, hda⟩ := ihidx a' ha htyidx
        constructor
        · rfl
        · simp [desugarExpr, hseg, hda]
  · intro ty e' hs _
    simp [surfOfCore] at hs
    subst hs
    exact ⟨rfl, by simp [desugarExpr]⟩
  · intro ty e' hs _
    simp [surfOfCore] at hs
    subst hs
    exact ⟨rfl, by simp [desugarExpr]⟩
  · intro fs idx e' hs _
    simp [surfOfCore] at hs
  · intro op a b iha ihb e' hs hty
    have hki : ∀ i : Nat, i < 2 ^ 128 →
        (BitVec.ofNat 128 i).toNat = i := by
      intro i hi
      rw [BitVec.toNat_ofNat]
      exact Nat.mod_eq_of_lt hi
    have hb0_of : isLitZero b = true → b = .lit .i32 0 := by
      intro hzero
      cases b with
      | lit tyb bitsb =>
          have h1 : (tyb == .i32) = true ∧ bitsb.toNat = 0 := by
            simpa [isLitZero, beq_iff_eq] using hzero
          obtain ⟨h1a, h1b⟩ := h1
          have htyb : tyb = .i32 := beq_iff_eq.mp h1a
          subst htyb
          have hbits : bitsb = 0 := by
            apply BitVec.eq_of_toNat_eq
            rw [h1b]
            rfl
          rw [hbits]
      | _ => simp [isLitZero] at hzero
    cases op with
    | extract8 i =>
        have hty2 : (exprTyped scope a = true ∧ isLitZero b = true) ∧
            i < 2 ^ Ty.i32.scalarWidth := by
          simpa [exprTyped] using hty
        have htya : exprTyped scope a = true := hty2.1.1
        have hzero : isLitZero b = true := hty2.1.2
        have hib : i < 2 ^ Ty.i32.scalarWidth := hty2.2
        have h128 : i < 2 ^ 128 := by
          have hle : (2 : Nat) ^ Ty.i32.scalarWidth ≤ 2 ^ 128 :=
            Nat.pow_le_pow_right (by decide) (by decide)
          omega
        have hb0 : b = .lit .i32 0 := hb0_of hzero
        cases ha : surfOfCore a with
        | none => simp [surfOfCore, ha] at hs
        | some a' =>
            simp [surfOfCore, surfOfCoreList, ha] at hs
            subst hs
            obtain ⟨-, hda⟩ := iha a' ha htya
            constructor
            · simp [typeOfSurf, laneOfName, typeOfExpr]
            · simp [desugarExpr, desugarExprList, laneOfName, hda, litNatOf,
                hki i h128, hib, hb0]
    | extract16 i =>
        have hty2 : (exprTyped scope a = true ∧ isLitZero b = true) ∧
            i < 2 ^ Ty.i32.scalarWidth := by
          simpa [exprTyped] using hty
        have htya : exprTyped scope a = true := hty2.1.1
        have hzero : isLitZero b = true := hty2.1.2
        have hib : i < 2 ^ Ty.i32.scalarWidth := hty2.2
        have h128 : i < 2 ^ 128 := by
          have hle : (2 : Nat) ^ Ty.i32.scalarWidth ≤ 2 ^ 128 :=
            Nat.pow_le_pow_right (by decide) (by decide)
          omega
        have hb0 : b = .lit .i32 0 := hb0_of hzero
        cases ha : surfOfCore a with
        | none => simp [surfOfCore, ha] at hs
        | some a' =>
            simp [surfOfCore, surfOfCoreList, ha] at hs
            subst hs
            obtain ⟨-, hda⟩ := iha a' ha htya
            constructor
            · simp [typeOfSurf, laneOfName, typeOfExpr]
            · simp [desugarExpr, desugarExprList, laneOfName, hda, litNatOf,
                hki i h128, hib, hb0]
    | insert8 i =>
        have hty2 : (exprTyped scope a = true ∧ exprTyped scope b = true) ∧
            i < 2 ^ Ty.i32.scalarWidth := by
          simpa [exprTyped] using hty
        have htya : exprTyped scope a = true := hty2.1.1
        have htyb : exprTyped scope b = true := hty2.1.2
        have hib : i < 2 ^ Ty.i32.scalarWidth := hty2.2
        have h128 : i < 2 ^ 128 := by
          have hle : (2 : Nat) ^ Ty.i32.scalarWidth ≤ 2 ^ 128 :=
            Nat.pow_le_pow_right (by decide) (by decide)
          omega
        cases ha : surfOfCore a with
        | none => simp [surfOfCore, ha] at hs
        | some a' =>
            cases hb : surfOfCore b with
            | none => simp [surfOfCore, ha, hb] at hs
            | some b' =>
                simp [surfOfCore, surfOfCoreList, ha, hb] at hs
                subst hs
                obtain ⟨-, hda⟩ := iha a' ha htya
                obtain ⟨-, hdb⟩ := ihb b' hb htyb
                constructor
                · simp [typeOfSurf, laneOfName, typeOfExpr]
                · simp [desugarExpr, desugarExprList, laneOfName, hda, hdb,
                    litNatOf, hki i h128, hib]
    | insert16 i =>
        have hty2 : (exprTyped scope a = true ∧ exprTyped scope b = true) ∧
            i < 2 ^ Ty.i32.scalarWidth := by
          simpa [exprTyped] using hty
        have htya : exprTyped scope a = true := hty2.1.1
        have htyb : exprTyped scope b = true := hty2.1.2
        have hib : i < 2 ^ Ty.i32.scalarWidth := hty2.2
        have h128 : i < 2 ^ 128 := by
          have hle : (2 : Nat) ^ Ty.i32.scalarWidth ≤ 2 ^ 128 :=
            Nat.pow_le_pow_right (by decide) (by decide)
          omega
        cases ha : surfOfCore a with
        | none => simp [surfOfCore, ha] at hs
        | some a' =>
            cases hb : surfOfCore b with
            | none => simp [surfOfCore, ha, hb] at hs
            | some b' =>
                simp [surfOfCore, surfOfCoreList, ha, hb] at hs
                subst hs
                obtain ⟨-, hda⟩ := iha a' ha htya
                obtain ⟨-, hdb⟩ := ihb b' hb htyb
                constructor
                · simp [typeOfSurf, laneOfName, typeOfExpr]
                · simp [desugarExpr, desugarExprList, laneOfName, hda, hdb,
                    litNatOf, hki i h128, hib]
    | popcnt8 =>
        have hty2 : exprTyped scope a = true ∧ isLitZero b = true := by
          simpa [exprTyped] using hty
        obtain ⟨htya, hzero⟩ := hty2
        have hb0 : b = .lit .i32 0 := hb0_of hzero
        cases ha : surfOfCore a with
        | none => simp [surfOfCore, ha] at hs
        | some a' =>
            simp [surfOfCore, surfOfCoreList, ha] at hs
            subst hs
            obtain ⟨-, hda⟩ := iha a' ha htya
            constructor
            · simp [typeOfSurf, laneOfName, typeOfExpr]
            · simp [desugarExpr, desugarExprList, laneOfName, hda, hb0]
    | splat8 =>
        have hty2 : exprTyped scope a = true ∧ isLitZero b = true := by
          simpa [exprTyped] using hty
        obtain ⟨htya, hzero⟩ := hty2
        have hb0 : b = .lit .i32 0 := hb0_of hzero
        cases ha : surfOfCore a with
        | none => simp [surfOfCore, ha] at hs
        | some a' =>
            simp [surfOfCore, surfOfCoreList, ha] at hs
            subst hs
            obtain ⟨-, hda⟩ := iha a' ha htya
            constructor
            · simp [typeOfSurf, laneOfName, typeOfExpr]
            · simp [desugarExpr, desugarExprList, laneOfName, hda, hb0]
    | splat16 =>
        have hty2 : exprTyped scope a = true ∧ isLitZero b = true := by
          simpa [exprTyped] using hty
        obtain ⟨htya, hzero⟩ := hty2
        have hb0 : b = .lit .i32 0 := hb0_of hzero
        cases ha : surfOfCore a with
        | none => simp [surfOfCore, ha] at hs
        | some a' =>
            simp [surfOfCore, surfOfCoreList, ha] at hs
            subst hs
            obtain ⟨-, hda⟩ := iha a' ha htya
            constructor
            · simp [typeOfSurf, laneOfName, typeOfExpr]
            · simp [desugarExpr, desugarExprList, laneOfName, hda, hb0]
    | _ =>
        have hty2 : exprTyped scope a = true ∧ exprTyped scope b = true := by
          simpa [exprTyped] using hty
        obtain ⟨htya, htyb⟩ := hty2
        cases ha : surfOfCore a with
        | none => simp [surfOfCore, ha] at hs
        | some a' =>
            cases hb : surfOfCore b with
            | none => simp [surfOfCore, ha, hb] at hs
            | some b' =>
                simp [surfOfCore, surfOfCoreList, ha, hb] at hs
                subst hs
                obtain ⟨-, hda⟩ := iha a' ha htya
                obtain ⟨-, hdb⟩ := ihb b' hb htyb
                constructor
                · simp [typeOfSurf, laneOfName, typeOfExpr]
                · simp [desugarExpr, desugarExprList, laneOfName, hda, hdb]
  · intro ty a iha e' hs hty
    have hty2 : (exprTyped scope a = true ∧ surfaceTypable ty = true) ∧
        ty.isScalar = true := by
      simpa [exprTyped] using hty
    have htya : exprTyped scope a = true := hty2.1.1
    cases ha : surfOfCore a with
    | none => simp [surfOfCore, ha] at hs
    | some a' =>
        simp [surfOfCore, ha] at hs
        subst hs
        obtain ⟨-, hda⟩ := iha a' ha htya
        constructor
        · simp [typeOfSurf, typeOfExpr]
        · simp [desugarExpr, hda]
  · intro ty tag payload _ e' hs _
    simp [surfOfCore] at hs
  · intro ty fields _ e' hs _
    simp [surfOfCore] at hs
  · intro l' hs _
    simp [surfOfCoreList] at hs
    subst hs
    rfl
  · intro hd tl ihd ihtl l' hs hty
    have hty2 : exprTyped scope hd = true ∧
        exprListTyped scope tl = true := by
      simpa [exprListTyped] using hty
    obtain ⟨htyhd, htytl⟩ := hty2
    cases ha : surfOfCore hd with
    | none => simp [surfOfCoreList, ha] at hs
    | some a' =>
        cases hb : surfOfCoreList tl with
        | none => simp [surfOfCoreList, ha, hb] at hs
        | some b' =>
            simp [surfOfCoreList, ha, hb] at hs
            subst hs
            obtain ⟨-, hda⟩ := ihd a' ha htyhd
            have hdb := ihtl b' hb htytl
            simp [desugarExprList, hda, hdb]


theorem validToken_toksOfTy (ty : Ty) (hty : surfaceTypable ty = true) :
    ∀ t ∈ toksOfTy ty, validToken t = true := by
  refine Ty.rec (motive_2 := fun _ => True) ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ty hty
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ t ht
    simp [toksOfTy, tyNameOf] at ht
    subst ht
    decide
  · intro _ _ hty
    simp [surfaceTypable] at hty
  · intro _ _ _ hty
    simp [surfaceTypable] at hty
  · intro e ismut ih htySlice t ht
    have he : surfaceTypable e = true := by
      simpa [surfaceTypable] using htySlice
    cases ismut with
    | true =>
        have ht2 : t = .amp ∨ t = .ident "mut" ∨ t = .lbracket ∨
            t ∈ toksOfTy e ∨ t = .rbracket := by
          simpa [toksOfTy, or_assoc] using ht
        rcases ht2 with rfl | rfl | rfl | ht | rfl
        · rfl
        · decide
        · rfl
        · exact ih he t ht
        · rfl
    | false =>
        have ht2 : t = .amp ∨ t = .lbracket ∨ t ∈ toksOfTy e ∨
            t = .rbracket := by
          simpa [toksOfTy, or_assoc] using ht
        rcases ht2 with rfl | rfl | ht | rfl
        · rfl
        · rfl
        · exact ih he t ht
        · rfl
  · trivial
  · intro _ _ _
    trivial

theorem validToken_extraParen (seed : Nat) (t : Token)
    (ht : t ∈ extraParen seed) : validToken t = true := by
  by_cases hc : seed % 2 == 0
  · simp [extraParen, hc] at ht
    subst ht
    rfl
  · simp [extraParen, hc] at ht

theorem validToken_extraCloseParen (seed : Nat) (t : Token)
    (ht : t ∈ extraCloseParen seed) : validToken t = true := by
  by_cases hc : seed % 2 == 0
  · simp [extraCloseParen, hc] at ht
    subst ht
    rfl
  · simp [extraCloseParen, hc] at ht

theorem validToken_toksParen (e : SurfExpr) :
    ∀ (seed : Nat), exprOk e = true →
      ∀ t ∈ toksParen e seed, validToken t = true := by
  refine SurfExpr.rec (motive_2 := fun l => ∀ (seed : Nat),
    exprListOk l = true →
    ∀ t ∈ toksCoreList l seed, validToken t = true)
    ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ e
  · intro ty n seed _ t ht
    have ht2 : t ∈ extraParen seed ∨ t ∈ toksCore (.lit ty n) seed ∨
        t ∈ extraCloseParen seed := by
      simpa [toksParen, List.mem_append, or_assoc] using ht
    rcases ht2 with ht | ht | ht
    · exact validToken_extraParen seed t ht
    · simp only [toksCore, List.mem_cons, List.mem_singleton] at ht
      by_cases h32 : (ty == .i32) = true
      · simp [h32] at ht
        subst ht
        rfl
      · simp [h32] at ht
        rcases ht with rfl | rfl
        · rfl
        · cases ty with
          | i8 => decide
          | i16 => decide
          | u8 => decide
          | u16 => decide
          | i32 => decide
          | i64 => decide
          | fix16 => decide
          | q15 => decide
          | q12 => decide
          | bam16 => decide
          | v128 => decide
          | void => decide
          | sliceTy e m =>
              show validToken (.ident "_") = true
              decide
          | structTy fs =>
              show validToken (.ident "_") = true
              decide
          | enumTy n ps =>
              show validToken (.ident "_") = true
              decide
    · exact validToken_extraCloseParen seed t ht
  · intro name seed hok t ht
    have hvalid : validToken (.ident name) = true := by
      have h1 : renderIdentOk name = true := by
        simpa [exprOk] using hok
      simp only [renderIdentOk, Bool.and_eq_true] at h1
      exact h1.1.1
    have ht2 : t ∈ extraParen seed ∨ t ∈ toksCore (.var name) seed ∨
        t ∈ extraCloseParen seed := by
      simpa [toksParen, List.mem_append, or_assoc] using ht
    rcases ht2 with ht | ht | ht
    · exact validToken_extraParen seed t ht
    · simp [toksCore] at ht
      subst ht
      exact hvalid
    · exact validToken_extraCloseParen seed t ht
  · intro op a b iha ihb seed hok t ht
    have hok2 : exprOk a = true ∧ exprOk b = true := by
      simpa [exprOk] using hok
    obtain ⟨hoka, hokb⟩ := hok2
    have ht2 : t ∈ extraParen seed ∨
        t ∈ toksCore (.binop op a b) seed ∨
        t ∈ extraCloseParen seed := by
      simpa [toksParen, List.mem_append, or_assoc] using ht
    rcases ht2 with ht | ht | ht
    · exact validToken_extraParen seed t ht
    · simp only [toksCore, List.mem_cons, List.mem_append, List.not_mem_nil,
        or_false, or_assoc] at ht
      rcases ht with rfl | ht | ht | ht | rfl
      · rfl
      · exact iha (seed + 1) hoka t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
      · cases op <;>
          simp only [opTokS, List.mem_cons, List.mem_singleton,
            List.not_mem_nil, or_false, or_self] at ht <;>
          subst ht <;> rfl
      · exact ihb (seed + 2) hokb t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
      · rfl
    · exact validToken_extraCloseParen seed t ht
  · intro op a iha seed hok t ht
    have hoka : exprOk a = true := by
      simpa [exprOk] using hok
    have ht2 : t ∈ extraParen seed ∨
        t ∈ toksCore (.unop op a) seed ∨
        t ∈ extraCloseParen seed := by
      simpa [toksParen, List.mem_append, or_assoc] using ht
    rcases ht2 with ht | ht | ht
    · exact validToken_extraParen seed t ht
    · cases op with
      | neg =>
          simp only [toksCore, List.mem_cons, List.mem_append,
            List.not_mem_nil, or_false, or_assoc] at ht
          rcases ht with rfl | ht
          · rfl
          · exact iha (seed + 1) hoka t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
      | lnot =>
          simp only [toksCore, List.mem_cons, List.mem_append,
            List.not_mem_nil, or_false, or_assoc] at ht
          rcases ht with rfl | ht
          · rfl
          · exact iha (seed + 1) hoka t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
      | bnot =>
          simp only [toksCore, List.mem_cons, List.mem_append,
            List.not_mem_nil, or_false, or_assoc] at ht
          rcases ht with rfl | ht
          · rfl
          · exact iha (seed + 1) hoka t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
    · exact validToken_extraCloseParen seed t ht
  · intro seg idx ihidx seed hok t ht
    have hok2 : renderIdentOk seg = true ∧ exprOk idx = true := by
      simpa [exprOk] using hok
    obtain ⟨hokseg, hokidx⟩ := hok2
    have hvalid : validToken (.ident seg) = true := by
      simp only [renderIdentOk, Bool.and_eq_true] at hokseg
      exact hokseg.1.1
    have ht2 : t ∈ extraParen seed ∨
        t ∈ toksCore (.load seg idx) seed ∨
        t ∈ extraCloseParen seed := by
      simpa [toksParen, List.mem_append, or_assoc] using ht
    rcases ht2 with ht | ht | ht
    · exact validToken_extraParen seed t ht
    · simp only [toksCore, List.mem_cons, List.mem_append,
        List.not_mem_nil, or_false, or_assoc] at ht
      rcases ht with rfl | rfl | ht | rfl
      · exact hvalid
      · rfl
      · exact ihidx (seed + 1) hokidx t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
      · rfl
    · exact validToken_extraCloseParen seed t ht
  · intro fn args ihargs seed hok t ht
    have hok2 : renderIdentOk fn = true ∧ exprListOk args = true := by
      simpa [exprOk] using hok
    obtain ⟨hokfn, hokargs⟩ := hok2
    have hvalid : validToken (.ident fn) = true := by
      simp only [renderIdentOk, Bool.and_eq_true] at hokfn
      exact hokfn.1.1
    have ht2 : t ∈ extraParen seed ∨
        t ∈ toksCore (.call fn args) seed ∨
        t ∈ extraCloseParen seed := by
      simpa [toksParen, List.mem_append, or_assoc] using ht
    rcases ht2 with ht | ht | ht
    · exact validToken_extraParen seed t ht
    · simp only [toksCore, List.mem_cons, List.mem_append,
        List.not_mem_nil, or_false, or_assoc] at ht
      rcases ht with rfl | rfl | ht | rfl
      · exact hvalid
      · rfl
      · exact ihargs (seed + 1) hokargs t ht
      · rfl
    · exact validToken_extraCloseParen seed t ht
  · intro isSize ty seed hok t ht
    have hty : surfaceTypable ty = true := by
      simpa [exprOk] using hok
    have ht2 : t ∈ extraParen seed ∨
        t ∈ toksCore (.sizeQuery isSize ty) seed ∨
        t ∈ extraCloseParen seed := by
      simpa [toksParen, List.mem_append, or_assoc] using ht
    rcases ht2 with ht | ht | ht
    · exact validToken_extraParen seed t ht
    · simp only [toksCore, List.mem_cons, List.mem_append,
        List.not_mem_nil, or_false, or_assoc] at ht
      rcases ht with rfl | rfl | ht | rfl
      · cases isSize <;> decide
      · rfl
      · exact validToken_toksOfTy ty hty t ht
      · rfl
    · exact validToken_extraCloseParen seed t ht
  · intro ty e ihe seed hok t ht
    have hok2 : surfaceTypable ty = true ∧ exprOk e = true := by
      simpa [exprOk] using hok
    obtain ⟨hty, hoke⟩ := hok2
    have ht2 : t ∈ extraParen seed ∨
        t ∈ toksCore (.cast ty e) seed ∨
        t ∈ extraCloseParen seed := by
      simpa [toksParen, List.mem_append, or_assoc] using ht
    rcases ht2 with ht | ht | ht
    · exact validToken_extraParen seed t ht
    · simp only [toksCore, List.mem_cons, List.mem_append,
        List.not_mem_nil, or_false, or_assoc] at ht
      rcases ht with rfl | ht | ht | ht | rfl
      · rfl
      · exact ihe (seed + 1) hoke t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
      · subst ht
        decide
      · exact validToken_toksOfTy ty hty t ht
      · rfl
    · exact validToken_extraCloseParen seed t ht
  · intro seed _ t ht
    simp [toksCoreList] at ht
  · intro hd tl ihd ihtl seed hok t ht
    have hok2 : exprOk hd = true ∧ exprListOk tl = true := by
      simpa [exprListOk] using hok
    obtain ⟨hokhd, hoktl⟩ := hok2
    by_cases htl : tl = .nil
    · have hform : toksCoreList (.cons hd tl) seed =
          toksCore hd seed := by
        rw [htl]
        simp [toksCoreList]
      rw [hform] at ht
      exact ihd seed hokhd t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
    · have hform : toksCoreList (.cons hd tl) seed =
          toksCore hd seed ++ .comma :: toksCoreList tl (seed + 1) := by
        cases tl with
        | nil => exact absurd rfl htl
        | cons e2 rest2 => simp [toksCoreList]
      rw [hform] at ht
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil,
        or_false, or_assoc] at ht
      rcases ht with ht | rfl | ht
      · exact ihd seed hokhd t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
      · rfl
      · exact ihtl (seed + 1) hoktl t ht

theorem lex_parse_desugar_render_expr (scope : Scope) (e : CoreExpr)
    (e' : SurfExpr) (seed : Nat)
    (hsurf : surfOfCore e = some e') (hty : exprTyped scope e = true)
    (hok : exprOk e' = true) :
    lex (ofBytesList (joinBytes (toksParen e' seed) seed)) =
        some (toksParen e' seed) ∧
      parseExpr (toksParen e' seed) = some (e', []) ∧
      desugarExpr scope e' = some e := by
  refine ⟨?_, parseExpr_toksParen e' seed hok,
    (typeOfSurf_desugar_surfOfCore scope e e' hsurf hty).2⟩
  exact lex_renderTokensJoin _ _ (fun t ht =>
    validToken_toksParen e' seed hok t ht)

mutual
/-- Fragment predicate for the desugar round-trip: no `catchBreak`,
    canonical store windows, `__call_void` call results, and
    assign/return type matches (so desugaring inserts no casts). -/
def coreStmtOk (retTy : Ty) (scope : Scope) : CoreStmt → Bool
  | .skip => true
  | .seq a b => coreStmtOk retTy scope a && coreStmtOk retTy scope b
  | .assign name e => exprTyped scope e &&
      (match scopeTy scope name with
       | none => true
       | some ty => decide (typeOfExpr scope e = some ty))
  | .store slice idx ty e => exprTyped scope idx && exprTyped scope e &&
      decide (slice = SliceRef.mk slice.seg 0 (segSize slice.seg) true) &&
      (match surfOfCore e with
       | some e' => (typeOfSurf scope e' == some ty)
       | none => false)
  | .callStmt _ args result =>
      exprListTyped scope args && decide (result = "__call_void")
  | .assignComptime _ _ args => exprListTyped scope args
  | .comptimeFor _ _ _ body => coreStmtOk retTy scope body
  | .bakeLut _ vals => exprListTyped scope vals
  | .ifStmt c t e =>
      exprTyped scope c && coreStmtOk retTy scope t &&
        coreStmtOk retTy scope e
  | .whileStmt c b => exprTyped scope c && coreStmtOk retTy scope b
  | .matchStmt s arms d =>
      exprTyped scope s && coreArmListOk retTy scope arms &&
        coreStmtOk retTy scope d
  | .breakStmt => true
  | .catchBreak _ _ => false
  | .returnStmt e =>
      exprTyped scope e && decide (typeOfExpr scope e = some retTy)

def coreArmListOk (retTy : Ty) (scope : Scope) : ArmList → Bool
  | .nil => true
  | .cons _ body rest =>
      coreStmtOk retTy scope body && coreArmListOk retTy scope rest
end

theorem desugarExprList_surfOfCoreList (scope : Scope) :
    ∀ (l : ExprList) (l' : SurfExprList), surfOfCoreList l = some l' →
      exprListTyped scope l = true →
      desugarExprList scope l' = some l := by
  intro l
  refine ExprList.rec (motive_1 := fun e => ∀ (e' : SurfExpr),
    surfOfCore e = some e' → exprTyped scope e = true →
    desugarExpr scope e' = some e)
    (fun _ _ e' hs h => (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ e' hs h => (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ _ _ _ _ _ e' hs h =>
      (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ _ _ _ e' hs h => (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ _ _ _ e' hs h => (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ e' hs h => (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ e' hs h => (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ _ e' hs h => (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ _ _ _ _ e' hs h =>
      (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ _ _ e' hs h => (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ _ _ _ e' hs h =>
      (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    (fun _ _ _ e' hs h => (typeOfSurf_desugar_surfOfCore scope _ e' hs h).2)
    ?_ ?_ l
  · intro l' hs _
    simp [surfOfCoreList] at hs
    subst hs
    rfl
  · intro hd tl _ ihtl l' hs hty
    have hty2 : exprTyped scope hd = true ∧
        exprListTyped scope tl = true := by
      simpa [exprListTyped] using hty
    obtain ⟨htyhd, htytl⟩ := hty2
    cases ha : surfOfCore hd with
    | none => simp [surfOfCoreList, ha] at hs
    | some a' =>
        cases hb : surfOfCoreList tl with
        | none => simp [surfOfCoreList, ha, hb] at hs
        | some b' =>
            simp [surfOfCoreList, ha, hb] at hs
            subst hs
            have hda := (typeOfSurf_desugar_surfOfCore scope hd a' ha
              htyhd).2
            have hdb := ihtl b' hb htytl
            simp [desugarExprList, hda, hdb]

theorem desugar_surfStmtOfCore (retTy : Ty) (scope : Scope) :
    ∀ (s : CoreStmt) (s' : SurfStmt), surfStmtOfCore s = some s' →
      coreStmtOk retTy scope s = true →
      desugarStmt retTy scope s' = some s := by
  intro s
  refine CoreStmt.rec (motive_2 := fun arms => ∀ (arms' : SurfArmList),
    surfArmOfCore arms = some arms' →
    coreArmListOk retTy scope arms = true →
    desugarArmList retTy scope arms' = some arms)
    ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ s
  · intro s' hs _
    simp [surfStmtOfCore] at hs
    subst hs
    simp [desugarStmt]
  · intro a b iha ihb s' hs hty
    have hty2 : coreStmtOk retTy scope a = true ∧
        coreStmtOk retTy scope b = true := by
      simpa [coreStmtOk] using hty
    obtain ⟨htya, htyb⟩ := hty2
    cases ha : surfStmtOfCore a with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        cases hb : surfStmtOfCore b with
        | none => simp [surfStmtOfCore, ha, hb] at hs
        | some b' =>
            simp [surfStmtOfCore, ha, hb] at hs
            subst hs
            have hda := iha a' ha htya
            have hdb := ihb b' hb htyb
            simp [desugarStmt, desugarStmtList, seqOfList, hda, hdb]
  · intro name e s' hs hty
    have hty2 : exprTyped scope e = true ∧
        (match scopeTy scope name with
         | none => true
         | some ty => decide (typeOfExpr scope e = some ty)) = true := by
      simpa [coreStmtOk] using hty
    obtain ⟨htye, htyc⟩ := hty2
    cases ha : surfOfCore e with
    | none => simp [surfStmtOfCore, ha] at hs
    | some e' =>
        simp [surfStmtOfCore, ha] at hs
        subst hs
        have hda := (typeOfSurf_desugar_surfOfCore scope e e' ha htye).2
        cases hsc : scopeTy scope name with
        | none => simp [desugarStmt, hsc, hda]
        | some ty =>
            have htype : typeOfExpr scope e = some ty := by
              have hc : decide (typeOfExpr scope e = some ty) = true := by
                simpa [hsc] using htyc
              exact of_decide_eq_true hc
            simp [desugarStmt, hsc, hda, htype, beq_iff_eq]
  · intro slice idx ty e s' hs hty
    have hty2 : ((exprTyped scope idx = true ∧ exprTyped scope e = true) ∧
        (slice = SliceRef.mk slice.seg 0 (segSize slice.seg) true)) ∧
        (match surfOfCore e with
         | some e' => (typeOfSurf scope e' == some ty)
         | none => false) = true := by
      simpa [coreStmtOk] using hty
    have htyidx : exprTyped scope idx = true := hty2.1.1.1
    have htye : exprTyped scope e = true := hty2.1.1.2
    have hcanon : slice =
        SliceRef.mk slice.seg 0 (segSize slice.seg) true := hty2.1.2
    have htycond := hty2.2
    cases ha : surfOfCore idx with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        cases hb : surfOfCore e with
        | none => simp [surfStmtOfCore, ha, hb] at hs
        | some b' =>
            simp [surfStmtOfCore, ha, hb] at hs
            subst hs
            have hseg : segmentOfName (segmentName slice.seg) =
                some slice.seg := by
              cases hseg2 : slice.seg <;> rfl
            have htySurf : typeOfSurf scope b' = some ty := by
              rw [hb] at htycond
              exact beq_iff_eq.mp htycond
            have hda := (typeOfSurf_desugar_surfOfCore scope idx a' ha
              htyidx).2
            have hdb := (typeOfSurf_desugar_surfOfCore scope e b' hb
              htye).2
            simp [desugarStmt, hseg, htySurf, hda, hdb]
            rw [hcanon]
  · intro fn args result s' hs hty
    have hty2 : exprListTyped scope args = true ∧
        result = "__call_void" := by
      simpa [coreStmtOk] using hty
    obtain ⟨htyargs, hret⟩ := hty2
    cases ha : surfOfCoreList args with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        simp [surfStmtOfCore, ha] at hs
        subst hs
        have hda := desugarExprList_surfOfCoreList scope args a' ha htyargs
        simp [desugarStmt, hda, hret]
  · intro name fn args s' hs hty
    have htyargs : exprListTyped scope args = true := by
      simpa [coreStmtOk] using hty
    cases ha : surfOfCoreList args with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        simp [surfStmtOfCore, ha] at hs
        subst hs
        have hda := desugarExprList_surfOfCoreList scope args a' ha htyargs
        simp [desugarStmt, hda]
  · intro var lo hi body ihbody s' hs hty
    have htyb : coreStmtOk retTy scope body = true := by
      simpa [coreStmtOk] using hty
    cases ha : surfStmtOfCore body with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        simp [surfStmtOfCore, ha] at hs
        subst hs
        have hda := ihbody a' ha htyb
        simp [desugarStmt, litNatOf, hda]
  · intro off vals s' hs hty
    have htyvals : exprListTyped scope vals = true := by
      simpa [coreStmtOk] using hty
    cases ha : surfOfCoreList vals with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        simp [surfStmtOfCore, ha] at hs
        subst hs
        have hda := desugarExprList_surfOfCoreList scope vals a' ha htyvals
        simp [desugarStmt, litNatOf, hda]
  · intro cond t e iht ihe s' hs hty
    have hty2 : ((exprTyped scope cond = true ∧
        coreStmtOk retTy scope t = true) ∧
        coreStmtOk retTy scope e = true) := by
      simpa [coreStmtOk] using hty
    have htyc : exprTyped scope cond = true := hty2.1.1
    have htyt : coreStmtOk retTy scope t = true := hty2.1.2
    have htye : coreStmtOk retTy scope e = true := hty2.2
    cases ha : surfOfCore cond with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        cases hb : surfStmtOfCore t with
        | none => simp [surfStmtOfCore, ha, hb] at hs
        | some b' =>
            cases hc : surfStmtOfCore e with
            | none => simp [surfStmtOfCore, ha, hb, hc] at hs
            | some c' =>
                simp [surfStmtOfCore, ha, hb, hc] at hs
                subst hs
                have hdc := (typeOfSurf_desugar_surfOfCore scope cond a'
                  ha htyc).2
                have hdt := iht b' hb htyt
                have hde := ihe c' hc htye
                simp [desugarStmt, hdc, hdt, hde]
  · intro cond body ihbody s' hs hty
    have hty2 : exprTyped scope cond = true ∧
        coreStmtOk retTy scope body = true := by
      simpa [coreStmtOk] using hty
    obtain ⟨htyc, htyb⟩ := hty2
    cases ha : surfOfCore cond with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        cases hb : surfStmtOfCore body with
        | none => simp [surfStmtOfCore, ha, hb] at hs
        | some b' =>
            simp [surfStmtOfCore, ha, hb] at hs
            subst hs
            have hdc := (typeOfSurf_desugar_surfOfCore scope cond a'
              ha htyc).2
            have hdb := ihbody b' hb htyb
            simp [desugarStmt, hdc, hdb]
  · intro scrut arms dflt iharms ihdflt s' hs hty
    have hty2 : ((exprTyped scope scrut = true ∧
        coreArmListOk retTy scope arms = true) ∧
        coreStmtOk retTy scope dflt = true) := by
      simpa [coreStmtOk] using hty
    have htys : exprTyped scope scrut = true := hty2.1.1
    have htyarms : coreArmListOk retTy scope arms = true := hty2.1.2
    have htyd : coreStmtOk retTy scope dflt = true := hty2.2
    cases ha : surfOfCore scrut with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        cases hb : surfArmOfCore arms with
        | none => simp [surfStmtOfCore, ha, hb] at hs
        | some b' =>
            cases hc : surfStmtOfCore dflt with
            | none => simp [surfStmtOfCore, ha, hb, hc] at hs
            | some c' =>
                simp [surfStmtOfCore, ha, hb, hc] at hs
                subst hs
                have hds := (typeOfSurf_desugar_surfOfCore scope scrut a'
                  ha htys).2
                have hdarms := iharms b' hb htyarms
                have hdd := ihdflt c' hc htyd
                simp [desugarStmt, hds, hdarms, hdd]
  · intro s' hs _
    simp [surfStmtOfCore] at hs
    subst hs
    simp [desugarStmt]
  · intro body ob _ _ s' hs hty
    simp [coreStmtOk] at hty
  · intro e s' hs hty
    have hty2 : exprTyped scope e = true ∧
        typeOfExpr scope e = some retTy := by
      simpa [coreStmtOk] using hty
    obtain ⟨htye, htype⟩ := hty2
    cases ha : surfOfCore e with
    | none => simp [surfStmtOfCore, ha] at hs
    | some a' =>
        simp [surfStmtOfCore, ha] at hs
        subst hs
        have hda := (typeOfSurf_desugar_surfOfCore scope e a' ha htye).2
        simp [desugarStmt, hda, htype, beq_iff_eq]
  · intro arms' hs _
    simp [surfArmOfCore] at hs
    subst hs
    simp [desugarArmList]
  · intro tag body rest ihbody ihrest arms' hs hty
    have hty2 : coreStmtOk retTy scope body = true ∧
        coreArmListOk retTy scope rest = true := by
      simpa [coreArmListOk] using hty
    obtain ⟨htybody, htyrest⟩ := hty2
    cases ha : surfStmtOfCore body with
    | none => simp [surfArmOfCore, ha] at hs
    | some a' =>
        cases hb : surfArmOfCore rest with
        | none => simp [surfArmOfCore, ha, hb] at hs
        | some b' =>
            simp [surfArmOfCore, ha, hb] at hs
            subst hs
            have hdb := ihbody a' ha htybody
            have hdr := ihrest b' hb htyrest
            simp [desugarArmList, hdb, hdr]


mutual
/-- Well-formedness of surface statements for the parse round-trip. -/
def surfStmtOk : SurfStmt → Bool
  | .skip => true
  | .block ss => surfStmtListOk ss
  | .decl name ty init =>
      renderIdentOk name && surfaceTypable ty &&
        (match init with
         | none => true
         | some e => exprOk e)
  | .assign name e => renderIdentOk name && exprOk e
  | .store seg idx e =>
      renderIdentOk seg && exprOk idx && exprOk e
  | .callStmt fn args =>
      renderIdentOk fn && !(fn == "bake_lut4") && exprListOk args
  | .assignComptime name fn args =>
      renderIdentOk name && renderIdentOk fn && exprListOk args
  | .bakeLut off vals => exprOk off && exprListOk vals
  | .ifStmt c t e => exprOk c && surfStmtOk t && surfStmtOk e
  | .whileStmt c b => exprOk c && surfStmtOk b
  | .forLoop var lo hi b =>
      renderIdentOk var && exprOk lo && exprOk hi && surfStmtOk b
  | .comptimeFor var lo hi b =>
      renderIdentOk var && exprOk lo && exprOk hi && surfStmtOk b
  | .matchStmt s arms d =>
      exprOk s && surfArmListOk arms &&
        (match d with
         | none => true
         | some d => surfStmtOk d)
  | .breakStmt => true
  | .returnStmt e =>
      (match e with
       | none => true
       | some e => exprOk e)

def surfStmtListOk : SurfStmtList → Bool
  | .nil => true
  | .cons s rest => surfStmtOk s && surfStmtListOk rest

def surfArmListOk : SurfArmList → Bool
  | .nil => true
  | .cons _ body rest => surfStmtOk body && surfArmListOk rest
end


theorem armAppend_nil_right : ∀ (xs : SurfArmList),
    armAppend xs .nil = xs
  | .nil => rfl
  | .cons t b rest => by simp [armAppend, armAppend_nil_right rest]

theorem armAppend_assoc : ∀ (xs ys zs : SurfArmList),
    armAppend (armAppend xs ys) zs =
      armAppend xs (armAppend ys zs)
  | .nil, _, _ => rfl
  | .cons t b rest, ys, zs => by
      simp [armAppend, armAppend_assoc rest ys zs]

theorem litSuffixTy_eq_none_of_isNone {s : String}
    (h : (litSuffixTy s).isNone = true) : litSuffixTy s = none := by
  cases hs : litSuffixTy s with
  | none => rfl
  | some ty => simp [hs] at h

theorem stmtToks_head_props (s : SurfStmt) (seed : Nat)
    (hs : surfStmtOk s = true) :
    (∀ r, stmtToks s seed ≠ .arrow :: r) ∧
    (∀ r, stmtToks s seed ≠ .rbrace :: r) ∧
    (∀ r, stmtToks s seed ≠ .lparen :: r) ∧
    (∀ r, stmtToks s seed ≠ .lbracket :: r) ∧
    (∀ r, stmtToks s seed ≠ .ident "as" :: r) ∧
    (∀ (x : String) (r : List Token),
      stmtToks s seed = .ident x :: r → litSuffixTy x = none) ∧
    (∀ r, binopOfTok (stmtToks s seed ++ r) = none) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro r h
    cases s with
    | decl name ty init => cases init <;> simp [stmtToks] at h
    | matchStmt scrut arms d => cases d <;> simp [stmtToks] at h
    | returnStmt e => cases e <;> simp [stmtToks] at h
    | _ => simp [stmtToks] at h
  · intro r h
    cases s with
    | decl name ty init => cases init <;> simp [stmtToks] at h
    | matchStmt scrut arms d => cases d <;> simp [stmtToks] at h
    | returnStmt e => cases e <;> simp [stmtToks] at h
    | _ => simp [stmtToks] at h
  · intro r h
    cases s with
    | decl name ty init => cases init <;> simp [stmtToks] at h
    | matchStmt scrut arms d => cases d <;> simp [stmtToks] at h
    | returnStmt e => cases e <;> simp [stmtToks] at h
    | _ => simp [stmtToks] at h
  · intro r h
    cases s with
    | decl name ty init => cases init <;> simp [stmtToks] at h
    | matchStmt scrut arms d => cases d <;> simp [stmtToks] at h
    | returnStmt e => cases e <;> simp [stmtToks] at h
    | _ => simp [stmtToks] at h

  · intro r h
    cases s with
    | assign name e =>
        simp [stmtToks] at h
        have hx : name = "as" := h.1
        subst hx
        have hok : renderIdentOk "as" = true ∧ exprOk e = true := by
          simpa [surfStmtOk] using hs
        have hd : renderIdentOk "as" = false := by decide
        simp [hd] at hok
    | store seg idx e =>
        simp [stmtToks] at h
        have hx : seg = "as" := h.1
        subst hx
        have hok : (renderIdentOk "as" = true ∧ exprOk idx = true) ∧
            exprOk e = true := by
          simpa [surfStmtOk] using hs
        have hd : renderIdentOk "as" = false := by decide
        simp [hd] at hok
    | callStmt fn args =>
        simp [stmtToks] at h
        have hx : fn = "as" := h.1
        subst hx
        have hok : (renderIdentOk "as" = true ∧
            ("as" == "bake_lut4") = false) ∧ exprListOk args = true := by
          simpa [surfStmtOk] using hs
        have hd : renderIdentOk "as" = false := by decide
        simp [hd] at hok
    | decl name ty init => cases init <;> simp [stmtToks] at h
    | matchStmt scrut arms d => cases d <;> simp [stmtToks] at h
    | returnStmt e => cases e <;> simp [stmtToks] at h
    | _ => simp [stmtToks] at h
  · intro x r h
    cases s with
    | skip => simp [stmtToks] at h
    | block ss => simp [stmtToks] at h
    | decl name ty init =>
        cases init with
        | none =>
            simp [stmtToks] at h
            have hx : x = "let" := h.1.symm
            subst hx
            decide
        | some e =>
            simp [stmtToks] at h
            have hx : x = "let" := h.1.symm
            subst hx
            decide
    | assign name e =>
        simp only [stmtToks, List.cons.injEq, Token.ident.injEq] at h
        obtain ⟨h1, -⟩ := h
        cases h1
        have hok : renderIdentOk x = true ∧ exprOk e = true := by
          simpa [surfStmtOk] using hs
        have h1 := hok.1
        simp only [renderIdentOk, Bool.and_eq_true] at h1
        exact litSuffixTy_eq_none_of_isNone h1.1.2
    | store seg idx e =>
        simp only [stmtToks, List.cons.injEq, Token.ident.injEq] at h
        obtain ⟨h1, -⟩ := h
        cases h1
        have hok : (renderIdentOk x = true ∧ exprOk idx = true) ∧
            exprOk e = true := by
          simpa [surfStmtOk] using hs
        have h1 := hok.1.1
        simp only [renderIdentOk, Bool.and_eq_true] at h1
        exact litSuffixTy_eq_none_of_isNone h1.1.2
    | callStmt fn args =>
        simp only [stmtToks, List.cons.injEq, Token.ident.injEq] at h
        obtain ⟨h1, -⟩ := h
        cases h1
        have hok : (renderIdentOk x = true ∧
            (x == "bake_lut4") = false) ∧ exprListOk args = true := by
          simpa [surfStmtOk] using hs
        have h1 := hok.1.1
        simp only [renderIdentOk, Bool.and_eq_true] at h1
        exact litSuffixTy_eq_none_of_isNone h1.1.2
    | assignComptime name fn args => simp [stmtToks] at h
    | bakeLut off vals =>
        simp [stmtToks] at h
        have hx : x = "bake_lut4" := h.1.symm
        subst hx
        decide
    | ifStmt c t e =>
        simp [stmtToks] at h
        have hx : x = "if" := h.1.symm
        subst hx
        decide
    | whileStmt c b =>
        simp [stmtToks] at h
        have hx : x = "while" := h.1.symm
        subst hx
        decide
    | forLoop var lo hi b =>
        simp [stmtToks] at h
        have hx : x = "for" := h.1.symm
        subst hx
        decide
    | comptimeFor var lo hi b =>
        simp [stmtToks] at h
        have hx : x = "comptime_for" := h.1.symm
        subst hx
        decide
    | matchStmt scrut arms d =>
        cases d with
        | none =>
            simp [stmtToks] at h
            have hx : x = "match" := h.1.symm
            subst hx
            decide
        | some d =>
            simp [stmtToks] at h
            have hx : x = "match" := h.1.symm
            subst hx
            decide
    | breakStmt =>
        simp [stmtToks] at h
        have hx : x = "break" := h.1.symm
        subst hx
        decide
    | returnStmt e =>
        cases e with
        | none =>
            simp [stmtToks] at h
            have hx : x = "return" := h.1.symm
            subst hx
            decide
        | some e =>
            simp [stmtToks] at h
            have hx : x = "return" := h.1.symm
            subst hx
            decide
  · intro r
    cases s with
    | decl name ty init => cases init <;> rfl
    | matchStmt scrut arms d => cases d <;> rfl
    | returnStmt e => cases e <;> rfl
    | _ => rfl

theorem parseExprListF_toksCoreList : ∀ (l : SurfExprList) (f : Nat)
    (seed : Nat) (rest : List Token),
    exprListOk l = true → (∃ r2, rest = .rparen :: r2) →
    3 * (toksCoreList l seed).length + rest.length + 2 + 25 ≤ f →
    parseExprListF f (toksCoreList l seed ++ rest) = some (l, rest) := by
  intro l
  refine SurfExprList.rec (motive_1 := fun _ => True)
    (fun _ _ => trivial) (fun _ => trivial)
    (fun _ _ _ _ _ => trivial) (fun _ _ _ => trivial)
    (fun _ _ _ => trivial) (fun _ _ _ => trivial)
    (fun _ _ => trivial) (fun _ _ _ => trivial) ?_ ?_ l
  · intro f seed rest _ hrp hb
    obtain ⟨r2, rfl⟩ := hrp
    cases f with
    | zero =>
        simp only [toksCoreList, List.length_nil, List.length_cons] at hb
        omega
    | succ G => simp [toksCoreList, parseExprListF]
  · intro hd tl _ ihtl f seed rest hok hrp hb
    have hok2 : exprOk hd = true ∧ exprListOk tl = true := by
      simpa [exprListOk] using hok
    obtain ⟨hokhd, hoktl⟩ := hok2
    obtain ⟨r2, rfl⟩ := hrp
    by_cases htl : tl = .nil
    · subst htl
      have hform : toksCoreList (.cons hd .nil) seed =
          toksCore hd seed := by
        simp [toksCoreList]
      rw [hform] at hb ⊢
      cases f with
      | zero => omega
      | succ G =>
          have hPE := (parse_all G hd).2.2.1 seed
            (.rparen :: r2) 0 hokhd
            (by intro s r h; cases h)
            (by intro r h; cases h)
            (by intro r h; cases h)
            (by intro r h; cases h)
            (by
              intro op prec r3 h
              simp [binopOfTok, binopTokPrec] at h)
            (by
              simp only [List.length_cons] at hb ⊢
              omega)
          simp [parseExprListF, hPE, toksCore_append_ne_rparen]
    · have hform : toksCoreList (.cons hd tl) seed =
          toksCore hd seed ++ .comma ::
            toksCoreList tl (seed + 1) := by
        cases tl with
        | nil => exact absurd rfl htl
        | cons e2 rest2 => simp [toksCoreList]
      rw [hform] at hb ⊢
      cases f with
      | zero => omega
      | succ G =>
          have hlenL : (toksCoreList (.cons hd tl) seed).length =
              (toksCore hd seed).length + 1 +
                (toksCoreList tl (seed + 1)).length := by
            rw [hform]
            simp only [List.length_append, List.length_cons]
            omega
          have hlenE : 1 ≤ (toksCore hd seed).length :=
            toksCore_length_pos hd seed
          have hPE := (parse_all G hd).2.2.1 seed
            (.comma :: (toksCoreList tl (seed + 1) ++ .rparen :: r2)) 0
            hokhd
            (by intro s r h; cases h)
            (by intro r h; cases h)
            (by intro r h; cases h)
            (by intro r h; cases h)
            (by
              intro op prec r3 h
              simp [binopOfTok, binopTokPrec] at h)
            (by
              simp only [List.length_cons, List.length_append] at hb ⊢
              omega)
          have htail := ihtl G (seed + 1) (.rparen :: r2) hoktl
            ⟨r2, rfl⟩ (by
              simp only [List.length_append, List.length_cons] at hb ⊢
              omega)
          simp [parseExprListF, hPE, htail, toksCore_append_ne_rparen]


theorem stmtToks_length_pos (s : SurfStmt) (seed : Nat) :
    1 ≤ (stmtToks s seed).length := by
  cases s with
  | decl name ty init => cases init <;> simp [stmtToks] <;> omega
  | matchStmt scrut arms d => cases d <;> simp [stmtToks] <;> omega
  | returnStmt e => cases e <;> simp [stmtToks] <;> omega
  | _ => simp [stmtToks] <;> omega

theorem stmtToks_append_ne {s : SurfStmt} {seed : Nat}
    (hs : surfStmtOk s = true) {tok : Token} {X r : List Token}
    (hhead : ∀ r, stmtToks s seed ≠ tok :: r) :
    stmtToks s seed ++ X ≠ tok :: r := by
  intro h
  have hpos := stmtToks_length_pos s seed
  cases ht : stmtToks s seed with
  | nil => simp [ht] at hpos
  | cons tok' tl =>
      rw [ht] at h
      simp only [List.cons_append] at h
      injection h with h1 _
      subst h1
      exact hhead tl ht

theorem toksParen_ne_semi (e : SurfExpr) (seed : Nat) (r : List Token) :
    toksParen e seed ≠ .semi :: r := by
  by_cases hc : seed % 2 == 0
  · intro h
    simp [toksParen, extraParen, hc] at h
  · intro h
    simp [toksParen, extraParen, extraCloseParen, hc] at h
    cases e with
    | lit ty n =>
        by_cases h32 : (ty == .i32) = true <;>
          simp [toksCore, h32] at h
    | unop op a => cases op <;> simp [toksCore] at h
    | _ => simp [toksCore] at h

theorem toksParen_append_ne_semi (e : SurfExpr) (seed : Nat)
    (X r : List Token) :
    toksParen e seed ++ X ≠ .semi :: r := by
  intro h
  have hpos := toksParen_length_pos e seed
  cases ht : toksParen e seed with
  | nil => simp [ht] at hpos
  | cons tok' tl =>
      rw [ht] at h
      simp only [List.cons_append] at h
      injection h with h1 _
      subst h1
      exact toksParen_ne_semi e seed tl ht


theorem renderIdentOk_ne_let {s : String}
    (h : renderIdentOk s = true) : s ≠ "let" := by
  intro hs
  subst hs
  have hd : renderIdentOk "let" = false := by decide
  rw [hd] at h
  cases h

theorem renderIdentOk_ne_if {s : String}
    (h : renderIdentOk s = true) : s ≠ "if" := by
  intro hs
  subst hs
  have hd : renderIdentOk "if" = false := by decide
  rw [hd] at h
  cases h

theorem renderIdentOk_ne_while {s : String}
    (h : renderIdentOk s = true) : s ≠ "while" := by
  intro hs
  subst hs
  have hd : renderIdentOk "while" = false := by decide
  rw [hd] at h
  cases h

theorem renderIdentOk_ne_for {s : String}
    (h : renderIdentOk s = true) : s ≠ "for" := by
  intro hs
  subst hs
  have hd : renderIdentOk "for" = false := by decide
  rw [hd] at h
  cases h

theorem renderIdentOk_ne_comptime_for {s : String}
    (h : renderIdentOk s = true) : s ≠ "comptime_for" := by
  intro hs
  subst hs
  have hd : renderIdentOk "comptime_for" = false := by decide
  rw [hd] at h
  cases h

theorem renderIdentOk_ne_match {s : String}
    (h : renderIdentOk s = true) : s ≠ "match" := by
  intro hs
  subst hs
  have hd : renderIdentOk "match" = false := by decide
  rw [hd] at h
  cases h

theorem renderIdentOk_ne_return {s : String}
    (h : renderIdentOk s = true) : s ≠ "return" := by
  intro hs
  subst hs
  have hd : renderIdentOk "return" = false := by decide
  rw [hd] at h
  cases h

theorem renderIdentOk_ne_break {s : String}
    (h : renderIdentOk s = true) : s ≠ "break" := by
  intro hs
  subst hs
  have hd : renderIdentOk "break" = false := by decide
  rw [hd] at h
  cases h


theorem stmtToks_append_ident_suffix {s : SurfStmt} {seed : Nat}
    (hs : surfStmtOk s = true) {X : List Token} {x : String}
    {r : List Token} :
    stmtToks s seed ++ X = .ident x :: r → litSuffixTy x = none := by
  intro h
  have hpos := stmtToks_length_pos s seed
  cases ht : stmtToks s seed with
  | nil => simp [ht] at hpos
  | cons tok' tl =>
      rw [ht] at h
      simp only [List.cons_append] at h
      injection h with h1 _
      subst h1
      exact (stmtToks_head_props s seed hs).2.2.2.2.2.1 x tl ht

theorem parse_stmt_all : ∀ (f : Nat) (s : SurfStmt),
    (∀ (seed : Nat) (rest : List Token),
      surfStmtOk s = true →
      3 * (stmtToks s seed).length + rest.length + 120 ≤ f →
      parseStmtF f (stmtToks s seed ++ rest) = some (s, rest)) ∧
    (∀ (ss : SurfStmtList) (seed : Nat) (rest : List Token),
      surfStmtListOk ss = true →
      3 * (stmtListToks ss seed).length + (rest.length + 1) + 122 ≤ f →
      parseStmtListF f (stmtListToks ss seed ++ .rbrace :: rest) =
        some (ss, rest)) ∧
    (∀ (arms : SurfArmList) (acc : SurfArmList) (seed seed' : Nat)
        (d : SurfStmt) (rest : List Token),
      surfArmListOk arms = true → surfStmtOk d = true →
      3 * (armToks arms seed).length + 3 * (stmtToks d seed').length +
        (rest.length + 2) + 120 ≤ f →
      parseMatchArmsF f acc (armToks arms seed ++ .ident "_" ::
        .arrow :: (stmtToks d seed' ++ .rbrace :: rest)) =
        some (armAppend (reverseArms acc) arms, some d, rest)) ∧
    (∀ (arms : SurfArmList) (acc : SurfArmList) (seed : Nat)
        (rest : List Token),
      surfArmListOk arms = true →
      3 * (armToks arms seed).length + (rest.length + 1) + 120 ≤ f →
      parseMatchArmsF f acc (armToks arms seed ++ .rbrace :: rest) =
        some (armAppend (reverseArms acc) arms, none, rest)) := by
  intro f
  refine Nat.strongRecOn f ?_
  intro f ih s
  have hP2 : ∀ (ss : SurfStmtList) (seed : Nat) (rest : List Token),
      surfStmtListOk ss = true →
      3 * (stmtListToks ss seed).length + (rest.length + 1) + 122 ≤ f →
      parseStmtListF f (stmtListToks ss seed ++ .rbrace :: rest) =
        some (ss, rest) := by
    intro ss seed rest hok hb
    cases ss with
    | nil =>
        cases f with
        | zero =>
            simp only [stmtListToks, List.length_nil] at hb
            omega
        | succ F => simp [stmtListToks, parseStmtListF]
    | cons s ss =>
        cases f with
        | zero =>
            simp only [stmtListToks, List.length_append] at hb
            omega
        | succ F =>
            have hok2 : surfStmtOk s = true ∧
                surfStmtListOk ss = true := by
              simpa [surfStmtListOk] using hok
            obtain ⟨hoks, hokss⟩ := hok2
            have hform : stmtListToks (.cons s ss) seed ++
                .rbrace :: rest =
                stmtToks s seed ++ (stmtListToks ss (seed + 1) ++
                  .rbrace :: rest) := by
              simp [stmtListToks, List.append_assoc]
            have hlenL : (stmtListToks (.cons s ss) seed).length =
                (stmtToks s seed).length +
                  (stmtListToks ss (seed + 1)).length := by
              simp [stmtListToks]
            have hlenS : 1 ≤ (stmtToks s seed).length :=
              stmtToks_length_pos s seed
            have hne : ∀ r, (stmtToks s seed ++
                (stmtListToks ss (seed + 1) ++ .rbrace :: rest)) ≠
                .rbrace :: r :=
              fun r => stmtToks_append_ne hoks
                (stmtToks_head_props s seed hoks).2.1
            have hS := (ih F (by omega) s).1 seed
              (stmtListToks ss (seed + 1) ++ .rbrace :: rest) hoks (by
                simp only [List.length_append, List.length_cons] at hb ⊢
                omega)
            have hL := (ih F (by omega) s).2.1 ss (seed + 1) rest hokss (by
              omega)
            rw [hform]
            simp [parseStmtListF, hne, hS, hL]
  have hP3 : ∀ (arms : SurfArmList) (acc : SurfArmList) (seed seed' : Nat)
        (d : SurfStmt) (rest : List Token),
      surfArmListOk arms = true → surfStmtOk d = true →
      3 * (armToks arms seed).length + 3 * (stmtToks d seed').length +
        (rest.length + 2) + 120 ≤ f →
      parseMatchArmsF f acc (armToks arms seed ++ .ident "_" ::
        .arrow :: (stmtToks d seed' ++ .rbrace :: rest)) =
        some (armAppend (reverseArms acc) arms, some d, rest) := by
    intro arms acc seed seed' d rest hok hokd hb
    cases arms with
    | nil =>
        cases f with
        | zero =>
            simp only [armToks, List.length_nil] at hb
            omega
        | succ F =>
            have hD := (ih F (by omega) d).1 seed' (.rbrace :: rest) hokd (by
              simp only [List.length_cons] at hb ⊢
              omega)
            simp [armToks, parseMatchArmsF, hD, armAppend_nil_right]
    | cons tag body arms =>
        cases f with
        | zero =>
            simp only [armToks, List.length_append, List.length_cons] at hb
            omega
        | succ F =>
            have hok2 : surfStmtOk body = true ∧
                surfArmListOk arms = true := by
              simpa [surfArmListOk] using hok
            obtain ⟨hokb, hokarms⟩ := hok2
            have hform : armToks (.cons tag body arms) seed ++
                .ident "_" :: .arrow ::
                  (stmtToks d seed' ++ .rbrace :: rest) =
                .num tag :: .arrow :: (stmtToks body seed ++
                  (armToks arms (seed + 1) ++ .ident "_" :: .arrow ::
                    (stmtToks d seed' ++ .rbrace :: rest))) := by
              simp [armToks, List.append_assoc]
            have hlenA : (armToks (.cons tag body arms) seed).length =
                (stmtToks body seed).length + 2 +
                  (armToks arms (seed + 1)).length := by
              simp only [armToks, List.length_append, List.length_cons,
                List.length_nil]
              omega
            have hlenB : 1 ≤ (stmtToks body seed).length :=
              stmtToks_length_pos body seed
            have hB := (ih F (by omega) body).1 seed
              (armToks arms (seed + 1) ++ .ident "_" :: .arrow ::
                (stmtToks d seed' ++ .rbrace :: rest)) hokb (by
                simp only [List.length_append, List.length_cons] at hb ⊢
                omega)
            have hArms := (ih F (by omega) body).2.2.1 arms
              (.cons tag body acc) (seed + 1) seed' d rest hokarms hokd (by
                omega)
            rw [hform]
            simp [parseMatchArmsF, hB, hArms, reverseArms, armAppend_assoc, armAppend]
  have hP4 : ∀ (arms : SurfArmList) (acc : SurfArmList) (seed : Nat)
        (rest : List Token),
      surfArmListOk arms = true →
      3 * (armToks arms seed).length + (rest.length + 1) + 120 ≤ f →
      parseMatchArmsF f acc (armToks arms seed ++ .rbrace :: rest) =
        some (armAppend (reverseArms acc) arms, none, rest) := by
    intro arms acc seed rest hok hb
    cases arms with
    | nil =>
        cases f with
        | zero =>
            simp only [armToks, List.length_nil] at hb
            omega
        | succ F => simp [armToks, parseMatchArmsF, armAppend_nil_right]
    | cons tag body arms =>
        cases f with
        | zero =>
            simp only [armToks, List.length_append, List.length_cons] at hb
            omega
        | succ F =>
            have hok2 : surfStmtOk body = true ∧
                surfArmListOk arms = true := by
              simpa [surfArmListOk] using hok
            obtain ⟨hokb, hokarms⟩ := hok2
            have hform : armToks (.cons tag body arms) seed ++
                .rbrace :: rest =
                .num tag :: .arrow :: (stmtToks body seed ++
                  (armToks arms (seed + 1) ++ .rbrace :: rest)) := by
              simp [armToks, List.append_assoc]
            have hlenA : (armToks (.cons tag body arms) seed).length =
                (stmtToks body seed).length + 2 +
                  (armToks arms (seed + 1)).length := by
              simp only [armToks, List.length_append, List.length_cons,
                List.length_nil]
              omega
            have hlenB : 1 ≤ (stmtToks body seed).length :=
              stmtToks_length_pos body seed
            have hB := (ih F (by omega) body).1 seed
              (armToks arms (seed + 1) ++ .rbrace :: rest) hokb (by
                simp only [List.length_append, List.length_cons] at hb ⊢
                omega)
            have hArms := (ih F (by omega) body).2.2.2 arms
              (.cons tag body acc) (seed + 1) rest hokarms (by
                omega)
            rw [hform]
            simp [parseMatchArmsF, hB, hArms, reverseArms, armAppend_assoc, armAppend]
  have hP1 : ∀ (seed : Nat) (rest : List Token),
      surfStmtOk s = true →
      3 * (stmtToks s seed).length + rest.length + 120 ≤ f →
      parseStmtF f (stmtToks s seed ++ rest) = some (s, rest) := by
    intro seed rest hok hb
    cases f with
    | zero => omega
    | succ F =>
        cases s with
        | skip => simp [stmtToks, parseStmtF]
        | block ss =>
            have hokss : surfStmtListOk ss = true := by
              simpa [surfStmtOk] using hok
            have hform : stmtToks (.block ss) seed ++ rest =
                .lbrace :: (stmtListToks ss (seed + 1) ++
                  .rbrace :: rest) := by
              simp [stmtToks, List.append_assoc]
            have hL := (ih F (by omega) (.block ss)).2.1 ss (seed + 1) rest
              hokss (by
                simp only [stmtToks, List.length_append, List.length_cons,
                  List.length_nil] at hb ⊢
                omega)
            rw [hform]
            simp [parseStmtF, hL]
        | decl name ty init =>
            cases init with
            | none =>
                have hok2 : (renderIdentOk name = true ∧
                    surfaceTypable ty = true) ∧ true = true := by
                  simpa [surfStmtOk] using hok
                have hty : surfaceTypable ty = true := hok2.1.2
                have hform : stmtToks (.decl name ty none) seed ++ rest =
                    .ident "let" :: .ident name :: .colon ::
                      (toksOfTy ty ++ .semi :: rest) := by
                  simp [stmtToks, List.append_assoc]
                have hty2 := parseTyF_toksOfTy ty (.semi :: rest) F hty (by
                  simp only [stmtToks, List.length_append, List.length_cons,
                    List.length_nil] at hb ⊢
                  omega)
                rw [hform]
                simp [parseStmtF, hty2]
            | some e =>
                have hok2 : ((renderIdentOk name = true ∧
                    surfaceTypable ty = true) ∧ exprOk e = true) := by
                  simpa [surfStmtOk] using hok
                have hty : surfaceTypable ty = true := hok2.1.2
                have hoke : exprOk e = true := hok2.2
                have hform : stmtToks (.decl name ty (some e)) seed ++
                    rest =
                    .ident "let" :: .ident name :: .colon ::
                      (toksOfTy ty ++ .assign ::
                        (toksParen e seed ++ .semi :: rest)) := by
                  simp [stmtToks, List.append_assoc]
                have hty2 := parseTyF_toksOfTy ty
                  (.assign :: (toksParen e seed ++ .semi :: rest)) F hty (by
                    simp only [stmtToks, List.length_append,
                      List.length_cons, List.length_nil] at hb ⊢
                    omega)
                have hPE := (parse_all F e).2.2.2.2.2.2.1 seed
                  (.semi :: rest) 0 hoke
                  (by intro s r h; cases h)
                  (by intro r h; cases h)
                  (by intro r h; cases h)
                  (by intro r h; cases h)
                  (by
                    intro op prec r' h
                    simp [binopOfTok, binopTokPrec] at h)
                  (by
                    have hlenE : 1 ≤ (toksParen e seed).length :=
                      toksParen_length_pos e seed
                    simp only [stmtToks, List.length_append,
                      List.length_cons, List.length_nil] at hb ⊢
                    omega)
                rw [hform]
                simp [parseStmtF, hty2, hPE]
        | assign name e =>
            have hok2 : renderIdentOk name = true ∧ exprOk e = true := by
              simpa [surfStmtOk] using hok
            obtain ⟨hokname, hoke⟩ := hok2
            have hb1 : (name == "let") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_let hokname (beq_iff_eq.mp hh))
            have hb2 : (name == "if") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_if hokname (beq_iff_eq.mp hh))
            have hb3 : (name == "while") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_while hokname (beq_iff_eq.mp hh))
            have hb4 : (name == "for") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_for hokname (beq_iff_eq.mp hh))
            have hb5 : (name == "comptime_for") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_comptime_for hokname (beq_iff_eq.mp hh))
            have hb6 : (name == "match") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_match hokname (beq_iff_eq.mp hh))
            have hb7 : (name == "return") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_return hokname (beq_iff_eq.mp hh))
            have hb8 : (name == "break") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_break hokname (beq_iff_eq.mp hh))
            have hform : stmtToks (.assign name e) seed ++ rest =
                .ident name :: .assign ::
                  (toksParen e seed ++ .semi :: rest) := by
              simp [stmtToks, List.append_assoc]
            have hPE := (parse_all F e).2.2.2.2.2.2.1 seed
              (.semi :: rest) 0 hoke
              (by intro s r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by
                intro op prec r' h
                simp [binopOfTok, binopTokPrec] at h)
              (by
                have hlenE : 1 ≤ (toksParen e seed).length :=
                  toksParen_length_pos e seed
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            rw [hform]
            simp only [parseStmtF]
            split <;> simp_all [renderIdentOk_ne_let hokname,
              renderIdentOk_ne_if hokname, renderIdentOk_ne_while hokname,
              renderIdentOk_ne_for hokname,
              renderIdentOk_ne_comptime_for hokname,
              renderIdentOk_ne_match hokname,
              renderIdentOk_ne_return hokname,
              renderIdentOk_ne_break hokname, hPE]
        | store seg idx e =>
            have hok2 : ((renderIdentOk seg = true ∧
                exprOk idx = true) ∧ exprOk e = true) := by
              simpa [surfStmtOk] using hok
            have hokseg : renderIdentOk seg = true := hok2.1.1
            have hokidx : exprOk idx = true := hok2.1.2
            have hoke : exprOk e = true := hok2.2
            have hb1 : (seg == "let") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_let hokseg (beq_iff_eq.mp hh))
            have hb2 : (seg == "if") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_if hokseg (beq_iff_eq.mp hh))
            have hb3 : (seg == "while") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_while hokseg (beq_iff_eq.mp hh))
            have hb4 : (seg == "for") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_for hokseg (beq_iff_eq.mp hh))
            have hb5 : (seg == "comptime_for") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_comptime_for hokseg (beq_iff_eq.mp hh))
            have hb6 : (seg == "match") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_match hokseg (beq_iff_eq.mp hh))
            have hb7 : (seg == "return") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_return hokseg (beq_iff_eq.mp hh))
            have hb8 : (seg == "break") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_break hokseg (beq_iff_eq.mp hh))
            have hform : stmtToks (.store seg idx e) seed ++ rest =
                .ident seg :: .lbracket ::
                  (toksParen idx seed ++ .rbracket :: .assign ::
                    (toksParen e (seed + 1) ++ .semi :: rest)) := by
              simp [stmtToks, List.append_assoc]
            have hPEidx := (parse_all F idx).2.2.2.2.2.2.1 seed
              (.rbracket :: .assign ::
                (toksParen e (seed + 1) ++ .semi :: rest)) 0 hokidx
              (by intro s r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by
                intro op prec r' h
                simp [binopOfTok, binopTokPrec] at h)
              (by
                have hlenI : 1 ≤ (toksParen idx seed).length :=
                  toksParen_length_pos idx seed
                have hlenE : 1 ≤ (toksParen e (seed + 1)).length :=
                  toksParen_length_pos e (seed + 1)
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            have hPEe := (parse_all F e).2.2.2.2.2.2.1 (seed + 1)
              (.semi :: rest) 0 hoke
              (by intro s r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by
                intro op prec r' h
                simp [binopOfTok, binopTokPrec] at h)
              (by
                have hlenI : 1 ≤ (toksParen idx seed).length :=
                  toksParen_length_pos idx seed
                have hlenE : 1 ≤ (toksParen e (seed + 1)).length :=
                  toksParen_length_pos e (seed + 1)
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            rw [hform]
            simp only [parseStmtF]
            split <;> simp_all [renderIdentOk_ne_let hokseg,
              renderIdentOk_ne_if hokseg, renderIdentOk_ne_while hokseg,
              renderIdentOk_ne_for hokseg,
              renderIdentOk_ne_comptime_for hokseg,
              renderIdentOk_ne_match hokseg,
              renderIdentOk_ne_return hokseg,
              renderIdentOk_ne_break hokseg, hPEidx, hPEe]
        | callStmt fn args =>
            have hok2 : ((renderIdentOk fn = true ∧
                (fn == "bake_lut4") = false) ∧
                exprListOk args = true) := by
              simpa [surfStmtOk] using hok
            have hokfn : renderIdentOk fn = true := hok2.1.1
            have hbBake : (fn == "bake_lut4") = false := hok2.1.2
            have hokargs : exprListOk args = true := hok2.2
            have hb1 : (fn == "let") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_let hokfn (beq_iff_eq.mp hh))
            have hb2 : (fn == "if") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_if hokfn (beq_iff_eq.mp hh))
            have hb3 : (fn == "while") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_while hokfn (beq_iff_eq.mp hh))
            have hb4 : (fn == "for") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_for hokfn (beq_iff_eq.mp hh))
            have hb5 : (fn == "comptime_for") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_comptime_for hokfn (beq_iff_eq.mp hh))
            have hb6 : (fn == "match") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_match hokfn (beq_iff_eq.mp hh))
            have hb7 : (fn == "return") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_return hokfn (beq_iff_eq.mp hh))
            have hb8 : (fn == "break") = false :=
              Bool.eq_false_iff.mpr (fun hh =>
                renderIdentOk_ne_break hokfn (beq_iff_eq.mp hh))
            have hform : stmtToks (.callStmt fn args) seed ++ rest =
                .ident fn :: .lparen ::
                  (toksCoreList args seed ++ .rparen :: .semi :: rest) := by
              simp [stmtToks, List.append_assoc]
            have hPL := parseExprListF_toksCoreList args F seed
              (.rparen :: .semi :: rest) hokargs ⟨.semi :: rest, rfl⟩ (by
                simp only [stmtToks, List.length_append, List.length_cons,
                  List.length_nil] at hb ⊢
                omega)
            rw [hform]
            simp only [parseStmtF]
            split <;> simp_all [renderIdentOk_ne_let hokfn,
              renderIdentOk_ne_if hokfn, renderIdentOk_ne_while hokfn,
              renderIdentOk_ne_for hokfn,
              renderIdentOk_ne_comptime_for hokfn,
              renderIdentOk_ne_match hokfn,
              renderIdentOk_ne_return hokfn,
              renderIdentOk_ne_break hokfn, hbBake, hPL]
        | assignComptime name fn args =>
            have hokargs : exprListOk args = true := by
              have hok2 : ((renderIdentOk name = true ∧
                  renderIdentOk fn = true) ∧
                  exprListOk args = true) := by
                simpa [surfStmtOk] using hok
              exact hok2.2
            have hform : stmtToks (.assignComptime name fn args) seed ++
                rest =
                .at :: .ident "comptime" :: .ident name :: .assign ::
                  .ident fn :: .lparen ::
                    (toksCoreList args seed ++
                      .rparen :: .semi :: rest) := by
              simp [stmtToks, List.append_assoc]
            have hPL := parseExprListF_toksCoreList args F seed
              (.rparen :: .semi :: rest) hokargs ⟨.semi :: rest, rfl⟩ (by
                simp only [stmtToks, List.length_append, List.length_cons,
                  List.length_nil] at hb ⊢
                omega)
            rw [hform]
            simp [parseStmtF, hPL]
        | bakeLut off vals =>
            have hok2 : exprOk off = true ∧ exprListOk vals = true := by
              simpa [surfStmtOk] using hok
            obtain ⟨hokoff, hokvals⟩ := hok2
            have hokargs : exprListOk (.cons off vals) = true := by
              simpa [surfStmtOk, exprListOk] using hok
            have hform : stmtToks (.bakeLut off vals) seed ++ rest =
                .ident "bake_lut4" :: .lparen ::
                  (toksCoreList (.cons off vals) seed ++
                    .rparen :: .semi :: rest) := by
              simp [stmtToks, List.append_assoc]
            have hPL := parseExprListF_toksCoreList (.cons off vals) F seed
              (.rparen :: .semi :: rest) hokargs ⟨.semi :: rest, rfl⟩ (by
                simp only [stmtToks, List.length_append, List.length_cons,
                  List.length_nil] at hb ⊢
                omega)
            rw [hform]
            simp [parseStmtF, hPL]
        | ifStmt cond t e =>
            have hok2 : ((exprOk cond = true ∧ surfStmtOk t = true) ∧
                surfStmtOk e = true) := by
              simpa [surfStmtOk] using hok
            have hokc : exprOk cond = true := hok2.1.1
            have hokt : surfStmtOk t = true := hok2.1.2
            have hoke : surfStmtOk e = true := hok2.2
            have hprops := stmtToks_head_props t (seed + 1) hokt
            have hform : stmtToks (.ifStmt cond t e) seed ++ rest =
                .ident "if" :: (toksParen cond seed ++
                  (stmtToks t (seed + 1) ++ .ident "else" ::
                    (stmtToks e (seed + 2) ++ rest))) := by
              simp [stmtToks, List.append_assoc]
            have hPE := (parse_all F cond).2.2.2.2.2.2.1 seed
              (stmtToks t (seed + 1) ++ .ident "else" ::
                (stmtToks e (seed + 2) ++ rest)) 0 hokc
              (fun x r hr => stmtToks_append_ident_suffix hokt hr)
              (fun r => stmtToks_append_ne hokt hprops.2.2.1)
              (fun r => stmtToks_append_ne hokt hprops.2.2.2.1)
              (fun r => stmtToks_append_ne hokt hprops.2.2.2.2.1)
              (by
                intro op prec r' hr
                have hnone := hprops.2.2.2.2.2.2
                  (.ident "else" :: (stmtToks e (seed + 2) ++ rest))
                rw [hnone] at hr
                cases hr)
              (by
                have hlenC : 1 ≤ (toksParen cond seed).length :=
                  toksParen_length_pos cond seed
                have hlenT : 1 ≤ (stmtToks t (seed + 1)).length :=
                  stmtToks_length_pos t (seed + 1)
                have hlenE : 1 ≤ (stmtToks e (seed + 2)).length :=
                  stmtToks_length_pos e (seed + 2)
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            have hT := (ih F (by omega) t).1 (seed + 1)
              (.ident "else" :: (stmtToks e (seed + 2) ++ rest)) hokt (by
                have hlenC : 1 ≤ (toksParen cond seed).length :=
                  toksParen_length_pos cond seed
                have hlenT : 1 ≤ (stmtToks t (seed + 1)).length :=
                  stmtToks_length_pos t (seed + 1)
                have hlenE : 1 ≤ (stmtToks e (seed + 2)).length :=
                  stmtToks_length_pos e (seed + 2)
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            have hE := (ih F (by omega) e).1 (seed + 2) rest hoke (by
              have hlenC : 1 ≤ (toksParen cond seed).length :=
                toksParen_length_pos cond seed
              have hlenT : 1 ≤ (stmtToks t (seed + 1)).length :=
                stmtToks_length_pos t (seed + 1)
              have hlenE : 1 ≤ (stmtToks e (seed + 2)).length :=
                stmtToks_length_pos e (seed + 2)
              simp only [stmtToks, List.length_append, List.length_cons,
                List.length_nil] at hb ⊢
              omega)
            rw [hform]
            simp [parseStmtF, hPE, hT, hE]
        | whileStmt cond body =>
            have hok2 : exprOk cond = true ∧ surfStmtOk body = true := by
              simpa [surfStmtOk] using hok
            obtain ⟨hokc, hokb⟩ := hok2
            have hprops := stmtToks_head_props body (seed + 1) hokb
            have hform : stmtToks (.whileStmt cond body) seed ++ rest =
                .ident "while" :: (toksParen cond seed ++
                  (stmtToks body (seed + 1) ++ rest)) := by
              simp [stmtToks, List.append_assoc]
            have hPE := (parse_all F cond).2.2.2.2.2.2.1 seed
              (stmtToks body (seed + 1) ++ rest) 0 hokc
              (fun x r hr => stmtToks_append_ident_suffix hokb hr)
              (fun r => stmtToks_append_ne hokb hprops.2.2.1)
              (fun r => stmtToks_append_ne hokb hprops.2.2.2.1)
              (fun r => stmtToks_append_ne hokb hprops.2.2.2.2.1)
              (by
                intro op prec r' hr
                have hnone := hprops.2.2.2.2.2.2 rest
                rw [hnone] at hr
                cases hr)
              (by
                have hlenC : 1 ≤ (toksParen cond seed).length :=
                  toksParen_length_pos cond seed
                have hlenB : 1 ≤ (stmtToks body (seed + 1)).length :=
                  stmtToks_length_pos body (seed + 1)
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            have hB := (ih F (by omega) body).1 (seed + 1) rest hokb (by
              have hlenC : 1 ≤ (toksParen cond seed).length :=
                toksParen_length_pos cond seed
              have hlenB : 1 ≤ (stmtToks body (seed + 1)).length :=
                stmtToks_length_pos body (seed + 1)
              simp only [stmtToks, List.length_append, List.length_cons,
                List.length_nil] at hb ⊢
              omega)
            rw [hform]
            simp [parseStmtF, hPE, hB]
        | forLoop var lo hi body =>
            have hok2 : ((renderIdentOk var = true ∧ exprOk lo = true) ∧
                exprOk hi = true) ∧ surfStmtOk body = true := by
              simpa [surfStmtOk] using hok
            have hoklo : exprOk lo = true := hok2.1.1.2
            have hokhi : exprOk hi = true := hok2.1.2
            have hokb : surfStmtOk body = true := hok2.2
            have hprops := stmtToks_head_props body (seed + 2) hokb
            have hform : stmtToks (.forLoop var lo hi body) seed ++ rest =
                .ident "for" :: .ident var :: .ident "in" ::
                  (toksParen lo seed ++ .dotdot ::
                    (toksParen hi (seed + 1) ++
                      (stmtToks body (seed + 2) ++ rest))) := by
              simp [stmtToks, List.append_assoc]
            have hPElo := (parse_all F lo).2.2.2.2.2.2.1 seed
              (.dotdot :: (toksParen hi (seed + 1) ++
                (stmtToks body (seed + 2) ++ rest))) 0 hoklo
              (by intro s r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by
                intro op prec r' h
                simp [binopOfTok, binopTokPrec] at h)
              (by
                have hlenL : 1 ≤ (toksParen lo seed).length :=
                  toksParen_length_pos lo seed
                have hlenH : 1 ≤ (toksParen hi (seed + 1)).length :=
                  toksParen_length_pos hi (seed + 1)
                have hlenB : 1 ≤ (stmtToks body (seed + 2)).length :=
                  stmtToks_length_pos body (seed + 2)
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            have hPEhi := (parse_all F hi).2.2.2.2.2.2.1 (seed + 1)
              (stmtToks body (seed + 2) ++ rest) 0 hokhi
              (fun x r hr => stmtToks_append_ident_suffix hokb hr)
              (fun r => stmtToks_append_ne hokb hprops.2.2.1)
              (fun r => stmtToks_append_ne hokb hprops.2.2.2.1)
              (fun r => stmtToks_append_ne hokb hprops.2.2.2.2.1)
              (by
                intro op prec r' hr
                have hnone := hprops.2.2.2.2.2.2 rest
                rw [hnone] at hr
                cases hr)
              (by
                have hlenL : 1 ≤ (toksParen lo seed).length :=
                  toksParen_length_pos lo seed
                have hlenH : 1 ≤ (toksParen hi (seed + 1)).length :=
                  toksParen_length_pos hi (seed + 1)
                have hlenB : 1 ≤ (stmtToks body (seed + 2)).length :=
                  stmtToks_length_pos body (seed + 2)
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            have hB := (ih F (by omega) body).1 (seed + 2) rest hokb (by
              have hlenL : 1 ≤ (toksParen lo seed).length :=
                toksParen_length_pos lo seed
              have hlenH : 1 ≤ (toksParen hi (seed + 1)).length :=
                toksParen_length_pos hi (seed + 1)
              have hlenB : 1 ≤ (stmtToks body (seed + 2)).length :=
                stmtToks_length_pos body (seed + 2)
              simp only [stmtToks, List.length_append, List.length_cons,
                List.length_nil] at hb ⊢
              omega)
            rw [hform]
            simp [parseStmtF, hPElo, hPEhi, hB]
        | comptimeFor var lo hi body =>
            have hok2 : ((renderIdentOk var = true ∧ exprOk lo = true) ∧
                exprOk hi = true) ∧ surfStmtOk body = true := by
              simpa [surfStmtOk] using hok
            have hoklo : exprOk lo = true := hok2.1.1.2
            have hokhi : exprOk hi = true := hok2.1.2
            have hokb : surfStmtOk body = true := hok2.2
            have hprops := stmtToks_head_props body (seed + 2) hokb
            have hform : stmtToks (.comptimeFor var lo hi body) seed ++
                rest =
                .ident "comptime_for" :: .ident var :: .ident "in" ::
                  (toksParen lo seed ++ .dotdot ::
                    (toksParen hi (seed + 1) ++
                      (stmtToks body (seed + 2) ++ rest))) := by
              simp [stmtToks, List.append_assoc]
            have hPElo := (parse_all F lo).2.2.2.2.2.2.1 seed
              (.dotdot :: (toksParen hi (seed + 1) ++
                (stmtToks body (seed + 2) ++ rest))) 0 hoklo
              (by intro s r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by intro r h; cases h)
              (by
                intro op prec r' h
                simp [binopOfTok, binopTokPrec] at h)
              (by
                have hlenL : 1 ≤ (toksParen lo seed).length :=
                  toksParen_length_pos lo seed
                have hlenH : 1 ≤ (toksParen hi (seed + 1)).length :=
                  toksParen_length_pos hi (seed + 1)
                have hlenB : 1 ≤ (stmtToks body (seed + 2)).length :=
                  stmtToks_length_pos body (seed + 2)
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            have hPEhi := (parse_all F hi).2.2.2.2.2.2.1 (seed + 1)
              (stmtToks body (seed + 2) ++ rest) 0 hokhi
              (fun x r hr => stmtToks_append_ident_suffix hokb hr)
              (fun r => stmtToks_append_ne hokb hprops.2.2.1)
              (fun r => stmtToks_append_ne hokb hprops.2.2.2.1)
              (fun r => stmtToks_append_ne hokb hprops.2.2.2.2.1)
              (by
                intro op prec r' hr
                have hnone := hprops.2.2.2.2.2.2 rest
                rw [hnone] at hr
                cases hr)
              (by
                have hlenL : 1 ≤ (toksParen lo seed).length :=
                  toksParen_length_pos lo seed
                have hlenH : 1 ≤ (toksParen hi (seed + 1)).length :=
                  toksParen_length_pos hi (seed + 1)
                have hlenB : 1 ≤ (stmtToks body (seed + 2)).length :=
                  stmtToks_length_pos body (seed + 2)
                simp only [stmtToks, List.length_append,
                  List.length_cons, List.length_nil] at hb ⊢
                omega)
            have hB := (ih F (by omega) body).1 (seed + 2) rest hokb (by
              have hlenL : 1 ≤ (toksParen lo seed).length :=
                toksParen_length_pos lo seed
              have hlenH : 1 ≤ (toksParen hi (seed + 1)).length :=
                toksParen_length_pos hi (seed + 1)
              have hlenB : 1 ≤ (stmtToks body (seed + 2)).length :=
                stmtToks_length_pos body (seed + 2)
              simp only [stmtToks, List.length_append, List.length_cons,
                List.length_nil] at hb ⊢
              omega)
            rw [hform]
            simp [parseStmtF, hPElo, hPEhi, hB]
        | matchStmt scrut arms d =>
            cases d with
            | none =>
                have hok2 : exprOk scrut = true ∧
                    surfArmListOk arms = true := by
                  simpa [surfStmtOk] using hok
                have hoks : exprOk scrut = true := hok2.1
                have hokarms : surfArmListOk arms = true := hok2.2
                have hform : stmtToks (.matchStmt scrut arms none) seed ++
                    rest =
                    .ident "match" :: (toksParen scrut seed ++
                      .lbrace :: (armToks arms (seed + 1) ++
                        .rbrace :: rest)) := by
                  simp [stmtToks, List.append_assoc]
                have hPE := (parse_all F scrut).2.2.2.2.2.2.1 seed
                  (.lbrace :: (armToks arms (seed + 1) ++
                    .rbrace :: rest)) 0 hoks
                  (by intro s r h; cases h)
                  (by intro r h; cases h)
                  (by intro r h; cases h)
                  (by intro r h; cases h)
                  (by
                    intro op prec r' h
                    simp [binopOfTok, binopTokPrec] at h)
                  (by
                    have hlenS : 1 ≤ (toksParen scrut seed).length :=
                      toksParen_length_pos scrut seed
                    simp only [stmtToks, List.length_append,
                      List.length_cons, List.length_nil] at hb ⊢
                    omega)
                have hArms := (ih F (by omega) (.matchStmt scrut arms none)).2.2.2
                  arms .nil (seed + 1) rest hokarms (by
                    have hlenS : 1 ≤ (toksParen scrut seed).length :=
                      toksParen_length_pos scrut seed
                    simp only [stmtToks, List.length_append,
                      List.length_cons, List.length_nil] at hb ⊢
                    omega)
                simp only [reverseArms, armAppend] at hArms
                rw [hform]
                simp [parseStmtF, hPE, hArms]
            | some d =>
                have hok2 : (exprOk scrut = true ∧
                    surfArmListOk arms = true) ∧
                    surfStmtOk d = true := by
                  simpa [surfStmtOk] using hok
                have hoks : exprOk scrut = true := hok2.1.1
                have hokarms : surfArmListOk arms = true := hok2.1.2
                have hokd : surfStmtOk d = true := hok2.2
                have hform : stmtToks (.matchStmt scrut arms (some d)) seed ++
                    rest =
                    .ident "match" :: (toksParen scrut seed ++
                      .lbrace :: (armToks arms (seed + 1) ++
                        .ident "_" :: .arrow ::
                          (stmtToks d (seed + 2) ++ .rbrace :: rest))) := by
                  simp [stmtToks, List.append_assoc]
                have hPE := (parse_all F scrut).2.2.2.2.2.2.1 seed
                  (.lbrace :: (armToks arms (seed + 1) ++
                    .ident "_" :: .arrow ::
                      (stmtToks d (seed + 2) ++ .rbrace :: rest))) 0 hoks
                  (by intro s r h; cases h)
                  (by intro r h; cases h)
                  (by intro r h; cases h)
                  (by intro r h; cases h)
                  (by
                    intro op prec r' h
                    simp [binopOfTok, binopTokPrec] at h)
                  (by
                    have hlenS : 1 ≤ (toksParen scrut seed).length :=
                      toksParen_length_pos scrut seed
                    have hlenD : 1 ≤ (stmtToks d (seed + 2)).length :=
                      stmtToks_length_pos d (seed + 2)
                    simp only [stmtToks, List.length_append,
                      List.length_cons, List.length_nil] at hb ⊢
                    omega)
                have hArms := (ih F (by omega)
                  (.matchStmt scrut arms (some d))).2.2.1 arms .nil
                  (seed + 1) (seed + 2) d rest hokarms hokd (by
                    have hlenS : 1 ≤ (toksParen scrut seed).length :=
                      toksParen_length_pos scrut seed
                    have hlenD : 1 ≤ (stmtToks d (seed + 2)).length :=
                      stmtToks_length_pos d (seed + 2)
                    simp only [stmtToks, List.length_append,
                      List.length_cons, List.length_nil] at hb ⊢
                    omega)
                simp only [reverseArms, armAppend] at hArms
                rw [hform]
                simp [parseStmtF, hPE, hArms]
        | breakStmt => simp [stmtToks, parseStmtF]
        | returnStmt e =>
            cases e with
            | none => simp [stmtToks, parseStmtF]
            | some e =>
                have hoke : exprOk e = true := by
                  simpa [surfStmtOk] using hok
                have hform : stmtToks (.returnStmt (some e)) seed ++ rest =
                    .ident "return" :: (toksParen e seed ++
                      .semi :: rest) := by
                  simp [stmtToks, List.append_assoc]
                have hne := toksParen_append_ne_semi e seed
                  (.semi :: rest)
                have hPE := (parse_all F e).2.2.2.2.2.2.1 seed
                  (.semi :: rest) 0 hoke
                  (by intro s r h; cases h)
                  (by intro r h; cases h)
                  (by intro r h; cases h)
                  (by intro r h; cases h)
                  (by
                    intro op prec r' h
                    simp [binopOfTok, binopTokPrec] at h)
                  (by
                    have hlenE : 1 ≤ (toksParen e seed).length :=
                      toksParen_length_pos e seed
                    simp only [stmtToks, List.length_append,
                      List.length_cons, List.length_nil] at hb ⊢
                    omega)
                rw [hform]
                simp [parseStmtF, hne, hPE]
  exact ⟨hP1, hP2, hP3, hP4⟩


theorem validToken_toksCoreList (l : SurfExprList) :
    ∀ (seed : Nat), exprListOk l = true →
      ∀ t ∈ toksCoreList l seed, validToken t = true := by
  refine SurfExprList.rec (motive_1 := fun _ => True)
    (fun _ _ => trivial) (fun _ => trivial)
    (fun _ _ _ _ _ => trivial) (fun _ _ _ => trivial)
    (fun _ _ _ => trivial) (fun _ _ _ => trivial)
    (fun _ _ => trivial) (fun _ _ _ => trivial) ?_ ?_ l
  · intro seed _ t ht
    simp [toksCoreList] at ht
  · intro hd tl _ ihtl seed hok t ht
    have hok2 : exprOk hd = true ∧ exprListOk tl = true := by
      simpa [exprListOk] using hok
    obtain ⟨hokhd, hoktl⟩ := hok2
    by_cases htl : tl = .nil
    · subst htl
      have hform : toksCoreList (.cons hd .nil) seed =
          toksCore hd seed := by
        simp [toksCoreList]
      rw [hform] at ht
      exact validToken_toksParen hd seed hokhd t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
    · have hform : toksCoreList (.cons hd tl) seed =
          toksCore hd seed ++ .comma ::
            toksCoreList tl (seed + 1) := by
        cases tl with
        | nil => exact absurd rfl htl
        | cons e2 rest2 => simp [toksCoreList]
      rw [hform] at ht
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil,
        or_false, or_assoc] at ht
      rcases ht with ht | rfl | ht
      · exact validToken_toksParen hd seed hokhd t (by simp only [toksParen, List.mem_append, or_assoc]; exact Or.inr (Or.inl ht))
      · rfl
      · exact ihtl (seed + 1) hoktl t ht

theorem validToken_stmtToks (s : SurfStmt) :
    ∀ (seed : Nat), surfStmtOk s = true →
      ∀ t ∈ stmtToks s seed, validToken t = true := by
  refine SurfStmt.rec
    (motive_2 := fun ss => ∀ (seed : Nat), surfStmtListOk ss = true →
      ∀ t ∈ stmtListToks ss seed, validToken t = true)
    (motive_3 := fun arms => ∀ (seed : Nat), surfArmListOk arms = true →
      ∀ t ∈ armToks arms seed, validToken t = true)
    (motive_4 := fun o => ∀ (seed : Nat),
      (match o with
       | none => true
       | some s => surfStmtOk s) = true →
      ∀ t ∈ (match o with
        | none => ([Token.rbrace] : List Token)
        | some s => .ident "_" :: .arrow :: (stmtToks s seed ++ [Token.rbrace])),
        validToken t = true)
    ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ ?_ s
  · intro seed _ t ht
    simp [stmtToks] at ht
    subst ht
    rfl
  · intro ss ihss seed hok t ht
    have hokss : surfStmtListOk ss = true := by
      simpa [surfStmtOk] using hok
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | ht | rfl
    · rfl
    · exact ihss (seed + 1) hokss t ht
    · rfl
  · intro name ty init seed hok t ht
    cases init with
    | none =>
        have hok2 : renderIdentOk name = true ∧
            surfaceTypable ty = true := by
          simpa [surfStmtOk] using hok
        simp only [stmtToks, List.mem_cons, List.mem_append,
          List.mem_singleton, List.not_mem_nil, or_false, or_assoc] at ht
        rcases ht with rfl | rfl | rfl | ht | rfl
        · decide
        · have h1 := hok2.1
          simp only [renderIdentOk, Bool.and_eq_true] at h1
          exact h1.1.1
        · rfl
        · exact validToken_toksOfTy ty hok2.2 t ht
        · rfl
    | some e =>
        have hok2 : ((renderIdentOk name = true ∧
            surfaceTypable ty = true) ∧ exprOk e = true) := by
          simpa [surfStmtOk] using hok
        have hoke : exprOk e = true := hok2.2
        simp only [stmtToks, List.mem_cons, List.mem_append,
          List.mem_singleton, List.not_mem_nil, or_false, or_assoc] at ht
        rcases ht with rfl | rfl | rfl | ht | rfl | ht | rfl
        · decide
        · have h1 := hok2.1.1
          simp only [renderIdentOk, Bool.and_eq_true] at h1
          exact h1.1.1
        · rfl
        · exact validToken_toksOfTy ty hok2.1.2 t ht
        · rfl
        · exact validToken_toksParen e seed hoke t ht
        · rfl
  · intro name e seed hok t ht
    have hok2 : renderIdentOk name = true ∧ exprOk e = true := by
      simpa [surfStmtOk] using hok
    have hvalid : validToken (.ident name) = true := by
      have h1 := hok2.1
      simp only [renderIdentOk, Bool.and_eq_true] at h1
      exact h1.1.1
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | rfl | ht | rfl
    · exact hvalid
    · rfl
    · exact validToken_toksParen e seed hok2.2 t ht
    · rfl
  · intro seg idx e seed hok t ht
    have hok2 : ((renderIdentOk seg = true ∧ exprOk idx = true) ∧
        exprOk e = true) := by
      simpa [surfStmtOk] using hok
    have hvalid : validToken (.ident seg) = true := by
      have h1 := hok2.1.1
      simp only [renderIdentOk, Bool.and_eq_true] at h1
      exact h1.1.1
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | rfl | ht | rfl | rfl | ht | rfl
    · exact hvalid
    · rfl
    · exact validToken_toksParen idx seed hok2.1.2 t ht
    · rfl
    · rfl
    · exact validToken_toksParen e (seed + 1) hok2.2 t ht
    · rfl
  · intro fn args seed hok t ht
    have hok2 : ((renderIdentOk fn = true ∧
        (fn == "bake_lut4") = false) ∧ exprListOk args = true) := by
      simpa [surfStmtOk] using hok
    have hvalid : validToken (.ident fn) = true := by
      have h1 := hok2.1.1
      simp only [renderIdentOk, Bool.and_eq_true] at h1
      exact h1.1.1
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | rfl | ht | rfl | rfl
    · exact hvalid
    · rfl
    · exact validToken_toksCoreList args seed hok2.2 t ht
    · rfl
    · rfl
  · intro name fn args seed hok t ht
    have hok2 : ((renderIdentOk name = true ∧
        renderIdentOk fn = true) ∧ exprListOk args = true) := by
      simpa [surfStmtOk] using hok
    have hvalid1 : validToken (.ident name) = true := by
      have h1 := hok2.1.1
      simp only [renderIdentOk, Bool.and_eq_true] at h1
      exact h1.1.1
    have hvalid2 : validToken (.ident fn) = true := by
      have h1 := hok2.1.2
      simp only [renderIdentOk, Bool.and_eq_true] at h1
      exact h1.1.1
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | rfl | rfl | rfl | rfl | rfl | ht | rfl | rfl
    · rfl
    · decide
    · exact hvalid1
    · rfl
    · exact hvalid2
    · rfl
    · exact validToken_toksCoreList args seed hok2.2 t ht
    · rfl
    · rfl
  · intro off vals seed hok t ht
    have hok2 : exprOk off = true ∧ exprListOk vals = true := by
      simpa [surfStmtOk] using hok
    have hokargs : exprListOk (.cons off vals) = true := by
      simpa [surfStmtOk, exprListOk] using hok
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | rfl | ht | rfl | rfl
    · decide
    · rfl
    · exact validToken_toksCoreList (.cons off vals) seed hokargs t ht
    · rfl
    · rfl
  · intro cond t e iht ihe seed hok t' ht
    have hok2 : ((exprOk cond = true ∧ surfStmtOk t = true) ∧
        surfStmtOk e = true) := by
      simpa [surfStmtOk] using hok
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | ht | ht | rfl | ht
    · decide
    · exact validToken_toksParen cond seed hok2.1.1 t' ht
    · exact iht (seed + 1) hok2.1.2 t' ht
    · decide
    · exact ihe (seed + 2) hok2.2 t' ht
  · intro cond body ihbody seed hok t ht
    have hok2 : exprOk cond = true ∧ surfStmtOk body = true := by
      simpa [surfStmtOk] using hok
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | ht | ht
    · decide
    · exact validToken_toksParen cond seed hok2.1 t ht
    · exact ihbody (seed + 1) hok2.2 t ht
  · intro var lo hi body ihbody seed hok t ht
    have hok2 : ((renderIdentOk var = true ∧ exprOk lo = true) ∧
        exprOk hi = true) ∧ surfStmtOk body = true := by
      simpa [surfStmtOk] using hok
    have hvalid : validToken (.ident var) = true := by
      have h1 := hok2.1.1.1
      simp only [renderIdentOk, Bool.and_eq_true] at h1
      exact h1.1.1
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | rfl | rfl | ht | rfl | ht | ht
    · decide
    · exact hvalid
    · decide
    · exact validToken_toksParen lo seed hok2.1.1.2 t ht
    · rfl
    · exact validToken_toksParen hi (seed + 1) hok2.1.2 t ht
    · exact ihbody (seed + 2) hok2.2 t ht
  · intro var lo hi body ihbody seed hok t ht
    have hok2 : ((renderIdentOk var = true ∧ exprOk lo = true) ∧
        exprOk hi = true) ∧ surfStmtOk body = true := by
      simpa [surfStmtOk] using hok
    have hvalid : validToken (.ident var) = true := by
      have h1 := hok2.1.1.1
      simp only [renderIdentOk, Bool.and_eq_true] at h1
      exact h1.1.1
    simp only [stmtToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | rfl | rfl | ht | rfl | ht | ht
    · decide
    · exact hvalid
    · decide
    · exact validToken_toksParen lo seed hok2.1.1.2 t ht
    · rfl
    · exact validToken_toksParen hi (seed + 1) hok2.1.2 t ht
    · exact ihbody (seed + 2) hok2.2 t ht
  · intro scrut arms dflt iharms ihdflt seed hok t ht
    cases dflt with
    | none =>
        have hok2 : exprOk scrut = true ∧ surfArmListOk arms = true := by
          simpa [surfStmtOk] using hok
        simp only [stmtToks, List.mem_cons, List.mem_append,
          List.not_mem_nil, or_false, or_assoc] at ht
        rcases ht with rfl | ht | rfl | ht | rfl
        · decide
        · exact validToken_toksParen scrut seed hok2.1 t ht
        · rfl
        · exact iharms (seed + 1) hok2.2 t ht
        · rfl
    | some d =>
        have hok2 : (exprOk scrut = true ∧ surfArmListOk arms = true) ∧
            surfStmtOk d = true := by
          simpa [surfStmtOk] using hok
        have hokd : surfStmtOk d = true := hok2.2
        simp only [stmtToks, List.mem_cons, List.mem_append,
          List.mem_singleton, List.not_mem_nil, or_false, or_assoc] at ht
        rcases ht with rfl | ht | rfl | ht | rfl | rfl | ht | rfl
        · decide
        · exact validToken_toksParen scrut seed hok2.1.1 t ht
        · rfl
        · exact iharms (seed + 1) hok2.1.2 t ht
        · decide
        · rfl
        · exact ihdflt (seed + 2) hokd t (by
            simp only [List.mem_cons, List.mem_append, List.not_mem_nil,
              or_false, or_assoc]
            exact Or.inr (Or.inr (Or.inl ht)))
        · rfl
  · intro seed _ t ht
    simp only [stmtToks, List.mem_cons, List.mem_singleton, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | rfl <;> decide
  · intro e seed hok t ht
    cases e with
    | none =>
        simp only [stmtToks, List.mem_cons, List.mem_singleton,
          List.not_mem_nil, or_false, or_assoc] at ht
        rcases ht with rfl | rfl <;> decide
    | some e =>
        have hoke : exprOk e = true := by
          simpa [surfStmtOk] using hok
        simp only [stmtToks, List.mem_cons, List.mem_append,
          List.not_mem_nil, or_false, or_assoc] at ht
        rcases ht with rfl | ht | rfl
        · decide
        · exact validToken_toksParen e seed hoke t ht
        · rfl
  · intro seed _ t ht
    simp [stmtListToks] at ht
  · intro hd tl ihd ihtl seed hok t ht
    have hok2 : surfStmtOk hd = true ∧ surfStmtListOk tl = true := by
      simpa [surfStmtListOk] using hok
    simp only [stmtListToks, List.mem_append] at ht
    rcases ht with ht | ht
    · exact ihd seed hok2.1 t ht
    · exact ihtl (seed + 1) hok2.2 t ht
  · intro seed _ t ht
    simp [armToks] at ht
  · intro tag body rest ihbody ihrest seed hok t ht
    have hok2 : surfStmtOk body = true ∧ surfArmListOk rest = true := by
      simpa [surfArmListOk] using hok
    simp only [armToks, List.mem_cons, List.mem_append, List.not_mem_nil,
      or_false, or_assoc] at ht
    rcases ht with rfl | rfl | ht | ht
    · rfl
    · rfl
    · exact ihbody seed hok2.1 t ht
    · exact ihrest (seed + 1) hok2.2 t ht
  · intro seed _ t ht
    simp at ht
    subst ht
    rfl
  · intro s ihs seed hok t ht
    have hoks : surfStmtOk s = true := by
      simpa using hok
    simp only [List.mem_cons, List.mem_append, List.mem_singleton,
      List.not_mem_nil, or_false, or_assoc] at ht
    rcases ht with rfl | rfl | ht | rfl
    · decide
    · rfl
    · exact ihs seed hoks t ht
    · rfl


/-- Pointwise relation between surface and core function lists. -/
inductive ListForall₂ (R : SurfFn → CoreFn → Prop) :
    List SurfFn → List CoreFn → Prop
  | nil : ListForall₂ R [] []
  | cons {a : SurfFn} {b : CoreFn} {l₁ : List SurfFn} {l₂ : List CoreFn} :
      R a b → ListForall₂ R l₁ l₂ → ListForall₂ R (a :: l₁) (b :: l₂)

/-- Scope computed by `desugarFn` for a rendered function body. -/
def fnScopeOf (f : CoreFn) (body' : SurfStmt) : Scope :=
  dedupByName (f.params ++ collectDecls body' ++
    collectAssigns (f.params ++ collectDecls body') body' ++
    collectForVars body' ++ [("__call_void", .void)])

/-- Locals computed by `desugarFn` for a rendered function body. -/
def fnLocalsOf (f : CoreFn) (body' : SurfStmt) : List (String × Ty) :=
  dedupByName (collectDecls body' ++
    collectAssigns (f.params ++ collectDecls body') body' ++
    collectForVars body' ++ [("__call_void", .void)])

/-- Conditions for a core function to survive render→parse→desugar. -/
def fnRoundTripOk (f : CoreFn) : Prop :=
  ∃ body', surfStmtOfCore f.body = some body' ∧ surfStmtOk body' = true ∧
    (∀ pp ∈ f.params, surfaceTypable pp.2 = true) ∧
    surfaceTypable f.retTy = true ∧ validToken (.ident f.name) = true ∧
    (∀ pp ∈ f.params, validToken (.ident pp.1) = true) ∧
    coreStmtOk f.retTy (fnScopeOf f body') f.body = true ∧
    f.locals = fnLocalsOf f body' ∧
    segWindows (collectSegs body') = some f.slices

theorem fnKindOfAttrs_render (k : FnKind) (c : Bool) :
    fnKindOfAttrs (kindAttrName k :: (if c then ["comptime"] else [])) =
      some (k, c) := by
  cases k <;> cases c <;> decide

theorem toksOfTy_length_pos (ty : Ty) : 1 ≤ (toksOfTy ty).length := by
  cases ty <;> simp [toksOfTy] <;> omega

theorem parseAttrsF_toks : ∀ (attrs : List String) (f : Nat)
    (rest : List Token),
    (∀ a ∈ attrs, allowedSurfaceAttr a = true) →
    (∀ r, rest ≠ .at :: r) → 2 * attrs.length + 1 ≤ f →
    parseAttrsF f ((attrs.flatMap (fun a => ([Token.at, Token.ident a] : List Token))) ++ rest) =
      some (attrs, rest) := by
  intro attrs
  induction attrs with
  | nil =>
      intro f rest _ hne _
      cases f with
      | zero => rfl
      | succ F =>
          cases rest with
          | nil => rfl
          | cons tok rest =>
              cases tok with
              | «at» => exact absurd rfl (hne rest)
              | _ => rfl
  | cons a attrs ih =>
      intro f rest hallow hne hb
      cases f with
      | zero => simp at hb
      | succ F =>
          have ha : allowedSurfaceAttr a = true := hallow a (by simp)
          have hallow' : ∀ x ∈ attrs, allowedSurfaceAttr x = true :=
            fun x hx => hallow x (by simp [hx])
          have e1 : (a :: attrs).flatMap
                (fun a => ([Token.at, Token.ident a] : List Token)) ++
              rest =
              .at :: .ident a ::
                (attrs.flatMap
                  (fun a => ([Token.at, Token.ident a] : List Token)) ++
                  rest) := by
            simp
          rw [e1]
          have e2 := ih F rest hallow' hne (by
            simp only [List.length_cons] at hb ⊢
            omega)
          simp [parseAttrsF, ha, e2]

theorem parseParamListF_toks : ∀ (ps : List (String × Ty)) (f : Nat)
    (rest : List Token),
    (∀ pp ∈ ps, surfaceTypable pp.2 = true) →
    3 * (paramToks ps).length + rest.length + 30 ≤ f →
    parseParamListF f (paramToks ps ++ .rparen :: rest) =
      some (ps, .rparen :: rest) := by
  intro ps
  induction ps with
  | nil =>
      intro f rest _ hb
      cases f with
      | zero =>
          simp only [paramToks, List.length_nil] at hb
          omega
      | succ F => simp [paramToks, parseParamListF]
  | cons pp ps ih =>
      obtain ⟨n, ty⟩ := pp
      intro f rest hok hb
      cases ps with
      | nil =>
          cases f with
          | zero =>
              simp only [paramToks, List.length_append, List.length_cons,
                List.length_nil] at hb
              omega
          | succ F =>
              have hty : surfaceTypable ty = true := hok (n, ty) (by simp)
              have hlenT : 1 ≤ (toksOfTy ty).length :=
                toksOfTy_length_pos ty
              have hty2 := parseTyF_toksOfTy ty (.rparen :: rest) F hty (by
                simp only [paramToks, List.length_append, List.length_cons,
                  List.length_nil] at hb ⊢
                omega)
              simp [paramToks, parseParamListF, hty2]
      | cons pp2 ps =>
          cases f with
          | zero =>
              simp only [paramToks, List.length_append, List.length_cons,
                List.length_nil] at hb
              omega
          | succ F =>
              have hty : surfaceTypable ty = true := hok (n, ty) (by simp)
              have hlenT : 1 ≤ (toksOfTy ty).length :=
                toksOfTy_length_pos ty
              have hlenP : 1 ≤ (paramToks (pp2 :: ps)).length := by
                cases pp2 with
                | mk n2 ty2 => cases ps <;> simp [paramToks] <;> omega
              have hty2 := parseTyF_toksOfTy ty
                (.comma :: (paramToks (pp2 :: ps) ++ .rparen :: rest)) F hty
                (by
                  simp only [paramToks, List.length_append,
                    List.length_cons, List.length_nil] at hb ⊢
                  omega)
              have hoktail : ∀ pp ∈ (pp2 :: ps),
                  surfaceTypable pp.2 = true :=
                fun pp hpp => hok pp (List.mem_cons_of_mem _ hpp)
              have ih' := ih F rest hoktail (by
                simp only [paramToks, List.length_append, List.length_cons,
                  List.length_nil] at hb ⊢
                omega)
              simp [paramToks, parseParamListF, hty2, ih']

theorem validToken_paramToks : ∀ (ps : List (String × Ty)),
    (∀ pp ∈ ps, surfaceTypable pp.2 = true) →
    (∀ pp ∈ ps, validToken (.ident pp.1) = true) →
    ∀ t ∈ paramToks ps, validToken t = true := by
  intro ps
  induction ps with
  | nil =>
      intro _ _ t ht
      simp [paramToks] at ht
  | cons pp ps ih =>
      obtain ⟨n, ty⟩ := pp
      intro hok hval t ht
      have hty : surfaceTypable ty = true := hok (n, ty) (by simp)
      have hname : validToken (.ident n) = true := hval (n, ty) (by simp)
      cases ps with
      | nil =>
          simp only [paramToks, List.mem_cons, List.mem_append,
            List.mem_singleton, List.not_mem_nil, or_false, or_assoc] at ht
          rcases ht with rfl | rfl | ht
          · exact hname
          · rfl
          · exact validToken_toksOfTy ty hty t ht
      | cons pp2 ps =>
          have hoktail : ∀ pp ∈ (pp2 :: ps),
              surfaceTypable pp.2 = true :=
            fun pp hpp => hok pp (List.mem_cons_of_mem _ hpp)
          have hvaltail : ∀ pp ∈ (pp2 :: ps),
              validToken (.ident pp.1) = true :=
            fun pp hpp => hval pp (List.mem_cons_of_mem _ hpp)
          simp only [paramToks, List.mem_cons, List.mem_append,
            List.not_mem_nil, or_false, or_assoc] at ht
          rcases ht with rfl | rfl | ht | rfl | ht
          · exact hname
          · rfl
          · exact validToken_toksOfTy ty hty t ht
          · rfl
          · exact ih hoktail hvaltail t ht


theorem parseFnF_toks (f : CoreFn) (body' : SurfStmt) (seed : Nat)
    (rest : List Token) (F : Nat)
    (hbody : surfStmtOfCore f.body = some body')
    (hokb : surfStmtOk body' = true)
    (hokparams : ∀ pp ∈ f.params, surfaceTypable pp.2 = true)
    (hretTy : surfaceTypable f.retTy = true)
    (hb : 3 * (fnToks f seed).length + rest.length + 200 ≤ F) :
    parseFnF F (fnToks f seed ++ rest) =
      some (⟨f.name,
        kindAttrName f.kind :: (if f.isComptime then ["comptime"] else []),
        f.params,
        (match f.retTy with | .void => none | ty => some ty), body'⟩,
        rest) := by
  have hlenFn : 1 ≤ (fnToks f seed).length := by
    simp only [fnToks, hbody, List.length_cons, List.length_append]
    omega
  have hflat : (kindAttrName f.kind ::
        (if f.isComptime then ["comptime"] else [])).flatMap
        (fun a => ([Token.at, Token.ident a] : List Token)) =
      .at :: .ident (kindAttrName f.kind) ::
        (if f.isComptime then [.at, .ident "comptime"] else []) := by
    cases hc : f.isComptime <;> simp [hc]
  have hform : fnToks f seed ++ rest =
      (kindAttrName f.kind ::
          (if f.isComptime then ["comptime"] else [])).flatMap
          (fun a => ([Token.at, Token.ident a] : List Token)) ++
        .ident "fn" :: .ident f.name :: .lparen ::
          (paramToks f.params ++ .rparen ::
            ((match f.retTy with
              | .void => []
              | ty => .arrow :: toksOfTy ty) ++
              (stmtToks body' seed ++ rest))) := by
    rw [hflat]
    simp [fnToks, hbody, List.append_assoc]
  cases hret : f.retTy with
  | void =>
      cases F with
      | zero => omega
      | succ F =>
          have hAttrs := parseAttrsF_toks
            (kindAttrName f.kind :: (if f.isComptime then ["comptime"] else [])) F
            (.ident "fn" :: .ident f.name :: .lparen ::
              (paramToks f.params ++ .rparen ::
                ((match f.retTy with
                  | .void => []
                  | ty => .arrow :: toksOfTy ty) ++
                  (stmtToks body' seed ++ rest))))
            (by
              intro a ha
              cases hk : f.kind <;> cases hc : f.isComptime <;>
                simp [hk, hc, kindAttrName, allowedSurfaceAttr] at ha ⊢ <;>
                try (rcases ha with rfl | rfl <;> rfl))
            (by intro r h; cases h)
            (by
              have hlenA : (kindAttrName f.kind ::
                  (if f.isComptime then ["comptime"] else [])).length ≤ 2 := by
                cases hc : f.isComptime <;> simp [hc]
              omega)
          have hParams := parseParamListF_toks f.params F
            ((match f.retTy with
              | .void => []
              | ty => .arrow :: toksOfTy ty) ++ (stmtToks body' seed ++ rest))
            hokparams
            (by
              have hlenP : 1 ≤ (paramToks f.params).length ∨
                  paramToks f.params = [] := by
                cases hp : paramToks f.params with
                | nil => exact Or.inr rfl
                | cons tok tl => exact Or.inl (by simp [hp])
              simp only [fnToks, hbody, List.length_append, List.length_cons,
                List.length_nil] at hb ⊢
              omega)
          have hBody := (parse_stmt_all F body').1 seed rest hokb (by
            simp only [fnToks, hbody, List.length_append, List.length_cons,
              List.length_nil] at hb ⊢
            omega)
          have hne : ∀ r, stmtToks body' seed ++ rest ≠ .arrow :: r :=
            fun r => stmtToks_append_ne hokb
              (stmtToks_head_props body' seed hokb).1
          rw [hform]
          simp only [List.flatMap_cons, List.cons_append, List.append_assoc] at hAttrs ⊢
          simp only [hret, List.nil_append] at hAttrs hParams ⊢
          simp [parseFnF, hAttrs, hParams, hBody, hne]
  | _ =>
      cases F with
      | zero => omega
      | succ F =>
          have hAttrs := parseAttrsF_toks
            (kindAttrName f.kind :: (if f.isComptime then ["comptime"] else [])) F
            (.ident "fn" :: .ident f.name :: .lparen ::
              (paramToks f.params ++ .rparen ::
                ((match f.retTy with
                  | .void => []
                  | ty => .arrow :: toksOfTy ty) ++
                  (stmtToks body' seed ++ rest))))
            (by
              intro a ha
              cases hk : f.kind <;> cases hc : f.isComptime <;>
                simp [hk, hc, kindAttrName, allowedSurfaceAttr] at ha ⊢ <;>
                try (rcases ha with rfl | rfl <;> rfl))
            (by intro r h; cases h)
            (by
              have hlenA : (kindAttrName f.kind ::
                  (if f.isComptime then ["comptime"] else [])).length ≤ 2 := by
                cases hc : f.isComptime <;> simp [hc]
              omega)
          have hParams := parseParamListF_toks f.params F
            ((match f.retTy with
              | .void => []
              | ty => .arrow :: toksOfTy ty) ++ (stmtToks body' seed ++ rest))
            hokparams
            (by
              have hlenP : 1 ≤ (paramToks f.params).length ∨
                  paramToks f.params = [] := by
                cases hp : paramToks f.params with
                | nil => exact Or.inr rfl
                | cons tok tl => exact Or.inl (by simp [hp])
              simp only [fnToks, hbody, List.length_append, List.length_cons,
                List.length_nil] at hb ⊢
              omega)
          have hBody := (parse_stmt_all F body').1 seed rest hokb (by
            simp only [fnToks, hbody, List.length_append, List.length_cons,
              List.length_nil] at hb ⊢
            omega)
          have hty2 := parseTyF_toksOfTy f.retTy
            (stmtToks body' seed ++ rest) F hretTy (by
              simp only [fnToks, hbody, hret, List.length_append,
                List.length_cons, List.length_nil] at hb ⊢
              omega)
          have hty2 := parseTyF_toksOfTy f.retTy
            (stmtToks body' seed ++ rest) F hretTy (by
              simp only [fnToks, hbody, hret, List.length_append,
                List.length_cons, List.length_nil] at hb ⊢
              omega)
          rw [hform]
          simp only [List.flatMap_cons, List.cons_append, List.append_assoc] at hAttrs ⊢
          simp only [hret, List.cons_append, List.nil_append] at hAttrs hParams hty2 ⊢
          simp [parseFnF, hAttrs, hParams, hty2, hBody]

theorem desugarFn_surfFnOf (f : CoreFn) (body' : SurfStmt)
    (hbody : surfStmtOfCore f.body = some body')
    (hstmt : coreStmtOk f.retTy (fnScopeOf f body') f.body = true)
    (hlocals : f.locals = fnLocalsOf f body')
    (hslices : segWindows (collectSegs body') = some f.slices) :
    desugarFn ⟨f.name,
      kindAttrName f.kind :: (if f.isComptime then ["comptime"] else []),
      f.params,
      (match f.retTy with | .void => none | ty => some ty), body'⟩ =
      some f := by
  cases f with
  | mk name kind isc params locals slices body retTy =>
      have hkind := fnKindOfAttrs_render kind isc
      have hbodyD : desugarStmt retTy
          (dedupByName (params ++ collectDecls body' ++
            collectAssigns (params ++ collectDecls body') body' ++
            collectForVars body' ++ [("__call_void", .void)])) body' =
          some body :=
        desugar_surfStmtOfCore retTy
          (fnScopeOf ⟨name, kind, isc, params, locals, slices, body,
            retTy⟩ body') body body' hbody hstmt
      simp only [List.append_assoc] at hbodyD
      dsimp only at hlocals hslices
      cases retTy <;>
        simp [desugarFn, fnScopeOf, fnLocalsOf, hkind, hslices, hbodyD,
          hlocals]

theorem validToken_fnToks (f : CoreFn) (body' : SurfStmt) (seed : Nat)
    (hbody : surfStmtOfCore f.body = some body')
    (hokb : surfStmtOk body' = true)
    (hokparams : ∀ pp ∈ f.params, surfaceTypable pp.2 = true)
    (hret : surfaceTypable f.retTy = true)
    (hname : validToken (.ident f.name) = true)
    (hparams : ∀ pp ∈ f.params, validToken (.ident pp.1) = true) :
    ∀ t ∈ fnToks f seed, validToken t = true := by
  intro t ht
  have hform : fnToks f seed =
      .at :: .ident (kindAttrName f.kind) ::
        ((if f.isComptime then [.at, .ident "comptime"] else []) ++
          .ident "fn" :: .ident f.name :: .lparen ::
            (paramToks f.params ++ .rparen ::
              ((match f.retTy with
                | .void => []
                | ty => .arrow :: toksOfTy ty) ++
                stmtToks body' seed))) := by
    simp [fnToks, hbody, List.append_assoc]
  rw [hform] at ht
  cases hc : f.isComptime with
  | false =>
      simp only [hc, Bool.false_eq_true, ite_false, List.nil_append,
        List.mem_cons, List.mem_append, List.not_mem_nil, or_false,
        or_assoc] at ht
      rcases ht with rfl | ht | rfl | rfl | rfl | ht | rfl | ht | ht
      · rfl
      · subst ht
        cases hk : f.kind <;> decide
      · rfl
      · exact hname
      · rfl
      · exact validToken_paramToks f.params hokparams hparams t ht
      · rfl
      · cases hret2 : f.retTy with
        | void => simp [hret2] at ht
        | _ =>
            simp only [hret2, List.mem_cons, List.mem_append,
              List.not_mem_nil, or_false, or_assoc] at ht
            rcases ht with rfl | ht
            · rfl
            · exact validToken_toksOfTy _ (by rw [← hret2]; exact hret)
                t ht
      · exact validToken_stmtToks body' seed hokb t ht
  | true =>
      simp only [hc, if_true, List.mem_cons, List.mem_append,
        List.not_mem_nil, or_false, or_assoc] at ht
      rcases ht with rfl | ht | rfl | rfl | rfl | rfl | rfl | ht | rfl |
        ht | ht
      · rfl
      · subst ht
        cases hk : f.kind <;> decide
      · rfl
      · decide
      · rfl
      · exact hname
      · rfl
      · exact validToken_paramToks f.params hokparams hparams t ht
      · rfl
      · cases hret2 : f.retTy with
        | void => simp [hret2] at ht
        | _ =>
            simp only [hret2, List.mem_cons, List.mem_append,
              List.not_mem_nil, or_false, or_assoc] at ht
            rcases ht with rfl | ht
            · rfl
            · exact validToken_toksOfTy _ (by rw [← hret2]; exact hret)
                t ht
      · exact validToken_stmtToks body' seed hokb t ht

theorem desugarFnList_of_forall₂ : ∀ (l1 : List SurfFn)
    (l2 : List CoreFn),
    ListForall₂ (fun f' f => desugarFn f' = some f) l1 l2 →
    desugarFnList l1 = some l2 := by
  intro l1 l2 h
  induction h with
  | nil => rfl
  | cons ha _ ih => simp [desugarFnList, ha, ih]

theorem parseFnListF_toks : ∀ (flist : List CoreFn) (F : Nat)
    (seed : Nat),
    (∀ f ∈ flist, fnRoundTripOk f) →
    3 * (flist.flatMap (fun f => fnToks f seed)).length + 300 ≤ F →
    ∃ sflist, parseFnListF F (flist.flatMap (fun f => fnToks f seed)) =
        some (sflist, []) ∧
      ListForall₂ (fun f' f => desugarFn f' = some f) sflist flist := by
  intro flist
  induction flist with
  | nil =>
      intro F seed _ _
      refine ⟨[], ?_, .nil⟩
      cases F with
      | zero => simp [parseFnListF]
      | succ F => simp [parseFnListF]
  | cons f flist ih =>
      intro F seed hok hb
      obtain ⟨body', hbody, hokb, hokparams, hretTy, _, _, hstmt,
        hlocals, hslices⟩ := hok f (by simp)
      have hoktail : ∀ f ∈ flist, fnRoundTripOk f :=
        fun f hf => hok f (List.mem_cons_of_mem _ hf)
      have hlenFn : 1 ≤ (fnToks f seed).length := by
        simp only [fnToks, hbody, List.length_cons, List.length_append]
        omega
      have hFn := parseFnF_toks f body' seed
        (flist.flatMap (fun f => fnToks f seed)) (F - 1) hbody hokb
        hokparams hretTy (by
          simp only [List.flatMap_cons, List.length_append] at hb ⊢
          omega)
      obtain ⟨sflist, hparse, hfor⟩ := ih (F - 1) seed hoktail (by
        simp only [List.flatMap_cons, List.length_append] at hb ⊢
        omega)
      refine ⟨⟨f.name,
          kindAttrName f.kind :: (if f.isComptime then ["comptime"] else []),
          f.params,
          (match f.retTy with | .void => none | ty => some ty), body'⟩ ::
          sflist, ?_, ?_⟩
      · have hformFn : fnToks f seed =
            .at :: .ident (kindAttrName f.kind) ::
              ((if f.isComptime then [.at, .ident "comptime"] else []) ++
                .ident "fn" :: .ident f.name :: .lparen ::
                  (paramToks f.params ++ .rparen ::
                    ((match f.retTy with
                      | .void => []
                      | ty => .arrow :: toksOfTy ty) ++
                      stmtToks body' seed))) := by
          simp [fnToks, hbody]
        cases F with
        | zero =>
            simp only [List.flatMap_cons, List.length_append] at hb
            omega
        | succ F =>
            simp only [List.flatMap_cons] at ⊢
            rw [hformFn] at hFn ⊢
            simp only [Nat.succ_sub_one, List.cons_append,
              List.append_assoc] at hFn hparse ⊢
            simp [parseFnListF, hFn, hparse]
      · exact ListForall₂.cons
          (desugarFn_surfFnOf f body' hbody hstmt hlocals hslices) hfor

theorem lex_parse_desugar_render (p : CoreProg) (seed : Nat)
    (htable : p.tableBytes = ofBytesList [])
    (hFn : ∀ f ∈ p.fns, fnRoundTripOk f) :
    ∃ sp : SurfProg,
      lex (ofBytesList (joinBytes (progToks p seed) seed)) =
          some (progToks p seed) ∧
        parse (progToks p seed) = some sp ∧
        desugar sp = some p := by
  have hprog : progToks p seed =
      p.fns.flatMap (fun f => fnToks f seed) := rfl
  obtain ⟨sflist, hparse, hfor⟩ := parseFnListF_toks p.fns
    (3 * (progToks p seed).length + 1000) seed hFn (by
      rw [hprog]
      omega)
  refine ⟨⟨sflist⟩, ?_, ?_, ?_⟩
  · apply lex_renderTokensJoin
    intro t ht
    rw [hprog] at ht
    simp only [List.mem_flatMap] at ht
    obtain ⟨f, hf, ht⟩ := ht
    obtain ⟨body', hbody, hokb, hokparams, hretTy, hname, hparams, -, -, -⟩ :=
      hFn f hf
    exact validToken_fnToks f body' seed hbody hokb hokparams hretTy hname
      hparams t ht
  · have hparse2 : parseFnListF
        (3 * (p.fns.flatMap (fun f => fnToks f seed)).length + 1000)
        (p.fns.flatMap (fun f => fnToks f seed)) =
        some (sflist, []) := hparse
    unfold parse
    rw [hprog, hparse2]
  · have hd := desugarFnList_of_forall₂ sflist p.fns hfor
    cases p with
    | mk fns tableBytes =>
        dsimp only at htable
        subst htable
        simp [desugar, hd]


/-- Source bytes of a rendered string (ASCII code points). -/
def bytesOfString (s : String) : ByteArray :=
  ofBytesList (s.toList.map (fun c => UInt8.ofNat c.toNat))

theorem bytesOfString_ofList (bs : List UInt8)
    (h : ∀ b ∈ bs, b.toNat < 128) :
    bytesOfString (String.ofList (bs.map (fun b => Char.ofNat b.toNat))) =
      ofBytesList bs := by
  unfold bytesOfString
  congr 1
  rw [String.toList_ofList, List.map_map]
  apply map_id_of_forall
  intro b hb
  have h128 : b.toNat < 128 := h b hb
  show UInt8.ofNat (Char.ofNat b.toNat).toNat = b
  have h1 : (Char.ofNat b.toNat).toNat = b.toNat := by
    have hv : (b.toNat).isValidChar := Or.inl (by omega)
    unfold Char.ofNat
    rw [dif_pos hv]
    rfl
  rw [h1]
  apply UInt8.toNat_inj.mp
  exact (UInt8.toNat_ofNat).trans (Nat.mod_eq_of_lt b.toNat_lt)

theorem variantBytes_lt128 (t : Token) (seed : Nat)
    (hv : validToken t = true) :
    ∀ b ∈ variantBytes t seed, b.toNat < 128 := by
  intro b hb
  cases t with
  | ident s =>
      have hv128 : ∀ c ∈ s.toList, c.toNat < 128 := by
        have h := hv
        simp only [validToken, Bool.and_eq_true, List.all_eq_true] at h
        exact fun c hc => of_decide_eq_true (h.1.2 c hc)
      simp only [variantBytes, tokenBytes, List.mem_map] at hb
      obtain ⟨c, hc, rfl⟩ := hb
      have h2 : (UInt8.ofNat c.toNat).toNat = c.toNat :=
        (UInt8.toNat_ofNat).trans
          (Nat.mod_eq_of_lt (by have hcc := hv128 c hc; omega))
      rw [h2]
      exact hv128 c hc
  | num n =>
      rcases (show seed % 3 = 0 ∨ seed % 3 = 1 ∨ seed % 3 = 2 by omega)
        with h | h | h
      · have hb2 : b ∈ tokenBytes (.num n) := by
          simpa [variantBytes, h] using hb
        simp only [tokenBytes, List.mem_map] at hb2
        obtain ⟨d, hd, rfl⟩ := hb2
        have hd10 : d < 10 := genDigits_lt 10 n (by decide) d hd
        have h2 : (UInt8.ofNat (48 + d)).toNat = 48 + d :=
          (UInt8.toNat_ofNat).trans
            (Nat.mod_eq_of_lt (by omega))
        rw [h2]
        omega
      · have hb2 : b ∈ hexBytes n := by
          simpa [variantBytes, h] using hb
        simp only [hexBytes, List.mem_cons, List.mem_map,
          List.not_mem_nil, or_false, or_assoc] at hb2
        rcases hb2 with rfl | rfl | hb2
        · decide
        · decide
        · obtain ⟨d, hd, rfl⟩ := hb2
          have hd16 : d < 16 := genDigits_lt 16 n (by decide) d hd
          have h2 : (UInt8.ofNat
                (if d < 10 then 48 + d else 87 + d)).toNat =
              (if d < 10 then 48 + d else 87 + d) :=
            (UInt8.toNat_ofNat).trans
              (Nat.mod_eq_of_lt (by split <;> omega))
          rw [h2]
          split <;> omega
      · have hb2 : b ∈ binBytes n := by
          simpa [variantBytes, h] using hb
        simp only [binBytes, List.mem_cons, List.mem_map,
          List.not_mem_nil, or_false, or_assoc] at hb2
        rcases hb2 with rfl | rfl | hb2
        · decide
        · decide
        · obtain ⟨d, hd, rfl⟩ := hb2
          have hd2 : d < 2 := genDigits_lt 2 n (by decide) d hd
          have h2 : (UInt8.ofNat (48 + d)).toNat = 48 + d :=
            (UInt8.toNat_ofNat).trans
              (Nat.mod_eq_of_lt (by omega))
          rw [h2]
          omega
  | lbrace => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | rbrace => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | lparen => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | rparen => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | lbracket => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | rbracket => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | semi => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | comma => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | colon => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | arrow => simp [variantBytes, tokenBytes] at hb <;> rcases hb with rfl | rfl <;> decide
  | assign => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | plus => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | minus => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | star => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | slash => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | percent => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | eqeq => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | neq => simp [variantBytes, tokenBytes] at hb <;> rcases hb with rfl | rfl <;> decide
  | lt => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | gt => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | le => simp [variantBytes, tokenBytes] at hb <;> rcases hb with rfl | rfl <;> decide
  | ge => simp [variantBytes, tokenBytes] at hb <;> rcases hb with rfl | rfl <;> decide
  | andand => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | oror => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | bang => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | amp => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | pipe => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | caret => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | tilde => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | dot => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | «at» => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide
  | dotdot => simp [variantBytes, tokenBytes] at hb <;> (try cases hb) <;> (try cases hb) <;> decide

theorem joinBytes_lt128 : ∀ (ts : List Token) (seed : Nat),
    (∀ t ∈ ts, validToken t = true) →
    ∀ b ∈ joinBytes ts seed, b.toNat < 128 := by
  intro ts
  induction ts with
  | nil =>
      intro seed _ b hb
      simp [joinBytes] at hb
  | cons t1 ts ih =>
      intro seed hv b hb
      by_cases hts : ts = []
      · subst hts
        have hh : b ∈ variantBytes t1 seed := by
          simpa [joinBytes] using hb
        exact variantBytes_lt128 t1 seed (hv t1 (by simp)) b hh
      · rcases ts with _ | ⟨t2, rest⟩
        · exact absurd rfl hts
        · have hv1 : validToken t1 = true := hv t1 (by simp)
          have hv2 : ∀ t ∈ t2 :: rest, validToken t = true :=
            fun t ht => hv t (List.mem_cons_of_mem t1 ht)
          simp only [joinBytes, List.mem_append, or_assoc] at hb
          rcases hb with hb | hb | hb
          · exact variantBytes_lt128 t1 seed hv1 b hb
          · by_cases h5 : seed % 5 == 0 <;>
            by_cases hc2 : seed % 2 == 0 <;>
            by_cases hel : elideOk t1 t2 seed (seed + 1) <;>
            by_cases h7 : seed % 7 == 0 <;>
            simp [sepBytes, h5, hc2, hel, h7] at hb <;>
            (try rcases hb with ⟨-, rfl⟩ | hb) <;> (try rcases hb with rfl | hb) <;> (try rcases hb with ⟨-, rfl⟩ | hb) <;> (try rcases hb with rfl | hb) <;> (try rcases hb with ⟨-, rfl⟩ | hb) <;> (try rcases hb with rfl | hb) <;> (try rcases hb with ⟨-, rfl⟩ | hb) <;> (try rcases hb with rfl | hb) <;> (try rcases hb with ⟨-, rfl⟩ | hb) <;> (try rcases hb with rfl | hb) <;> (try rcases hb with ⟨-, rfl⟩ | hb) <;> (try rcases hb with rfl | hb) <;> (try rcases hb with ⟨-, rfl⟩ | hb) <;> (try rcases hb with rfl | hb) <;> (try rcases hb with ⟨-, rfl⟩ | hb) <;> (try rcases hb with rfl | hb) <;> (try subst hb) <;> (try cases hb) <;> decide
          · exact ih (seed + 1) hv2 b hb

theorem validToken_progToks (p : CoreProg) (seed : Nat)
    (hFn : ∀ f ∈ p.fns, fnRoundTripOk f) :
    ∀ t ∈ progToks p seed, validToken t = true := by
  intro t ht
  simp only [progToks, List.mem_flatMap] at ht
  obtain ⟨f, hf, ht⟩ := ht
  obtain ⟨body', hbody, hokb, hokparams, hretTy, hname, hparams, -, -, -⟩ :=
    hFn f hf
  exact validToken_fnToks f body' seed hbody hokb hokparams hretTy hname
    hparams t ht

theorem lex_render (p : CoreProg) (seed : Nat)
    (hFn : ∀ f ∈ p.fns, fnRoundTripOk f) :
    lex (bytesOfString (render p seed)) = some (progToks p seed) := by
  have hvalid := validToken_progToks p seed hFn
  have hlt : ∀ b ∈ joinBytes (progToks p seed) seed, b.toNat < 128 := by
    have hprog : progToks p seed =
        p.fns.flatMap (fun f => fnToks f seed) := rfl
    rw [hprog]
    exact joinBytes_lt128 _ seed (fun t ht =>
      hvalid t (by rw [hprog]; exact ht))
  unfold render
  rw [bytesOfString_ofList _ hlt]
  exact lex_renderTokensJoin _ seed hvalid

/-- Full lex→parse→desugar round trip on the rendered *string*
    (not just on the token join): the string re-lexes to the
    rendered tokens, parses, and desugars back to the program. -/
theorem lex_parse_desugar_render_string (p : CoreProg) (seed : Nat)
    (htable : p.tableBytes = ofBytesList [])
    (hFn : ∀ f ∈ p.fns, fnRoundTripOk f) :
    ∃ sp : SurfProg,
      lex (bytesOfString (render p seed)) = some (progToks p seed) ∧
        parse (progToks p seed) = some sp ∧
        desugar sp = some p := by
  obtain ⟨sp, -, hparse, hdes⟩ := lex_parse_desugar_render p seed htable hFn
  exact ⟨sp, lex_render p seed hFn, hparse, hdes⟩

/-- A concrete core function in the round-trip fragment. -/
def fnWitness : CoreFn :=
  { name := "f", kind := .pure, isComptime := false, params := [],
    locals := [("__call_void", .void)], slices := [], body := .skip,
    retTy := .void }

theorem fnRoundTripOk_example : fnRoundTripOk fnWitness := by
  refine ⟨.skip, rfl, rfl, ?_, rfl, by decide, ?_, rfl, ?_, ?_⟩
  · intro pp hpp
    simp [fnWitness] at hpp
  · intro pp hpp
    simp [fnWitness] at hpp
  · simp [fnLocalsOf, fnWitness, dedupByName, collectDecls, collectAssigns,
      collectForVars]
  · decide

example : ∃ sp : SurfProg,
    lex (bytesOfString (render ⟨[fnWitness], ofBytesList []⟩ 0)) =
        some (progToks ⟨[fnWitness], ofBytesList []⟩ 0) ∧
      parse (progToks ⟨[fnWitness], ofBytesList []⟩ 0) = some sp ∧
      desugar sp = some ⟨[fnWitness], ofBytesList []⟩ := by
  have hFn : ∀ f ∈ [fnWitness], fnRoundTripOk f := by
    intro f hf
    simp at hf
    subst hf
    exact fnRoundTripOk_example
  obtain ⟨sp, -, h2, h3⟩ :=
    lex_parse_desugar_render ⟨[fnWitness], ofBytesList []⟩ 0 rfl hFn
  exact ⟨sp, lex_render _ _ hFn, h2, h3⟩

/-- A nontrivial witness exercising parameters, an assignment with a
    binary operation, a store, and a load on the same segment
    (store-then-load order). -/
def fnWitness2 : CoreFn :=
  { name := "g", kind := .pure, isComptime := false,
    params := [("x", .i32)],
    locals := [("y", .i32), ("__call_void", .void)],
    slices := [{ seg := .state, off := 0, len := segSize .state, isMut := true }],
    body := .seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 1)))
      (.seq (.store { seg := .state, off := 0, len := segSize .state, isMut := true }
            (.lit .i32 0) .i32 (.var "y"))
        (.returnStmt (.loadE .state (.lit .i32 0) .i32))),
    retTy := .i32 }

def bodyWitness2 : SurfStmt :=
  .block (.cons (.assign "y" (.binop .add (.var "x") (.lit .i32 1)))
    (.cons (.block (.cons (.store "state" (.lit .i32 0) (.var "y"))
      (.cons (.returnStmt (some (.load "state" (.lit .i32 0)))) .nil)))
      .nil))

theorem fnScopeOf_fnWitness2 :
    fnScopeOf fnWitness2 bodyWitness2 =
      [("x", .i32), ("y", .i32), ("__call_void", .void)] := by
  simp [fnWitness2, bodyWitness2, fnScopeOf, dedupByName, collectDecls,
    collectDeclsList, collectAssigns, collectAssignsList, collectForVars,
    collectForVarsList, typeOfSurf, scopeTy]

theorem fnRoundTripOk_fnWitness2 : fnRoundTripOk fnWitness2 := by
  refine ⟨bodyWitness2, ?_, by decide, ?_, by decide, by decide, ?_,
    ?_, ?_, by decide⟩
  · simp [fnWitness2, bodyWitness2, surfStmtOfCore, surfOfCore, segmentName]
  · intro pp hpp
    simp [fnWitness2] at hpp
    subst hpp
    rfl
  · intro pp hpp
    simp [fnWitness2] at hpp
    subst hpp
    decide
  · rw [fnScopeOf_fnWitness2]
    decide
  · simp [fnWitness2, bodyWitness2, fnLocalsOf, dedupByName, collectDecls,
      collectDeclsList, collectAssigns, collectAssignsList, collectForVars,
      collectForVarsList, typeOfSurf, scopeTy]

/-- End-to-end string round trip for the nontrivial witness at a
    seed whose first separator carries a comment. -/
example : ∃ sp : SurfProg,
    lex (bytesOfString (render ⟨[fnWitness2], ofBytesList []⟩ 5)) =
        some (progToks ⟨[fnWitness2], ofBytesList []⟩ 5) ∧
      parse (progToks ⟨[fnWitness2], ofBytesList []⟩ 5) = some sp ∧
      desugar sp = some ⟨[fnWitness2], ofBytesList []⟩ := by
  have hFn : ∀ f ∈ [fnWitness2], fnRoundTripOk f := by
    intro f hf
    simp at hf
    subst hf
    exact fnRoundTripOk_fnWitness2
  exact lex_parse_desugar_render_string _ _ rfl hFn


end WrelaSpec









