/-
  WrelaSpec.DeclLex — Maximal-munch ASCII tokenizer for `.Wrela 2.0` (Phase 22).

  Supports:
  - Identifiers & keywords (`ident`), double-quoted printable ASCII strings (`str`),
  - Decimal, `0x` hex, and `0b` binary numerals (with optional `_` visual separators),
  - Line (`// ...`) and block (`/* ... */`) comments,
  - All declarative punctuation & 10-level Pratt operators (`->`, `=>`, `+=`, `^=`,
    `<<`, `>>`, `<=`, `>=`, `==`, `!=`, `&&`, `||`, `..`, `\`, `@`, etc.),
  - Universal hostile-separator roundtrip theorem (`declLex_joinBytes`) and
    token-pair adjacency safety theorem (`declTokenPair_safe`).
-/
import WrelaSpec.Lex

namespace WrelaSpec

inductive DeclToken where
  | ident (s : String)
  | num (n : Nat)
  | str (s : String)
  | lbrace | rbrace | lparen | rparen | lbracket | rbracket
  | semi | comma | colon
  | arrow | fatArrow
  | assign | plusEq | caretEq
  | plus | minus | star | slash | percent | backslash
  | eqeq | neq | lt | gt | le | ge | shl | shr
  | andand | oror | bang | amp | pipe | caret | tilde
  | dot | dotdot | at
  deriving DecidableEq, Repr, Inhabited

/-- Printable ASCII byte allowed inside a `.Wrela 2.0` string literal (excludes `"` and `\`). -/
def isDeclStrB (b : UInt8) : Bool :=
  32 ≤ b.toNat && b.toNat ≤ 126 && b != 34 && b != 92

def isDecDigitOrSep (b : UInt8) : Bool :=
  isDigitB b || b == 95

def isHexDigitOrSep (b : UInt8) : Bool :=
  (hexVal b).isSome || b == 95

def isBinDigitOrSep (b : UInt8) : Bool :=
  (binVal b).isSome || b == 95

/-- Maximal-munch punctuation/operator scanner (2-byte operators before 1-byte). -/
def scanDeclPunct : List UInt8 → Option (DeclToken × List UInt8)
  | 45 :: 62 :: rest => some (.arrow, rest)
  | 61 :: 62 :: rest => some (.fatArrow, rest)
  | 61 :: 61 :: rest => some (.eqeq, rest)
  | 33 :: 61 :: rest => some (.neq, rest)
  | 43 :: 61 :: rest => some (.plusEq, rest)
  | 94 :: 61 :: rest => some (.caretEq, rest)
  | 60 :: 60 :: rest => some (.shl, rest)
  | 60 :: 61 :: rest => some (.le, rest)
  | 62 :: 62 :: rest => some (.shr, rest)
  | 62 :: 61 :: rest => some (.ge, rest)
  | 38 :: 38 :: rest => some (.andand, rest)
  | 124 :: 124 :: rest => some (.oror, rest)
  | 46 :: 46 :: rest => some (.dotdot, rest)
  | 123 :: rest => some (.lbrace, rest)
  | 125 :: rest => some (.rbrace, rest)
  | 40 :: rest => some (.lparen, rest)
  | 41 :: rest => some (.rparen, rest)
  | 91 :: rest => some (.lbracket, rest)
  | 93 :: rest => some (.rbracket, rest)
  | 59 :: rest => some (.semi, rest)
  | 44 :: rest => some (.comma, rest)
  | 58 :: rest => some (.colon, rest)
  | 61 :: rest => some (.assign, rest)
  | 43 :: rest => some (.plus, rest)
  | 45 :: rest => some (.minus, rest)
  | 42 :: rest => some (.star, rest)
  | 47 :: rest => some (.slash, rest)
  | 37 :: rest => some (.percent, rest)
  | 92 :: rest => some (.backslash, rest)
  | 60 :: rest => some (.lt, rest)
  | 62 :: rest => some (.gt, rest)
  | 33 :: rest => some (.bang, rest)
  | 38 :: rest => some (.amp, rest)
  | 124 :: rest => some (.pipe, rest)
  | 94 :: rest => some (.caret, rest)
  | 126 :: rest => some (.tilde, rest)
  | 46 :: rest => some (.dot, rest)
  | 64 :: rest => some (.at, rest)
  | _ => none

/-- Scan a single maximal-munch declarative token from a non-empty byte list. -/
def scanDeclToken : List UInt8 → Option (DeclToken × List UInt8)
  | [] => none
  | b :: bs =>
      if isAlphaB b || b == 95 then
        let taken := (b :: bs).takeWhile isWordB
        let rest := (b :: bs).drop taken.length
        some (.ident (identOfBytes taken), rest)
      else if isDigitB b then
        if b == 48 && bs.take 1 == [120] then
          let taken := (bs.drop 1).takeWhile isHexDigitOrSep
          let digs := taken.filter (fun x => x != 95)
          if digs.isEmpty then none
          else
            let vals := digs.map (fun x => (hexVal x).getD 0)
            some (.num (digitsValue 16 vals), (bs.drop 1).drop taken.length)
        else if b == 48 && bs.take 1 == [98] then
          let taken := (bs.drop 1).takeWhile isBinDigitOrSep
          let digs := taken.filter (fun x => x != 95)
          if digs.isEmpty then none
          else
            let vals := digs.map (fun x => (binVal x).getD 0)
            some (.num (digitsValue 2 vals), (bs.drop 1).drop taken.length)
        else
          let taken := (b :: bs).takeWhile isDecDigitOrSep
          let digs := taken.filter (fun x => x != 95)
          let vals := digs.map (fun x => x.toNat - 48)
          some (.num (digitsValue 10 vals), (b :: bs).drop taken.length)
      else if b == 34 then
        let taken := bs.takeWhile isDeclStrB
        match bs.drop taken.length with
        | 34 :: rest => some (.str (identOfBytes taken), rest)
        | _ => none
      else
        scanDeclPunct (b :: bs)

mutual
def declLexListF : Nat → List UInt8 → Option (List DeclToken)
  | _, [] => some []
  | 0, _ => none
  | fuel + 1, b :: bs =>
      if isWs b then declLexListF fuel bs
      else if b == 47 then
        match bs with
        | 47 :: rest => declSkipLineCommentF fuel rest
        | 42 :: rest => declSkipBlockCommentF fuel rest
        | _ =>
            match scanDeclToken (b :: bs) with
            | some (t, rest) => (t :: ·) <$> declLexListF fuel rest
            | none => none
      else
        match scanDeclToken (b :: bs) with
        | some (t, rest) => (t :: ·) <$> declLexListF fuel rest
        | none => none

def declSkipLineCommentF : Nat → List UInt8 → Option (List DeclToken)
  | _, [] => some []
  | 0, _ => none
  | fuel + 1, b :: rest =>
      if b.toNat ≥ 128 then none
      else if b == 10 then declLexListF fuel rest
      else declSkipLineCommentF fuel rest

def declSkipBlockCommentF : Nat → List UInt8 → Option (List DeclToken)
  | _, [] => none
  | 0, _ => none
  | fuel + 1, b :: rest =>
      if b.toNat ≥ 128 then none
      else
        match rest with
        | b2 :: rest2 =>
            if b == 42 && b2 == 47 then declLexListF fuel rest2
            else declSkipBlockCommentF fuel (b2 :: rest2)
        | [] => none
end

/-- Maximal-munch ASCII tokenizer for `.Wrela 2.0`. -/
def declLex (bs : ByteArray) : Option (List DeclToken) :=
  declLexListF (byteList bs).length (byteList bs)

/-- Canonical byte spelling of a `DeclToken` (decimal numerals). -/
def declTokenBytes : DeclToken → List UInt8
  | .ident s => s.toList.map (fun c => UInt8.ofNat c.toNat)
  | .num n => (genDigits 10 n).map (fun d => UInt8.ofNat (48 + d))
  | .str s => [34] ++ s.toList.map (fun c => UInt8.ofNat c.toNat) ++ [34]
  | .lbrace => [123] | .rbrace => [125]
  | .lparen => [40] | .rparen => [41]
  | .lbracket => [91] | .rbracket => [93]
  | .semi => [59] | .comma => [44] | .colon => [58]
  | .arrow => [45, 62] | .fatArrow => [61, 62]
  | .assign => [61] | .plusEq => [43, 61] | .caretEq => [94, 61]
  | .plus => [43] | .minus => [45] | .star => [42] | .slash => [47]
  | .percent => [37] | .backslash => [92]
  | .eqeq => [61, 61] | .neq => [33, 61]
  | .lt => [60] | .gt => [62] | .le => [60, 61] | .ge => [62, 61]
  | .shl => [60, 60] | .shr => [62, 62]
  | .andand => [38, 38] | .oror => [124, 124]
  | .bang => [33] | .amp => [38] | .pipe => [124]
  | .caret => [94] | .tilde => [126]
  | .dot => [46] | .dotdot => [46, 46] | .at => [64]

/-- Seed-driven variant spelling (decimal / `0x` hex / `0b` binary numerals). -/
def declVariantBytes (t : DeclToken) (seed : Nat) : List UInt8 :=
  match t with
  | .num n =>
      if seed % 3 == 0 then declTokenBytes t
      else if seed % 3 == 1 then hexBytes n
      else binBytes n
  | _ => declTokenBytes t

/-- Valid ASCII identifier predicate. -/
def validDeclIdent (s : String) : Bool :=
  !(s.toList.isEmpty) &&
    s.toList.all (fun c => isWordB (UInt8.ofNat c.toNat)) &&
    s.toList.all (fun c => c.toNat < 128) &&
    (match s.toList with
     | [] => false
     | c :: _ => isAlphaB (UInt8.ofNat c.toNat) || (UInt8.ofNat c.toNat) == 95)

/-- Valid printable ASCII string literal body predicate. -/
def validDeclStr (s : String) : Bool :=
  s.toList.all (fun c => c.toNat < 128 && isDeclStrB (UInt8.ofNat c.toNat))

/-- Validity of a single `DeclToken` for lossless byte rendering. -/
def validDeclToken : DeclToken → Bool
  | .ident s => validDeclIdent s
  | .str s => validDeclStr s
  | _ => true

/-- Scan-level safety of eliding whitespace between `t1` and next byte `b`. -/
def declElideSafe (t1 : DeclToken) (s1 : Nat) (b : UInt8) : Bool :=
  match t1 with
  | .ident _ => !(isWordB b)
  | .num _ =>
      if s1 % 3 == 0 then !(isDecDigitOrSep b) && !(b == 120) && !(b == 98)
      else if s1 % 3 == 1 then !(isHexDigitOrSep b)
      else !(isBinDigitOrSep b)
  | .lt => !(b == 60) && !(b == 61)
  | .gt => !(b == 62) && !(b == 61)
  | .assign => !(b == 61) && !(b == 62)
  | .plus => !(b == 61)
  | .caret => !(b == 61)
  | .amp => !(b == 38)
  | .pipe => !(b == 124)
  | .bang => !(b == 61)
  | .minus => !(b == 62)
  | .dot => !(b == 46)
  | .slash => !(b == 47) && !(b == 42)
  | _ => true

/-- Whether whitespace between `t1` and `t2` can be elided cleanly under maximal munch. -/
def declElideOk (t1 t2 : DeclToken) (s1 s2 : Nat) : Bool :=
  match declVariantBytes t2 s2 with
  | [] => false
  | b :: _ => declElideSafe t1 s1 b

/-- Hostile randomized separator bytes between adjacent tokens:
    minimal spaces (elided whenever maximal munch separates cleanly),
    mixed block/line comments, mixed `\r\n`, `\n`, and tabs. -/
def declSepBytes (t1 t2 : DeclToken) (s1 s2 seed : Nat) : List UInt8 :=
  (if declElideOk t1 t2 s1 s2 && !(t1 == .slash && seed % 5 == 0) then []
   else [32]) ++
  (if seed % 5 == 0 then
    (if seed % 2 == 0 then [47, 42, 120, 42, 47]
     else [47, 47, 120, 10])
   else []) ++
  (if seed % 7 == 0 then (if seed % 2 == 0 then [13, 10] else [9]) else [])

/-- Join a list of declarative tokens using hostile separators. -/
def declJoinBytes : List DeclToken → Nat → List UInt8
  | [], _ => []
  | [t], seed => declVariantBytes t seed
  | t1 :: t2 :: rest, seed =>
      declVariantBytes t1 seed ++ declSepBytes t1 t2 seed (seed + 1) seed ++
        declJoinBytes (t2 :: rest) (seed + 1)

/-! ## Universal Lexer Soundness Proofs (`declLex_joinBytes`, `declTokenPair_safe`) -/

mutual
private theorem declLexListF_fuel_mono :
    ∀ (f1 f2 : Nat) (l : List UInt8) (res : List DeclToken),
      f1 ≤ f2 → declLexListF f1 l = some res → declLexListF f2 l = some res
  | 0, f2, [], res, _, h => by
      simp only [declLexListF, Option.some.injEq] at h; subst h; cases f2 <;> rfl
  | 0, _, _ :: _, _, _, h => by simp [declLexListF] at h
  | f1 + 1, f2, [], res, _, h => by
      simp only [declLexListF, Option.some.injEq] at h; subst h; cases f2 <;> rfl
  | f1 + 1, 0, _ :: _, _, hle, _ => by omega
  | f1 + 1, f2 + 1, b :: bs, res, hle, h => by
      have hle' : f1 ≤ f2 := by omega
      by_cases hws : isWs b
      · simp only [declLexListF, hws, ite_true] at h ⊢
        exact declLexListF_fuel_mono f1 f2 bs res hle' h
      · by_cases h47 : b == 47
        · simp only [declLexListF, hws, h47, Bool.false_eq_true, ite_false, ite_true] at h ⊢
          cases bs with
          | nil =>
              cases hscan : scanDeclToken [b] with
              | none => simp [hscan] at h
              | some p =>
                  cases p with
                  | mk t rest =>
                      simp only [hscan] at h ⊢
                      cases hr : declLexListF f1 rest with
                      | none => simp [hr] at h
                      | some ts =>
                          rw [hr] at h
                          rw [declLexListF_fuel_mono f1 f2 rest ts hle' hr]; exact h
          | cons b2 bs2 =>
              by_cases h2_47 : b2 = 47
              · subst h2_47; exact declSkipLine_mono f1 f2 bs2 res hle' h
              · by_cases h2_42 : b2 = 42
                · subst h2_42; exact declSkipBlock_mono f1 f2 bs2 res hle' h
                · cases hscan : scanDeclToken (b :: b2 :: bs2) with
                  | none =>
                      have hm :
                          (match b2 :: bs2 with
                           | 47 :: rest => declSkipLineCommentF f1 rest
                           | 42 :: rest => declSkipBlockCommentF f1 rest
                           | _ => match scanDeclToken (b :: b2 :: bs2) with
                             | some (t, rest) => (t :: ·) <$> declLexListF f1 rest
                             | none => none) = none := by
                        simp only [hscan]
                        split
                        · rename_i heq; exact absurd (by injection heq) h2_47
                        · rename_i heq; exact absurd (by injection heq) h2_42
                        · rfl
                      rw [hm] at h; cases h
                  | some p =>
                      cases p with
                      | mk t rest =>
                          have hm : ∀ (f : Nat),
                              (match b2 :: bs2 with
                               | 47 :: rest => declSkipLineCommentF f rest
                               | 42 :: rest => declSkipBlockCommentF f rest
                               | _ => match some (t, rest) with
                                 | some (t, rest) => (t :: ·) <$> declLexListF f rest
                                 | none => none) =
                              ((t :: ·) <$> declLexListF f rest) := by
                            intro f
                            split
                            · rename_i heq; exact absurd (by injection heq) h2_47
                            · rename_i heq; exact absurd (by injection heq) h2_42
                            · rfl
                          rw [hscan] at h
                          rw [hm f1] at h
                          rw [hm f2]
                          cases hr : declLexListF f1 rest with
                          | none => simp [hr] at h
                          | some ts =>
                              rw [hr] at h
                              rw [declLexListF_fuel_mono f1 f2 rest ts hle' hr]; exact h
        · simp only [declLexListF, hws, h47, Bool.false_eq_true, ite_false] at h ⊢
          cases hscan : scanDeclToken (b :: bs) with
          | none => simp [hscan] at h
          | some p =>
              cases p with
              | mk t rest =>
                  simp only [hscan] at h ⊢
                  cases hr : declLexListF f1 rest with
                  | none => simp [hr] at h
                  | some ts =>
                      rw [hr] at h
                      rw [declLexListF_fuel_mono f1 f2 rest ts hle' hr]; exact h
termination_by f1 _ _ _ _ _ => f1

private theorem declSkipLine_mono :
    ∀ (f1 f2 : Nat) (l : List UInt8) (res : List DeclToken),
      f1 ≤ f2 → declSkipLineCommentF f1 l = some res → declSkipLineCommentF f2 l = some res
  | 0, f2, [], res, _, h => by
      simp only [declSkipLineCommentF, Option.some.injEq] at h; subst h; cases f2 <;> rfl
  | 0, _, _ :: _, _, _, h => by simp [declSkipLineCommentF] at h
  | f1 + 1, f2, [], res, _, h => by
      simp only [declSkipLineCommentF, Option.some.injEq] at h; subst h; cases f2 <;> rfl
  | f1 + 1, 0, _ :: _, _, hle, _ => by omega
  | f1 + 1, f2 + 1, b :: rest, res, hle, h => by
      by_cases hascii : b.toNat ≥ 128
      · simp only [declSkipLineCommentF, hascii, ite_true] at h; cases h
      · by_cases h10 : b == 10
        · simp only [declSkipLineCommentF, hascii, ite_false, h10, ite_true] at h ⊢
          exact declLexListF_fuel_mono f1 f2 rest res (by omega) h
        · simp only [declSkipLineCommentF, hascii, ite_false, h10, Bool.false_eq_true] at h ⊢
          exact declSkipLine_mono f1 f2 rest res (by omega) h
termination_by f1 _ _ _ _ _ => f1

private theorem declSkipBlock_mono :
    ∀ (f1 f2 : Nat) (l : List UInt8) (res : List DeclToken),
      f1 ≤ f2 → declSkipBlockCommentF f1 l = some res → declSkipBlockCommentF f2 l = some res
  | 0, _, l, _, _, h => by cases l <;> cases h
  | f1 + 1, 0, _, _, hle, _ => by omega
  | f1 + 1, _, [], _, _, h => by simp [declSkipBlockCommentF] at h
  | f1 + 1, f2 + 1, b :: rest, res, hle, h => by
      by_cases hascii : b.toNat ≥ 128
      · simp only [declSkipBlockCommentF, hascii, ite_true] at h; cases h
      · cases rest with
        | nil => simp only [declSkipBlockCommentF, hascii, ite_false] at h; cases h
        | cons b2 rest2 =>
            by_cases hc : b == 42 && b2 == 47
            · simp only [declSkipBlockCommentF, hascii, ite_false, hc, ite_true] at h ⊢
              exact declLexListF_fuel_mono f1 f2 rest2 res (by omega) h
            · simp only [declSkipBlockCommentF, hascii, ite_false, hc, Bool.false_eq_true] at h ⊢
              exact declSkipBlock_mono f1 f2 (b2 :: rest2) res (by omega) h
termination_by f1 _ _ _ _ _ => f1
end

private theorem declVariantBytes_ne_nil (t : DeclToken) (s : Nat) (hv : validDeclToken t = true) :
    declVariantBytes t s ≠ [] := by
  cases t with
  | ident str =>
      simp only [declVariantBytes, declTokenBytes, ne_eq, List.map_eq_nil_iff]
      simp only [validDeclToken, validDeclIdent, Bool.and_eq_true, Bool.not_eq_true'] at hv
      intro hempty
      have hnil : str.toList.isEmpty = true := by simp [hempty]
      rw [hnil] at hv
      simp at hv
  | num n =>
      simp only [declVariantBytes]
      by_cases h0 : s % 3 == 0
      · simp only [h0, ite_true, declTokenBytes, ne_eq, List.map_eq_nil_iff]
        exact genDigits_ne_nil 10 n
      · by_cases h1 : s % 3 == 1
        · simp [h0, h1, hexBytes]
        · simp [h0, h1, binBytes]
  | str _ => simp [declVariantBytes, declTokenBytes]
  | _ => simp [declVariantBytes, declTokenBytes]

private theorem map_dec_digits (ds : List Nat) (hlt : ∀ d ∈ ds, d < 10) :
    (∀ b ∈ ds.map (fun d => UInt8.ofNat (48 + d)), isDecDigitOrSep b = true ∧ b ≠ 95) ∧
    (ds.map (fun d => UInt8.ofNat (48 + d))).map (fun x => x.toNat - 48) = ds := by
  induction ds with
  | nil => simp
  | cons d ds ih =>
      have hd : d < 10 := hlt d (by simp)
      have hrest := ih (fun x hx => hlt x (by simp [hx]))
      have hd10 : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 ∨ d = 8 ∨ d = 9 := by omega
      have hprop : isDecDigitOrSep (UInt8.ofNat (48 + d)) = true ∧ UInt8.ofNat (48 + d) ≠ 95 ∧
          (UInt8.ofNat (48 + d)).toNat - 48 = d := by
        rcases hd10 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
      refine ⟨?_, ?_⟩
      · intro b hb
        simp only [List.map_cons, List.mem_cons] at hb
        rcases hb with rfl | hmem
        · exact ⟨hprop.1, hprop.2.1⟩
        · exact hrest.1 b hmem
      · simp only [List.map_cons, hprop.2.2, hrest.2]

private theorem map_hex_digits (ds : List Nat) (hlt : ∀ d ∈ ds, d < 16) :
    (∀ b ∈ ds.map (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d)),
        isHexDigitOrSep b = true ∧ b ≠ 95) ∧
    (ds.map (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).map (fun x => (hexVal x).getD 0) = ds := by
  induction ds with
  | nil => simp
  | cons d ds ih =>
      have hd : d < 16 := hlt d (by simp)
      have hrest := ih (fun x hx => hlt x (by simp [hx]))
      have hd16 : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 ∨
                  d = 8 ∨ d = 9 ∨ d = 10 ∨ d = 11 ∨ d = 12 ∨ d = 13 ∨ d = 14 ∨ d = 15 := by omega
      have hprop :
          isHexDigitOrSep (UInt8.ofNat (if d < 10 then 48 + d else 87 + d)) = true ∧
          UInt8.ofNat (if d < 10 then 48 + d else 87 + d) ≠ 95 ∧
          (hexVal (UInt8.ofNat (if d < 10 then 48 + d else 87 + d))).getD 0 = d := by
        rcases hd16 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
          rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
      refine ⟨?_, ?_⟩
      · intro b hb
        simp only [List.map_cons, List.mem_cons] at hb
        rcases hb with rfl | hmem
        · exact ⟨hprop.1, hprop.2.1⟩
        · exact hrest.1 b hmem
      · simp only [List.map_cons, hprop.2.2, hrest.2]

private theorem map_bin_digits (ds : List Nat) (hlt : ∀ d ∈ ds, d < 2) :
    (∀ b ∈ ds.map (fun d => UInt8.ofNat (48 + d)), isBinDigitOrSep b = true ∧ b ≠ 95) ∧
    (ds.map (fun d => UInt8.ofNat (48 + d))).map (fun x => (binVal x).getD 0) = ds := by
  induction ds with
  | nil => simp
  | cons d ds ih =>
      have hd : d < 2 := hlt d (by simp)
      have hrest := ih (fun x hx => hlt x (by simp [hx]))
      have hd2 : d = 0 ∨ d = 1 := by omega
      have hprop : isBinDigitOrSep (UInt8.ofNat (48 + d)) = true ∧ UInt8.ofNat (48 + d) ≠ 95 ∧
          (binVal (UInt8.ofNat (48 + d))).getD 0 = d := by
        rcases hd2 with rfl | rfl <;> decide
      refine ⟨?_, ?_⟩
      · intro b hb
        simp only [List.map_cons, List.mem_cons] at hb
        rcases hb with rfl | hmem
        · exact ⟨hprop.1, hprop.2.1⟩
        · exact hrest.1 b hmem
      · simp only [List.map_cons, hprop.2.2, hrest.2]

private theorem filter_ne95_all {l : List UInt8} (h : ∀ b ∈ l, b ≠ 95) :
    l.filter (fun x => x != 95) = l := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
      have hx : (x != 95) = true := bne_iff_ne.mpr (h x (by simp))
      simp [hx, ih (fun y hy => h y (by simp [hy]))]

private theorem takeWhile_append_stop (p : UInt8 → Bool) (xs rest : List UInt8)
    (hxs : ∀ b ∈ xs, p b = true)
    (hstop : ∀ b bs, rest = b :: bs → p b = false) :
    (xs ++ rest).takeWhile p = xs := by
  rw [takeWhile_append_all p xs rest hxs]
  cases rest with
  | nil => simp
  | cons b bs =>
      have hf : p b = false := hstop b bs rfl
      simp [List.takeWhile, hf]

private theorem identOfBytes_map_ofNat (cs : List Char) (hlt : ∀ c ∈ cs, c.toNat < 128) :
    identOfBytes (cs.map (fun c => UInt8.ofNat c.toNat)) = String.ofList cs := by
  unfold identOfBytes
  rw [List.map_map]
  have hmap : cs.map ((fun b => Char.ofNat b.toNat) ∘ (fun c => UInt8.ofNat c.toNat)) = cs := by
    apply map_id_of_forall
    intro ch hch
    have h128 := hlt ch hch
    change Char.ofNat (UInt8.ofNat ch.toNat).toNat = ch
    have hu : (UInt8.ofNat ch.toNat).toNat = ch.toNat := by
      simp; omega
    rw [hu]
    exact Char.ofNat_toNat ch
  rw [hmap]

private theorem scanDeclToken_variant (t : DeclToken) (s : Nat) (rest : List UInt8)
    (hv : validDeclToken t = true)
    (hstop : ∀ b bs, rest = b :: bs → declElideSafe t s b = true) :
    scanDeclToken (declVariantBytes t s ++ rest) = some (t, rest) := by
  cases t with
  | ident str =>
      simp only [validDeclToken, validDeclIdent, Bool.and_eq_true, Bool.not_eq_true',
        List.all_eq_true] at hv
      obtain ⟨⟨⟨hne, hword⟩, hlt128⟩, hhead⟩ := hv
      cases hcs : str.toList with
      | nil => rw [hcs] at hne; simp at hne
      | cons c cs =>
          rw [hcs] at hhead
          have hbytes : declVariantBytes (.ident str) s =
              (UInt8.ofNat c.toNat) :: cs.map (fun ch => UInt8.ofNat ch.toNat) := by
            simp [declVariantBytes, declTokenBytes, hcs]
          rw [hbytes, List.cons_append]
          have hall : ∀ b ∈ (UInt8.ofNat c.toNat) :: cs.map (fun ch => UInt8.ofNat ch.toNat),
              isWordB b = true := by
            intro b hb
            simp only [List.mem_cons, List.mem_map] at hb
            rcases hb with rfl | ⟨ch, hch, rfl⟩
            · exact hword c (by rw [hcs]; simp)
            · exact hword ch (by rw [hcs]; simp [hch])
          have htw : ((UInt8.ofNat c.toNat :: cs.map (fun ch => UInt8.ofNat ch.toNat)) ++ rest).takeWhile isWordB =
              UInt8.ofNat c.toNat :: cs.map (fun ch => UInt8.ofNat ch.toNat) := by
            apply takeWhile_append_stop isWordB _ rest hall
            intro b bs hrest
            have hs := hstop b bs hrest
            simp [declElideSafe] at hs; exact hs
          have hident : identOfBytes (UInt8.ofNat c.toNat :: cs.map (fun ch => UInt8.ofNat ch.toNat)) = str := by
            have h1 := identOfBytes_map_ofNat (c :: cs) (fun ch hch => decide_eq_true_eq.mp (hlt128 ch (by rw [hcs]; exact hch)))
            have h2 : String.ofList (c :: cs) = str := by rw [← hcs]; exact String.ofList_toList
            simpa [List.map_cons] using h1.trans h2
          have hdrop : ((UInt8.ofNat c.toNat :: cs.map (fun ch => UInt8.ofNat ch.toNat)) ++ rest).drop
              (UInt8.ofNat c.toNat :: cs.map (fun ch => UInt8.ofNat ch.toNat)).length = rest :=
            drop_append_length_left _ rest
          simp only [scanDeclToken, hhead, ite_true]
          have hcons : UInt8.ofNat c.toNat :: (cs.map (fun ch => UInt8.ofNat ch.toNat) ++ rest) =
              (UInt8.ofNat c.toNat :: cs.map (fun ch => UInt8.ofNat ch.toNat)) ++ rest := rfl
          rw [hcons, htw, hident, hdrop]
  | num n =>
      by_cases h0 : s % 3 == 0
      · have hdigs := genDigits_lt 10 n (by omega)
        have hval := genDigits_value 10 n (by omega)
        have hne := genDigits_ne_nil 10 n
        have ⟨hall, hmap⟩ := map_dec_digits (genDigits 10 n) hdigs
        cases hgd : genDigits 10 n with
        | nil => exact absurd hgd hne
        | cons d ds =>
            have hd10 : d < 10 := hdigs d (by rw [hgd]; simp)
            have hd10_cases : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 ∨ d = 8 ∨ d = 9 := by omega
            have hna : (isAlphaB (UInt8.ofNat (48 + d)) || UInt8.ofNat (48 + d) == 95) = false := by
              rcases hd10_cases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
            have hisd : isDigitB (UInt8.ofNat (48 + d)) = true := by
              rcases hd10_cases with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
            let dbs := (d :: ds).map (fun x => UInt8.ofNat (48 + x))
            have hall' : ∀ b ∈ dbs, isDecDigitOrSep b = true := fun b hb => (hall b (by rwa [hgd])).1
            have hne95' : ∀ b ∈ dbs, b ≠ 95 := fun b hb => (hall b (by rwa [hgd])).2
            have htail_not_xb : ∀ x xs, (ds.map (fun y => UInt8.ofNat (48 + y)) ++ rest) = x :: xs →
                x ≠ 120 ∧ x ≠ 98 := by
              intro x xs heq
              cases ds with
              | nil =>
                  simp only [List.map_nil, List.nil_append] at heq
                  have hs := hstop x xs heq
                  simp only [declElideSafe, h0, ite_true, Bool.and_eq_true, Bool.not_eq_true',
                    beq_eq_false_iff_ne] at hs
                  exact ⟨hs.1.2, hs.2⟩
              | cons d2 ds2 =>
                  simp only [List.map_cons, List.cons_append, List.cons.injEq] at heq
                  have hd2 : d2 < 10 := hdigs d2 (by rw [hgd]; simp)
                  have hd2c : d2 = 0 ∨ d2 = 1 ∨ d2 = 2 ∨ d2 = 3 ∨ d2 = 4 ∨ d2 = 5 ∨ d2 = 6 ∨ d2 = 7 ∨ d2 = 8 ∨ d2 = 9 := by omega
                  rw [← heq.1]
                  rcases hd2c with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide
            have hnot_hex : (UInt8.ofNat (48 + d) == 48 &&
                (ds.map (fun y => UInt8.ofNat (48 + y)) ++ rest).take 1 == [120]) = false := by
              cases hrem : ds.map (fun y => UInt8.ofNat (48 + y)) ++ rest with
              | nil => simp
              | cons x xs =>
                  have hne120 := (htail_not_xb x xs hrem).1
                  simp [hne120]
            have hnot_bin : (UInt8.ofNat (48 + d) == 48 &&
                (ds.map (fun y => UInt8.ofNat (48 + y)) ++ rest).take 1 == [98]) = false := by
              cases hrem : ds.map (fun y => UInt8.ofNat (48 + y)) ++ rest with
              | nil => simp
              | cons x xs =>
                  have hne98 := (htail_not_xb x xs hrem).2
                  simp [hne98]
            have htw : (dbs ++ rest).takeWhile isDecDigitOrSep = dbs := by
              apply takeWhile_append_stop isDecDigitOrSep dbs rest hall'
              intro b bs hrest
              have hs := hstop b bs hrest
              simp only [declElideSafe, h0, ite_true, Bool.and_eq_true, Bool.not_eq_true'] at hs
              exact hs.1.1
            have hfilt : dbs.filter (fun x => x != 95) = dbs := filter_ne95_all hne95'
            have hmap' : dbs.map (fun x => x.toNat - 48) = d :: ds := by simpa [dbs, hgd] using hmap
            have hval' : digitsValue 10 (d :: ds) = n := by simpa [hgd] using hval
            have hbytes : declVariantBytes (.num n) s ++ rest =
                UInt8.ofNat (48 + d) :: (ds.map (fun y => UInt8.ofNat (48 + y)) ++ rest) := by
              simp [declVariantBytes, h0, declTokenBytes, hgd]
            rw [hbytes]
            simp only [scanDeclToken, hna, hisd, hnot_hex, hnot_bin, Bool.false_eq_true, ite_false, ite_true]
            have hcons : UInt8.ofNat (48 + d) :: (ds.map (fun y => UInt8.ofNat (48 + y)) ++ rest) = dbs ++ rest := rfl
            rw [hcons, htw, hfilt, hmap', hval', drop_append_length_left]
      · by_cases h1 : s % 3 == 1
        · have hdigs := genDigits_lt 16 n (by omega)
          have hval := genDigits_value 16 n (by omega)
          have hne := genDigits_ne_nil 16 n
          have ⟨hall, hmap⟩ := map_hex_digits (genDigits 16 n) hdigs
          let hbs := (genDigits 16 n).map (fun d => UInt8.ofNat (if d < 10 then 48 + d else 87 + d))
          have hall' : ∀ b ∈ hbs, isHexDigitOrSep b = true := fun b hb => (hall b hb).1
          have hne95' : ∀ b ∈ hbs, b ≠ 95 := fun b hb => (hall b hb).2
          have htw : (hbs ++ rest).takeWhile isHexDigitOrSep = hbs := by
            apply takeWhile_append_stop isHexDigitOrSep hbs rest hall'
            intro b bs hrest
            have hs := hstop b bs hrest
            simp only [declElideSafe, h0, h1, Bool.false_eq_true, ite_false, ite_true, Bool.not_eq_true'] at hs
            exact hs
          have hfilt : hbs.filter (fun x => x != 95) = hbs := filter_ne95_all hne95'
          have hne_hbs : hbs.isEmpty = false := by
            cases hgd : genDigits 16 n with
            | nil => exact absurd hgd hne
            | cons _ _ => simp [hbs, hgd]
          have hbytes : declVariantBytes (.num n) s ++ rest = 48 :: 120 :: (hbs ++ rest) := by
            simp [declVariantBytes, h0, h1, hexBytes, hbs]
          rw [hbytes]
          have h48a : (isAlphaB 48 || (48 : UInt8) == 95) = false := by decide
          have h48d : isDigitB 48 = true := by decide
          simp only [scanDeclToken, h48a, h48d, Bool.false_eq_true, ite_false, ite_true,
            List.take, List.drop, beq_self_eq_true, Bool.and_self]
          simp only [htw, hfilt, hne_hbs, Bool.false_eq_true, ite_false, drop_append_length_left]
          simp [hbs, hmap, hval]
        · have hdigs := genDigits_lt 2 n (by omega)
          have hval := genDigits_value 2 n (by omega)
          have hne := genDigits_ne_nil 2 n
          have ⟨hall, hmap⟩ := map_bin_digits (genDigits 2 n) hdigs
          let bbs := (genDigits 2 n).map (fun d => UInt8.ofNat (48 + d))
          have hall' : ∀ b ∈ bbs, isBinDigitOrSep b = true := fun b hb => (hall b hb).1
          have hne95' : ∀ b ∈ bbs, b ≠ 95 := fun b hb => (hall b hb).2
          have htw : (bbs ++ rest).takeWhile isBinDigitOrSep = bbs := by
            apply takeWhile_append_stop isBinDigitOrSep bbs rest hall'
            intro b bs hrest
            have hs := hstop b bs hrest
            simp only [declElideSafe, h0, h1, Bool.false_eq_true, ite_false, Bool.not_eq_true'] at hs
            exact hs
          have hfilt : bbs.filter (fun x => x != 95) = bbs := filter_ne95_all hne95'
          have hne_bbs : bbs.isEmpty = false := by
            cases hgd : genDigits 2 n with
            | nil => exact absurd hgd hne
            | cons _ _ => simp [bbs, hgd]
          have hbytes : declVariantBytes (.num n) s ++ rest = 48 :: 98 :: (bbs ++ rest) := by
            simp [declVariantBytes, h0, h1, binBytes, bbs]
          rw [hbytes]
          have h48a : (isAlphaB 48 || (48 : UInt8) == 95) = false := by decide
          have h48d : isDigitB 48 = true := by decide
          have h98ne : ([98] == ([120] : List UInt8)) = false := by decide
          simp only [scanDeclToken, h48a, h48d, h98ne, Bool.false_eq_true, ite_false, ite_true,
            List.take, List.drop, beq_self_eq_true, Bool.and_self, Bool.and_false]
          simp only [htw, hfilt, hne_bbs, Bool.false_eq_true, ite_false, drop_append_length_left]
          change some (DeclToken.num (digitsValue 2 (bbs.map (fun x => (binVal x).getD 0))), rest) =
            some (DeclToken.num n, rest)
          rw [hmap, hval]
  | str str =>
      simp only [validDeclToken, validDeclStr, List.all_eq_true, Bool.and_eq_true] at hv
      let sbs := str.toList.map (fun c => UInt8.ofNat c.toNat)
      have hall : ∀ b ∈ sbs, isDeclStrB b = true := by
        intro b hb
        simp only [sbs, List.mem_map] at hb
        obtain ⟨c, hc, rfl⟩ := hb
        exact (hv c hc).2
      have htw : (sbs ++ (34 :: rest)).takeWhile isDeclStrB = sbs := by
        apply takeWhile_append_stop isDeclStrB sbs (34 :: rest) hall
        intro b _ hcons
        injection hcons with hb _
        subst hb; decide
      have hident : identOfBytes sbs = str := by
        have h1 := identOfBytes_map_ofNat str.toList (fun ch hch => decide_eq_true_eq.mp (hv ch hch).1)
        exact h1.trans String.ofList_toList
      have hbytes : declVariantBytes (.str str) s ++ rest = 34 :: (sbs ++ (34 :: rest)) := by
        simp [declVariantBytes, declTokenBytes, sbs, List.append_assoc]
      rw [hbytes]
      have h34a : (isAlphaB 34 || (34 : UInt8) == 95) = false := by decide
      have h34d : isDigitB 34 = false := by decide
      simp only [scanDeclToken, h34a, h34d, beq_self_eq_true, Bool.false_eq_true, ite_false, ite_true]
      rw [htw, drop_append_length_left, hident]
      rfl
  | assign =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          obtain ⟨h61, h62⟩ := hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, h61, h62]
  | plus =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, hs]
  | caret =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, hs]
  | minus =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, hs]
  | lt =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          obtain ⟨h60, h61⟩ := hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, h60, h61]
  | gt =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          obtain ⟨h62, h61⟩ := hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, h62, h61]
  | bang =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, hs]
  | amp =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, hs]
  | pipe =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, hs]
  | dot =>
      cases rest with
      | nil => simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]
      | cons b bs =>
          have hs := hstop b bs rfl
          simp only [declElideSafe, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB, hs]
  | _ =>
      cases rest <;>
        simp [declVariantBytes, declTokenBytes, scanDeclToken, scanDeclPunct, isAlphaB, isDigitB]

private theorem declElideSafe_space (t : DeclToken) (s : Nat) : declElideSafe t s 32 = true := by
  cases t with
  | num _ =>
      simp only [declElideSafe]
      by_cases h0 : s % 3 == 0
      · simp [h0]; decide
      · by_cases h1 : s % 3 == 1 <;> simp [h0, h1] <;> decide
  | _ => simp [declElideSafe, isWordB, isAlphaB, isDigitB]

private theorem declElideSafe_comment_start (t : DeclToken) (s : Nat) (ht : t ≠ .slash) :
    declElideSafe t s 47 = true := by
  cases t with
  | slash => exact absurd rfl ht
  | num _ =>
      simp only [declElideSafe]
      by_cases h0 : s % 3 == 0
      · simp [h0]; decide
      · by_cases h1 : s % 3 == 1 <;> simp [h0, h1] <;> decide
  | _ => simp [declElideSafe, isWordB, isAlphaB, isDigitB]

private theorem declElideSafe_cr (t : DeclToken) (s : Nat) : declElideSafe t s 13 = true := by
  cases t with
  | num _ =>
      simp only [declElideSafe]
      by_cases h0 : s % 3 == 0
      · simp [h0]; decide
      · by_cases h1 : s % 3 == 1 <;> simp [h0, h1] <;> decide
  | _ => simp [declElideSafe, isWordB, isAlphaB, isDigitB]

private theorem declElideSafe_tab (t : DeclToken) (s : Nat) : declElideSafe t s 9 = true := by
  cases t with
  | num _ =>
      simp only [declElideSafe]
      by_cases h0 : s % 3 == 0
      · simp [h0]; decide
      · by_cases h1 : s % 3 == 1 <;> simp [h0, h1] <;> decide
  | _ => simp [declElideSafe, isWordB, isAlphaB, isDigitB]

private theorem declVariantBytes_first_not_ws (t : DeclToken) (s : Nat) (hv : validDeclToken t = true) :
    ∀ b bs, declVariantBytes t s = b :: bs → isWs b = false ∧ (b = 47 → t = .slash) := by
  intro b bs heq
  cases t with
  | ident str =>
      simp only [validDeclToken, validDeclIdent, Bool.and_eq_true, Bool.not_eq_true'] at hv
      cases hcs : str.toList with
      | nil => rw [hcs] at hv; simp at hv
      | cons c cs =>
          rw [hcs] at hv
          simp only [declVariantBytes, declTokenBytes, hcs, List.map_cons, List.cons.injEq] at heq
          obtain ⟨rfl, _⟩ := heq
          have hhead := hv.2
          refine ⟨?_, ?_⟩
          · cases hα : isAlphaB (UInt8.ofNat c.toNat) with
            | true =>
                simp only [isAlphaB, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq] at hα
                simp only [isWs, Bool.or_eq_false_iff, beq_eq_false_iff_ne]
                refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩ <;> (intro h; rw [h] at hα; simp at hα)
            | false =>
                simp [hα] at hhead; rw [hhead]; decide
          · intro h47
            exfalso
            dsimp only at hhead
            rw [h47] at hhead
            revert hhead; decide
  | num n =>
      by_cases h0 : s % 3 == 0
      · simp only [declVariantBytes, h0, ite_true, declTokenBytes] at heq
        cases hgd : genDigits 10 n with
        | nil => exact absurd hgd (genDigits_ne_nil 10 n)
        | cons d ds =>
            have hd : d < 10 := genDigits_lt 10 n (by omega) d (by rw [hgd]; simp)
            have hdc : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨ d = 5 ∨ d = 6 ∨ d = 7 ∨ d = 8 ∨ d = 9 := by omega
            rw [hgd] at heq; simp only [List.map_cons, List.cons.injEq] at heq
            obtain ⟨rfl, _⟩ := heq
            rcases hdc with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
              exact ⟨by decide, fun h => by cases h⟩
      · by_cases h1 : s % 3 == 1
        · simp only [declVariantBytes, h0, h1, Bool.false_eq_true, ite_false, ite_true, hexBytes,
            List.cons.injEq] at heq
          obtain ⟨rfl, _⟩ := heq; exact ⟨by decide, fun h => by cases h⟩
        · simp only [declVariantBytes, h0, h1, Bool.false_eq_true, ite_false, binBytes,
            List.cons.injEq] at heq
          obtain ⟨rfl, _⟩ := heq; exact ⟨by decide, fun h => by cases h⟩
  | str _ =>
      simp only [declVariantBytes, declTokenBytes, List.cons_append, List.cons.injEq] at heq
      obtain ⟨rfl, _⟩ := heq; exact ⟨by decide, fun h => by cases h⟩
  | slash =>
      simp only [declVariantBytes, declTokenBytes, List.cons.injEq] at heq
      obtain ⟨rfl, _⟩ := heq; exact ⟨by decide, fun _ => rfl⟩
  | _ =>
      simp only [declVariantBytes, declTokenBytes, List.cons.injEq] at heq
      obtain ⟨rfl, _⟩ := heq; exact ⟨by decide, fun h => by cases h⟩

private theorem declLexListF_skipSep (t1 t2 : DeclToken) (s1 s2 seed : Nat) (tail : List UInt8)
    (res : List DeclToken)
    (htail : declLexListF tail.length tail = some res) :
    declLexListF (declSepBytes t1 t2 s1 s2 seed ++ tail).length
      (declSepBytes t1 t2 s1 s2 seed ++ tail) = some res := by
  have hmono : ∀ (l : List UInt8) (n : Nat), l.length ≤ n → declLexListF l.length l = some res →
      declLexListF n l = some res := fun l n hle h => declLexListF_fuel_mono l.length n l res hle h
  unfold declSepBytes
  simp only [List.append_assoc]
  have step_ws : ∀ (w : UInt8) (l : List UInt8), isWs w = true →
      declLexListF l.length l = some res →
      declLexListF (w :: l).length (w :: l) = some res := by
    intro w l hw hl
    simp only [List.length_cons, declLexListF, hw, ite_true]
    exact hl
  have step_tail_ws : ∀ (l : List UInt8),
      declLexListF l.length l = some res →
      declLexListF ((if seed % 7 == 0 then (if seed % 2 == 0 then [13, 10] else [9]) else []) ++ l).length
        ((if seed % 7 == 0 then (if seed % 2 == 0 then [13, 10] else [9]) else []) ++ l) = some res := by
    intro l hl
    by_cases h7 : seed % 7 == 0
    · by_cases h2 : seed % 2 == 0
      · simp only [h7, h2, ite_true, List.cons_append, List.nil_append]
        exact step_ws 13 (10 :: l) (by decide) (step_ws 10 l (by decide) hl)
      · simp only [h7, h2, ite_true, Bool.false_eq_true, ite_false, List.cons_append, List.nil_append]
        exact step_ws 9 l (by decide) hl
    · simp only [h7, Bool.false_eq_true, ite_false, List.nil_append]; exact hl
  have step_comment : ∀ (l : List UInt8),
      declLexListF l.length l = some res →
      declLexListF ((if seed % 5 == 0 then (if seed % 2 == 0 then [47, 42, 120, 42, 47] else [47, 47, 120, 10]) else []) ++ l).length
        ((if seed % 5 == 0 then (if seed % 2 == 0 then [47, 42, 120, 42, 47] else [47, 47, 120, 10]) else []) ++ l) = some res := by
    intro l hl
    by_cases h5 : seed % 5 == 0
    · by_cases h2 : seed % 2 == 0
      · simp only [h5, h2, ite_true, List.cons_append, List.nil_append, List.length_cons]
        change declLexListF (l.length + 5) (47 :: 42 :: 120 :: 42 :: 47 :: l) = some res
        simp only [declLexListF, declSkipBlockCommentF, isWs, beq_self_eq_true, ite_true]
        exact hmono l (l.length + 2) (by omega) hl
      · simp only [h5, h2, ite_true, Bool.false_eq_true, ite_false, List.cons_append, List.nil_append, List.length_cons]
        change declLexListF (l.length + 4) (47 :: 47 :: 120 :: 10 :: l) = some res
        simp only [declLexListF, declSkipLineCommentF, isWs, beq_self_eq_true, ite_true]
        exact hmono l (l.length + 1) (by omega) hl
    · simp only [h5, Bool.false_eq_true, ite_false, List.nil_append]; exact hl
  have h23 := step_comment _ (step_tail_ws tail htail)
  by_cases hsp : declElideOk t1 t2 s1 s2 && !(t1 == .slash && seed % 5 == 0)
  · simp only [hsp, ite_true, List.nil_append]; exact h23
  · simp only [hsp, Bool.false_eq_true, ite_false, List.cons_append, List.nil_append]
    exact step_ws 32 _ (by decide) h23

private theorem declLexListF_joinBytes :
    ∀ (ts : List DeclToken) (seed : Nat),
      (∀ t ∈ ts, validDeclToken t = true) →
      declLexListF (declJoinBytes ts seed).length (declJoinBytes ts seed) = some ts
  | [], _, _ => rfl
  | [t], seed, hv => by
      have hvt : validDeclToken t = true := hv t (by simp)
      have hscan := scanDeclToken_variant t seed [] hvt (fun _ _ h => by cases h)
      have hne := declVariantBytes_ne_nil t seed hvt
      cases hvb : declVariantBytes t seed with
      | nil => exact absurd hvb hne
      | cons b bs =>
          have ⟨hnws, hslash⟩ := declVariantBytes_first_not_ws t seed hvt b bs hvb
          simp only [declJoinBytes, hvb, List.length_cons]
          rw [hvb, List.append_nil] at hscan
          by_cases h47 : b == 47
          · have hb47 : b = 47 := beq_iff_eq.mp h47
            have hts : t = .slash := hslash hb47
            subst hb47
            subst hts
            simp only [declVariantBytes, declTokenBytes, List.cons.injEq] at hvb
            obtain ⟨_, rfl⟩ := hvb
            decide
          · simp only [declLexListF, hnws, h47, Bool.false_eq_true, ite_false]
            rw [hscan]
            cases bs <;> rfl
  | t1 :: t2 :: rest, seed, hv => by
      have hv1 : validDeclToken t1 = true := hv t1 (by simp)
      have hv2 : validDeclToken t2 = true := hv t2 (by simp)
      have hvRest : ∀ t ∈ (t2 :: rest), validDeclToken t = true :=
        fun t ht => hv t (by simp [ht])
      have ih := declLexListF_joinBytes (t2 :: rest) (seed + 1) hvRest
      let tail := declJoinBytes (t2 :: rest) (seed + 1)
      let sep := declSepBytes t1 t2 seed (seed + 1) seed
      have htail_first : ∀ b bs, tail = b :: bs →
          ∃ bs2, declVariantBytes t2 (seed + 1) = b :: bs2 := by
        intro b bs htail
        have hne2 := declVariantBytes_ne_nil t2 (seed + 1) hv2
        cases hvb2 : declVariantBytes t2 (seed + 1) with
        | nil => exact absurd hvb2 hne2
        | cons b2 bs2 =>
            cases rest with
            | nil =>
                simp only [tail, declJoinBytes, hvb2] at htail
                injection htail with hb _
                subst hb; exact ⟨bs2, rfl⟩
            | cons t3 rest3 =>
                simp only [tail, declJoinBytes, hvb2, List.cons_append] at htail
                injection htail with hb _
                subst hb; exact ⟨bs2, rfl⟩
      have hstop : ∀ b bs, sep ++ tail = b :: bs → declElideSafe t1 seed b = true := by
        intro b bs heq
        unfold sep declSepBytes at heq
        by_cases hsp : declElideOk t1 t2 seed (seed + 1) && !(t1 == .slash && seed % 5 == 0)
        · simp only [hsp, ite_true, List.nil_append] at heq
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hsp
          obtain ⟨helide, hnotSlash5⟩ := hsp
          by_cases h5 : seed % 5 == 0
          · have ht1ne : t1 ≠ .slash := by
              intro h; subst h; simp [h5] at hnotSlash5
            by_cases h2 : seed % 2 == 0
            · simp only [h5, h2, ite_true, List.cons_append, List.nil_append, List.cons.injEq] at heq
              obtain ⟨rfl, _⟩ := heq
              exact declElideSafe_comment_start t1 seed ht1ne
            · simp only [h5, h2, ite_true, Bool.false_eq_true, ite_false, List.cons_append, List.nil_append, List.cons.injEq] at heq
              obtain ⟨rfl, _⟩ := heq
              exact declElideSafe_comment_start t1 seed ht1ne
          · simp only [h5, Bool.false_eq_true, ite_false, List.nil_append] at heq
            by_cases h7 : seed % 7 == 0
            · by_cases h2 : seed % 2 == 0
              · simp only [h7, h2, ite_true, List.cons_append, List.nil_append, List.cons.injEq] at heq
                obtain ⟨rfl, _⟩ := heq; exact declElideSafe_cr t1 seed
              · simp only [h7, h2, ite_true, Bool.false_eq_true, ite_false, List.cons_append, List.nil_append, List.cons.injEq] at heq
                obtain ⟨rfl, _⟩ := heq; exact declElideSafe_tab t1 seed
            · simp only [h7, Bool.false_eq_true, ite_false, List.nil_append] at heq
              obtain ⟨bs2, hvb2⟩ := htail_first b bs heq
              simpa [declElideOk, hvb2] using helide
        · simp only [hsp, Bool.false_eq_true, ite_false, List.cons_append, List.nil_append, List.cons.injEq] at heq
          obtain ⟨rfl, _⟩ := heq
          exact declElideSafe_space t1 seed
      have hscan := scanDeclToken_variant t1 seed (sep ++ tail) hv1 hstop
      have hne1 := declVariantBytes_ne_nil t1 seed hv1
      have hskip := declLexListF_skipSep t1 t2 seed (seed + 1) seed tail (t2 :: rest) ih
      cases hvb1 : declVariantBytes t1 seed with
      | nil => exact absurd hvb1 hne1
      | cons b bs =>
          have ⟨hnws, hslash⟩ := declVariantBytes_first_not_ws t1 seed hv1 b bs hvb1
          have hrest_lex : declLexListF (bs ++ (sep ++ tail)).length (sep ++ tail) = some (t2 :: rest) := by
            apply declLexListF_fuel_mono (sep ++ tail).length (bs ++ (sep ++ tail)).length (sep ++ tail) (t2 :: rest)
            · simp
            · exact hskip
          simp only [declJoinBytes]
          change declLexListF ((declVariantBytes t1 seed ++ sep) ++ tail).length
            ((declVariantBytes t1 seed ++ sep) ++ tail) = some (t1 :: t2 :: rest)
          rw [List.append_assoc, hvb1, List.cons_append, List.length_cons]
          rw [hvb1, List.cons_append] at hscan
          by_cases h47 : b == 47
          · have hb47 : b = 47 := beq_iff_eq.mp h47
            have hts : t1 = .slash := hslash hb47
            subst hts
            simp only [declVariantBytes, declTokenBytes, List.cons.injEq] at hvb1
            obtain ⟨_, rfl⟩ := hvb1
            simp only [List.nil_append] at hscan hrest_lex ⊢
            cases hst : sep ++ tail with
            | nil =>
                simp only [declLexListF, hnws, h47, Bool.false_eq_true, ite_false, ite_true]
                rw [hst] at hscan hrest_lex
                rw [hscan]
                simpa using hrest_lex
            | cons x xs =>
                have hx := hstop x xs hst
                simp only [declElideSafe, Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hx
                obtain ⟨hne47, hne42⟩ := hx
                simp only [declLexListF, hnws, h47, Bool.false_eq_true, ite_false, ite_true]
                rw [hst] at hscan hrest_lex
                split
                · rename_i heq; exact absurd (by injection heq) hne47
                · rename_i heq; exact absurd (by injection heq) hne42
                · rw [hscan]; simpa using hrest_lex
          · simp only [declLexListF, hnws, h47, Bool.false_eq_true, ite_false]
            rw [hscan]
            have hrest' : declLexListF (bs.length + (sep.length + tail.length)) (sep ++ tail) = some (t2 :: rest) := by
              simpa [List.length_append] using hrest_lex
            simp [hrest']

/-- Phase 22 universal lexer roundtrip theorem: for every valid declarative token
    stream and every hostile rendering seed, `declLex` recovers the exact token stream. -/
theorem declLex_joinBytes (ts : List DeclToken) (seed : Nat)
    (hv : ∀ t ∈ ts, validDeclToken t = true) :
    declLex (ofBytesList (declJoinBytes ts seed)) = some ts := by
  unfold declLex
  rw [byteList_ofBytesList]
  exact declLexListF_joinBytes ts seed hv

/-- Phase 22 token-pair adjacency safety theorem: EVERY valid pair `(t1, t2)` of
    declarative tokens (across all 41 `DeclToken` constructors, all identifiers, strings,
    numeral bases, and hostile separator modes) lexes back to exactly `[t1, t2]`. -/
theorem declTokenPair_safe (t1 t2 : DeclToken) (seed : Nat)
    (h1 : validDeclToken t1 = true) (h2 : validDeclToken t2 = true) :
    declLex (ofBytesList (declVariantBytes t1 seed ++
      declSepBytes t1 t2 seed (seed + 1) seed ++
      declVariantBytes t2 (seed + 1))) = some [t1, t2] := by
  have h := declLex_joinBytes [t1, t2] seed (by
    intro t ht; simp only [List.mem_cons, List.not_mem_nil, or_false] at ht
    rcases ht with rfl | rfl <;> assumption)
  simpa [declJoinBytes, List.append_assoc] using h

private theorem declVariantBytes_ascii (t : DeclToken) (s : Nat) (hv : validDeclToken t = true) :
    ∀ b ∈ declVariantBytes t s, b.toNat < 128 := by
  cases t with
  | ident str =>
      simp only [validDeclToken, validDeclIdent, Bool.and_eq_true, List.all_eq_true] at hv
      intro b hb
      simp only [declVariantBytes, declTokenBytes, List.mem_map] at hb
      obtain ⟨c, hc, rfl⟩ := hb
      have hlt : c.toNat < 128 := of_decide_eq_true (hv.1.2 c hc)
      have htn : (UInt8.ofNat c.toNat).toNat = c.toNat % 256 := UInt8.toNat_ofNat
      omega
  | str body =>
      simp only [validDeclToken, validDeclStr, List.all_eq_true, Bool.and_eq_true] at hv
      intro b hb
      simp only [declVariantBytes, declTokenBytes, List.mem_append, List.mem_cons, List.mem_map,
        List.not_mem_nil, or_false] at hb
      rcases hb with (rfl | ⟨c, hc, rfl⟩) | rfl
      · decide
      · have hlt : c.toNat < 128 := of_decide_eq_true (hv c hc).1
        have htn : (UInt8.ofNat c.toNat).toNat = c.toNat % 256 := UInt8.toNat_ofNat
        omega
      · decide
  | num n =>
      unfold declVariantBytes
      cases h0 : (s % 3 == 0)
      · cases h1 : (s % 3 == 1)
        · simp only [Bool.false_eq_true, ite_false, binBytes, List.mem_cons, List.mem_map]
          have hdigs := genDigits_lt 2 n (by omega)
          intro b hb
          rcases hb with rfl | rfl | ⟨d, hd, rfl⟩
          · decide
          · decide
          · have hlt := hdigs d hd
            have htn : (UInt8.ofNat (48 + d)).toNat = (48 + d) % 256 := UInt8.toNat_ofNat
            omega
        · simp only [Bool.false_eq_true, ite_false, ite_true, hexBytes, List.mem_cons, List.mem_map]
          have hdigs := genDigits_lt 16 n (by omega)
          intro b hb
          rcases hb with rfl | rfl | ⟨d, hd, rfl⟩
          · decide
          · decide
          · have hlt := hdigs d hd
            split
            · have htn : (UInt8.ofNat (48 + d)).toNat = (48 + d) % 256 := UInt8.toNat_ofNat
              omega
            · have htn : (UInt8.ofNat (87 + d)).toNat = (87 + d) % 256 := UInt8.toNat_ofNat
              omega
      · simp only [ite_true, declTokenBytes, List.mem_map]
        have hdigs := genDigits_lt 10 n (by omega)
        intro b hb
        obtain ⟨d, hd, rfl⟩ := hb
        have hlt := hdigs d hd
        have htn : (UInt8.ofNat (48 + d)).toNat = (48 + d) % 256 := UInt8.toNat_ofNat
        omega
  | _ =>
      intro b hb
      simp only [declVariantBytes, declTokenBytes, List.mem_cons, List.not_mem_nil, or_false] at hb
      rcases hb with rfl | rfl <;> decide

private theorem declSepBytes_ascii (t1 t2 : DeclToken) (s1 s2 seed : Nat) :
    ∀ b ∈ declSepBytes t1 t2 s1 s2 seed, b.toNat < 128 := by
  intro b hb
  unfold declSepBytes at hb
  simp only [List.mem_append] at hb
  rcases hb with (h1 | h2) | h3
  · split at h1 <;> simp at h1; subst h1; decide
  · split at h2
    · split at h2 <;> (simp only [List.mem_cons, List.not_mem_nil, or_false] at h2; rcases h2 with rfl | rfl | rfl | rfl | rfl <;> decide)
    · cases h2
  · split at h3
    · split at h3 <;> (simp only [List.mem_cons, List.not_mem_nil, or_false] at h3; rcases h3 with rfl | rfl <;> decide)
    · cases h3

/-- Every byte emitted by `declJoinBytes` for valid declarative tokens is strictly ASCII (`< 128`). -/
theorem declJoinBytes_ascii :
    ∀ (ts : List DeclToken) (seed : Nat),
      (∀ t ∈ ts, validDeclToken t = true) →
      ∀ b ∈ declJoinBytes ts seed, b.toNat < 128
  | [], _, _, _, hb => by cases hb
  | [t], seed, hv, b, hb => declVariantBytes_ascii t seed (hv t (by simp)) b hb
  | t1 :: t2 :: rest, seed, hv, b, hb => by
      simp only [declJoinBytes, List.mem_append] at hb
      rcases hb with (h1 | h2) | h3
      · exact declVariantBytes_ascii t1 seed (hv t1 (by simp)) b h1
      · exact declSepBytes_ascii t1 t2 seed (seed + 1) seed b h2
      · exact declJoinBytes_ascii (t2 :: rest) (seed + 1) (fun x hx => hv x (by simp [hx])) b h3

end WrelaSpec
