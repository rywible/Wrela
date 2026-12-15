/-
  WrelaLang.DeclSpanLex — Spanned Maximal-Munch ASCII Lexer for `.Wrela 2.0` (Phase 34).

  Features:
  - Attaches exact byte spans (`WrelaCore.Span`) to every `DeclToken` (`Spanned DeclToken`).
  - Returns `CheckM (List (Spanned DeclToken))` with structured diagnostic codes:
    - `E1001`: unexpected byte or malformed numeric literal
    - `E1003`: unclosed string literal or unclosed block comment
  - Supports explicit saturating operators (`+|`, `-|`, `*|`) alongside all 10-level Pratt
    operators, comments (`//`, `/* ... */`), and decimal / `0x` hex / `0b` binary numerals.
  - Proves `declSpanLex_joinBytes`: universal hostile-separator round-trip over `CheckM.toOption`.

  Strict 3-axiom TCB hygiene: zero `sorry`, `admit`, `axiom`, `native_decide`,
  `Float`, `unsafe`, `partial`, `opaque`, `extern`.
-/
import WrelaCore
import WrelaLang.DeclAST

namespace WrelaLang

open WrelaCore

/-- Lexical tokens for `.Wrela 2.0` (including saturating operators `+|`, `-|`, `*|`). -/
inductive DeclToken where
  | ident (s : String)
  | num (n : Nat)
  | str (s : String)
  | lbrace | rbrace | lparen | rparen | lbracket | rbracket
  | semi | comma | colon
  | arrow | fatArrow
  | assign | plusEq | caretEq
  | plusPipe | minusPipe | starPipe
  | plus | minus | star | slash | percent | backslash
  | eqeq | neq | lt | gt | le | ge | shl | shr
  | andand | oror | bang | amp | pipe | caret | tilde
  | dot | dotdot | at
  deriving DecidableEq, Repr, Inhabited

/-- Strip source spans from a spanned token stream. -/
def stripTokenSpans (ts : List (Spanned DeclToken)) : List DeclToken :=
  ts.map Spanned.val

/-! ## 1. ASCII Character Classifiers & Digit Helpers -/

def isWsB (b : UInt8) : Bool :=
  b == 32 || b == 9 || b == 10 || b == 13

def isAlphaB (b : UInt8) : Bool :=
  (65 ≤ b.toNat && b.toNat ≤ 90) || (97 ≤ b.toNat && b.toNat ≤ 122)

def isDigitB (b : UInt8) : Bool :=
  48 ≤ b.toNat && b.toNat ≤ 57

def isWordB (b : UInt8) : Bool :=
  isAlphaB b || isDigitB b || b == 95

def hexValB (b : UInt8) : Option Nat :=
  if 48 ≤ b.toNat && b.toNat ≤ 57 then some (b.toNat - 48)
  else if 65 ≤ b.toNat && b.toNat ≤ 70 then some (b.toNat - 55)
  else if 97 ≤ b.toNat && b.toNat ≤ 102 then some (b.toNat - 87)
  else none

def binValB (b : UInt8) : Option Nat :=
  if b == 48 then some 0 else if b == 49 then some 1 else none

def isDeclStrB (b : UInt8) : Bool :=
  32 ≤ b.toNat && b.toNat ≤ 126 && b != 34 && b != 92

def isDecDigitOrSep (b : UInt8) : Bool :=
  isDigitB b || b == 95

def isHexDigitOrSep (b : UInt8) : Bool :=
  (hexValB b).isSome || b == 95

def isBinDigitOrSep (b : UInt8) : Bool :=
  (binValB b).isSome || b == 95

def identOfBytes (bs : List UInt8) : String :=
  String.ofList (bs.map (fun b => Char.ofNat b.toNat))

def digitsValue (base : Nat) (ds : List Nat) : Nat :=
  ds.foldl (fun acc d => acc * base + d) 0

def genDigitsFuel (base : Nat) : Nat → Nat → List Nat
  | 0, _ => [0]
  | fuel + 1, n =>
      if n < base then [n]
      else genDigitsFuel base fuel (n / base) ++ [n % base]

def genDigits (base n : Nat) : List Nat :=
  genDigitsFuel base (n + 1) n

def hexDigitByte (d : Nat) : UInt8 :=
  if d < 10 then UInt8.ofNat (48 + d) else UInt8.ofNat (87 + d)

def decBytes (n : Nat) : List UInt8 :=
  (genDigits 10 n).map (fun d => UInt8.ofNat (48 + d))

def hexBytes (n : Nat) : List UInt8 :=
  [48, 120] ++ (genDigits 16 n).map hexDigitByte

def binBytes (n : Nat) : List UInt8 :=
  [48, 98] ++ (genDigits 2 n).map (fun d => UInt8.ofNat (48 + d))

/-! ## 2. Spanned Maximal-Munch Scanner (`CheckM`) -/

/-- Maximal-munch punctuation & operator scanner (1st-byte dispatch, 2-byte before 1-byte). -/
def scanPunctWith {α : Type} (pos : Nat)
    (emit : DeclToken → List UInt8 → Nat → CheckM α) : List UInt8 → CheckM α
  | 45 :: rest =>
      match rest with
      | 62 :: r => emit .arrow r 2
      | 124 :: r => emit .minusPipe r 2
      | _ => emit .minus rest 1
  | 61 :: rest =>
      match rest with
      | 62 :: r => emit .fatArrow r 2
      | 61 :: r => emit .eqeq r 2
      | _ => emit .assign rest 1
  | 33 :: rest =>
      match rest with
      | 61 :: r => emit .neq r 2
      | _ => emit .bang rest 1
  | 43 :: rest =>
      match rest with
      | 61 :: r => emit .plusEq r 2
      | 124 :: r => emit .plusPipe r 2
      | _ => emit .plus rest 1
  | 94 :: rest =>
      match rest with
      | 61 :: r => emit .caretEq r 2
      | _ => emit .caret rest 1
  | 42 :: rest =>
      match rest with
      | 124 :: r => emit .starPipe r 2
      | _ => emit .star rest 1
  | 60 :: rest =>
      match rest with
      | 60 :: r => emit .shl r 2
      | 61 :: r => emit .le r 2
      | _ => emit .lt rest 1
  | 62 :: rest =>
      match rest with
      | 62 :: r => emit .shr r 2
      | 61 :: r => emit .ge r 2
      | _ => emit .gt rest 1
  | 38 :: rest =>
      match rest with
      | 38 :: r => emit .andand r 2
      | _ => emit .amp rest 1
  | 124 :: rest =>
      match rest with
      | 124 :: r => emit .oror r 2
      | _ => emit .pipe rest 1
  | 46 :: rest =>
      match rest with
      | 46 :: r => emit .dotdot r 2
      | _ => emit .dot rest 1
  | 123 :: rest => emit .lbrace rest 1
  | 125 :: rest => emit .rbrace rest 1
  | 40 :: rest => emit .lparen rest 1
  | 41 :: rest => emit .rparen rest 1
  | 91 :: rest => emit .lbracket rest 1
  | 93 :: rest => emit .rbracket rest 1
  | 59 :: rest => emit .semi rest 1
  | 44 :: rest => emit .comma rest 1
  | 58 :: rest => emit .colon rest 1
  | 47 :: rest => emit .slash rest 1
  | 37 :: rest => emit .percent rest 1
  | 92 :: rest => emit .backslash rest 1
  | 126 :: rest => emit .tilde rest 1
  | 64 :: rest => emit .at rest 1
  | b :: _ =>
      CheckM.fail "E1001" { byteStart := pos, byteEnd := pos + 1 }
        s!"unexpected byte 0x{Nat.toDigits 16 b.toNat |> String.ofList}"
        (some "remove or replace this byte with valid ASCII .Wrela 2.0 syntax")
  | [] =>
      CheckM.fail "E1001" { byteStart := pos, byteEnd := pos } "unexpected end of input"

def scanDeclPunct (pos : Nat) : List UInt8 → CheckM (DeclToken × List UInt8) :=
  scanPunctWith pos (fun t rest _ => .ok (t,rest))

/-- Scan one maximal-munch token starting at byte offset `pos`. -/
def scanTokenWith {α : Type} (pos : Nat)
    (emit : DeclToken → List UInt8 → Nat → CheckM α) : List UInt8 → CheckM α
  | [] =>
      CheckM.fail "E1001" { byteStart := pos, byteEnd := pos } "unexpected end of input"
  | b :: bs =>
      if b.toNat ≥ 128 then
        CheckM.fail "E1001" { byteStart := pos, byteEnd := pos + 1 }
          s!"non-ASCII byte 0x{Nat.toDigits 16 b.toNat |> String.ofList} is not allowed"
          (some ".Wrela 2.0 source files must be pure 7-bit ASCII")
      else if isAlphaB b || b == 95 then
        let taken := (b :: bs).takeWhile isWordB
        let rest := (b :: bs).drop taken.length
        emit (.ident (identOfBytes taken)) rest taken.length
      else if isDigitB b then
        if b == 48 && bs.take 1 == [120] then
          let taken := (bs.drop 1).takeWhile isHexDigitOrSep
          let digs := taken.filter (fun x => x != 95)
          if digs.isEmpty then
            CheckM.fail "E1001" { byteStart := pos, byteEnd := pos + 2 }
              "hexadecimal literal `0x` requires at least one hex digit"
          else
            let vals := digs.map (fun x => (hexValB x).getD 0)
            emit (.num (digitsValue 16 vals)) ((bs.drop 1).drop taken.length) (taken.length + 2)
        else if b == 48 && bs.take 1 == [98] then
          let taken := (bs.drop 1).takeWhile isBinDigitOrSep
          let digs := taken.filter (fun x => x != 95)
          if digs.isEmpty then
            CheckM.fail "E1001" { byteStart := pos, byteEnd := pos + 2 }
              "binary literal `0b` requires at least one binary digit"
          else
            let vals := digs.map (fun x => (binValB x).getD 0)
            emit (.num (digitsValue 2 vals)) ((bs.drop 1).drop taken.length) (taken.length + 2)
        else
          let taken := (b :: bs).takeWhile isDecDigitOrSep
          let digs := taken.filter (fun x => x != 95)
          let vals := digs.map (fun x => x.toNat - 48)
          emit (.num (digitsValue 10 vals)) ((b :: bs).drop taken.length) taken.length
      else if b == 34 then
        let taken := bs.takeWhile isDeclStrB
        match bs.drop taken.length with
        | 34 :: rest => emit (.str (identOfBytes taken)) rest (taken.length + 2)
        | _ =>
            CheckM.fail "E1003" { byteStart := pos, byteEnd := pos + 1 + taken.length }
              "unclosed string literal"
              (some "terminate the string literal with a closing `\"` on the same line")
      else
        scanPunctWith pos emit (b :: bs)


def scanDeclToken (pos : Nat) : List UInt8 → CheckM (DeclToken × List UInt8) :=
  scanTokenWith pos (fun t rest _ => .ok (t,rest))

private theorem punctWidth {α : Type} (pos : Nat) (emit : DeclToken → List UInt8 → Nat → CheckM α)
    (xs : List UInt8) :
    scanPunctWith pos emit xs =
      match scanDeclPunct pos xs with
      | .ok (t,rest) => emit t rest (xs.length - rest.length)
      | .error d => .error d := by
  unfold scanDeclPunct
  rw [scanPunctWith.eq_def,scanPunctWith.eq_def]
  split <;> first | rfl | (simp; done) | (split <;> simp [Nat.add_assoc])

private theorem prefix_length (f : UInt8 → Bool) (xs : List UInt8) :
    (xs.takeWhile f).length ≤ xs.length := by
  induction xs with
  | nil => exact Nat.le_refl _
  | cons x xs ih =>
    rw [List.takeWhile_cons]
    split <;> simp [ih]

/-- Width from the locally consumed bytes equals the original length
    difference, including punctuation, digit separators and
    string quotes. No successful scan has to walk the unconsumed suffix. -/
theorem scanTokenWith_eq {α : Type} (pos : Nat) (emit : DeclToken → List UInt8 → Nat → CheckM α)
    (xs : List UInt8) :
    scanTokenWith pos emit xs =
      match scanDeclToken pos xs with
      | .ok (t,rest) => emit t rest (xs.length - rest.length)
      | .error d => .error d := by
  cases xs with
  | nil => rfl
  | cons b bs =>
    unfold scanDeclToken
    rw [scanTokenWith,scanTokenWith]
    dsimp only
    split
    · rfl
    split
    · dsimp only
      rw [List.length_drop,Nat.sub_sub_self (prefix_length _ _)]
    split
    · split
      · rename_i h
        have pos : 0 < bs.length := by cases bs <;> simp_all
        split
        · rfl
        · dsimp only
          have ht := prefix_length isHexDigitOrSep (bs.drop 1)
          simp only [List.length_drop] at ht
          simp only [List.length_drop,List.length_cons]
          congr 1
          omega
      · split
        · rename_i h
          have pos : 0 < bs.length := by cases bs <;> simp_all
          split
          · rfl
          · dsimp only
            have ht := prefix_length isBinDigitOrSep (bs.drop 1)
            simp only [List.length_drop] at ht
            simp only [List.length_drop,List.length_cons]
            congr 1
            omega
        · dsimp only
          rw [List.length_drop,Nat.sub_sub_self (prefix_length _ _)]
    split
    · split
      · rename_i rest hr
        have hl := congrArg List.length hr
        simp only [List.length_drop,List.length_cons] at hl
        dsimp only
        rw [List.length_cons]
        congr 1
        omega
      · rfl
    · exact punctWidth pos emit (b :: bs)

mutual
def declSpanLexListF : Nat → Nat → List UInt8 → CheckM (List (Spanned DeclToken))
  | _, _, [] => .ok []
  | 0, pos, _ =>
      CheckM.fail "E1001" { byteStart := pos, byteEnd := pos } "lexer fuel exhausted"
  | fuel + 1, pos, b :: bs =>
      if isWsB b then
        declSpanLexListF fuel (pos + 1) bs
      else if b == 47 then
        match bs with
        | 47 :: rest => declSpanSkipLineCommentF fuel (pos + 2) rest
        | 42 :: rest => declSpanSkipBlockCommentF fuel pos (pos + 2) rest
        | _ =>
            scanTokenWith pos (fun t rest consumed =>
              let tok : Spanned DeclToken := ⟨t,⟨pos,pos+consumed⟩⟩
              (tok :: ·) <$> declSpanLexListF fuel (pos+consumed) rest) (b :: bs)
      else
        scanTokenWith pos (fun t rest consumed =>
          let tok : Spanned DeclToken := ⟨t,⟨pos,pos+consumed⟩⟩
          (tok :: ·) <$> declSpanLexListF fuel (pos+consumed) rest) (b :: bs)

def declSpanSkipLineCommentF : Nat → Nat → List UInt8 → CheckM (List (Spanned DeclToken))
  | _, _, [] => .ok []
  | 0, pos, _ =>
      CheckM.fail "E1001" { byteStart := pos, byteEnd := pos } "lexer fuel exhausted in comment"
  | fuel + 1, pos, b :: rest =>
      if b.toNat ≥ 128 then
        CheckM.fail "E1001" { byteStart := pos, byteEnd := pos + 1 }
          "non-ASCII byte inside line comment"
      else if b == 10 then
        declSpanLexListF fuel (pos + 1) rest
      else
        declSpanSkipLineCommentF fuel (pos + 1) rest

def declSpanSkipBlockCommentF : Nat → Nat → Nat → List UInt8 → CheckM (List (Spanned DeclToken))
  | _, openPos, pos, [] =>
      CheckM.fail "E1003" { byteStart := openPos, byteEnd := pos }
        "unclosed block comment `/*`"
        (some "add a closing `*/` before end of file")
  | 0, openPos, pos, _ =>
      CheckM.fail "E1003" { byteStart := openPos, byteEnd := pos }
        "unclosed block comment `/*`"
  | fuel + 1, openPos, pos, b :: rest =>
      if b.toNat ≥ 128 then
        CheckM.fail "E1001" { byteStart := pos, byteEnd := pos + 1 }
          "non-ASCII byte inside block comment"
      else
        match rest with
        | b2 :: rest2 =>
            if b == 42 && b2 == 47 then
              declSpanLexListF fuel (pos + 2) rest2
            else
              declSpanSkipBlockCommentF fuel openPos (pos + 1) (b2 :: rest2)
        | [] =>
            CheckM.fail "E1003" { byteStart := openPos, byteEnd := pos + 1 }
              "unclosed block comment `/*`"
              (some "add a closing `*/` before end of file")
end

/-- Spanned maximal-munch ASCII tokenizer for `.Wrela 2.0`. -/
def declSpanLex (bs : ByteArray) : CheckM (List (Spanned DeclToken)) :=
  let list := byteList bs
  declSpanLexListF list.length 0 list

/-! ## 3. Canonical Token Rendering & Hostile Separators -/

def declTokenBytes : DeclToken → List UInt8
  | .ident s => s.toList.map (fun c => UInt8.ofNat c.toNat)
  | .num n => decBytes n
  | .str s => [34] ++ s.toList.map (fun c => UInt8.ofNat c.toNat) ++ [34]
  | .lbrace => [123] | .rbrace => [125]
  | .lparen => [40] | .rparen => [41]
  | .lbracket => [91] | .rbracket => [93]
  | .semi => [59] | .comma => [44] | .colon => [58]
  | .arrow => [45, 62] | .fatArrow => [61, 62]
  | .assign => [61] | .plusEq => [43, 61] | .caretEq => [94, 61]
  | .plusPipe => [43, 124] | .minusPipe => [45, 124] | .starPipe => [42, 124]
  | .plus => [43] | .minus => [45] | .star => [42] | .slash => [47]
  | .percent => [37] | .backslash => [92]
  | .eqeq => [61, 61] | .neq => [33, 61]
  | .lt => [60] | .gt => [62] | .le => [60, 61] | .ge => [62, 61]
  | .shl => [60, 60] | .shr => [62, 62]
  | .andand => [38, 38] | .oror => [124, 124]
  | .bang => [33] | .amp => [38] | .pipe => [124]
  | .caret => [94] | .tilde => [126]
  | .dot => [46] | .dotdot => [46, 46] | .at => [64]

def declVariantBytes (t : DeclToken) (seed : Nat) : List UInt8 :=
  match t with
  | .num n =>
      if seed % 3 == 0 then decBytes n
      else if seed % 3 == 1 then hexBytes n
      else binBytes n
  | _ => declTokenBytes t

def validDeclIdent (s : String) : Bool :=
  !(s.toList.isEmpty) &&
    s.toList.all (fun c => isWordB (UInt8.ofNat c.toNat)) &&
    s.toList.all (fun c => c.toNat < 128) &&
    (match s.toList with
     | [] => false
     | c :: _ => isAlphaB (UInt8.ofNat c.toNat) || (UInt8.ofNat c.toNat) == 95)

def validDeclStr (s : String) : Bool :=
  s.toList.all (fun c => c.toNat < 128 && isDeclStrB (UInt8.ofNat c.toNat))

def validDeclToken : DeclToken → Bool
  | .ident s => validDeclIdent s
  | .str s => validDeclStr s
  | _ => true

/-- Maximal-munch adjacency safety: eliding whitespace between `t1` and next byte `b`
    cannot merge `t1` with `b` into a different token. -/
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
  | .plus => !(b == 61) && !(b == 124)
  | .minus => !(b == 62) && !(b == 124)
  | .star => !(b == 124)
  | .caret => !(b == 61)
  | .amp => !(b == 38)
  | .pipe => !(b == 124)
  | .bang => !(b == 61)
  | .dot => !(b == 46)
  | .slash => !(b == 47) && !(b == 42)
  | _ => true

def declElideOk (t1 t2 : DeclToken) (s1 s2 : Nat) : Bool :=
  match declVariantBytes t2 s2 with
  | [] => false
  | b :: _ => declElideSafe t1 s1 b

/-- Hostile randomized separator bytes (maximal-munch elision, comments, `\r\n`, tabs). -/
def declSepBytes (t1 t2 : DeclToken) (s1 s2 seed : Nat) : List UInt8 :=
  (if declElideOk t1 t2 s1 s2 && !(t1 == .slash && seed % 5 == 0) then []
   else [32]) ++
  (if seed % 5 == 0 then
    (if seed % 2 == 0 then [47, 42, 120, 42, 47]
     else [47, 47, 120, 10])
   else if seed % 5 == 1 then [13, 10, 9]
   else if seed % 5 == 2 then [10]
   else [])

def declJoinBytesAux : List DeclToken → Nat → List UInt8
  | [], _ => []
  | [t], seed => declVariantBytes t seed
  | t1 :: t2 :: rest, seed =>
      declVariantBytes t1 seed ++
      declSepBytes t1 t2 seed (seed + 1) (seed + 7) ++
      declJoinBytesAux (t2 :: rest) (seed + 1)

def declJoinBytes (ts : List DeclToken) (seed : Nat) : List UInt8 :=
  (if seed % 3 == 0 then [47, 47, 119, 10] else [32, 9]) ++
  declJoinBytesAux ts seed ++
  (if seed % 2 == 0 then [13, 10] else [32, 47, 42, 42, 47])

/-! ## 4. Lexer Round-Trip Proof (`declSpanLex_joinBytes`) -/

private theorem genDigitsFuel_nonempty (base : Nat) :
    ∀ fuel n, genDigitsFuel base fuel n ≠ [] := by
  intro fuel
  induction fuel with
  | zero => intro n; simp [genDigitsFuel]
  | succ f _ =>
      intro n
      simp only [genDigitsFuel]
      split <;> simp

private theorem genDigits_nonempty (base n : Nat) : genDigits base n ≠ [] :=
  genDigitsFuel_nonempty base (n + 1) n

private theorem genDigitsFuel_lt (base : Nat) (hbase : 2 ≤ base) :
    ∀ fuel n, n < fuel → ∀ d ∈ genDigitsFuel base fuel n, d < base := by
  intro fuel
  induction fuel with
  | zero => intro n hn; omega
  | succ f ih =>
      intro n hn d hd
      simp only [genDigitsFuel] at hd
      split at hd
      · rename_i hlt; simp at hd; subst hd; exact hlt
      · simp only [List.mem_append, List.mem_singleton] at hd
        rcases hd with hd1 | rfl
        · exact ih (n / base) (by
            have hdiv : n / base < n := Nat.div_lt_self (by omega) (by omega)
            omega) d hd1
        · exact Nat.mod_lt n (by omega)

private theorem genDigits_lt (base n : Nat) (hbase : 2 ≤ base) :
    ∀ d ∈ genDigits base n, d < base :=
  genDigitsFuel_lt base hbase (n + 1) n (by omega)

private theorem digitsValue_append (base : Nat) (xs ys : List Nat) :
    digitsValue base (xs ++ ys) =
      ys.foldl (fun acc d => acc * base + d) (digitsValue base xs) := by
  simp [digitsValue, List.foldl_append]

private theorem digitsValue_genDigitsFuel (base : Nat) (hbase : 2 ≤ base) :
    ∀ fuel n, n < fuel → digitsValue base (genDigitsFuel base fuel n) = n := by
  intro fuel
  induction fuel with
  | zero => intro n hn; omega
  | succ f ih =>
      intro n hn
      simp only [genDigitsFuel]
      split
      · simp [digitsValue]
      · rw [digitsValue_append]
        simp only [List.foldl_cons, List.foldl_nil]
        have hdiv : n / base < n := Nat.div_lt_self (by omega) (by omega)
        rw [ih (n / base) (by omega)]
        have h := Nat.div_add_mod n base
        rw [Nat.mul_comm] at h
        exact h

private theorem digitsValue_genDigits (base n : Nat) (hbase : 2 ≤ base) :
    digitsValue base (genDigits base n) = n :=
  digitsValue_genDigitsFuel base hbase (n + 1) n (by omega)

private theorem uint8_ofNat_toNat {k : Nat} (hk : k < 256) :
    (UInt8.ofNat k).toNat = k := by
  simp [Nat.mod_eq_of_lt hk]

private theorem uint8_ne_of_toNat {a b : UInt8} (h : a.toNat ≠ b.toNat) : a ≠ b :=
  fun heq => h (congrArg UInt8.toNat heq)

private theorem isWsB_false_of_ge48 {b : UInt8} (h : 48 ≤ b.toNat) : isWsB b = false := by
  have h1 : (b == 32) = false := beq_false_of_ne (uint8_ne_of_toNat (by change b.toNat ≠ 32; omega))
  have h2 : (b == 9) = false := beq_false_of_ne (uint8_ne_of_toNat (by change b.toNat ≠ 9; omega))
  have h3 : (b == 10) = false := beq_false_of_ne (uint8_ne_of_toNat (by change b.toNat ≠ 10; omega))
  have h4 : (b == 13) = false := beq_false_of_ne (uint8_ne_of_toNat (by change b.toNat ≠ 13; omega))
  simp [isWsB, h1, h2, h3, h4]

private theorem isAlphaB_or_95_false_of_digit {b : UInt8} (h1 : 48 ≤ b.toNat) (h2 : b.toNat ≤ 57) :
    (isAlphaB b || b == 95) = false := by
  have ha : isAlphaB b = false := by
    simp only [isAlphaB, Bool.or_eq_false_iff, Bool.and_eq_false_iff, decide_eq_false_iff_not]
    exact ⟨Or.inl (by omega), Or.inl (by omega)⟩
  have h95 : (b == 95) = false := beq_false_of_ne (uint8_ne_of_toNat (by change b.toNat ≠ 95; omega))
  simp [ha, h95]

private theorem identOfBytes_map_toList (s : String)
    (hascii : s.toList.all (fun c => c.toNat < 128) = true) :
    identOfBytes (s.toList.map (fun c => UInt8.ofNat c.toNat)) = s := by
  simp only [identOfBytes, List.map_map]
  have hmap : ∀ cs : List Char, cs.all (fun c => c.toNat < 128) = true →
      List.map ((fun b : UInt8 => Char.ofNat b.toNat) ∘ fun c : Char => UInt8.ofNat c.toNat) cs = cs := by
    intro cs
    induction cs with
    | nil => intro _; rfl
    | cons c cs' ih =>
        intro ha
        simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at ha
        simp only [List.map_cons, Function.comp_apply, List.cons.injEq]
        refine ⟨?_, ih ha.2⟩
        rw [uint8_ofNat_toNat (by omega), Char.ofNat_toNat]
  rw [hmap s.toList hascii, String.ofList_toList]

private theorem takeWhile_append_of_all {α : Type} (p : α → Bool) (xs ys : List α)
    (hall : xs.all p = true) (hhead : ∀ y ys', ys = y :: ys' → p y = false) :
    (xs ++ ys).takeWhile p = xs := by
  induction xs with
  | nil =>
      cases ys with
      | nil => rfl
      | cons y ys' =>
          have hy := hhead y ys' rfl
          simp [hy]
  | cons x xs' ih =>
      simp only [List.all_cons, Bool.and_eq_true] at hall
      simp [hall.1, ih hall.2]

private theorem list_map_id_mem {α : Type} (f : α → α) :
    ∀ xs : List α, (∀ x ∈ xs, f x = x) → xs.map f = xs := by
  intro xs
  induction xs with
  | nil => intro _; rfl
  | cons x xs' ih =>
      intro h
      simp only [List.map_cons, List.cons.injEq]
      exact ⟨h x (by simp), ih (fun y hy => h y (by simp [hy]))⟩

private theorem drop_append_length {α : Type} (xs ys : List α) :
    (xs ++ ys).drop xs.length = ys := by
  induction xs with
  | nil => rfl
  | cons _ xs' ih => simp [ih]

private theorem declVariantBytes_nonempty (t : DeclToken) (s : Nat)
    (hv : validDeclToken t = true) : declVariantBytes t s ≠ [] := by
  cases t
  case ident str =>
      simp only [validDeclToken, validDeclIdent, Bool.and_eq_true, Bool.not_eq_true'] at hv
      simp only [declVariantBytes, declTokenBytes]
      intro h
      have hnil : str.toList = [] := by
        cases hc : str.toList with
        | nil => rfl
        | cons _ _ => rw [hc] at h; simp at h
      rw [hnil] at hv
      simp at hv
  case num n =>
      simp only [declVariantBytes]
      split
      · simp only [decBytes]
        intro h
        have hne := genDigits_nonempty 10 n
        have : genDigits 10 n = [] := by
          cases hg : genDigits 10 n with
          | nil => rfl
          | cons _ _ => rw [hg] at h; simp at h
        exact hne this
      · split <;> simp [hexBytes, binBytes]
  all_goals simp [declVariantBytes, declTokenBytes]

private theorem scanDeclToken_cons (pos : Nat) (b : UInt8) (bs : List UInt8) :
    scanDeclToken pos (b :: bs) =
      if b.toNat ≥ 128 then
        CheckM.fail "E1001" { byteStart := pos, byteEnd := pos + 1 }
          s!"non-ASCII byte 0x{Nat.toDigits 16 b.toNat |> String.ofList} is not allowed"
          (some ".Wrela 2.0 source files must be pure 7-bit ASCII")
      else if isAlphaB b || b == 95 then
        let taken := (b :: bs).takeWhile isWordB
        let rest := (b :: bs).drop taken.length
        .ok (.ident (identOfBytes taken), rest)
      else if isDigitB b then
        if b == 48 && bs.take 1 == [120] then
          let taken := (bs.drop 1).takeWhile isHexDigitOrSep
          let digs := taken.filter (fun x => x != 95)
          if digs.isEmpty then
            CheckM.fail "E1001" { byteStart := pos, byteEnd := pos + 2 }
              "hexadecimal literal `0x` requires at least one hex digit"
          else
            let vals := digs.map (fun x => (hexValB x).getD 0)
            .ok (.num (digitsValue 16 vals), (bs.drop 1).drop taken.length)
        else if b == 48 && bs.take 1 == [98] then
          let taken := (bs.drop 1).takeWhile isBinDigitOrSep
          let digs := taken.filter (fun x => x != 95)
          if digs.isEmpty then
            CheckM.fail "E1001" { byteStart := pos, byteEnd := pos + 2 }
              "binary literal `0b` requires at least one binary digit"
          else
            let vals := digs.map (fun x => (binValB x).getD 0)
            .ok (.num (digitsValue 2 vals), (bs.drop 1).drop taken.length)
        else
          let taken := (b :: bs).takeWhile isDecDigitOrSep
          let digs := taken.filter (fun x => x != 95)
          let vals := digs.map (fun x => x.toNat - 48)
          .ok (.num (digitsValue 10 vals), (b :: bs).drop taken.length)
      else if b == 34 then
        let taken := bs.takeWhile isDeclStrB
        match bs.drop taken.length with
        | 34 :: rest => .ok (.str (identOfBytes taken), rest)
        | _ =>
            CheckM.fail "E1003" { byteStart := pos, byteEnd := pos + 1 + taken.length }
              "unclosed string literal"
              (some "terminate the string literal with a closing `\"` on the same line")
      else
        scanDeclPunct pos (b :: bs) := rfl

private theorem declSpanLexListF_cons (fuel pos : Nat) (b : UInt8) (bs : List UInt8) :
    declSpanLexListF (fuel + 1) pos (b :: bs) =
      if isWsB b then
        declSpanLexListF fuel (pos + 1) bs
      else if b == 47 then
        match bs with
        | 47 :: rest => declSpanSkipLineCommentF fuel (pos + 2) rest
        | 42 :: rest => declSpanSkipBlockCommentF fuel pos (pos + 2) rest
        | _ =>
            match scanDeclToken pos (b :: bs) with
            | .ok (t, rest) =>
                let consumed := (b :: bs).length - rest.length
                let tok : Spanned DeclToken := { val := t, span := { byteStart := pos, byteEnd := pos + consumed } }
                (tok :: ·) <$> declSpanLexListF fuel (pos + consumed) rest
            | .error d => .error d
      else
        match scanDeclToken pos (b :: bs) with
        | .ok (t, rest) =>
            let consumed := (b :: bs).length - rest.length
            let tok : Spanned DeclToken := { val := t, span := { byteStart := pos, byteEnd := pos + consumed } }
            (tok :: ·) <$> declSpanLexListF fuel (pos + consumed) rest
        | .error d => .error d := by
  conv => lhs; unfold declSpanLexListF
  simp only [scanTokenWith_eq]

private theorem scanDeclToken_punct_of_byte (pos : Nat) (b0 : UInt8) (bs : List UInt8)
    (h1 : b0.toNat < 128) (h2 : (isAlphaB b0 || b0 == 95) = false)
    (h3 : isDigitB b0 = false) (h4 : (b0 == 34) = false) :
    scanDeclToken pos (b0 :: bs) = scanDeclPunct pos (b0 :: bs) := by
  rw [scanDeclToken_cons]
  have h1' : ¬ b0.toNat ≥ 128 := by omega
  simp only [h1', h2, h3, h4, Bool.false_eq_true, ↓reduceIte]

private theorem scanDeclToken_variant (t : DeclToken) (s pos : Nat) (rest : List UInt8)
    (hv : validDeclToken t = true)
    (hsafe : ∀ b bs', rest = b :: bs' → declElideSafe t s b = true) :
    scanDeclToken pos (declVariantBytes t s ++ rest) = .ok (t, rest) := by
  cases t with
  | ident str =>
      simp only [validDeclToken, validDeclIdent, Bool.and_eq_true, Bool.not_eq_true'] at hv
      cases hcs : str.toList with
      | nil => rw [hcs] at hv; simp at hv
      | cons c cs =>
          rw [hcs] at hv
          obtain ⟨⟨⟨_, hallW⟩, hallA⟩, hfirst⟩ := hv
          simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at hallW hallA
          have hlt128 : (UInt8.ofNat c.toNat).toNat < 128 := by
            rw [uint8_ofNat_toNat (by omega)]; omega
          simp only [declVariantBytes, declTokenBytes, hcs, List.map_cons, List.cons_append, scanDeclToken_cons]
          have hnotge : ¬ (UInt8.ofNat c.toNat).toNat ≥ 128 := by omega
          simp only [hnotge, ↓reduceIte, hfirst]
          have hallAll : (List.map (fun c : Char => UInt8.ofNat c.toNat) (c :: cs)).all isWordB = true := by
            simp only [List.all_cons, List.all_map, Bool.and_eq_true]
            exact ⟨hallW.1, hallW.2⟩
          have hhead : ∀ y ys', rest = y :: ys' → isWordB y = false := by
            intro y ys' hrest
            have hs := hsafe y ys' hrest
            simp only [declElideSafe, Bool.not_eq_true'] at hs
            exact hs
          have htake : (UInt8.ofNat c.toNat :: (cs.map (fun c => UInt8.ofNat c.toNat) ++ rest)).takeWhile isWordB =
              List.map (fun c => UInt8.ofNat c.toNat) (c :: cs) := by
            simpa only [List.map_cons, List.cons_append] using takeWhile_append_of_all isWordB _ rest hallAll hhead
          rw [htake]
          have hdrop : (UInt8.ofNat c.toNat :: (cs.map (fun c => UInt8.ofNat c.toNat) ++ rest)).drop
              (List.map (fun c => UInt8.ofNat c.toNat) (c :: cs)).length = rest := by
            simpa only [List.map_cons, List.cons_append] using drop_append_length (List.map (fun c => UInt8.ofNat c.toNat) (c :: cs)) rest
          rw [hdrop]
          have hid : identOfBytes (List.map (fun c => UInt8.ofNat c.toNat) (c :: cs)) = str := by
            have := identOfBytes_map_toList str (by rw [hcs]; simp [hallA.1, hallA.2])
            rw [hcs] at this; exact this
          rw [hid]
  | num n =>
      simp only [declVariantBytes]
      by_cases hm0 : (s % 3 == 0) = true
      · simp only [hm0, ↓reduceIte]
        have hne := genDigits_nonempty 10 n
        have hlt := genDigits_lt 10 n (by omega)
        have hval := digitsValue_genDigits 10 n (by omega)
        cases hg : genDigits 10 n with
        | nil => exact absurd hg hne
        | cons d ds =>
            have hd_lt : d < 10 := hlt d (by rw [hg]; simp)
            have hds_lt : ∀ x ∈ ds, x < 10 := fun x hx => hlt x (by rw [hg]; simp [hx])
            simp only [decBytes, hg, List.map_cons, List.cons_append, scanDeclToken_cons]
            have hb_nat : (UInt8.ofNat (48 + d)).toNat = 48 + d := uint8_ofNat_toNat (by omega)
            have hnot128 : ¬ (UInt8.ofNat (48 + d)).toNat ≥ 128 := by omega
            have hnotAlpha : (isAlphaB (UInt8.ofNat (48 + d)) || UInt8.ofNat (48 + d) == 95) = false :=
              isAlphaB_or_95_false_of_digit (by omega) (by omega)
            have hdig : isDigitB (UInt8.ofNat (48 + d)) = true := by
              simp [isDigitB]; omega
            have hnotHex : (UInt8.ofNat (48 + d) == 48 && (ds.map (fun d => UInt8.ofNat (48 + d)) ++ rest).take 1 == [120]) = false := by
              cases ds with
              | nil =>
                  cases rest with
                  | nil => simp
                  | cons b bs' =>
                      have hs := hsafe b bs' rfl
                      simp only [declElideSafe, hm0, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hs
                      simp [hs.1.2]
              | cons d2 ds2 =>
                  have hd2 : d2 < 10 := hds_lt d2 (by simp)
                  have hne : UInt8.ofNat (48 + d2) ≠ 120 := uint8_ne_of_toNat (by
                    rw [uint8_ofNat_toNat (by omega)]; change 48 + d2 ≠ 120; omega)
                  have htake1 : ((List.map (fun d => UInt8.ofNat (48 + d)) (d2 :: ds2) ++ rest).take 1 == [120]) = false := by
                    simp only [List.map_cons, List.cons_append, List.take_succ_cons, List.take_zero, beq_eq_false_iff_ne]
                    intro heq; injection heq with h; exact hne h
                  rw [htake1, Bool.and_false]
            have hnotBin : (UInt8.ofNat (48 + d) == 48 && (ds.map (fun d => UInt8.ofNat (48 + d)) ++ rest).take 1 == [98]) = false := by
              cases ds with
              | nil =>
                  cases rest with
                  | nil => simp
                  | cons b bs' =>
                      have hs := hsafe b bs' rfl
                      simp only [declElideSafe, hm0, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hs
                      simp [hs.2]
              | cons d2 ds2 =>
                  have hd2 : d2 < 10 := hds_lt d2 (by simp)
                  have hne : UInt8.ofNat (48 + d2) ≠ 98 := uint8_ne_of_toNat (by
                    rw [uint8_ofNat_toNat (by omega)]; change 48 + d2 ≠ 98; omega)
                  have htake1 : ((List.map (fun d => UInt8.ofNat (48 + d)) (d2 :: ds2) ++ rest).take 1 == [98]) = false := by
                    simp only [List.map_cons, List.cons_append, List.take_succ_cons, List.take_zero, beq_eq_false_iff_ne]
                    intro heq; injection heq with h; exact hne h
                  rw [htake1, Bool.and_false]
            simp only [hnot128, hnotAlpha, hdig, hnotHex, hnotBin, Bool.false_eq_true, ↓reduceIte]
            have hallDec : ((d :: ds).map (fun x => UInt8.ofNat (48 + x))).all isDecDigitOrSep = true := by
              rw [List.all_eq_true]
              intro b hb
              simp only [List.mem_map] at hb
              obtain ⟨x, hx, rfl⟩ := hb
              have hxl : x < 10 := by
                simp only [List.mem_cons] at hx
                rcases hx with rfl | hx'; exact hd_lt; exact hds_lt x hx'
              have : (UInt8.ofNat (48 + x)).toNat = 48 + x := by
                simp [UInt8.toNat_ofNat, Nat.mod_eq_of_lt (by omega : 48 + x < 256)]
              simp [isDecDigitOrSep, isDigitB]; omega
            have hhead : ∀ b bs', rest = b :: bs' → isDecDigitOrSep b = false := by
              intro b bs' hrest
              have hs := hsafe b bs' hrest
              simp only [declElideSafe, hm0, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hs
              exact hs.1.1
            have htake : (UInt8.ofNat (48 + d) :: (ds.map (fun d => UInt8.ofNat (48 + d)) ++ rest)).takeWhile isDecDigitOrSep =
                (d :: ds).map (fun x => UInt8.ofNat (48 + x)) := by
              simpa only [List.map_cons, List.cons_append] using takeWhile_append_of_all isDecDigitOrSep _ rest hallDec hhead
            rw [htake]
            have hdrop : (UInt8.ofNat (48 + d) :: (ds.map (fun d => UInt8.ofNat (48 + d)) ++ rest)).drop
                ((d :: ds).map (fun x => UInt8.ofNat (48 + x))).length = rest := by
              simpa only [List.map_cons, List.cons_append] using drop_append_length ((d :: ds).map (fun x => UInt8.ofNat (48 + x))) rest
            rw [hdrop]
            have hfilt : ((d :: ds).map (fun x => UInt8.ofNat (48 + x))).filter (fun x => x != 95) =
                (d :: ds).map (fun x => UInt8.ofNat (48 + x)) := by
              rw [List.filter_eq_self]
              intro b hb
              simp only [List.mem_map] at hb
              obtain ⟨x, hx, rfl⟩ := hb
              have hxl : x < 10 := by
                simp only [List.mem_cons] at hx
                rcases hx with rfl | hx'; exact hd_lt; exact hds_lt x hx'
              exact bne_iff_ne.mpr (uint8_ne_of_toNat (by
                rw [uint8_ofNat_toNat (by omega)]; change 48 + x ≠ 95; omega))
            rw [hfilt]
            have hvals : ((d :: ds).map (fun x => UInt8.ofNat (48 + x))).map (fun x => x.toNat - 48) = d :: ds := by
              rw [List.map_map]
              have : ∀ x ∈ d :: ds, ((fun x : UInt8 => x.toNat - 48) ∘ (fun x => UInt8.ofNat (48 + x))) x = x := by
                intro x hx
                have hxl : x < 10 := by
                  simp only [List.mem_cons] at hx
                  rcases hx with rfl | hx'; exact hd_lt; exact hds_lt x hx'
                rw [Function.comp_apply, uint8_ofNat_toNat (by omega)]; omega
              exact list_map_id_mem _ _ this
            rw [hvals, ← hg, hval]
      · simp only [hm0, Bool.false_eq_true, ↓reduceIte]
        by_cases hm1 : (s % 3 == 1) = true
        · simp only [hm1, ↓reduceIte]
          have hne := genDigits_nonempty 16 n
          have hlt := genDigits_lt 16 n (by omega)
          have hval := digitsValue_genDigits 16 n (by omega)
          simp only [hexBytes, List.cons_append, List.nil_append]
          rw [scanDeclToken_cons]
          have h1 : ¬ ((48 : UInt8).toNat ≥ 128) := by decide
          have h2 : (isAlphaB 48 || (48 : UInt8) == 95) = false := by decide
          have h3 : isDigitB 48 = true := by decide
          have h4 : ((48 : UInt8) == 48 && ((120 : UInt8) :: ((genDigits 16 n).map hexDigitByte ++ rest)).take 1 == [120]) = true := by
            simp [List.take]
          simp only [h1, h2, h3, h4, Bool.false_eq_true, ↓reduceIte, List.drop_succ_cons, List.drop_zero]
          have hallHex : ((genDigits 16 n).map hexDigitByte).all isHexDigitOrSep = true := by
            rw [List.all_eq_true]
            intro b hb
            simp only [List.mem_map] at hb
            obtain ⟨x, hx, rfl⟩ := hb
            have hxl : x < 16 := hlt x hx
            simp only [isHexDigitOrSep, hexDigitByte, hexValB]
            split
            · have htn : (UInt8.ofNat (48 + x)).toNat = 48 + x := uint8_ofNat_toNat (by omega)
              rw [htn]; simp [show 48 ≤ 48 + x ∧ 48 + x ≤ 57 by omega]
            · have htn : (UInt8.ofNat (87 + x)).toNat = 87 + x := uint8_ofNat_toNat (by omega)
              rw [htn]
              have hnot1 : ¬ (48 ≤ 87 + x ∧ 87 + x ≤ 57) := by omega
              have hnot2 : ¬ (65 ≤ 87 + x ∧ 87 + x ≤ 70) := by omega
              have hok3 : 97 ≤ 87 + x ∧ 87 + x ≤ 102 := by omega
              simp [hnot1, hnot2, hok3]
          have hhead : ∀ b bs', rest = b :: bs' → isHexDigitOrSep b = false := by
            intro b bs' hrest
            have hs := hsafe b bs' hrest
            simp only [declElideSafe, hm0, hm1, Bool.false_eq_true, ↓reduceIte, Bool.not_eq_true'] at hs
            exact hs
          have htake := takeWhile_append_of_all isHexDigitOrSep ((genDigits 16 n).map hexDigitByte) rest hallHex hhead
          rw [htake, drop_append_length]
          have hfilt : ((genDigits 16 n).map hexDigitByte).filter (fun x => x != 95) =
              (genDigits 16 n).map hexDigitByte := by
            rw [List.filter_eq_self]
            intro b hb
            simp only [List.mem_map] at hb
            obtain ⟨x, hx, rfl⟩ := hb
            have hxl : x < 16 := hlt x hx
            simp only [hexDigitByte, bne_iff_ne]
            split
            · exact uint8_ne_of_toNat (by rw [uint8_ofNat_toNat (by omega)]; change 48 + x ≠ 95; omega)
            · exact uint8_ne_of_toNat (by rw [uint8_ofNat_toNat (by omega)]; change 87 + x ≠ 95; omega)
          rw [hfilt]
          have hneMap : ((genDigits 16 n).map hexDigitByte).isEmpty = false := by
            cases hg : genDigits 16 n with
            | nil => exact absurd hg hne
            | cons _ _ => rfl
          simp only [hneMap, Bool.false_eq_true, ↓reduceIte]
          have hvals : ((genDigits 16 n).map hexDigitByte).map (fun x => (hexValB x).getD 0) = genDigits 16 n := by
            rw [List.map_map]
            have : ∀ x ∈ genDigits 16 n, ((fun b => (hexValB b).getD 0) ∘ hexDigitByte) x = x := by
              intro x hx
              have hxl : x < 16 := hlt x hx
              simp only [Function.comp_apply, hexDigitByte, hexValB]
              split
              · have htn : (UInt8.ofNat (48 + x)).toNat = 48 + x := uint8_ofNat_toNat (by omega)
                rw [htn]; simp [show 48 ≤ 48 + x ∧ 48 + x ≤ 57 by omega]
              · have htn : (UInt8.ofNat (87 + x)).toNat = 87 + x := uint8_ofNat_toNat (by omega)
                rw [htn]
                have hnot1 : ¬ (48 ≤ 87 + x ∧ 87 + x ≤ 57) := by omega
                have hnot2 : ¬ (65 ≤ 87 + x ∧ 87 + x ≤ 70) := by omega
                have hok3 : 97 ≤ 87 + x ∧ 87 + x ≤ 102 := by omega
                simp [hnot1, hnot2, hok3]
            exact list_map_id_mem _ _ this
          rw [hvals, hval]
        · simp only [hm1, Bool.false_eq_true, ↓reduceIte]
          have hne := genDigits_nonempty 2 n
          have hlt := genDigits_lt 2 n (by omega)
          have hval := digitsValue_genDigits 2 n (by omega)
          simp only [binBytes, List.cons_append, List.nil_append]
          rw [scanDeclToken_cons]
          have h1 : ¬ ((48 : UInt8).toNat ≥ 128) := by decide
          have h2 : (isAlphaB 48 || (48 : UInt8) == 95) = false := by decide
          have h3 : isDigitB 48 = true := by decide
          have h4 : ((48 : UInt8) == 48 && ((98 : UInt8) :: ((genDigits 2 n).map (fun d => UInt8.ofNat (48 + d)) ++ rest)).take 1 == [120]) = false := by
            simp [List.take]
          have h5 : ((48 : UInt8) == 48 && ((98 : UInt8) :: ((genDigits 2 n).map (fun d => UInt8.ofNat (48 + d)) ++ rest)).take 1 == [98]) = true := by
            simp [List.take]
          simp only [h1, h2, h3, h4, h5, Bool.false_eq_true, ↓reduceIte, List.drop_succ_cons, List.drop_zero]
          have hallBin : ((genDigits 2 n).map (fun d => UInt8.ofNat (48 + d))).all isBinDigitOrSep = true := by
            rw [List.all_eq_true]
            intro b hb
            simp only [List.mem_map] at hb
            obtain ⟨x, hx, rfl⟩ := hb
            have hxl : x < 2 := hlt x hx
            have : x = 0 ∨ x = 1 := by omega
            rcases this with rfl | rfl <;> decide
          have hhead : ∀ b bs', rest = b :: bs' → isBinDigitOrSep b = false := by
            intro b bs' hrest
            have hs := hsafe b bs' hrest
            simp only [declElideSafe, hm0, hm1, Bool.false_eq_true, ↓reduceIte, Bool.not_eq_true'] at hs
            exact hs
          have htake := takeWhile_append_of_all isBinDigitOrSep ((genDigits 2 n).map (fun d => UInt8.ofNat (48 + d))) rest hallBin hhead
          rw [htake, drop_append_length]
          have hfilt : ((genDigits 2 n).map (fun d => UInt8.ofNat (48 + d))).filter (fun x => x != 95) =
              (genDigits 2 n).map (fun d => UInt8.ofNat (48 + d)) := by
            rw [List.filter_eq_self]
            intro b hb
            simp only [List.mem_map] at hb
            obtain ⟨x, hx, rfl⟩ := hb
            have hxl : x < 2 := hlt x hx
            have : x = 0 ∨ x = 1 := by omega
            rcases this with rfl | rfl <;> decide
          rw [hfilt]
          have hneMap : ((genDigits 2 n).map (fun d => UInt8.ofNat (48 + d))).isEmpty = false := by
            cases hg : genDigits 2 n with
            | nil => exact absurd hg hne
            | cons _ _ => rfl
          simp only [hneMap, Bool.false_eq_true, ↓reduceIte]
          have hvals : ((genDigits 2 n).map (fun d => UInt8.ofNat (48 + d))).map (fun x => (binValB x).getD 0) = genDigits 2 n := by
            rw [List.map_map]
            have : ∀ x ∈ genDigits 2 n, ((fun b => (binValB b).getD 0) ∘ (fun d => UInt8.ofNat (48 + d))) x = x := by
              intro x hx
              have hxl : x < 2 := hlt x hx
              have : x = 0 ∨ x = 1 := by omega
              rcases this with rfl | rfl <;> decide
            exact list_map_id_mem _ _ this
          rw [hvals, hval]
  | str str =>
      simp only [validDeclToken, validDeclStr] at hv
      simp only [declVariantBytes, declTokenBytes, List.cons_append, List.nil_append,
        List.append_assoc, scanDeclToken_cons]
      have h1 : ¬ ((34 : UInt8).toNat ≥ 128) := by decide
      have h2 : (isAlphaB 34 || (34 : UInt8) == 95) = false := by decide
      have h3 : isDigitB 34 = false := by decide
      have h4 : ((34 : UInt8) == 34) = true := rfl
      simp only [h1, h2, h3, h4, Bool.false_eq_true, ↓reduceIte]
      have hallStr : (str.toList.map (fun c => UInt8.ofNat c.toNat)).all isDeclStrB = true := by
        rw [List.all_eq_true]
        intro b hb
        simp only [List.mem_map] at hb
        obtain ⟨c, hc, rfl⟩ := hb
        rw [List.all_eq_true] at hv
        exact (Bool.and_eq_true _ _ |>.mp (hv c hc)).2
      have hhead : ∀ y ys', (34 : UInt8) :: rest = y :: ys' → isDeclStrB y = false := by
        intro y ys' h; injection h with hy _; subst hy; decide
      have htake := takeWhile_append_of_all isDeclStrB (str.toList.map (fun c => UInt8.ofNat c.toNat)) (34 :: rest) hallStr hhead
      rw [htake, drop_append_length]
      have hascii : str.toList.all (fun c => c.toNat < 128) = true := by
        rw [List.all_eq_true] at hv ⊢
        intro c hc
        exact (Bool.and_eq_true _ _ |>.mp (hv c hc)).1
      rw [identOfBytes_map_toList str hascii]
      rfl
  | lbrace | rbrace | lparen | rparen | lbracket | rbracket
  | semi | comma | colon
  | arrow | fatArrow | plusEq | caretEq | plusPipe | minusPipe | starPipe
  | percent | backslash | eqeq | neq | le | ge | shl | shr
  | andand | oror | tilde | dotdot | «at» | slash =>
      rfl
  | assign | plus | minus | star | lt | gt | bang | amp | pipe | caret | dot =>
      cases rest with
      | nil => rfl
      | cons b bs' =>
          have hs := hsafe b bs' rfl
          simp only [declElideSafe, Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hs
          simp only [declVariantBytes, declTokenBytes, List.cons_append, List.nil_append]
          rw [scanDeclToken_punct_of_byte _ _ _ (by decide) (by decide) (by decide) (by decide)]
          simp only [scanDeclPunct,scanPunctWith]
          split <;> first
            | rfl
            | (rename_i heq; injection heq with hb _; exact absurd hb hs.1)
            | (rename_i heq; injection heq with hb _; exact absurd hb hs.2)
            | (rename_i heq; injection heq with hb _; exact absurd hb hs)

private theorem declElideSafe_ws (t : DeclToken) (s : Nat) (b : UInt8) (hws : isWsB b = true) :
    declElideSafe t s b = true := by
  have hb : b = 32 ∨ b = 9 ∨ b = 10 ∨ b = 13 := by
    simp only [isWsB, Bool.or_eq_true, beq_iff_eq] at hws
    rcases hws with ((h | h) | h) | h <;> simp [h]
  rcases hb with rfl | rfl | rfl | rfl <;>
    (cases t
     case num _ =>
       simp only [declElideSafe]
       split
       · decide
       · split <;> decide
     all_goals rfl)

private theorem declElideSafe_slash (t : DeclToken) (s : Nat) (ht : t ≠ .slash) :
    declElideSafe t s 47 = true := by
  cases t
  case slash => exact absurd rfl ht
  case num _ =>
      simp only [declElideSafe]
      split
      · decide
      · split <;> decide
  all_goals rfl

private theorem declVariantBytes_head_not_ws (t : DeclToken) (s : Nat) (b0 : UInt8) (bs0 : List UInt8)
    (hv : validDeclToken t = true) (hvb : declVariantBytes t s = b0 :: bs0) :
    isWsB b0 = false := by
  cases t
  case ident str =>
      simp only [validDeclToken, validDeclIdent, Bool.and_eq_true] at hv
      cases hcs : str.toList with
      | nil => rw [hcs] at hv; simp at hv
      | cons c cs =>
          simp only [declVariantBytes, declTokenBytes, hcs, List.map_cons] at hvb
          injection hvb with hb0 _
          subst hb0
          rw [hcs] at hv
          have hf := hv.2
          simp only [isAlphaB, Bool.or_eq_true, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hf
          apply isWsB_false_of_ge48
          rcases hf with (⟨h1, _⟩ | ⟨h1, _⟩) | h95
          · omega
          · omega
          · rw [h95]; decide
  case num n =>
      simp only [declVariantBytes] at hvb
      split at hvb
      · have hlt := genDigits_lt 10 n (by omega)
        cases hg : genDigits 10 n with
        | nil => exact absurd hg (genDigits_nonempty 10 n)
        | cons d ds =>
            have hd : d < 10 := hlt d (by rw [hg]; simp)
            simp only [decBytes, hg, List.map_cons] at hvb
            injection hvb with hb0 _
            subst hb0
            apply isWsB_false_of_ge48
            rw [uint8_ofNat_toNat (by omega)]; omega
      · split at hvb
        · simp only [hexBytes, List.cons_append] at hvb
          injection hvb with hb0 _
          subst hb0; decide
        · simp only [binBytes, List.cons_append] at hvb
          injection hvb with hb0 _
          subst hb0; decide
  all_goals
    simp only [declVariantBytes, declTokenBytes] at hvb
    injection hvb with hb0 _
    subst hb0
    decide

private theorem declVariantBytes_head_slash (t : DeclToken) (s : Nat) (bs0 : List UInt8)
    (hv : validDeclToken t = true) (hvb : declVariantBytes t s = 47 :: bs0) :
    t = .slash ∧ bs0 = [] := by
  cases t
  case slash =>
      simp only [declVariantBytes, declTokenBytes] at hvb
      injection hvb with _ hnil; exact ⟨rfl, hnil.symm⟩
  case ident str =>
      simp only [validDeclToken, validDeclIdent, Bool.and_eq_true] at hv
      cases hcs : str.toList with
      | nil => rw [hcs] at hv; simp at hv
      | cons c cs =>
          simp only [declVariantBytes, declTokenBytes, hcs, List.map_cons] at hvb
          injection hvb with hb0 _
          rw [hcs] at hv
          have hf := hv.2
          simp only [hb0] at hf
          simp [isAlphaB] at hf
  case num n =>
      simp only [declVariantBytes] at hvb
      split at hvb
      · have hlt := genDigits_lt 10 n (by omega)
        cases hg : genDigits 10 n with
        | nil => exact absurd hg (genDigits_nonempty 10 n)
        | cons d ds =>
            have hd : d < 10 := hlt d (by rw [hg]; simp)
            simp only [decBytes, hg, List.map_cons] at hvb
            injection hvb with hb0 _
            have hEq := congrArg UInt8.toNat hb0
            rw [uint8_ofNat_toNat (by omega)] at hEq
            change 48 + d = 47 at hEq; omega
      · split at hvb
        · simp only [hexBytes, List.cons_append] at hvb
          injection hvb with hb0 _; cases hb0
        · simp only [binBytes, List.cons_append] at hvb
          injection hvb with hb0 _; cases hb0
  all_goals
    simp only [declVariantBytes, declTokenBytes] at hvb
    injection hvb with hb0 _
    cases hb0

private theorem declSpanLex_step_token (fuel pos : Nat) (t : DeclToken) (s : Nat) (rest : List UInt8)
    (hv : validDeclToken t = true)
    (hsafe : ∀ b bs', rest = b :: bs' → declElideSafe t s b = true)
    (hslash : t = .slash → ∀ b bs', rest = b :: bs' → b ≠ 47 ∧ b ≠ 42)
    (hfuel : (declVariantBytes t s ++ rest).length ≤ fuel) :
    (declSpanLexListF fuel pos (declVariantBytes t s ++ rest)).toOption.map stripTokenSpans =
      ((declSpanLexListF (fuel - 1) (pos + (declVariantBytes t s).length) rest).toOption.map stripTokenSpans).map (t :: ·) := by
  have hne := declVariantBytes_nonempty t s hv
  cases hvb : declVariantBytes t s with
  | nil => exact absurd hvb hne
  | cons b0 bs0 =>
      have hfl : ∃ f, fuel = f + 1 := by
        cases fuel with
        | zero => rw [hvb] at hfuel; simp at hfuel
        | succ f => exact ⟨f, rfl⟩
      obtain ⟨f, rfl⟩ := hfl
      have hscan := scanDeclToken_variant t s pos rest hv hsafe
      rw [hvb, List.cons_append] at hscan
      have hnotWs := declVariantBytes_head_not_ws t s b0 bs0 hv hvb
      have hlen_sub : (b0 :: (bs0 ++ rest)).length - rest.length = (b0 :: bs0).length := by
        simp; omega
      simp only [List.cons_append]
      rw [declSpanLexListF_cons]
      simp only [hnotWs, Bool.false_eq_true, ↓reduceIte]
      by_cases h47 : (b0 == 47) = true
      · have hb47 : b0 = 47 := beq_iff_eq.mp h47
        subst hb47
        obtain ⟨rfl, rfl⟩ := declVariantBytes_head_slash t s bs0 hv hvb
        have hns := hslash rfl
        have h47eq : ((47 : UInt8) == 47) = true := rfl
        simp only [List.nil_append] at hscan hlen_sub
        simp only [List.nil_append, h47eq, ↓reduceIte]
        cases rest with
        | nil =>
            simp only [hscan, Nat.add_sub_cancel, List.length_singleton]
            cases declSpanLexListF f (pos + 1) [] <;>
              simp [Functor.map, Except.map, CheckM.toOption, stripTokenSpans]
        | cons b2 rest2 =>
            have ⟨hne47, hne42⟩ := hns b2 rest2 rfl
            have hbranch : (match b2 :: rest2 with
              | 47 :: rest => declSpanSkipLineCommentF f (pos + 2) rest
              | 42 :: rest => declSpanSkipBlockCommentF f pos (pos + 2) rest
              | _ =>
                  match scanDeclToken pos (47 :: b2 :: rest2) with
                  | .ok (t, rest) =>
                      let consumed := (47 :: b2 :: rest2).length - rest.length
                      let tok : Spanned DeclToken := { val := t, span := { byteStart := pos, byteEnd := pos + consumed } }
                      (tok :: ·) <$> declSpanLexListF f (pos + consumed) rest
                  | .error d => .error d) =
              (match scanDeclToken pos (47 :: b2 :: rest2) with
              | .ok (t, rest) =>
                  let consumed := (47 :: b2 :: rest2).length - rest.length
                  let tok : Spanned DeclToken := { val := t, span := { byteStart := pos, byteEnd := pos + consumed } }
                  (tok :: ·) <$> declSpanLexListF f (pos + consumed) rest
              | .error d => .error d) := by
              split
              · rename_i heq; injection heq with hb _; exact absurd hb hne47
              · rename_i heq; injection heq with hb _; exact absurd hb hne42
              · rfl
            rw [hbranch, hscan]
            dsimp only
            rw [hlen_sub]
            simp only [Nat.add_sub_cancel, List.length_singleton]
            cases declSpanLexListF f (pos + 1) (b2 :: rest2) <;>
              simp [Functor.map, Except.map, CheckM.toOption, stripTokenSpans]
      · simp only [h47, Bool.false_eq_true, ↓reduceIte, hscan, hlen_sub, Nat.add_sub_cancel]
        cases declSpanLexListF f (pos + (b0 :: bs0).length) rest <;>
          simp [Functor.map, Except.map, CheckM.toOption, stripTokenSpans]

private theorem lex_ws_step (b : UInt8) (hb : isWsB b = true) (f p : Nat) (xs : List UInt8) :
    declSpanLexListF (f + 1) p (b :: xs) = declSpanLexListF f (p + 1) xs := by
  rw [declSpanLexListF_cons]
  simp only [hb, ↓reduceIte]

private theorem lex_line_comment_x (f p : Nat) (xs : List UInt8) :
    declSpanLexListF (f + 3) p (47 :: 47 :: 120 :: 10 :: xs) = declSpanLexListF f (p + 4) xs := by
  rw [declSpanLexListF]
  have h1 : isWsB 47 = false := by decide
  have h2 : ((47 : UInt8) == 47) = true := rfl
  simp only [h1, h2, Bool.false_eq_true, ↓reduceIte]
  rw [declSpanSkipLineCommentF]
  have h3 : ¬ ((120 : UInt8).toNat ≥ 128) := by decide
  have h4 : ((120 : UInt8) == 10) = false := by decide
  simp only [h3, h4, Bool.false_eq_true, ↓reduceIte]
  rw [declSpanSkipLineCommentF]
  have h5 : ¬ ((10 : UInt8).toNat ≥ 128) := by decide
  have h6 : ((10 : UInt8) == 10) = true := rfl
  simp only [h5, h6, ↓reduceIte]

private theorem lex_line_comment_w (f p : Nat) (xs : List UInt8) :
    declSpanLexListF (f + 3) p (47 :: 47 :: 119 :: 10 :: xs) = declSpanLexListF f (p + 4) xs := by
  rw [declSpanLexListF]
  have h1 : isWsB 47 = false := by decide
  have h2 : ((47 : UInt8) == 47) = true := rfl
  simp only [h1, h2, Bool.false_eq_true, ↓reduceIte]
  rw [declSpanSkipLineCommentF]
  have h3 : ¬ ((119 : UInt8).toNat ≥ 128) := by decide
  have h4 : ((119 : UInt8) == 10) = false := by decide
  simp only [h3, h4, Bool.false_eq_true, ↓reduceIte]
  rw [declSpanSkipLineCommentF]
  have h5 : ¬ ((10 : UInt8).toNat ≥ 128) := by decide
  have h6 : ((10 : UInt8) == 10) = true := rfl
  simp only [h5, h6, ↓reduceIte]

private theorem lex_block_comment_x (f p : Nat) (xs : List UInt8) :
    declSpanLexListF (f + 3) p (47 :: 42 :: 120 :: 42 :: 47 :: xs) = declSpanLexListF f (p + 5) xs := by
  rw [declSpanLexListF]
  have h1 : isWsB 47 = false := by decide
  have h2 : ((47 : UInt8) == 47) = true := rfl
  simp only [h1, h2, Bool.false_eq_true, ↓reduceIte]
  rw [declSpanSkipBlockCommentF]
  have h3 : ¬ ((120 : UInt8).toNat ≥ 128) := by decide
  have h4 : ((120 : UInt8) == 42 && (42 : UInt8) == 47) = false := by decide
  simp only [h3, h4, Bool.false_eq_true, ↓reduceIte]
  rw [declSpanSkipBlockCommentF]
  have h5 : ¬ ((42 : UInt8).toNat ≥ 128) := by decide
  have h6 : ((42 : UInt8) == 42 && (47 : UInt8) == 47) = true := by decide
  simp only [h5, h6, ↓reduceIte]

private theorem declSpanLex_trailing (fuel pos seed : Nat)
    (hfuel : (if seed % 2 == 0 then ([13, 10] : List UInt8) else [32, 47, 42, 42, 47]).length ≤ fuel) :
    (declSpanLexListF fuel pos (if seed % 2 == 0 then [13, 10] else [32, 47, 42, 42, 47])).toOption.map stripTokenSpans = some [] := by
  cases h2 : (seed % 2 == 0)
  · simp only [h2, Bool.false_eq_true, ↓reduceIte, List.length_cons, List.length_nil] at hfuel ⊢
    obtain ⟨k, rfl⟩ : ∃ k, fuel = k + 4 := ⟨fuel - 4, by omega⟩
    simp [declSpanLexListF, declSpanSkipBlockCommentF, isWsB, CheckM.toOption, stripTokenSpans]
  · simp only [h2, ↓reduceIte, List.length_cons, List.length_nil] at hfuel ⊢
    obtain ⟨k, rfl⟩ : ∃ k, fuel = k + 2 := ⟨fuel - 2, by omega⟩
    simp [declSpanLexListF, isWsB, CheckM.toOption, stripTokenSpans]

private theorem declSpanLex_joinBytesAux : ∀ (ts : List DeclToken) (fuel pos seed : Nat)
    (trailing : List UInt8),
    ts.all validDeclToken = true →
    (∀ b bs', trailing = b :: bs' → isWsB b = true) →
    (declJoinBytesAux ts seed ++ trailing).length ≤ fuel →
    (∀ f p, trailing.length ≤ f → (declSpanLexListF f p trailing).toOption.map stripTokenSpans = some []) →
    (declSpanLexListF fuel pos (declJoinBytesAux ts seed ++ trailing)).toOption.map stripTokenSpans = some ts := by
  intro ts
  induction ts with
  | nil =>
      intro fuel pos seed trailing _ _ hfuel htrail
      simp only [declJoinBytesAux, List.nil_append] at hfuel ⊢
      exact htrail fuel pos hfuel
  | cons t1 rest ih =>
      intro fuel pos seed trailing hall htr_ws hfuel htrail
      simp only [List.all_cons, Bool.and_eq_true] at hall
      cases rest with
      | nil =>
          simp only [declJoinBytesAux] at hfuel ⊢
          have hsafe : ∀ b bs', trailing = b :: bs' → declElideSafe t1 seed b = true :=
            fun b bs' h => declElideSafe_ws t1 seed b (htr_ws b bs' h)
          have hslash : t1 = .slash → ∀ b bs', trailing = b :: bs' → b ≠ 47 ∧ b ≠ 42 := by
            intro _ b bs' h
            have hws := htr_ws b bs' h
            simp only [isWsB, Bool.or_eq_true, beq_iff_eq] at hws
            rcases hws with ((rfl | rfl) | rfl) | rfl <;> decide
          rw [declSpanLex_step_token fuel pos t1 seed trailing hall.1 hsafe hslash hfuel]
          have hlen1 : 1 ≤ (declVariantBytes t1 seed).length := by
            have hne := declVariantBytes_nonempty t1 seed hall.1
            cases hv : declVariantBytes t1 seed with
            | nil => exact absurd hv hne
            | cons _ _ => simp
          have htf : trailing.length ≤ fuel - 1 := by simp [List.length_append] at hfuel; omega
          rw [htrail (fuel - 1) (pos + (declVariantBytes t1 seed).length) htf]
          rfl
      | cons t2 ts2 =>
          simp only [declJoinBytesAux, List.append_assoc] at hfuel ⊢
          let sep := declSepBytes t1 t2 seed (seed + 1) (seed + 7)
          let tail := declJoinBytesAux (t2 :: ts2) (seed + 1) ++ trailing
          have hsafe : ∀ b bs', sep ++ tail = b :: bs' → declElideSafe t1 seed b = true := by
            intro b bs' hEq
            simp only [sep, declSepBytes, List.append_assoc] at hEq
            split at hEq
            · rename_i hel
              simp only [Bool.and_eq_true, Bool.not_eq_true'] at hel
              simp only [List.nil_append] at hEq
              split at hEq
              · rename_i h5
                have htne : t1 ≠ .slash := by
                  intro heq; subst heq; simp [h5] at hel
                split at hEq <;> (injection hEq with hb _; subst hb; exact declElideSafe_slash t1 seed htne)
              · split at hEq
                · injection hEq with hb _; subst hb; exact declElideSafe_ws t1 seed 13 (by decide)
                · split at hEq
                  · injection hEq with hb _; subst hb; exact declElideSafe_ws t1 seed 10 (by decide)
                  · simp only [List.nil_append, tail] at hEq
                    have hv2 : validDeclToken t2 = true := (Bool.and_eq_true _ _ |>.mp hall.2).1
                    have hne2 := declVariantBytes_nonempty t2 (seed + 1) hv2
                    have hel1 := hel.1
                    simp only [declElideOk] at hel1
                    cases hvb2 : declVariantBytes t2 (seed + 1) with
                    | nil => exact absurd hvb2 hne2
                    | cons b2 bs2 =>
                        rw [hvb2] at hel1
                        cases ts2 <;>
                          (simp only [declJoinBytesAux, hvb2, List.cons_append, List.append_assoc] at hEq
                           injection hEq with hb _
                           subst hb; exact hel1)
            · injection hEq with hb _; subst hb; exact declElideSafe_ws t1 seed 32 (by decide)
          have hslash : t1 = .slash → ∀ b bs', sep ++ tail = b :: bs' → b ≠ 47 ∧ b ≠ 42 := by
            intro ht1 b bs' hEq; subst ht1
            simp only [sep, declSepBytes, List.append_assoc] at hEq
            split at hEq
            · rename_i hel
              simp only [Bool.and_eq_true, Bool.not_eq_true', beq_self_eq_true, Bool.true_and] at hel
              simp only [List.nil_append] at hEq
              simp only [hel.2, Bool.false_eq_true, ↓reduceIte] at hEq
              split at hEq
              · injection hEq with hb _; subst hb; decide
              · split at hEq
                · injection hEq with hb _; subst hb; decide
                · simp only [List.nil_append, tail] at hEq
                  have hv2 : validDeclToken t2 = true := (Bool.and_eq_true _ _ |>.mp hall.2).1
                  have hne2 := declVariantBytes_nonempty t2 (seed + 1) hv2
                  have hel1 := hel.1
                  simp only [declElideOk] at hel1
                  cases hvb2 : declVariantBytes t2 (seed + 1) with
                  | nil => exact absurd hvb2 hne2
                  | cons b2 bs2 =>
                      rw [hvb2] at hel1
                      simp only [declElideSafe, Bool.and_eq_true, Bool.not_eq_true', beq_eq_false_iff_ne] at hel1
                      cases ts2 <;>
                        (simp only [declJoinBytesAux, hvb2, List.cons_append, List.append_assoc] at hEq
                         injection hEq with hb _
                         subst hb; exact hel1)
            · injection hEq with hb _; subst hb; decide
          rw [declSpanLex_step_token fuel pos t1 seed (sep ++ tail) hall.1 hsafe hslash hfuel]
          have hlen1 : 1 ≤ (declVariantBytes t1 seed).length := by
            have hne := declVariantBytes_nonempty t1 seed hall.1
            cases hv : declVariantBytes t1 seed with
            | nil => exact absurd hv hne
            | cons _ _ => simp
          have hrem : (sep ++ tail).length ≤ fuel - 1 := by
            have hlenEq : (declVariantBytes t1 seed ++ (sep ++ tail)).length =
                (declVariantBytes t1 seed).length + (sep ++ tail).length := List.length_append
            have hfuel' : (declVariantBytes t1 seed ++ (sep ++ tail)).length ≤ fuel := hfuel
            omega
          have hsep : ∃ f' p', tail.length ≤ f' ∧
              (declSpanLexListF (fuel - 1) (pos + (declVariantBytes t1 seed).length) (sep ++ tail)).toOption.map stripTokenSpans =
              (declSpanLexListF f' p' tail).toOption.map stripTokenSpans := by
            have hstepTail : ∀ (fl p : Nat),
                ((if (seed + 7) % 5 == 0 then
                    if (seed + 7) % 2 == 0 then [47, 42, 120, 42, 47] else [47, 47, 120, 10]
                  else if (seed + 7) % 5 == 1 then [13, 10, 9]
                  else if (seed + 7) % 5 == 2 then [10]
                  else []) ++ tail).length ≤ fl →
                ∃ fl' p', tail.length ≤ fl' ∧
                  (declSpanLexListF fl p ((if (seed + 7) % 5 == 0 then
                      if (seed + 7) % 2 == 0 then [47, 42, 120, 42, 47] else [47, 47, 120, 10]
                    else if (seed + 7) % 5 == 1 then [13, 10, 9]
                    else if (seed + 7) % 5 == 2 then [10]
                    else []) ++ tail)).toOption.map stripTokenSpans =
                  (declSpanLexListF fl' p' tail).toOption.map stripTokenSpans := by
              intro fl p hfl
              cases h50 : ((seed + 7) % 5 == 0)
              · simp only [h50, Bool.false_eq_true, ↓reduceIte] at hfl ⊢
                cases h51 : ((seed + 7) % 5 == 1)
                · simp only [h51, Bool.false_eq_true, ↓reduceIte] at hfl ⊢
                  cases h52 : ((seed + 7) % 5 == 2)
                  · simp only [h52, Bool.false_eq_true, ↓reduceIte, List.nil_append] at hfl ⊢
                    exact ⟨fl, p, hfl, rfl⟩
                  · simp only [h52, ↓reduceIte, List.cons_append, List.nil_append, List.length_cons] at hfl ⊢
                    obtain ⟨k, rfl⟩ : ∃ k, fl = k + 1 := ⟨fl - 1, by omega⟩
                    refine ⟨k, p + 1, by omega, ?_⟩
                    rw [lex_ws_step 10 (by decide)]
                · simp only [h51, ↓reduceIte, List.cons_append, List.nil_append, List.length_cons] at hfl ⊢
                  obtain ⟨k, rfl⟩ : ∃ k, fl = k + 3 := ⟨fl - 3, by omega⟩
                  refine ⟨k, p + 3, by omega, ?_⟩
                  rw [lex_ws_step 13 (by decide), lex_ws_step 10 (by decide), lex_ws_step 9 (by decide)]
              · simp only [h50, ↓reduceIte] at hfl ⊢
                cases h20 : ((seed + 7) % 2 == 0)
                · simp only [h20, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.nil_append, List.length_cons] at hfl ⊢
                  obtain ⟨k, rfl⟩ : ∃ k, fl = k + 3 := ⟨fl - 3, by omega⟩
                  refine ⟨k, p + 4, by omega, ?_⟩
                  rw [lex_line_comment_x]
                · simp only [h20, ↓reduceIte, List.cons_append, List.nil_append, List.length_cons] at hfl ⊢
                  obtain ⟨k, rfl⟩ : ∃ k, fl = k + 3 := ⟨fl - 3, by omega⟩
                  refine ⟨k, p + 5, by omega, ?_⟩
                  rw [lex_block_comment_x]
            simp only [sep, declSepBytes, List.append_assoc] at hrem ⊢
            cases hc : (declElideOk t1 t2 seed (seed + 1) && !(t1 == DeclToken.slash && (seed + 7) % 5 == 0))
            · simp only [hc, Bool.false_eq_true, ↓reduceIte, List.cons_append, List.nil_append, List.length_cons] at hrem ⊢
              obtain ⟨f1, hf1⟩ : ∃ f1, fuel - 1 = f1 + 1 := ⟨fuel - 2, by omega⟩
              rw [hf1, lex_ws_step 32 (by decide)]
              exact hstepTail f1 (pos + (declVariantBytes t1 seed).length + 1) (by omega)
            · simp only [hc, ↓reduceIte, List.nil_append] at hrem ⊢
              exact hstepTail (fuel - 1) (pos + (declVariantBytes t1 seed).length) hrem
          obtain ⟨f', p', hf', heq⟩ := hsep
          rw [heq, ih f' p' (seed + 1) trailing hall.2 htr_ws hf' htrail]
          rfl

/-- Universal hostile-separator round-trip theorem for `declSpanLex`. -/
theorem declSpanLex_joinBytes (ts : List DeclToken) (seed : Nat)
    (hall : ts.all validDeclToken = true) :
    (declSpanLex (ofBytesList (declJoinBytes ts seed))).toOption.map stripTokenSpans = some ts := by
  simp only [declSpanLex, byteList_ofBytesList, declJoinBytes, List.append_assoc]
  let tr : List UInt8 := if seed % 2 == 0 then [13, 10] else [32, 47, 42, 42, 47]
  have htr_ws : ∀ b bs', tr = b :: bs' → isWsB b = true := by
    intro b bs' hEq
    simp only [tr] at hEq
    split at hEq <;> (injection hEq with hb _; subst hb; decide)
  have htrail : ∀ f p, tr.length ≤ f →
      (declSpanLexListF f p tr).toOption.map stripTokenSpans = some [] := by
    intro f p hf; exact declSpanLex_trailing f p seed hf
  cases h3 : (seed % 3 == 0)
  · simp only [Bool.false_eq_true, ↓reduceIte, List.cons_append, List.nil_append, List.length_cons]
    rw [lex_ws_step 32 (by decide), lex_ws_step 9 (by decide)]
    exact declSpanLex_joinBytesAux ts _ 2 seed tr hall htr_ws (Nat.le_refl _) htrail
  · simp only [↓reduceIte, List.cons_append, List.nil_append, List.length_cons]
    rw [lex_line_comment_w]
    exact declSpanLex_joinBytesAux ts _ 4 seed tr hall htr_ws (Nat.le_succ _) htrail

end WrelaLang
