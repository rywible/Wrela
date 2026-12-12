/-
  WrelaSpec.Lex — ASCII-only maximal-munch tokenizer for .Wrela
  surface syntax. Tokens are `ident` (ASCII letters/digits/underscore)
  and `num` (decimal, `0x` hex, `0b` binary), plus fixed punctuation.
  Whitespace (space/tab/CR/LF) and both comment forms are skipped.
  The lexer is fuel-bounded (fuel = input length) so termination is
  structural on the fuel.
-/
import WrelaSpec.Memory

namespace WrelaSpec

inductive Token where
  | ident (s : String)
  | num (n : Nat)
  | lbrace | rbrace | lparen | rparen | lbracket | rbracket
  | semi | comma | colon | arrow | assign
  | plus | minus | star | slash | percent
  | eqeq | neq | lt | gt | le | ge
  | andand | oror | bang | amp | pipe | caret | tilde | dot | at
  | dotdot
  deriving DecidableEq, Repr, Inhabited

def isWs (b : UInt8) : Bool :=
  b == 32 || b == 9 || b == 10 || b == 13

def isAlphaB (b : UInt8) : Bool :=
  (65 ≤ b.toNat && b.toNat ≤ 90) || (97 ≤ b.toNat && b.toNat ≤ 122)

def isDigitB (b : UInt8) : Bool :=
  48 ≤ b.toNat && b.toNat ≤ 57

def isWordB (b : UInt8) : Bool :=
  isAlphaB b || isDigitB b || b == 95

def hexVal (b : UInt8) : Option Nat :=
  if isDigitB b then some (b.toNat - 48)
  else if 97 ≤ b.toNat && b.toNat ≤ 102 then some (b.toNat - 87)
  else if 65 ≤ b.toNat && b.toNat ≤ 70 then some (b.toNat - 55)
  else none

def binVal (b : UInt8) : Option Nat :=
  if b == 48 then some 0 else if b == 49 then some 1 else none

def identOfBytes (bs : List UInt8) : String :=
  String.ofList (bs.map (fun b => Char.ofNat b.toNat))

/-- Interpret a digit list (most significant first) in base `b`. -/
def digitsValue (b : Nat) (ds : List Nat) : Nat :=
  ds.foldl (fun acc d => acc * b + d) 0

/-- Digits of `n` in base `b`, most significant first (for `b < 2`
    the result is `[n]`, a degenerate total definition). -/
def genDigits (b n : Nat) : List Nat :=
  if n < b then [n]
  else if b < 2 then [n]
  else genDigits b (n / b) ++ [n % b]
termination_by n
decreasing_by
  have hpos : 0 < n := by omega
  have hlt : n / b < n := Nat.div_lt_self hpos (by omega)
  omega

theorem digitsValue_append_single (b : Nat) (ds : List Nat) (x : Nat) :
    digitsValue b (ds ++ [x]) = digitsValue b ds * b + x := by
  simp [digitsValue, List.foldl_append]

theorem genDigits_spec : ∀ (k b n : Nat), n ≤ k → 1 < b →
    (∀ d ∈ genDigits b n, d < b) ∧
      digitsValue b (genDigits b n) = n
  | 0, b, n, hn, hb => by
      have hn0 : n = 0 := by omega
      subst hn0
      constructor
      · intro d hd
        have h1 : genDigits b 0 = [0] := by
          rw [genDigits.eq_def]; simp [show (0:Nat) < b by omega]
        rw [h1] at hd
        simp at hd
        omega
      · have h1 : genDigits b 0 = [0] := by rw [genDigits.eq_def]; simp [show (0:Nat) < b by omega]
        rw [h1]
        simp [digitsValue]
  | k + 1, b, n, hn, hb => by
      by_cases hnb : n < b
      · have h1 : genDigits b n = [n] := by rw [genDigits.eq_def]; simp [hnb]
        rw [h1]
        exact ⟨fun d hd => by simp at hd; omega,
          by simp [digitsValue]⟩
      · have hb2 : ¬ b < 2 := by omega
        have hpos : 0 < n := by omega
        have hdiv : n / b < n := Nat.div_lt_self hpos hb
        have hle : n / b ≤ k := by omega
        have h1 : genDigits b n =
            genDigits b (n / b) ++ [n % b] := by
          rw [genDigits.eq_def]; simp [hnb, hb2]
        obtain ⟨ih1, ih2⟩ := genDigits_spec k b (n / b) hle hb
        rw [h1]
        constructor
        · intro d hd
          simp only [List.mem_append, List.mem_singleton] at hd
          rcases hd with hd | rfl
          · exact ih1 d hd
          · exact Nat.mod_lt n (by omega)
        · rw [digitsValue_append_single, ih2]
          have hdm := Nat.div_add_mod n b
          have hcomm : b * (n / b) = n / b * b := Nat.mul_comm _ _
          omega

/-- Scan one maximal token from the front of the byte list. -/
def scanToken : List UInt8 → Option (Token × List UInt8)
  | [] => none
  | b :: bs =>
      if isAlphaB b || b == 95 then
        let taken := (b :: bs).takeWhile isWordB
        some (.ident (identOfBytes taken),
          (b :: bs).drop taken.length)
      else if isDigitB b then
        if bs.take 1 == [120] then
          let taken := (bs.drop 1).takeWhile (fun x => (hexVal x).isSome)
          if taken.isEmpty then none
          else
            some (.num (digitsValue 16
                (taken.map (fun x => (hexVal x).getD 0))),
              bs.drop (1 + taken.length))
        else if bs.take 1 == [98] then
          let taken := (bs.drop 1).takeWhile (fun x => (binVal x).isSome)
          if taken.isEmpty then none
          else
            some (.num (digitsValue 2
                (taken.map (fun x => (binVal x).getD 0))),
              bs.drop (1 + taken.length))
        else
          let taken := (b :: bs).takeWhile isDigitB
          some (.num (digitsValue 10
              (taken.map (fun x => x.toNat - 48))),
            (b :: bs).drop taken.length)
      else
        match b :: bs with
        | 61 :: 61 :: rest => some (.eqeq, rest)
        | 33 :: 61 :: rest => some (.neq, rest)
        | 60 :: 61 :: rest => some (.le, rest)
        | 62 :: 61 :: rest => some (.ge, rest)
        | 38 :: 38 :: rest => some (.andand, rest)
        | 124 :: 124 :: rest => some (.oror, rest)
        | 45 :: 62 :: rest => some (.arrow, rest)
        | 46 :: 46 :: rest => some (.dotdot, rest)
        | 61 :: rest => some (.assign, rest)
        | 60 :: rest => some (.lt, rest)
        | 62 :: rest => some (.gt, rest)
        | 38 :: rest => some (.amp, rest)
        | 124 :: rest => some (.pipe, rest)
        | 33 :: rest => some (.bang, rest)
        | 123 :: rest => some (.lbrace, rest)
        | 125 :: rest => some (.rbrace, rest)
        | 40 :: rest => some (.lparen, rest)
        | 41 :: rest => some (.rparen, rest)
        | 91 :: rest => some (.lbracket, rest)
        | 93 :: rest => some (.rbracket, rest)
        | 59 :: rest => some (.semi, rest)
        | 44 :: rest => some (.comma, rest)
        | 58 :: rest => some (.colon, rest)
        | 43 :: rest => some (.plus, rest)
        | 45 :: rest => some (.minus, rest)
        | 42 :: rest => some (.star, rest)
        | 47 :: rest => some (.slash, rest)
        | 37 :: rest => some (.percent, rest)
        | 94 :: rest => some (.caret, rest)
        | 126 :: rest => some (.tilde, rest)
        | 46 :: rest => some (.dot, rest)
        | 64 :: rest => some (.at, rest)
        | _ => none

mutual
def lexListF : Nat → List UInt8 → Option (List Token)
  | _, [] => some []
  | 0, _ => none
  | fuel + 1, b :: bs =>
      if isWs b then lexListF fuel bs
      else if b == 47 then
        match bs with
        | 47 :: rest => skipLineCommentF fuel rest
        | 42 :: rest => skipBlockCommentF fuel rest
        | _ =>
            match scanToken (b :: bs) with
            | some (t, rest) => (t :: ·) <$> lexListF fuel rest
            | none => none
      else
        match scanToken (b :: bs) with
        | some (t, rest) => (t :: ·) <$> lexListF fuel rest
        | none => none

def skipLineCommentF : Nat → List UInt8 → Option (List Token)
  | _, [] => some []
  | 0, _ => none
  | fuel + 1, 10 :: rest => lexListF fuel rest
  | fuel + 1, _ :: rest => skipLineCommentF fuel rest

def skipBlockCommentF : Nat → List UInt8 → Option (List Token)
  | _, [] => none
  | 0, _ => none
  | fuel + 1, 42 :: 47 :: rest => lexListF fuel rest
  | fuel + 1, _ :: rest => skipBlockCommentF fuel rest
end

/-- Maximal-munch ASCII lexer: `none` on any invalid byte sequence
    (non-ASCII bytes, unterminated block comment, empty `0x`/`0b`
    numeral, unknown punctuation). -/
def lex (bs : ByteArray) : Option (List Token) :=
  lexListF (byteList bs).length (byteList bs)

/-- Canonical spelling of a token (decimal numerals). -/
def tokenBytes : Token → List UInt8
  | .ident s => s.toList.map (fun c => UInt8.ofNat c.toNat)
  | .num n => (genDigits 10 n).map (fun d => UInt8.ofNat (48 + d))
  | .lbrace => [123] | .rbrace => [125]
  | .lparen => [40] | .rparen => [41]
  | .lbracket => [91] | .rbracket => [93]
  | .semi => [59] | .comma => [44] | .colon => [58]
  | .arrow => [45, 62] | .assign => [61]
  | .plus => [43] | .minus => [45] | .star => [42]
  | .slash => [47] | .percent => [37]
  | .eqeq => [61, 61] | .neq => [33, 61]
  | .lt => [60] | .gt => [62] | .le => [60, 61] | .ge => [62, 61]
  | .andand => [38, 38] | .oror => [124, 124]
  | .bang => [33] | .amp => [38] | .pipe => [124]
  | .caret => [94] | .tilde => [126] | .dot => [46] | .at => [64]
  | .dotdot => [46, 46]

/-- Hexadecimal spelling of a numeral (for hostile rendering). -/
def hexBytes (n : Nat) : List UInt8 :=
  48 :: 120 :: (genDigits 16 n).map (fun d =>
    UInt8.ofNat (if d < 10 then 48 + d else 87 + d))

/-- Binary spelling of a numeral (for hostile rendering). -/
def binBytes (n : Nat) : List UInt8 :=
  48 :: 98 :: (genDigits 2 n).map (fun d => UInt8.ofNat (48 + d))

/-- A token is valid for rendering if its spelling lexes back to
    itself: identifiers are nonempty ASCII word strings. -/
def validToken : Token → Bool
  | .ident s =>
      !(s.toList.isEmpty) &&
        s.toList.all (fun c => isWordB (UInt8.ofNat c.toNat)) &&
        s.toList.all (fun c => c.toNat < 128) &&
        (match s.toList with
         | [] => false
         | c :: _ => isAlphaB (UInt8.ofNat c.toNat) ||
             (UInt8.ofNat c.toNat) == 95)
  | _ => true

theorem takeWhile_append_all (p : UInt8 → Bool) :
    ∀ (xs ys : List UInt8), (∀ b ∈ xs, p b = true) →
      (xs ++ ys).takeWhile p = xs ++ ys.takeWhile p
  | [], _, _ => rfl
  | x :: xs, ys, h => by
      have hx : p x = true := h x (by simp)
      have hxs : ∀ b ∈ xs, p b = true :=
        fun b hb => h b (by simp [hb])
      simp [List.takeWhile, hx, takeWhile_append_all p xs ys hxs]

theorem drop_append_length_left : ∀ (xs ys : List UInt8),
    (xs ++ ys).drop xs.length = ys
  | [], _ => rfl
  | _ :: xs, ys => drop_append_length_left xs ys

theorem map_id_of_forall {α : Type} (f : α → α) :
    ∀ (l : List α), (∀ x ∈ l, f x = x) → l.map f = l
  | [], _ => rfl
  | x :: xs, h => by
      simp only [List.map_cons]
      rw [h x (by simp), map_id_of_forall f xs (fun y hy => h y (by simp [hy]))]

theorem genDigits_ne_nil (b n : Nat) : genDigits b n ≠ [] := by
  rw [genDigits.eq_def]
  by_cases h1 : n < b <;> by_cases h2 : b < 2 <;> simp [h1, h2]

theorem genDigits_lt (b n : Nat) (hb : 1 < b) :
    ∀ d ∈ genDigits b n, d < b :=
  (genDigits_spec n b n (Nat.le_refl n) hb).1

theorem genDigits_value (b n : Nat) (hb : 1 < b) :
    digitsValue b (genDigits b n) = n :=
  (genDigits_spec n b n (Nat.le_refl n) hb).2

theorem scanToken_rest_length_lt : ∀ (l : List UInt8) (t : Token)
    (rest : List UInt8), scanToken l = some (t, rest) →
    rest.length < l.length
  | [], _, _, h => by simp [scanToken] at h
  | b :: bs, t, rest, h => by
      by_cases halpha : isAlphaB b || b == 95
      · have hw : isWordB b = true := by
          by_cases ha : isAlphaB b = true
          · simp [isWordB, ha]
          · have h95 : (b == 95) = true := by
              simpa [ha] using halpha
            simp [isWordB, h95]
        have htaken : 1 ≤ ((b :: bs).takeWhile isWordB).length := by
          have htw : (b :: bs).takeWhile isWordB =
              b :: bs.takeWhile isWordB := by
            simp [List.takeWhile, hw]
          rw [htw]
          simp
        simp only [scanToken, halpha, if_true] at h
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨_, rfl⟩ := h
        rw [List.length_drop]
        simp at htaken ⊢
        omega
      by_cases hdigit : isDigitB b
      · by_cases hhex : bs.take 1 == [120]
        · cases htaken : (bs.drop 1).takeWhile
              (fun x => (hexVal x).isSome) with
          | nil =>
              have hempty : ((bs.drop 1).takeWhile
                  (fun x => (hexVal x).isSome)).isEmpty = true := by
                cases bs with | nil => simp | cons x xs => simp [htaken] <;> exact htaken
              have hscan : scanToken (b :: bs) = none := by
                unfold scanToken
                simp [halpha, hdigit, hhex, hempty]
                cases bs with | nil => simp | cons x xs => exact htaken
              rw [hscan] at h
              simp at h
          | cons x xs =>
              have hlen1 : 1 ≤ ((bs.drop 1).takeWhile
                  (fun x => (hexVal x).isSome)).length := by
                rw [htaken]
                simp
              have hle : ((bs.drop 1).takeWhile
                  (fun x => (hexVal x).isSome)).length ≤ bs.length := by
                calc _ ≤ (bs.drop 1).length :=
                      List.IsPrefix.length_le (List.takeWhile_prefix _)
                  _ ≤ bs.length := by
                      rw [List.length_drop]
                      omega
              simp only [scanToken, halpha, hdigit, hhex, if_true,
                htaken, List.isEmpty_iff, Bool.false_eq_true,
                if_false, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨_, rfl⟩ := h
              rw [List.length_drop]
              simp only [List.length_cons]
              rw [htaken] at hlen1 hle
              simp at hlen1 hle ⊢
              omega
        by_cases hbin : bs.take 1 == [98]
        · cases htaken : (bs.drop 1).takeWhile
              (fun x => (binVal x).isSome) with
          | nil =>
              have hempty : ((bs.drop 1).takeWhile
                  (fun x => (binVal x).isSome)).isEmpty = true := by
                cases bs with | nil => simp | cons x xs => simp [htaken] <;> exact htaken
              have hscan : scanToken (b :: bs) = none := by
                unfold scanToken
                simp [halpha, hdigit, hhex, hbin, hempty]
                cases bs with | nil => simp | cons x xs => exact htaken
              rw [hscan] at h
              simp at h
          | cons x xs =>
              have hlen1 : 1 ≤ ((bs.drop 1).takeWhile
                  (fun x => (binVal x).isSome)).length := by
                rw [htaken]
                simp
              have hle : ((bs.drop 1).takeWhile
                  (fun x => (binVal x).isSome)).length ≤ bs.length := by
                calc _ ≤ (bs.drop 1).length :=
                      List.IsPrefix.length_le (List.takeWhile_prefix _)
                  _ ≤ bs.length := by
                      rw [List.length_drop]
                      omega
              simp only [scanToken, halpha, hdigit, hhex, hbin,
                Bool.false_eq_true, if_true, htaken, List.isEmpty_iff,
                Bool.false_eq_true, if_false, Option.some.injEq,
                Prod.mk.injEq] at h
              obtain ⟨_, rfl⟩ := h
              rw [List.length_drop]
              simp only [List.length_cons]
              rw [htaken] at hlen1 hle
              simp at hlen1 hle ⊢
              omega
        · have hw : isDigitB b = true := hdigit
          have htaken : 1 ≤ ((b :: bs).takeWhile isDigitB).length := by
            have htw : (b :: bs).takeWhile isDigitB =
                b :: bs.takeWhile isDigitB := by
              simp [List.takeWhile, hw]
            rw [htw]
            simp
          simp only [scanToken, halpha, hdigit, hhex, hbin,
            Bool.false_eq_true, if_true, Option.some.injEq,
            Prod.mk.injEq] at h
          obtain ⟨_, rfl⟩ := h
          rw [List.length_drop]
          simp at htaken ⊢
          omega
      · by_cases hb61 : b = 61
        · subst hb61
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs =>
              by_cases hc : c = 61
              · subst hc; simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
              · simp [scanToken, hc] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb33 : b = 33
        · subst hb33
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs =>
              by_cases hc : c = 61
              · subst hc; simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
              · simp [scanToken, hc] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb60 : b = 60
        · subst hb60
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs =>
              by_cases hc : c = 61
              · subst hc; simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
              · simp [scanToken, hc] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb62 : b = 62
        · subst hb62
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs =>
              by_cases hc : c = 61
              · subst hc; simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
              · simp [scanToken, hc] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb38 : b = 38
        · subst hb38
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs =>
              by_cases hc : c = 38
              · subst hc; simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
              · simp [scanToken, hc] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb124 : b = 124
        · subst hb124
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs =>
              by_cases hc : c = 124
              · subst hc; simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
              · simp [scanToken, hc] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb45 : b = 45
        · subst hb45
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs =>
              by_cases hc : c = 62
              · subst hc; simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
              · simp [scanToken, hc] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb46 : b = 46
        · subst hb46
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs =>
              by_cases hc : c = 46
              · subst hc; simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
              · simp [scanToken, hc] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb123 : b = 123
        · subst hb123
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb125 : b = 125
        · subst hb125
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb40 : b = 40
        · subst hb40
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb41 : b = 41
        · subst hb41
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb91 : b = 91
        · subst hb91
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb93 : b = 93
        · subst hb93
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb59 : b = 59
        · subst hb59
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb44 : b = 44
        · subst hb44
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb58 : b = 58
        · subst hb58
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb43 : b = 43
        · subst hb43
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb42 : b = 42
        · subst hb42
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb47 : b = 47
        · subst hb47
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb37 : b = 37
        · subst hb37
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb94 : b = 94
        · subst hb94
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb126 : b = 126
        · subst hb126
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        by_cases hb64 : b = 64
        · subst hb64
          cases bs with
          | nil => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
          | cons c cs => simp [scanToken] at h; obtain ⟨_, rfl⟩ := h; simp only [List.length_cons]; omega
        simp [scanToken, halpha, hdigit, hb61, hb33, hb60, hb62, hb38, hb124, hb45, hb46, hb123, hb125, hb40, hb41, hb91, hb93, hb59, hb44, hb58, hb43, hb42, hb47, hb37, hb94, hb126, hb64] at h
theorem fuel_mono_all : ∀ f₂ : Nat,
    (∀ (f₁ : Nat) (l : List UInt8), l.length ≤ f₁ → f₁ ≤ f₂ →
      lexListF f₂ l = lexListF f₁ l) ∧
    (∀ (f₁ : Nat) (l : List UInt8), l.length ≤ f₁ → f₁ ≤ f₂ →
      skipLineCommentF f₂ l = skipLineCommentF f₁ l) ∧
    (∀ (f₁ : Nat) (l : List UInt8), l.length ≤ f₁ → f₁ ≤ f₂ →
      skipBlockCommentF f₂ l = skipBlockCommentF f₁ l) := by
  intro f₂
  induction f₂ with
  | zero =>
      refine ⟨?_, ?_, ?_⟩ <;>
        · intro f₁ l h1 h2
          have hl : l = [] := by
            cases l with
            | nil => rfl
            | cons b bs =>
                exfalso
                simp only [List.length_cons] at h1
                omega
          subst hl
          have hf : f₁ = 0 := by omega
          subst hf
          rfl
  | succ f₂ IH =>
      obtain ⟨IHlex, IHline, IHblock⟩ := IH
      refine ⟨?_, ?_, ?_⟩
      · intro f₁ l h1 h2
        cases f₁ with
        | zero =>
            have hl : l = [] := by
              cases l with
              | nil => rfl
              | cons b bs =>
                  exfalso
                  simp only [List.length_cons] at h1
                  omega
            subst hl
            rfl
        | succ f₁ =>
            cases l with
            | nil => rfl
            | cons b bs =>
                by_cases hws : isWs b = true
                · simp only [lexListF, hws, eq_self_iff_true, ite_true]
                  exact IHlex f₁ bs (by simp at h1 ⊢; omega) (by omega)
                by_cases hslash : (b == 47) = true
                · have hb47 : b = 47 := by simpa using hslash
                  subst hb47
                  cases bs with
                  | nil => simp [lexListF, hws, scanToken, isAlphaB, isDigitB]
                  | cons c cs =>
                      by_cases hc1 : c = 47
                      · subst hc1
                        simp [lexListF, hws]
                        exact IHline f₁ cs (by simp at h1 ⊢; omega)
                          (by omega)
                      by_cases hc2 : c = 42
                      · subst hc2
                        simp [lexListF, hws, hc1]
                        exact IHblock f₁ cs (by simp at h1 ⊢; omega)
                          (by omega)
                      · cases hscan : scanToken (47 :: c :: cs) with
                        | none =>
                            simp [lexListF, hws, hc1, hc2, hscan]
                        | some tc =>
                            obtain ⟨t, rest⟩ := tc
                            simp [lexListF, hws, hc1, hc2, hscan]
                            congr 1
                            have hlt := scanToken_rest_length_lt
                              (47 :: c :: cs) t rest hscan
                            exact IHlex f₁ rest (by
                              simp at h1 hlt ⊢; omega) (by omega)
                · cases hscan : scanToken (b :: bs) with
                  | none => simp [lexListF, hws, hslash, hscan]
                  | some tc =>
                      obtain ⟨t, rest⟩ := tc
                      simp only [lexListF, hws, hslash, hscan,
                        ite_true, ite_false, Bool.false_eq_true]
                      congr 1
                      have hlt := scanToken_rest_length_lt (b :: bs) t rest
                        hscan
                      exact IHlex f₁ rest (by simp at h1 hlt ⊢; omega)
                        (by omega)
      · intro f₁ l h1 h2
        cases f₁ with
        | zero =>
            have hl : l = [] := by
              cases l with
              | nil => rfl
              | cons b bs =>
                  exfalso
                  simp only [List.length_cons] at h1
                  omega
            subst hl
            rfl
        | succ f₁ =>
            cases l with
            | nil => rfl
            | cons b bs =>
                by_cases hb : b = 10
                · subst hb
                  simp only [skipLineCommentF]
                  exact IHlex f₁ bs (by simp at h1 ⊢; omega) (by omega)
                · simp only [skipLineCommentF, hb]
                  exact IHline f₁ bs (by simp at h1 ⊢; omega) (by omega)
      · intro f₁ l h1 h2
        cases f₁ with
        | zero =>
            have hl : l = [] := by
              cases l with
              | nil => rfl
              | cons b bs =>
                  exfalso
                  simp only [List.length_cons] at h1
                  omega
            subst hl
            rfl
        | succ f₁ =>
            cases l with
            | nil => rfl
            | cons b bs =>
                by_cases hb1 : b = 42
                · subst hb1
                  cases bs with
                  | nil => simp [skipBlockCommentF]
                  | cons c cs =>
                      by_cases hb2 : c = 47
                      · subst hb2
                        simp [skipBlockCommentF]
                        exact IHlex f₁ cs (by simp at h1 ⊢; omega)
                          (by omega)
                      · simp [skipBlockCommentF, hb2]
                        exact IHblock f₁ (c :: cs) (by
                          simp at h1 ⊢; omega) (by omega)
                · simp [skipBlockCommentF, hb1]
                  exact IHblock f₁ bs (by simp at h1 ⊢; omega) (by omega)

theorem lexListF_fuel_mono (f₂ f₁ : Nat) (l : List UInt8)
    (h1 : l.length ≤ f₁) (h2 : f₁ ≤ f₂) :
    lexListF f₂ l = lexListF f₁ l :=
  (fuel_mono_all f₂).1 f₁ l h1 h2

theorem identOfBytes_tokenBytes (s : String)
    (h : ∀ c ∈ s.toList, c.toNat < 128) :
    identOfBytes (tokenBytes (.ident s)) = s := by
  apply String.toList_injective
  simp only [identOfBytes, tokenBytes, String.toList_ofList]
  rw [List.map_map]
  apply map_id_of_forall
  intro c hc
  show Char.ofNat (UInt8.ofNat c.toNat).toNat = c
  rw [show (UInt8.ofNat c.toNat).toNat = c.toNat from
    UInt8.toNat_ofNat.trans
      (Nat.mod_eq_of_lt (show c.toNat < 2 ^ 8 by
        have := h c hc
        omega))]
  exact Char.ofNat_toNat c

theorem tokenBytes_ne_nil_of_valid (t : Token) (hv : validToken t = true) :
    ∃ b bs, tokenBytes t = b :: bs := by
  cases t with
  | ident s =>
      have hv1 := hv
      simp only [validToken, Bool.and_eq_true, Bool.not_eq_true,
        List.isEmpty_iff] at hv1
      have hne : s.toList ≠ [] := by
        intro hcon
        have h1 := hv1.1.1.1
        rw [hcon] at h1
        simp at h1
      obtain ⟨c, cs, hs⟩ := List.exists_cons_of_ne_nil hne
      exact ⟨UInt8.ofNat c.toNat,
        cs.map (fun c => UInt8.ofNat c.toNat),
        by simp [tokenBytes, hs]⟩
  | num n =>
      obtain ⟨d, ds, hd⟩ : ∃ d ds, genDigits 10 n = d :: ds := by
        cases hg : genDigits 10 n with
        | nil => exact absurd hg (genDigits_ne_nil 10 n)
        | cons d ds => exact ⟨d, ds, rfl⟩
      exact ⟨UInt8.ofNat (48 + d), ds.map (fun d => UInt8.ofNat (48 + d)),
        by simp [tokenBytes, hd]⟩
  | _ => exact ⟨_, _, rfl⟩

theorem tokenBytes_head_not_ws (t : Token) (hv : validToken t = true)
    (b : UInt8) (bs : List UInt8) (hb : tokenBytes t = b :: bs) :
    isWs b = false := by
  cases t with
  | ident s =>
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
        simp at h1
      obtain ⟨c, cs, hs⟩ := List.exists_cons_of_ne_nil hne
      have hb_eq : b = UInt8.ofNat c.toNat := by
        simp [tokenBytes, hs] at hb
        exact hb.1.symm
      subst hb_eq
      have hword := hall c (by rw [hs]; simp)
      have hbyte : (UInt8.ofNat c.toNat).toNat = c.toNat := by
        have hlt : c.toNat < 256 := by
          have := h128 c (by rw [hs]; simp)
          omega
        exact UInt8.toNat_ofNat.trans (Nat.mod_eq_of_lt hlt)
      have hhead' : isAlphaB (UInt8.ofNat c.toNat) = true ∨
          ((UInt8.ofNat c.toNat) == 95) = true := by
        have hh := hv1.2
        rw [hs] at hh
        simpa using hh
      have hne_of : ∀ k : UInt8, k = 32 ∨ k = 9 ∨ k = 10 ∨
          k = 13 → (UInt8.ofNat c.toNat) ≠ k := by
        intro k hk he
        have h2 := congrArg UInt8.toNat he
        simp only [hbyte] at h2
        have hk2 : k.toNat = 32 ∨ k.toNat = 9 ∨ k.toNat = 10 ∨
            k.toNat = 13 := by
          rcases hk with rfl | rfl | rfl | rfl <;> simp
        rcases hhead' with ha | h95
        · simp [isAlphaB, hbyte] at ha
          rcases ha with ⟨ha1, ha2⟩ | ⟨ha1, ha2⟩ <;>
            rcases hk2 with hkk | hkk | hkk | hkk <;> omega
        · have h95' : c.toNat = 95 := by
            have h3 : (UInt8.ofNat c.toNat) = 95 := by
              simpa using h95
            have h4 := congrArg UInt8.toNat h3
            simpa [hbyte] using h4
          rcases hk2 with hkk | hkk | hkk | hkk <;> omega
      simp [isWs, beq_iff_eq, hne_of 32 (by simp),
        hne_of 9 (by simp), hne_of 10 (by simp), hne_of 13 (by simp)]
  | num n =>
      obtain ⟨d, ds, hd⟩ : ∃ d ds, genDigits 10 n = d :: ds := by
        cases hg : genDigits 10 n with
        | nil => exact absurd hg (genDigits_ne_nil 10 n)
        | cons d ds => exact ⟨d, ds, rfl⟩
      have hb_eq : b = UInt8.ofNat (48 + d) := by
        simp only [tokenBytes, hd, List.map_cons, List.cons.injEq] at hb
        exact hb.1.symm
      subst hb_eq
      have hd10 : d < 10 := by
        have hmem : d ∈ genDigits 10 n := by rw [hd]; simp
        exact genDigits_lt 10 n (by decide) d hmem
      have hbyte : (UInt8.ofNat (48 + d)).toNat = 48 + d :=
        UInt8.toNat_ofNat.trans (Nat.mod_eq_of_lt (by omega))
      have hne_of : ∀ k : UInt8, k = 32 ∨ k = 9 ∨ k = 10 ∨
          k = 13 → (UInt8.ofNat (48 + d)) ≠ k := by
        intro k hk he
        have h2 := congrArg UInt8.toNat he
        simp only [hbyte] at h2
        rcases hk with rfl | rfl | rfl | rfl <;> simp at h2 <;> omega
      simp [-UInt8.ofNat_add, isWs, beq_iff_eq, hne_of 32 (by simp),
        hne_of 9 (by simp), hne_of 10 (by simp), hne_of 13 (by simp)]
  | _ => simp [tokenBytes] at hb; obtain ⟨rfl, -⟩ := hb; decide

theorem tokenBytes_head47_rest_nil (t : Token) (hv : validToken t = true)
    (b : UInt8) (bs : List UInt8) (hb : tokenBytes t = b :: bs)
    (h47 : (b == 47) = true) : bs = [] := by
  cases t with
  | ident s =>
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
        simp at h1
      obtain ⟨c, cs, hs⟩ := List.exists_cons_of_ne_nil hne
      have hb_eq : b = UInt8.ofNat c.toNat := by
        simp [tokenBytes, hs] at hb
        exact hb.1.symm
      have hb47 : b = 47 := by simpa using h47
      have hbyte : (UInt8.ofNat c.toNat).toNat = c.toNat := by
        have hword := hall c (by rw [hs]; simp)
        have hlt : c.toNat < 256 := by
          have := h128 c (by rw [hs]; simp)
          omega
        exact UInt8.toNat_ofNat.trans (Nat.mod_eq_of_lt hlt)
      have hhead' : isAlphaB (UInt8.ofNat c.toNat) = true ∨
          ((UInt8.ofNat c.toNat) == 95) = true := by
        have hh := hv1.2
        rw [hs] at hh
        simpa using hh
      have h2 := congrArg UInt8.toNat (hb_eq.symm.trans hb47)
      simp only [hbyte] at h2
      simp at h2
      rcases hhead' with ha | h95
      · simp [isAlphaB, hbyte] at ha
        rcases ha with ⟨ha1, ha2⟩ | ⟨ha1, ha2⟩ <;> omega
      · have h3 : (UInt8.ofNat c.toNat) = 95 := by simpa using h95
        have h4 := congrArg UInt8.toNat h3
        simp only [hbyte] at h4
        simp at h4
        omega
  | num n =>
      exfalso
      obtain ⟨d, ds, hd⟩ : ∃ d ds, genDigits 10 n = d :: ds := by
        cases hg : genDigits 10 n with
        | nil => exact absurd hg (genDigits_ne_nil 10 n)
        | cons d ds => exact ⟨d, ds, rfl⟩
      have hb_eq : b = UInt8.ofNat (48 + d) := by
        simp only [tokenBytes, hd, List.map_cons, List.cons.injEq] at hb
        exact hb.1.symm
      have hb47 : b = 47 := by simpa using h47
      have hd10 : d < 10 := by
        have hmem : d ∈ genDigits 10 n := by rw [hd]; simp
        exact genDigits_lt 10 n (by decide) d hmem
      have hbyte : (UInt8.ofNat (48 + d)).toNat = 48 + d :=
        UInt8.toNat_ofNat.trans (Nat.mod_eq_of_lt (by omega))
      have h2 := congrArg UInt8.toNat (hb_eq.symm.trans hb47)
      simp [hbyte] at h2
      omega
  | _ => simp only [tokenBytes, List.cons.injEq] at hb; obtain ⟨rfl, rfl⟩ := hb; simp at h47 ⊢

theorem scanToken_tokenBytes_self (t : Token) (hv : validToken t = true) :
    scanToken (tokenBytes t) = some (t, []) := by
  cases t with
  | ident s =>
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
        simp at h1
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
      have htake : (tokenBytes (.ident s)).takeWhile isWordB =
          tokenBytes (.ident s) := by
        simpa using takeWhile_append_all isWordB _ [] hword
      have hident : identOfBytes (tokenBytes (.ident s)) = s :=
        identOfBytes_tokenBytes s h128
      have hhead' : isAlphaB (UInt8.ofNat c.toNat) = true ∨
          ((UInt8.ofNat c.toNat) == 95) = true := by
        have hh := hv1.2
        rw [hs] at hh
        simpa using hh
      rw [hL] at htake hident ⊢
      by_cases ha : isAlphaB (UInt8.ofNat c.toNat) = true
      · simp [scanToken, ha, htake, hident]
      · have h95 : ((UInt8.ofNat c.toNat) == 95) = true := by
          rcases hhead' with h | h
          · exact absurd h ha
          · exact h
        simp [scanToken, ha, h95, htake, hident]
  | num n =>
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
      have htake : (tokenBytes (.num n)).takeWhile isDigitB =
          tokenBytes (.num n) := by
        simpa using takeWhile_append_all isDigitB _ [] hallb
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
      have hne120 : ((ds.map (fun d => UInt8.ofNat (48 + d))).take 1 ==
          [120]) = false := by
        cases ds with
        | nil => simp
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
      have hne98 : ((ds.map (fun d => UInt8.ofNat (48 + d))).take 1 ==
          [98]) = false := by
        cases ds with
        | nil => simp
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
        simp only [beq_iff_eq, Bool.eq_false_iff, hne95, not_false_eq_true]
        intro heqBool
        have heq : (UInt8.ofNat (48 + d0)) = 95 := beq_iff_eq.mp heqBool
        have h2 := congrArg UInt8.toNat heq
        simp [UInt8.toNat_add, UInt8.toNat_ofNat] at h2
        omega
      rw [hL] at htake hval ⊢
      simp only [scanToken, halpha0, h95, hdigit0, hne120, hne98, htake,
        hval, List.drop_length, Bool.false_or, Bool.false_eq_true,
        ite_true, ite_false]
  | _ => exact rfl

theorem lex_tokenBytes (t : Token) (hv : validToken t = true) :
    lex (ofBytesList (tokenBytes t)) = some [t] := by
  unfold lex
  rw [byteList_ofBytesList]
  obtain ⟨b0, rest, hL⟩ := tokenBytes_ne_nil_of_valid t hv
  have hscan : scanToken (tokenBytes t) = some (t, []) :=
    scanToken_tokenBytes_self t hv
  have hws : isWs b0 = false :=
    tokenBytes_head_not_ws t hv b0 rest hL
  rw [hL] at hscan ⊢
  show lexListF (rest.length + 1) (b0 :: rest) = some [t]
  by_cases hb47 : (b0 == 47) = true
  · have hrest : rest = [] :=
      tokenBytes_head47_rest_nil t hv b0 rest hL hb47
    subst hrest
    simp only [lexListF, hws, hb47, ite_true, ite_false,
      Bool.false_eq_true]
    simp [hscan, lexListF]
  · simp only [lexListF, hws, hb47, ite_true, ite_false,
      Bool.false_eq_true]
    simp [hscan, lexListF]

theorem scanToken_tokenBytes_space (t : Token) (hv : validToken t = true)
    (bs : List UInt8) :
    scanToken (tokenBytes t ++ 32 :: bs) = some (t, 32 :: bs) := by
  cases t with
  | ident s =>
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
        simp at h1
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
      have htake : (tokenBytes (.ident s) ++ 32 :: bs).takeWhile
          isWordB = tokenBytes (.ident s) := by
        rw [takeWhile_append_all isWordB _ _ hword]
        simp [show isWordB (32 : UInt8) = false from by decide]
      have hident : identOfBytes (tokenBytes (.ident s)) = s :=
        identOfBytes_tokenBytes s h128
      have hhead' : isAlphaB (UInt8.ofNat c.toNat) = true ∨
          ((UInt8.ofNat c.toNat) == 95) = true := by
        have hh := hv1.2
        rw [hs] at hh
        simpa using hh
      have hdrop : (tokenBytes (.ident s) ++ 32 :: bs).drop
          (tokenBytes (.ident s)).length = 32 :: bs :=
        drop_append_length_left _ _
      rw [hL] at htake hident hdrop ⊢
      have htake' : ((UInt8.ofNat c.toNat) ::
          (cs.map (fun c => UInt8.ofNat c.toNat) ++ 32 :: bs)).takeWhile
          isWordB =
          (UInt8.ofNat c.toNat) :: (cs.map (fun c => UInt8.ofNat c.toNat)) :=
        htake
      have hdrop' : ((UInt8.ofNat c.toNat) ::
          (cs.map (fun c => UInt8.ofNat c.toNat) ++ 32 :: bs)).drop
          ((UInt8.ofNat c.toNat) ::
            (cs.map (fun c => UInt8.ofNat c.toNat))).length = 32 :: bs :=
        hdrop
      by_cases ha : isAlphaB (UInt8.ofNat c.toNat) = true
      · simp [scanToken, ha, htake', hident, hdrop']
      · have h95 : ((UInt8.ofNat c.toNat) == 95) = true := by
          rcases hhead' with h | h
          · exact absurd h ha
          · exact h
        simp [scanToken, ha, h95, htake', hident, hdrop']
  | num n =>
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
      have htake : (tokenBytes (.num n) ++ 32 :: bs).takeWhile
          isDigitB = tokenBytes (.num n) := by
        rw [takeWhile_append_all isDigitB _ _ hallb]
        simp [show isDigitB (32 : UInt8) = false from by decide]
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
          32 :: bs).take 1 == [120]) = false := by
        cases ds with
        | nil => simp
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
          32 :: bs).take 1 == [98]) = false := by
        cases ds with
        | nil => simp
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
      have hdrop : (tokenBytes (.num n) ++ 32 :: bs).drop
          (tokenBytes (.num n)).length = 32 :: bs :=
        drop_append_length_left _ _
      rw [hL] at htake hval hdrop ⊢
      have htake' : ((UInt8.ofNat (48 + d0)) ::
          ((ds.map (fun d => UInt8.ofNat (48 + d))) ++ 32 :: bs)).takeWhile
          isDigitB =
          (UInt8.ofNat (48 + d0)) ::
            (ds.map (fun d => UInt8.ofNat (48 + d))) :=
        htake
      have hdrop' : ((UInt8.ofNat (48 + d0)) ::
          ((ds.map (fun d => UInt8.ofNat (48 + d))) ++ 32 :: bs)).drop
          ((UInt8.ofNat (48 + d0)) ::
            (ds.map (fun d => UInt8.ofNat (48 + d)))).length =
          32 :: bs :=
        hdrop
      simp only [List.cons_append, scanToken, halpha0, h95, hdigit0,
        hne120, hne98, htake', hval, hdrop', Bool.false_or,
        Bool.false_eq_true, ite_true, ite_false]
  | _ => simp [tokenBytes, scanToken, isAlphaB, isDigitB, UInt8.toNat_ofNat]

theorem lex_pair_space (t1 t2 : Token) (h1 : validToken t1 = true)
    (h2 : validToken t2 = true) :
    lex (ofBytesList (tokenBytes t1 ++ [32] ++ tokenBytes t2)) =
      some [t1, t2] := by
  unfold lex
  rw [byteList_ofBytesList]
  have hscan := scanToken_tokenBytes_space t1 h1 (tokenBytes t2)
  have hlex2 : lexListF (tokenBytes t2).length (tokenBytes t2) =
      some [t2] := by
    have hh := lex_tokenBytes t2 h2
    unfold lex at hh
    rwa [byteList_ofBytesList] at hh
  obtain ⟨b0, rest1, hL⟩ := tokenBytes_ne_nil_of_valid t1 h1
  have hws : isWs b0 = false :=
    tokenBytes_head_not_ws t1 h1 b0 rest1 hL
  have hlen : (tokenBytes t1 ++ [32] ++ tokenBytes t2).length =
      (rest1 ++ tokenBytes t2).length + 2 := by
    simp only [hL, List.length_append, List.length_cons, List.length_nil] <;> omega
  rw [hlen, hL]
  show lexListF ((rest1 ++ tokenBytes t2).length + 2)
      (b0 :: (rest1 ++ [32] ++ tokenBytes t2)) = some [t1, t2]
  rw [hL] at hscan
  have hscan' : scanToken (b0 :: (rest1 ++ 32 :: tokenBytes t2)) =
      some (t1, 32 :: tokenBytes t2) := hscan
  by_cases hb47 : (b0 == 47) = true
  · have hrest : rest1 = [] :=
      tokenBytes_head47_rest_nil t1 h1 b0 rest1 hL hb47
    subst hrest
    simp only [lexListF, hws, hb47, ite_true, ite_false,
      Bool.false_eq_true, List.nil_append, List.cons_append]
    have hscan'' : scanToken (b0 :: (32 :: tokenBytes t2)) =
        some (t1, 32 :: tokenBytes t2) := hscan'
    rw [hscan'']
    show (t1 :: ·) <$> lexListF ((tokenBytes t2).length + 1)
        (32 :: tokenBytes t2) = some [t1, t2]
    simp only [lexListF, show isWs (32 : UInt8) = true from by decide,
      ite_true]
    simp [hlex2]
  · show lexListF (((rest1 ++ tokenBytes t2).length + 1) + 1)
      (b0 :: (rest1 ++ [32] ++ tokenBytes t2)) = some [t1, t2]
    simp only [lexListF, hws, hb47, ite_true, ite_false,
      Bool.false_eq_true, List.cons_append, List.append_assoc, List.nil_append]
    rw [hscan']
    dsimp only
    simp only [lexListF, show isWs (32 : UInt8) = true from by decide,
      ite_true]
    rw [lexListF_fuel_mono ((rest1 ++ tokenBytes t2).length)
      (tokenBytes t2).length (tokenBytes t2)
      (by simp [List.length_append]) (by simp [List.length_append])]
    simp [hlex2]

end WrelaSpec
