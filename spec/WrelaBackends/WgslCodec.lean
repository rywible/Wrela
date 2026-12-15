/-
  WrelaBackends.WgslCodec — Phase 37 Part 3: Concrete Pure-Integer W3C WGSL IR,
  Canonical LL(1) Text Emitter/Decoder, and Zero-Float Round-Trip Closure.

  Models genuine pure-integer W3C WGSL compute modules:
  - Multi-entry `@compute` modules with 3D `@workgroup_size(wx, wy, wz)`.
  - `@group(g) @binding(b) var<storage, read|read_write> name : array<ty> ;`
  - `var<workgroup> name : array<ty, count> ;` and `var<workgroup> name : atomic<u32> ;`
  - `workgroupBarrier();`, `atomicAdd`, `atomicOr`, `atomicLoad`
  - `countLeadingZeros`, `countOneBits`, `select`, `u32`, `i32`, `vec4<u32>`
  - ZERO float types (`f32`/`f16`/`f64`) exist in the IR AST by construction.

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  - `decode_emit_wgsl`: `wellFormedWgsl sh = true → decodeWgslText (emitWgslText sh) = some sh`
  - `wgsl_text_zero_float`: `wellFormedWgsl sh = true → wgslTextZeroFloatAudit (emitWgslText sh) = true`
  - `parWgslModuleToWgslIR_wf`: every `ParWgslModule` lowers to a `wellFormedWgsl` `WgslModule`!
  - `witness_wgslCodec_multi_entry_and_observe`: concrete multi-entry 3D workgroup + atomics +
    `countLeadingZeros` + `countOneBits` + `select` + `vec4<u32>` round-trip & zero-float witness!
-/
import WrelaBackends.ParToWgsl

namespace WrelaBackends

open WrelaCore
open WrelaLang
open WrelaIR

/-! ## 1. Pure-Integer W3C WGSL Concrete IR (`WgslModule`) -/

inductive WgslTy where
  | u32
  | i32
  | vec4u32
  deriving DecidableEq, Repr, Inhabited

inductive WgslAccess where
  | read
  | readWrite
  deriving DecidableEq, Repr, Inhabited

structure WgslStorageBinding where
  group : Nat
  binding : Nat
  access : WgslAccess
  name : String
  elemTy : WgslTy
  deriving DecidableEq, Repr, Inhabited

inductive WgslWorkgroupVar where
  | arrayVar (name : String) (elemTy : WgslTy) (count : Nat)
  | atomicU32 (name : String)
  deriving DecidableEq, Repr, Inhabited

inductive WgslUnOp where
  | neg | bitNot | bitcastI32 | bitcastU32
  | castU32 | castI32 | countLeadingZeros | countOneBits
  deriving DecidableEq, Repr, Inhabited

inductive WgslBinOp where
  | add | sub | mul | bitAnd | bitOr | bitXor | shl | shr
  | eq | ne | lt | le | gt | ge
  deriving DecidableEq, Repr, Inhabited

inductive WgslBuiltin where
  | gidX | gidY | gidZ | lidX | lidY | lidZ | widX | widY | widZ
  deriving DecidableEq, Repr, Inhabited

inductive WgslExpr where
  | litU32 (n : Nat)
  | litI32 (z : Int)
  | var (name : String)
  | builtin (b : WgslBuiltin)
  | index (arr : String) (idx : WgslExpr)
  | unop (op : WgslUnOp) (e : WgslExpr)
  | binop (op : WgslBinOp) (a b : WgslExpr)
  | select (falseVal trueVal cond : WgslExpr)
  | atomicLoad (name : String)
  | vec4Make (a b c d : WgslExpr)
  deriving DecidableEq, Repr, Inhabited

inductive WgslStmt where
  | letBind (name : String) (ty : WgslTy) (val : WgslExpr)
  | varBind (name : String) (ty : WgslTy) (val : WgslExpr)
  | assignVar (name : String) (val : WgslExpr)
  | assignIndex (arr : String) (idx val : WgslExpr)
  | atomicAdd (name : String) (val : WgslExpr)
  | atomicOr (name : String) (val : WgslExpr)
  | workgroupBarrier
  | ifStmt (cond : WgslExpr) (thenBody elseBody : List WgslStmt)
  | forRange (varName : String) (startExpr endExpr : WgslExpr) (body : List WgslStmt)
  | block (stmts : List WgslStmt)
  deriving BEq, Inhabited

structure WgslEntryPoint where
  name : String
  wx : Nat
  wy : Nat
  wz : Nat
  body : List WgslStmt
  deriving BEq, Inhabited

structure WgslModule where
  storageBindings : List WgslStorageBinding
  workgroupVars : List WgslWorkgroupVar
  entries : List WgslEntryPoint
  deriving BEq, Inhabited

/-! ## 2. Self-Contained Decimal & Space-Split Codecs (With Proved Bijections) -/

def isAsciiDigit (c : Char) : Bool := '0' ≤ c && c ≤ '9'

def isAsciiAlpha (c : Char) : Bool :=
  ('a' ≤ c && c ≤ 'z') || ('A' ≤ c && c ≤ 'Z') || c == '_'

def isAsciiAlnum (c : Char) : Bool := isAsciiAlpha c || isAsciiDigit c

def decDigitChar (d : Nat) : Char := Char.ofNat (48 + d)

def natToDecCharsAux : Nat → Nat → List Char → List Char
  | 0, _, acc => acc
  | _ + 1, 0, acc => acc
  | fuel + 1, n, acc => natToDecCharsAux fuel (n / 10) (decDigitChar (n % 10) :: acc)

def natToDecChars (n : Nat) : List Char :=
  if n == 0 then ['0'] else natToDecCharsAux (n + 1) n []

def natToDecStr (n : Nat) : String := String.ofList (natToDecChars n)

def parseDecCharsAux (acc : Nat) : List Char → Option Nat
  | [] => some acc
  | c :: rest =>
      if isAsciiDigit c then parseDecCharsAux (acc * 10 + (c.toNat - 48)) rest
      else none

def parseDecChars : List Char → Option Nat
  | [] => none
  | cs => parseDecCharsAux 0 cs

def parseNatTok (tok : String) : Option Nat := parseDecChars tok.toList

private theorem decDigitChar_isDigit (d : Nat) (hd : d < 10) :
    isAsciiDigit (decDigitChar d) = true := by
  have h10 : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨
             d = 5 ∨ d = 6 ∨ d = 7 ∨ d = 8 ∨ d = 9 := by omega
  rcases h10 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

private theorem decDigitChar_val (d : Nat) (hd : d < 10) :
    (decDigitChar d).toNat - 48 = d := by
  have h10 : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 ∨
             d = 5 ∨ d = 6 ∨ d = 7 ∨ d = 8 ∨ d = 9 := by omega
  rcases h10 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

private theorem natToDecCharsAux_all_digits (fuel n : Nat) (acc : List Char)
    (hacc : acc.all isAsciiDigit = true) :
    (natToDecCharsAux fuel n acc).all isAsciiDigit = true := by
  induction fuel generalizing n acc with
  | zero => exact hacc
  | succ f' ih =>
      cases n with
      | zero => exact hacc
      | succ n' =>
          simp only [natToDecCharsAux]
          apply ih
          simp only [List.all_cons, hacc, Bool.and_true]
          exact decDigitChar_isDigit _ (Nat.mod_lt _ (by decide))

private theorem natToDecCharsAux_nonempty (fuel n : Nat) (acc : List Char)
    (hne : (0 < n ∧ 0 < fuel) ∨ acc ≠ []) :
    natToDecCharsAux fuel n acc ≠ [] := by
  induction fuel generalizing n acc with
  | zero =>
      cases hne with
      | inl h => omega
      | inr h => exact h
  | succ f' ih =>
      cases n with
      | zero =>
          cases hne with
          | inl h => omega
          | inr h => exact h
      | succ n' =>
          simp only [natToDecCharsAux]
          exact ih _ _ (Or.inr (by simp))

theorem natToDecChars_all_digits (n : Nat) :
    (natToDecChars n).all isAsciiDigit = true := by
  unfold natToDecChars
  cases n with
  | zero => decide
  | succ n' => exact natToDecCharsAux_all_digits _ _ [] rfl

theorem natToDecChars_nonempty (n : Nat) : natToDecChars n ≠ [] := by
  unfold natToDecChars
  cases n with
  | zero => simp
  | succ n' => exact natToDecCharsAux_nonempty (n' + 2) (n' + 1) [] (Or.inl ⟨by omega, by omega⟩)

private theorem parseDecCharsAux_natAux :
    ∀ (fuel n : Nat) (acc : List Char),
      n < fuel →
      parseDecCharsAux 0 (natToDecCharsAux fuel n acc) = parseDecCharsAux n acc := by
  intro fuel
  induction fuel with
  | zero => intro n _ hn; omega
  | succ f' ih =>
      intro n acc hn
      cases n with
      | zero => rfl
      | succ n' =>
          simp only [natToDecCharsAux]
          have hlt : (n' + 1) / 10 < f' := by omega
          rw [ih ((n' + 1) / 10) (decDigitChar ((n' + 1) % 10) :: acc) hlt]
          unfold parseDecCharsAux
          have hd := decDigitChar_isDigit ((n' + 1) % 10) (Nat.mod_lt _ (by decide))
          have hv := decDigitChar_val ((n' + 1) % 10) (Nat.mod_lt _ (by decide))
          simp only [hd, ↓reduceIte, hv]
          have hdm : (n' + 1) / 10 * 10 + (n' + 1) % 10 = n' + 1 := by omega
          rw [hdm]; cases acc <;> rfl

theorem parseDecChars_natToDecChars (n : Nat) :
    parseDecChars (natToDecChars n) = some n := by
  unfold natToDecChars
  cases n with
  | zero => decide
  | succ n' =>
      have hne := natToDecCharsAux_nonempty (n' + 2) (n' + 1) [] (Or.inl ⟨by omega, by omega⟩)
      have heq := parseDecCharsAux_natAux (n' + 2) (n' + 1) [] (by omega)
      cases hcs : natToDecCharsAux (n' + 2) (n' + 1) [] with
      | nil => exact absurd hcs hne
      | cons c rest =>
          rw [hcs] at heq
          simpa [parseDecChars, parseDecCharsAux] using heq

theorem parseNatTok_natToDecStr (n : Nat) :
    parseNatTok (natToDecStr n) = some n := by
  unfold parseNatTok natToDecStr
  rw [String.toList_ofList]
  exact parseDecChars_natToDecChars n

def joinSpaceChars : List String → List Char
  | [] => []
  | [s] => s.toList
  | s :: rest => s.toList ++ (' ' :: joinSpaceChars rest)

def splitSpaceCharsAux (cur : List Char) : List Char → List String
  | [] => if cur.isEmpty then [] else [String.ofList cur.reverse]
  | c :: rest =>
      if c == ' ' then
        if cur.isEmpty then splitSpaceCharsAux [] rest
        else String.ofList cur.reverse :: splitSpaceCharsAux [] rest
      else
        splitSpaceCharsAux (c :: cur) rest

def wgslLex (s : String) : List String := splitSpaceCharsAux [] s.toList

private theorem splitSpaceCharsAux_prefix (cur pre suf : List Char)
    (hno : ∀ c ∈ pre, c ≠ ' ') :
    splitSpaceCharsAux cur (pre ++ suf) = splitSpaceCharsAux (pre.reverse ++ cur) suf := by
  induction pre generalizing cur with
  | nil => rfl
  | cons c rest ih =>
      have hc : c ≠ ' ' := hno c (by simp)
      have hrest : ∀ x ∈ rest, x ≠ ' ' := fun x hx => hno x (List.mem_cons_of_mem c hx)
      simp only [List.cons_append, splitSpaceCharsAux, beq_iff_eq, hc, ↓reduceIte]
      rw [ih (c :: cur) hrest, List.reverse_cons, List.append_assoc, List.singleton_append]

theorem wgslLex_joinSpaceChars (ts : List String)
    (hclean : ∀ s ∈ ts, s.toList ≠ [] ∧ ∀ c ∈ s.toList, c ≠ ' ') :
    wgslLex (String.ofList (joinSpaceChars ts)) = ts := by
  unfold wgslLex
  rw [String.toList_ofList]
  induction ts with
  | nil => rfl
  | cons s rest ih =>
      have hs := hclean s (by simp)
      have hne : s.toList.reverse.isEmpty = false := by
        cases h : s.toList.reverse with
        | nil =>
            have : s.toList = [] := by have := congrArg List.reverse h; simpa using this
            exact absurd this hs.1
        | cons _ _ => rfl
      cases rest with
      | nil =>
          simp only [joinSpaceChars]
          have h0 := splitSpaceCharsAux_prefix [] s.toList [] hs.2
          rw [List.append_nil] at h0
          rw [h0, List.append_nil]
          simp only [splitSpaceCharsAux, hne, Bool.false_eq_true, ↓reduceIte,
                     List.reverse_reverse, String.ofList_toList]
      | cons s2 rest2 =>
          simp only [joinSpaceChars]
          rw [splitSpaceCharsAux_prefix [] s.toList (' ' :: joinSpaceChars (s2 :: rest2)) hs.2]
          rw [List.append_nil]
          simp only [splitSpaceCharsAux, beq_self_eq_true, ↓reduceIte, hne, Bool.false_eq_true,
                     List.reverse_reverse, String.ofList_toList]
          exact congrArg (s :: ·) (ih (fun x hx => hclean x (List.mem_cons_of_mem s hx)))

/-! ## 3. Exact Character-List Substring Matcher & Zero-Float Audit -/

def listStartsWith : List Char → List Char → Bool
  | _, [] => true
  | [], _ :: _ => false
  | x :: xs, y :: ys => x == y && listStartsWith xs ys

def listContainsSublist (cs pat : List Char) : Bool :=
  match cs with
  | [] => pat.isEmpty
  | _ :: rest => listStartsWith cs pat || listContainsSublist rest pat

def wgslForbiddenFloatPats : List (List Char) :=
  ["f32", "f16", "f64", "vec2<f", "vec3<f", "vec4<f", "mat2x", "mat3x", "mat4x",
   "sin(", "cos(", "sqrt(", "pow("].map String.toList

def wgslTokZeroFloat (tok : String) : Bool :=
  wgslForbiddenFloatPats.all (fun pat => !listContainsSublist tok.toList pat)

def wgslTextZeroFloatAudit (text : String) : Bool :=
  (wgslLex text).all wgslTokZeroFloat

private theorem listContainsSublist_false_of_head_absent (cs : List Char) (ch : Char) (restP : List Char)
    (habs : ∀ c ∈ cs, c ≠ ch) :
    listContainsSublist cs (ch :: restP) = false := by
  induction cs with
  | nil => rfl
  | cons x xs ih =>
      have hx : (x == ch) = false := beq_false_of_ne (habs x (by simp))
      have hxs : ∀ c ∈ xs, c ≠ ch := fun c hc => habs c (List.mem_cons_of_mem x hc)
      simp only [listContainsSublist, listStartsWith, hx, Bool.false_and, Bool.false_or]
      exact ih hxs

def wgslReservedKeywords : List String :=
  ["let", "var", "if", "else", "for", "fn", "u32", "i32", "vec4", "array", "atomic",
   "select", "countLeadingZeros", "countOneBits", "workgroupBarrier", "atomicAdd",
   "atomicOr", "atomicLoad", "bitcast", "gid", "lid", "wid", "f32", "f16", "f64",
   "sin", "cos", "sqrt", "pow"]

def wfWgslIdent (s : String) : Bool :=
  match s.toList with
  | [] => false
  | c :: rest =>
      isAsciiAlpha c && rest.all isAsciiAlnum &&
      !wgslReservedKeywords.contains s &&
      wgslTokZeroFloat s

def wfWgslExpr : WgslExpr → Bool
  | .litU32 _ | .litI32 _ | .builtin _ => true
  | .var nm | .atomicLoad nm => wfWgslIdent nm
  | .index arr idx => wfWgslIdent arr && wfWgslExpr idx
  | .unop _ e => wfWgslExpr e
  | .binop _ a b => wfWgslExpr a && wfWgslExpr b
  | .select f t c => wfWgslExpr f && wfWgslExpr t && wfWgslExpr c
  | .vec4Make a b c d => wfWgslExpr a && wfWgslExpr b && wfWgslExpr c && wfWgslExpr d

def wfWgslStmtWith (wfSub : List WgslStmt → Bool) : WgslStmt → Bool
  | .letBind nm _ v | .varBind nm _ v | .assignVar nm v
  | .atomicAdd nm v | .atomicOr nm v => wfWgslIdent nm && wfWgslExpr v
  | .assignIndex arr idx v => wfWgslIdent arr && wfWgslExpr idx && wfWgslExpr v
  | .workgroupBarrier => true
  | .ifStmt c t e => wfWgslExpr c && wfSub t && wfSub e
  | .forRange nm sE eE body => wfWgslIdent nm && wfWgslExpr sE && wfWgslExpr eE && wfSub body
  | .block ss => wfSub ss

def wfWgslStmtListWith (wfSub : List WgslStmt → Bool) : List WgslStmt → Bool
  | [] => true
  | s :: rest => wfWgslStmtWith wfSub s && wfWgslStmtListWith wfSub rest

def wfWgslStmtListFuel : Nat → List WgslStmt → Bool
  | 0, _ => false
  | fuel + 1, ss => wfWgslStmtListWith (wfWgslStmtListFuel fuel) ss

def wfWgslStorageBinding (b : WgslStorageBinding) : Bool := wfWgslIdent b.name

def wfWgslWorkgroupVar : WgslWorkgroupVar → Bool
  | .arrayVar nm _ cnt => wfWgslIdent nm && 0 < cnt
  | .atomicU32 nm => wfWgslIdent nm

def wfWgslEntryPoint (e : WgslEntryPoint) : Bool :=
  wfWgslIdent e.name && 0 < e.wx && 0 < e.wy && 0 < e.wz && wfWgslStmtListFuel 32 e.body

def wellFormedWgsl (m : WgslModule) : Bool :=
  m.storageBindings.all wfWgslStorageBinding &&
  m.workgroupVars.all wfWgslWorkgroupVar &&
  m.entries.all wfWgslEntryPoint

/-! ## 4. Canonical Valid W3C WGSL Emitter (`emitWgslText`) & LL(1) Parser (`decodeWgslText`) -/

def wgslTyTok : WgslTy → String
  | .u32 => "u32" | .i32 => "i32" | .vec4u32 => "vec4<u32>"

def wgslAccessTok : WgslAccess → String
  | .read => "read" | .readWrite => "read_write"

def wgslBuiltinTok : WgslBuiltin → String
  | .gidX => "gid.x" | .gidY => "gid.y" | .gidZ => "gid.z"
  | .lidX => "lid.x" | .lidY => "lid.y" | .lidZ => "lid.z"
  | .widX => "wid.x" | .widY => "wid.y" | .widZ => "wid.z"

def wgslUnOpTok : WgslUnOp → String
  | .neg => "-" | .bitNot => "~" | .bitcastI32 => "bitcast<i32>"
  | .bitcastU32 => "bitcast<u32>" | .castU32 => "u32" | .castI32 => "i32"
  | .countLeadingZeros => "countLeadingZeros" | .countOneBits => "countOneBits"

def wgslBinOpTok : WgslBinOp → String
  | .add => "+" | .sub => "-" | .mul => "*"
  | .bitAnd => "&" | .bitOr => "|" | .bitXor => "^"
  | .shl => "<<" | .shr => ">>"
  | .eq => "==" | .ne => "!=" | .lt => "<" | .le => "<=" | .gt => ">" | .ge => ">="

def intToI32LitStr (z : Int) : String :=
  match z with
  | Int.ofNat n => String.ofList (natToDecChars n ++ ['i'])
  | Int.negSucc n => String.ofList ('-' :: (natToDecChars (n + 1) ++ ['i']))

def u32LitStr (n : Nat) : String := String.ofList (natToDecChars n ++ ['u'])

def wgArrayCountCloseStr (cnt : Nat) : String := String.ofList (natToDecChars cnt ++ ['u', '>'])

def emitExprToks : WgslExpr → List String
  | .litU32 n => [u32LitStr n]
  | .litI32 z => [intToI32LitStr z]
  | .var nm => [nm]
  | .builtin b => [wgslBuiltinTok b]
  | .index arr idx => [arr, "["] ++ emitExprToks idx ++ ["]"]
  | .unop op e => [wgslUnOpTok op, "("] ++ emitExprToks e ++ [")"]
  | .binop op a b => ["("] ++ emitExprToks a ++ [wgslBinOpTok op] ++ emitExprToks b ++ [")"]
  | .select f t c =>
      ["select", "("] ++ emitExprToks f ++ [","] ++ emitExprToks t ++ [","] ++ emitExprToks c ++ [")"]
  | .atomicLoad nm => ["atomicLoad", "(", "&", nm, ")"]
  | .vec4Make a b c d =>
      ["vec4<u32>", "("] ++ emitExprToks a ++ [","] ++ emitExprToks b ++ [","] ++
        emitExprToks c ++ [","] ++ emitExprToks d ++ [")"]

def emitStmtWith (emitSub : List WgslStmt → List String) : WgslStmt → List String
  | .letBind nm ty v => ["let", nm, ":", wgslTyTok ty, "="] ++ emitExprToks v ++ [";"]
  | .varBind nm ty v => ["var", nm, ":", wgslTyTok ty, "="] ++ emitExprToks v ++ [";"]
  | .assignVar nm v => [nm, "="] ++ emitExprToks v ++ [";"]
  | .assignIndex arr idx v => [arr, "["] ++ emitExprToks idx ++ ["]", "="] ++ emitExprToks v ++ [";"]
  | .atomicAdd nm v => ["atomicAdd", "(", "&", nm, ","] ++ emitExprToks v ++ [")", ";"]
  | .atomicOr nm v => ["atomicOr", "(", "&", nm, ","] ++ emitExprToks v ++ [")", ";"]
  | .workgroupBarrier => ["workgroupBarrier();"]
  | .ifStmt c t e =>
      ["if", "("] ++ emitExprToks c ++ [")", "{"] ++ emitSub t ++
      ["}", "else", "{"] ++ emitSub e ++ ["}"]
  | .forRange nm sE eE body =>
      ["for", "(", "var", nm, ":", "u32", "="] ++ emitExprToks sE ++ [";", nm, "<"] ++
      emitExprToks eE ++ [";", nm, "=", nm, "+", "1u", ")", "{"] ++ emitSub body ++ ["}"]
  | .block ss => ["{"] ++ emitSub ss ++ ["}"]

def emitStmtListWith (emitSub : List WgslStmt → List String) : List WgslStmt → List String
  | [] => []
  | s :: rest => emitStmtWith emitSub s ++ emitStmtListWith emitSub rest

def emitStmtListToksFuel : Nat → List WgslStmt → List String
  | 0, _ => []
  | fuel + 1, ss => emitStmtListWith (emitStmtListToksFuel fuel) ss

def emitStorageBindingToks (b : WgslStorageBinding) : List String :=
  ["@group(", natToDecStr b.group, ")", "@binding(", natToDecStr b.binding, ")",
   "var<storage,", wgslAccessTok b.access ++ ">", b.name, ":",
   "array<" ++ wgslTyTok b.elemTy ++ ">", ";"]

def emitWorkgroupVarToks : WgslWorkgroupVar → List String
  | .arrayVar nm ty cnt =>
      ["var<workgroup>", nm, ":", "array<" ++ wgslTyTok ty ++ ",", wgArrayCountCloseStr cnt, ";"]
  | .atomicU32 nm =>
      ["var<workgroup>", nm, ":", "atomic<u32>", ";"]

def emitEntryPointToks (e : WgslEntryPoint) : List String :=
  ["@compute", "@workgroup_size(", natToDecStr e.wx, ",", natToDecStr e.wy, ",", natToDecStr e.wz, ")",
   "fn", e.name, "(", "@builtin(global_invocation_id)", "gid", ":", "vec3<u32>", ",",
   "@builtin(local_invocation_id)", "lid", ":", "vec3<u32>", ",",
   "@builtin(workgroup_id)", "wid", ":", "vec3<u32>", ")", "{"] ++
  emitStmtListToksFuel 32 e.body ++ ["}"]

def emitWgslTokens (m : WgslModule) : List String :=
  (m.storageBindings.flatMap emitStorageBindingToks) ++
  (m.workgroupVars.flatMap emitWorkgroupVarToks) ++
  (m.entries.flatMap emitEntryPointToks)

def emitWgslText (m : WgslModule) : String :=
  String.ofList (joinSpaceChars (emitWgslTokens m))

/-! ### Exact LL(1) Parsers -/

def parseU32LitTok (tok : String) : Option Nat :=
  match tok.toList.reverse with
  | 'u' :: revDigits => parseDecChars revDigits.reverse
  | _ => none

def parseI32LitTok (tok : String) : Option Int :=
  match tok.toList.reverse with
  | 'i' :: revRest =>
      match revRest.reverse with
      | '-' :: digits =>
          match parseDecChars digits with
          | some (n + 1) => some (Int.negSucc n)
          | _ => none
      | digits =>
          match parseDecChars digits with
          | some n => some (Int.ofNat n)
          | none => none
  | _ => none

def parseWgArrayCountCloseTok (tok : String) : Option Nat :=
  match tok.toList.reverse with
  | '>' :: 'u' :: revDigits => parseDecChars revDigits.reverse
  | _ => none

def parseTyTok (s : String) : Option WgslTy :=
  if s == "u32" then some .u32
  else if s == "i32" then some .i32
  else if s == "vec4<u32>" then some .vec4u32
  else none

def parseAccessCloseTok (s : String) : Option WgslAccess :=
  if s == "read>" then some .read
  else if s == "read_write>" then some .readWrite
  else none

def parseArrayTyTok (s : String) : Option WgslTy :=
  if s == "array<u32>" then some .u32
  else if s == "array<i32>" then some .i32
  else if s == "array<vec4<u32>>" then some .vec4u32
  else none

def parseWgArrayPrefixTok (s : String) : Option WgslTy :=
  if s == "array<u32," then some .u32
  else if s == "array<i32," then some .i32
  else if s == "array<vec4<u32>," then some .vec4u32
  else none

def parseBuiltinTok (s : String) : Option WgslBuiltin :=
  if s == "gid.x" then some .gidX else if s == "gid.y" then some .gidY else if s == "gid.z" then some .gidZ
  else if s == "lid.x" then some .lidX else if s == "lid.y" then some .lidY else if s == "lid.z" then some .lidZ
  else if s == "wid.x" then some .widX else if s == "wid.y" then some .widY else if s == "wid.z" then some .widZ
  else none

def parseUnOpTok (s : String) : Option WgslUnOp :=
  if s == "-" then some .neg else if s == "~" then some .bitNot
  else if s == "bitcast<i32>" then some .bitcastI32 else if s == "bitcast<u32>" then some .bitcastU32
  else if s == "u32" then some .castU32 else if s == "i32" then some .castI32
  else if s == "countLeadingZeros" then some .countLeadingZeros
  else if s == "countOneBits" then some .countOneBits
  else none

def parseBinOpTok (s : String) : Option WgslBinOp :=
  if s == "+" then some .add else if s == "-" then some .sub else if s == "*" then some .mul
  else if s == "&" then some .bitAnd else if s == "|" then some .bitOr else if s == "^" then some .bitXor
  else if s == "<<" then some .shl else if s == ">>" then some .shr
  else if s == "==" then some .eq else if s == "!=" then some .ne
  else if s == "<" then some .lt else if s == "<=" then some .le
  else if s == ">" then some .gt else if s == ">=" then some .ge
  else none

def parseExprFuel : Nat → List String → Option (WgslExpr × List String)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, tok :: rest =>
      if tok == "(" then
        match parseExprFuel fuel rest with
        | some (a, opTok :: rest1) =>
            match parseBinOpTok opTok with
            | some op =>
                match parseExprFuel fuel rest1 with
                | some (b, ")" :: rest2) => some (.binop op a b, rest2)
                | _ => none
            | none => none
        | _ => none
      else if tok == "select" then
        match rest with
        | "(" :: rest0 =>
            match parseExprFuel fuel rest0 with
            | some (f, "," :: rest1) =>
                match parseExprFuel fuel rest1 with
                | some (t, "," :: rest2) =>
                    match parseExprFuel fuel rest2 with
                    | some (c, ")" :: rest3) => some (.select f t c, rest3)
                    | _ => none
                | _ => none
            | _ => none
        | _ => none
      else if tok == "atomicLoad" then
        match rest with
        | "(" :: "&" :: nm :: ")" :: rest1 =>
            if wfWgslIdent nm then some (.atomicLoad nm, rest1) else none
        | _ => none
      else if tok == "vec4<u32>" then
        match rest with
        | "(" :: rest0 =>
            match parseExprFuel fuel rest0 with
            | some (a, "," :: rest1) =>
                match parseExprFuel fuel rest1 with
                | some (b, "," :: rest2) =>
                    match parseExprFuel fuel rest2 with
                    | some (c, "," :: rest3) =>
                        match parseExprFuel fuel rest3 with
                        | some (d, ")" :: rest4) => some (.vec4Make a b c d, rest4)
                        | _ => none
                    | _ => none
                | _ => none
            | _ => none
        | _ => none
      else
        match parseUnOpTok tok with
        | some uop =>
            match rest with
            | "(" :: rest0 =>
                match parseExprFuel fuel rest0 with
                | some (e, ")" :: rest1) => some (.unop uop e, rest1)
                | _ => none
            | _ => none
        | none =>
            match parseBuiltinTok tok with
            | some b => some (.builtin b, rest)
            | none =>
                match parseU32LitTok tok with
                | some n => some (.litU32 n, rest)
                | none =>
                    match parseI32LitTok tok with
                    | some z => some (.litI32 z, rest)
                    | none =>
                        if wfWgslIdent tok then
                          match rest with
                          | "[" :: rest0 =>
                              match parseExprFuel fuel rest0 with
                              | some (idx, "]" :: rest1) => some (.index tok idx, rest1)
                              | _ => none
                          | _ => some (.var tok, rest)
                        else none

def parseStmtsFuel : Nat → List String → Option (List WgslStmt × List String)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, tok :: rest =>
      if tok == "}" then some ([], tok :: rest)
      else if tok == "let" then
        match rest with
        | nm :: ":" :: tyTok :: "=" :: rest0 =>
            if wfWgslIdent nm then
              match parseTyTok tyTok, parseExprFuel (fuel + 1) rest0 with
              | some ty, some (v, ";" :: rest1) =>
                  match parseStmtsFuel fuel rest1 with
                  | some (ss, tail) => some (.letBind nm ty v :: ss, tail)
                  | none => none
              | _, _ => none
            else none
        | _ => none
      else if tok == "var" then
        match rest with
        | nm :: ":" :: tyTok :: "=" :: rest0 =>
            if wfWgslIdent nm then
              match parseTyTok tyTok, parseExprFuel (fuel + 1) rest0 with
              | some ty, some (v, ";" :: rest1) =>
                  match parseStmtsFuel fuel rest1 with
                  | some (ss, tail) => some (.varBind nm ty v :: ss, tail)
                  | none => none
              | _, _ => none
            else none
        | _ => none
      else if tok == "atomicAdd" then
        match rest with
        | "(" :: "&" :: nm :: "," :: rest0 =>
            if wfWgslIdent nm then
              match parseExprFuel (fuel + 1) rest0 with
              | some (v, ")" :: ";" :: rest1) =>
                  match parseStmtsFuel fuel rest1 with
                  | some (ss, tail) => some (.atomicAdd nm v :: ss, tail)
                  | none => none
              | _ => none
            else none
        | _ => none
      else if tok == "atomicOr" then
        match rest with
        | "(" :: "&" :: nm :: "," :: rest0 =>
            if wfWgslIdent nm then
              match parseExprFuel (fuel + 1) rest0 with
              | some (v, ")" :: ";" :: rest1) =>
                  match parseStmtsFuel fuel rest1 with
                  | some (ss, tail) => some (.atomicOr nm v :: ss, tail)
                  | none => none
              | _ => none
            else none
        | _ => none
      else if tok == "workgroupBarrier();" then
        match parseStmtsFuel fuel rest with
        | some (ss, tail) => some (.workgroupBarrier :: ss, tail)
        | none => none
      else if tok == "if" then
        match rest with
        | "(" :: rest0 =>
            match parseExprFuel (fuel + 1) rest0 with
            | some (c, ")" :: "{" :: rest1) =>
                match parseStmtsFuel fuel rest1 with
                | some (tBody, "}" :: "else" :: "{" :: rest2) =>
                    match parseStmtsFuel fuel rest2 with
                    | some (eBody, "}" :: rest3) =>
                        match parseStmtsFuel fuel rest3 with
                        | some (ss, tail) => some (.ifStmt c tBody eBody :: ss, tail)
                        | none => none
                    | _ => none
                | _ => none
            | _ => none
        | _ => none
      else if tok == "for" then
        match rest with
        | "(" :: "var" :: nm :: ":" :: "u32" :: "=" :: rest0 =>
            if wfWgslIdent nm then
              match parseExprFuel (fuel + 1) rest0 with
              | some (sE, ";" :: nm1 :: "<" :: rest1) =>
                  if nm1 == nm then
                    match parseExprFuel (fuel + 1) rest1 with
                    | some (eE, ";" :: nm2 :: "=" :: nm3 :: "+" :: "1u" :: ")" :: "{" :: rest2) =>
                        if nm2 == nm && nm3 == nm then
                          match parseStmtsFuel fuel rest2 with
                          | some (body, "}" :: rest3) =>
                              match parseStmtsFuel fuel rest3 with
                              | some (ss, tail) => some (.forRange nm sE eE body :: ss, tail)
                              | none => none
                          | _ => none
                        else none
                    | _ => none
                  else none
              | _ => none
            else none
        | _ => none
      else if tok == "{" then
        match parseStmtsFuel fuel rest with
        | some (inner, "}" :: rest1) =>
            match parseStmtsFuel fuel rest1 with
            | some (ss, tail) => some (.block inner :: ss, tail)
            | none => none
        | _ => none
      else if wfWgslIdent tok then
        match rest with
        | "=" :: rest0 =>
            match parseExprFuel (fuel + 1) rest0 with
            | some (v, ";" :: rest1) =>
                match parseStmtsFuel fuel rest1 with
                | some (ss, tail) => some (.assignVar tok v :: ss, tail)
                | none => none
            | _ => none
        | "[" :: rest0 =>
            match parseExprFuel (fuel + 1) rest0 with
            | some (idx, "]" :: "=" :: rest1) =>
                match parseExprFuel (fuel + 1) rest1 with
                | some (v, ";" :: rest2) =>
                    match parseStmtsFuel fuel rest2 with
                    | some (ss, tail) => some (.assignIndex tok idx v :: ss, tail)
                    | none => none
                | _ => none
            | _ => none
        | _ => none
      else none

def parseStorageBindingsFuel : Nat → List String → List WgslStorageBinding × List String
  | 0, toks => ([], toks)
  | _, [] => ([], [])
  | fuel + 1, tok :: rest =>
      if tok == "@group(" then
        match rest with
        | gTok :: ")" :: "@binding(" :: bTok :: ")" :: "var<storage," :: accTok :: nm :: ":" :: tyTok :: ";" :: rest1 =>
            match parseNatTok gTok, parseNatTok bTok, parseAccessCloseTok accTok, parseArrayTyTok tyTok with
            | some g, some b, some acc, some ty =>
                if wfWgslIdent nm then
                  let (more, tail) := parseStorageBindingsFuel fuel rest1
                  ({ group := g, binding := b, access := acc, name := nm, elemTy := ty } :: more, tail)
                else ([], tok :: rest)
            | _, _, _, _ => ([], tok :: rest)
        | _ => ([], tok :: rest)
      else ([], tok :: rest)

def parseWorkgroupVarsFuel : Nat → List String → List WgslWorkgroupVar × List String
  | 0, toks => ([], toks)
  | _, [] => ([], [])
  | fuel + 1, tok :: rest =>
      if tok == "var<workgroup>" then
        match rest with
        | nm :: ":" :: tyOrAtom :: rest1 =>
            if tyOrAtom == "atomic<u32>" then
              match rest1 with
              | ";" :: rest2 =>
                  if wfWgslIdent nm then
                    let (more, tail) := parseWorkgroupVarsFuel fuel rest2
                    (.atomicU32 nm :: more, tail)
                  else ([], tok :: rest)
              | _ => ([], tok :: rest)
            else
              match rest1 with
              | cntTok :: ";" :: rest2 =>
                  match parseWgArrayPrefixTok tyOrAtom, parseWgArrayCountCloseTok cntTok with
                  | some ty, some cnt =>
                      if wfWgslIdent nm && 0 < cnt then
                        let (more, tail) := parseWorkgroupVarsFuel fuel rest2
                        (.arrayVar nm ty cnt :: more, tail)
                      else ([], tok :: rest)
                  | _, _ => ([], tok :: rest)
              | _ => ([], tok :: rest)
        | _ => ([], tok :: rest)
      else ([], tok :: rest)

def parseEntriesFuel : Nat → List String → Option (List WgslEntryPoint × List String)
  | 0, [] => some ([], [])
  | 0, _ => none
  | _, [] => some ([], [])
  | fuel + 1,
    "@compute" :: "@workgroup_size(" :: wxTok :: "," :: wyTok :: "," :: wzTok :: ")" ::
    "fn" :: nm :: "(" :: "@builtin(global_invocation_id)" :: "gid" :: ":" :: "vec3<u32>" :: "," ::
    "@builtin(local_invocation_id)" :: "lid" :: ":" :: "vec3<u32>" :: "," ::
    "@builtin(workgroup_id)" :: "wid" :: ":" :: "vec3<u32>" :: ")" :: "{" :: rest =>
      match parseNatTok wxTok, parseNatTok wyTok, parseNatTok wzTok with
      | some wx, some wy, some wz =>
          if wfWgslIdent nm && 0 < wx && 0 < wy && 0 < wz then
            match parseStmtsFuel (rest.length + 1) rest with
            | some (body, "}" :: rest1) =>
                match parseEntriesFuel fuel rest1 with
                | some (more, tail) =>
                    some ({ name := nm, wx := wx, wy := wy, wz := wz, body := body } :: more, tail)
                | none => none
            | _ => none
          else none
      | _, _, _ => none
  | _, _ => none

def decodeWgslText (text : String) : Option WgslModule :=
  let toks := wgslLex text
  let fuel := toks.length + 1
  let (sbs, rest1) := parseStorageBindingsFuel fuel toks
  let (wgvs, rest2) := parseWorkgroupVarsFuel fuel rest1
  match parseEntriesFuel fuel rest2 with
  | some (entries, []) => some { storageBindings := sbs, workgroupVars := wgvs, entries := entries }
  | _ => none

/-! ## 5. Kernel-Checked Proofs: `wgsl_text_zero_float` and `decode_emit_wgsl` -/

def wgslTokClean (tok : String) : Prop :=
  tok.toList ≠ [] ∧ (∀ c ∈ tok.toList, c ≠ ' ') ∧ wgslTokZeroFloat tok = true

private theorem litTok_clean (s : String) (hne : s.toList ≠ []) (hno : ∀ c ∈ s.toList, c ≠ ' ')
    (hzf : wgslTokZeroFloat s = true) : wgslTokClean s := ⟨hne, hno, hzf⟩

private theorem safeLitChar_clean (cs : List Char) (hne : cs ≠ [])
    (hall : ∀ c ∈ cs, isAsciiDigit c = true ∨ c = '-' ∨ c = 'u' ∨ c = 'i' ∨ c = '>') :
    wgslTokClean (String.ofList cs) := by
  have hno : ∀ ch : Char,
      ch = ' ' ∨ ch = 'f' ∨ ch = 'v' ∨ ch = 'm' ∨ ch = 's' ∨ ch = 'c' ∨ ch = 'p' →
      ∀ c ∈ cs, c ≠ ch := by
    intro ch hch c hc heq
    subst heq
    rcases hall c hc with hd | rfl | rfl | rfl | rfl
    · unfold isAsciiDigit at hd
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hd
      rcases hch with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> simp at hd
    all_goals (rcases hch with h | h | h | h | h | h | h <;> cases h)
  refine ⟨by rw [String.toList_ofList]; exact hne,
          by rw [String.toList_ofList]; exact hno ' ' (Or.inl rfl), ?_⟩
  unfold wgslTokZeroFloat wgslForbiddenFloatPats
  rw [String.toList_ofList]
  have hf1 := listContainsSublist_false_of_head_absent cs 'f' ['3', '2'] (hno 'f' (by simp))
  have hf2 := listContainsSublist_false_of_head_absent cs 'f' ['1', '6'] (hno 'f' (by simp))
  have hf3 := listContainsSublist_false_of_head_absent cs 'f' ['6', '4'] (hno 'f' (by simp))
  have hv1 := listContainsSublist_false_of_head_absent cs 'v' ['e', 'c', '2', '<', 'f'] (hno 'v' (by simp))
  have hv2 := listContainsSublist_false_of_head_absent cs 'v' ['e', 'c', '3', '<', 'f'] (hno 'v' (by simp))
  have hv3 := listContainsSublist_false_of_head_absent cs 'v' ['e', 'c', '4', '<', 'f'] (hno 'v' (by simp))
  have hm1 := listContainsSublist_false_of_head_absent cs 'm' ['a', 't', '2', 'x'] (hno 'm' (by simp))
  have hm2 := listContainsSublist_false_of_head_absent cs 'm' ['a', 't', '3', 'x'] (hno 'm' (by simp))
  have hm3 := listContainsSublist_false_of_head_absent cs 'm' ['a', 't', '4', 'x'] (hno 'm' (by simp))
  have hs1 := listContainsSublist_false_of_head_absent cs 's' ['i', 'n', '('] (hno 's' (by simp))
  have hc1 := listContainsSublist_false_of_head_absent cs 'c' ['o', 's', '('] (hno 'c' (by simp))
  have hs2 := listContainsSublist_false_of_head_absent cs 's' ['q', 'r', 't', '('] (hno 's' (by simp))
  have hp1 := listContainsSublist_false_of_head_absent cs 'p' ['o', 'w', '('] (hno 'p' (by simp))
  simp [hf1, hf2, hf3, hv1, hv2, hv3, hm1, hm2, hm3, hs1, hc1, hs2, hp1]

private theorem natToDecStr_clean (n : Nat) : wgslTokClean (natToDecStr n) :=
  safeLitChar_clean (natToDecChars n) (natToDecChars_nonempty n)
    (fun c hc => Or.inl (List.all_eq_true.mp (natToDecChars_all_digits n) c hc))

private theorem u32LitStr_clean (n : Nat) : wgslTokClean (u32LitStr n) :=
  safeLitChar_clean (natToDecChars n ++ ['u']) (by simp) (fun c hc => by
    simp only [List.mem_append, List.mem_singleton] at hc
    rcases hc with hd | rfl
    · exact Or.inl (List.all_eq_true.mp (natToDecChars_all_digits n) c hd)
    · exact Or.inr (Or.inr (Or.inl rfl)))

private theorem intToI32LitStr_clean (z : Int) : wgslTokClean (intToI32LitStr z) := by
  cases z with
  | ofNat n =>
      exact safeLitChar_clean (natToDecChars n ++ ['i']) (by simp) (fun c hc => by
        simp only [List.mem_append, List.mem_singleton] at hc
        rcases hc with hd | rfl
        · exact Or.inl (List.all_eq_true.mp (natToDecChars_all_digits n) c hd)
        · exact Or.inr (Or.inr (Or.inr (Or.inl rfl))))
  | negSucc n =>
      exact safeLitChar_clean ('-' :: (natToDecChars (n + 1) ++ ['i'])) (by simp) (fun c hc => by
        simp only [List.mem_cons, List.mem_append, List.not_mem_nil, or_false] at hc
        rcases hc with rfl | hd | rfl
        · exact Or.inr (Or.inl rfl)
        · exact Or.inl (List.all_eq_true.mp (natToDecChars_all_digits (n + 1)) c hd)
        · exact Or.inr (Or.inr (Or.inr (Or.inl rfl))))

private theorem wgArrayCountCloseStr_clean (cnt : Nat) : wgslTokClean (wgArrayCountCloseStr cnt) :=
  safeLitChar_clean (natToDecChars cnt ++ ['u', '>']) (by simp) (fun c hc => by
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hc
    rcases hc with hd | rfl | rfl
    · exact Or.inl (List.all_eq_true.mp (natToDecChars_all_digits cnt) c hd)
    · exact Or.inr (Or.inr (Or.inl rfl))
    · exact Or.inr (Or.inr (Or.inr (Or.inr rfl))))

private theorem wfWgslIdent_clean (s : String) (h : wfWgslIdent s = true) : wgslTokClean s := by
  unfold wfWgslIdent at h
  cases hcs : s.toList with
  | nil => simp [hcs] at h
  | cons c rest =>
      simp only [hcs, Bool.and_eq_true, List.all_eq_true] at h
      refine ⟨by rw [hcs]; simp, ?_, h.2⟩
      intro x hx
      rw [hcs, List.mem_cons] at hx
      rcases hx with rfl | hmem
      · intro heq; subst heq; simp [isAsciiAlpha] at h
      · have hal := h.1.1.2 x hmem
        intro heq; subst heq; simp [isAsciiAlnum, isAsciiAlpha, isAsciiDigit] at hal

private theorem emitExprToks_clean (e : WgslExpr) (h : wfWgslExpr e = true) :
    ∀ t ∈ emitExprToks e, wgslTokClean t := by
  induction e with
  | litU32 n =>
      intro t ht; simp only [emitExprToks, List.mem_singleton] at ht; subst ht; exact u32LitStr_clean n
  | litI32 z =>
      intro t ht; simp only [emitExprToks, List.mem_singleton] at ht; subst ht; exact intToI32LitStr_clean z
  | var nm =>
      intro t ht; simp only [emitExprToks, List.mem_singleton] at ht; subst ht; exact wfWgslIdent_clean _ h
  | builtin b =>
      intro t ht; simp only [emitExprToks, List.mem_singleton] at ht; subst ht
      cases b <;> refine ⟨by decide, by decide, by decide⟩
  | index arr idx ih =>
      simp only [wfWgslExpr, Bool.and_eq_true] at h
      intro t ht
      simp only [emitExprToks, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with ((rfl | rfl) | hidx) | rfl
      · exact wfWgslIdent_clean _ h.1
      · refine ⟨by decide, by decide, by decide⟩
      · exact ih h.2 t hidx
      · refine ⟨by decide, by decide, by decide⟩
  | unop op e ih =>
      intro t ht
      simp only [emitExprToks, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with ((rfl | rfl) | he) | rfl
      · cases op <;> refine ⟨by decide, by decide, by decide⟩
      · refine ⟨by decide, by decide, by decide⟩
      · exact ih h t he
      · refine ⟨by decide, by decide, by decide⟩
  | binop op a b iha ihb =>
      simp only [wfWgslExpr, Bool.and_eq_true] at h
      intro t ht
      simp only [emitExprToks, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with (((rfl | ha) | rfl) | hb) | rfl
      · refine ⟨by decide, by decide, by decide⟩
      · exact iha h.1 t ha
      · cases op <;> refine ⟨by decide, by decide, by decide⟩
      · exact ihb h.2 t hb
      · refine ⟨by decide, by decide, by decide⟩
  | select f t' c ihf iht ihc =>
      simp only [wfWgslExpr, Bool.and_eq_true] at h
      intro tok htok
      simp only [emitExprToks, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at htok
      rcases htok with ((((((rfl | rfl) | hf) | rfl) | ht2) | rfl) | hc) | rfl
      · refine ⟨by decide, by decide, by decide⟩
      · refine ⟨by decide, by decide, by decide⟩
      · exact ihf h.1.1 tok hf
      · refine ⟨by decide, by decide, by decide⟩
      · exact iht h.1.2 tok ht2
      · refine ⟨by decide, by decide, by decide⟩
      · exact ihc h.2 tok hc
      · refine ⟨by decide, by decide, by decide⟩
  | atomicLoad nm =>
      intro t ht
      simp only [emitExprToks, List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with rfl | rfl | rfl | rfl | rfl
      · refine ⟨by decide, by decide, by decide⟩
      · refine ⟨by decide, by decide, by decide⟩
      · refine ⟨by decide, by decide, by decide⟩
      · exact wfWgslIdent_clean _ h
      · refine ⟨by decide, by decide, by decide⟩
  | vec4Make a b c d iha ihb ihc ihd =>
      simp only [wfWgslExpr, Bool.and_eq_true] at h
      intro t ht
      simp only [emitExprToks, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ht
      rcases ht with ((((((((rfl | rfl) | ha) | rfl) | hb) | rfl) | hc) | rfl) | hd) | rfl
      · refine ⟨by decide, by decide, by decide⟩
      · refine ⟨by decide, by decide, by decide⟩
      · exact iha h.1.1.1 t ha
      · refine ⟨by decide, by decide, by decide⟩
      · exact ihb h.1.1.2 t hb
      · refine ⟨by decide, by decide, by decide⟩
      · exact ihc h.1.2 t hc
      · refine ⟨by decide, by decide, by decide⟩
      · exact ihd h.2 t hd
      · refine ⟨by decide, by decide, by decide⟩

private theorem wgslTyTok_clean (ty : WgslTy) : wgslTokClean (wgslTyTok ty) := by
  cases ty <;> refine ⟨by decide, by decide, by decide⟩

private theorem emitStmtListToksFuel_clean :
    ∀ (fuel : Nat) (ss : List WgslStmt),
      wfWgslStmtListFuel fuel ss = true →
      ∀ t ∈ emitStmtListToksFuel fuel ss, wgslTokClean t := by
  intro fuel
  induction fuel with
  | zero => intro ss h; simp [wfWgslStmtListFuel] at h
  | succ f' ih =>
      intro ss
      induction ss with
      | nil => intro _ t ht; simp [emitStmtListToksFuel, emitStmtListWith] at ht
      | cons s rest ihr =>
          intro hwf t ht
          simp only [wfWgslStmtListFuel, wfWgslStmtListWith, Bool.and_eq_true] at hwf
          simp only [emitStmtListToksFuel, emitStmtListWith, List.mem_append] at ht
          rcases ht with hs | hrest
          · cases s with
            | letBind nm ty v | varBind nm ty v =>
                simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                simp only [emitStmtWith, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hs
                rcases hs with ((rfl | rfl | rfl | rfl | rfl) | hv) | rfl
                · refine ⟨by decide, by decide, by decide⟩
                · exact wfWgslIdent_clean _ hwf.1.1
                · refine ⟨by decide, by decide, by decide⟩
                · exact wgslTyTok_clean ty
                · refine ⟨by decide, by decide, by decide⟩
                · exact emitExprToks_clean v hwf.1.2 t hv
                · refine ⟨by decide, by decide, by decide⟩
            | assignVar nm v =>
                simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                simp only [emitStmtWith, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hs
                rcases hs with ((rfl | rfl) | hv) | rfl
                · exact wfWgslIdent_clean _ hwf.1.1
                · refine ⟨by decide, by decide, by decide⟩
                · exact emitExprToks_clean v hwf.1.2 t hv
                · refine ⟨by decide, by decide, by decide⟩
            | assignIndex arr idx v =>
                simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                simp only [emitStmtWith, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hs
                rcases hs with ((((rfl | rfl) | hi) | (rfl | rfl)) | hv) | rfl
                · exact wfWgslIdent_clean _ hwf.1.1.1
                · refine ⟨by decide, by decide, by decide⟩
                · exact emitExprToks_clean idx hwf.1.1.2 t hi
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · exact emitExprToks_clean v hwf.1.2 t hv
                · refine ⟨by decide, by decide, by decide⟩
            | atomicAdd nm v | atomicOr nm v =>
                simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                simp only [emitStmtWith, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hs
                rcases hs with ((rfl | rfl | rfl | rfl | rfl) | hv) | (rfl | rfl)
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · exact wfWgslIdent_clean _ hwf.1.1
                · refine ⟨by decide, by decide, by decide⟩
                · exact emitExprToks_clean v hwf.1.2 t hv
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
            | workgroupBarrier =>
                simp only [emitStmtWith, List.mem_singleton] at hs; subst hs
                refine ⟨by decide, by decide, by decide⟩
            | ifStmt c tb eb =>
                simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                simp only [emitStmtWith, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hs
                rcases hs with ((((((rfl | rfl) | hc) | (rfl | rfl)) | htb) | (rfl | rfl | rfl)) | heb) | rfl
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · exact emitExprToks_clean c hwf.1.1.1 t hc
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · exact ih tb hwf.1.1.2 t htb
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · exact ih eb hwf.1.2 t heb
                · refine ⟨by decide, by decide, by decide⟩
            | forRange nm sE eE body =>
                simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                simp only [emitStmtWith, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hs
                rcases hs with ((((((rfl | rfl | rfl | rfl | rfl | rfl | rfl) | hsE) | (rfl | rfl | rfl)) | heE) |
                                (rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl)) | hbd) | rfl
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · exact wfWgslIdent_clean _ hwf.1.1.1.1
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · exact emitExprToks_clean sE hwf.1.1.1.2 t hsE
                · refine ⟨by decide, by decide, by decide⟩
                · exact wfWgslIdent_clean _ hwf.1.1.1.1
                · refine ⟨by decide, by decide, by decide⟩
                · exact emitExprToks_clean eE hwf.1.1.2 t heE
                · refine ⟨by decide, by decide, by decide⟩
                · exact wfWgslIdent_clean _ hwf.1.1.1.1
                · refine ⟨by decide, by decide, by decide⟩
                · exact wfWgslIdent_clean _ hwf.1.1.1.1
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · refine ⟨by decide, by decide, by decide⟩
                · exact ih body hwf.1.2 t hbd
                · refine ⟨by decide, by decide, by decide⟩
            | block inner =>
                simp only [emitStmtWith, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hs
                rcases hs with (rfl | hi) | rfl
                · refine ⟨by decide, by decide, by decide⟩
                · exact ih inner hwf.1 t hi
                · refine ⟨by decide, by decide, by decide⟩
          · exact ihr hwf.2 t hrest

private theorem emitWgslTokens_clean (m : WgslModule) (hwf : wellFormedWgsl m = true) :
    ∀ t ∈ emitWgslTokens m, wgslTokClean t := by
  unfold wellFormedWgsl at hwf
  simp only [Bool.and_eq_true, List.all_eq_true] at hwf
  rcases hwf with ⟨⟨hsb, hwgv⟩, hent⟩
  intro t ht
  unfold emitWgslTokens at ht
  simp only [List.mem_append, List.mem_flatMap] at ht
  rcases ht with (⟨b, hb, htb⟩ | ⟨w, hw, htw⟩) | ⟨e, he, hte⟩
  · have hwfB := hsb b hb
    unfold emitStorageBindingToks at htb
    simp only [List.mem_cons, List.not_mem_nil, or_false] at htb
    rcases htb with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · refine ⟨by decide, by decide, by decide⟩
    · exact natToDecStr_clean b.group
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · exact natToDecStr_clean b.binding
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · cases b.access <;> refine ⟨by decide, by decide, by decide⟩
    · exact wfWgslIdent_clean _ hwfB
    · refine ⟨by decide, by decide, by decide⟩
    · cases b.elemTy <;> refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
  · have hwfW := hwgv w hw
    cases w with
    | arrayVar nm ty cnt =>
        simp only [wfWgslWorkgroupVar, Bool.and_eq_true] at hwfW
        simp only [emitWorkgroupVarToks, List.mem_cons, List.not_mem_nil, or_false] at htw
        rcases htw with rfl | rfl | rfl | rfl | rfl | rfl
        · refine ⟨by decide, by decide, by decide⟩
        · exact wfWgslIdent_clean _ hwfW.1
        · refine ⟨by decide, by decide, by decide⟩
        · cases ty <;> refine ⟨by decide, by decide, by decide⟩
        · exact wgArrayCountCloseStr_clean cnt
        · refine ⟨by decide, by decide, by decide⟩
    | atomicU32 nm =>
        simp only [emitWorkgroupVarToks, List.mem_cons, List.not_mem_nil, or_false] at htw
        rcases htw with rfl | rfl | rfl | rfl | rfl
        · refine ⟨by decide, by decide, by decide⟩
        · exact wfWgslIdent_clean _ hwfW
        · refine ⟨by decide, by decide, by decide⟩
        · refine ⟨by decide, by decide, by decide⟩
        · refine ⟨by decide, by decide, by decide⟩
  · have hwfE := hent e he
    unfold wfWgslEntryPoint at hwfE
    simp only [Bool.and_eq_true] at hwfE
    unfold emitEntryPointToks at hte
    simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hte
    rcases hte with ((rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                      rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
                      rfl | rfl | rfl | rfl | rfl) | hbd) | rfl
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · exact natToDecStr_clean e.wx
    · refine ⟨by decide, by decide, by decide⟩
    · exact natToDecStr_clean e.wy
    · refine ⟨by decide, by decide, by decide⟩
    · exact natToDecStr_clean e.wz
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · exact wfWgslIdent_clean _ hwfE.1.1.1.1
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · refine ⟨by decide, by decide, by decide⟩
    · exact emitStmtListToksFuel_clean 32 e.body hwfE.2 t hbd
    · refine ⟨by decide, by decide, by decide⟩

/-- **Theorem (`wgsl_text_zero_float`)**:
    For EVERY well-formed pure-integer `WgslModule sh`, the emitted W3C WGSL shader text
    passes `wgslTextZeroFloatAudit` unconditionally (ZERO float types or transcendental calls)! -/
theorem wgsl_text_zero_float (sh : WgslModule) (hwf : wellFormedWgsl sh = true) :
    wgslTextZeroFloatAudit (emitWgslText sh) = true := by
  have hclean := emitWgslTokens_clean sh hwf
  unfold wgslTextZeroFloatAudit emitWgslText
  rw [wgslLex_joinSpaceChars (emitWgslTokens sh) (fun s hs => ⟨(hclean s hs).1, (hclean s hs).2.1⟩)]
  rw [List.all_eq_true]
  exact fun t ht => (hclean t ht).2.2

/-! ### Exact Round-Trip Proof (`decode_emit_wgsl`) -/

private theorem parseU32LitTok_u32LitStr (n : Nat) :
    parseU32LitTok (u32LitStr n) = some n := by
  unfold parseU32LitTok u32LitStr
  rw [String.toList_ofList, List.reverse_append]
  simp only [List.reverse_cons, List.reverse_nil, List.nil_append, List.singleton_append,
             List.reverse_reverse]
  exact parseDecChars_natToDecChars n

private theorem parseI32LitTok_intToI32LitStr (z : Int) :
    parseI32LitTok (intToI32LitStr z) = some z := by
  unfold parseI32LitTok intToI32LitStr
  cases z with
  | ofNat n =>
      rw [String.toList_ofList, List.reverse_append]
      simp only [List.reverse_cons, List.reverse_nil, List.nil_append, List.singleton_append,
                 List.reverse_reverse]
      have hd := natToDecChars_all_digits n
      have hne := natToDecChars_nonempty n
      have hdec := parseDecChars_natToDecChars n
      cases hcs : natToDecChars n with
      | nil => exact absurd hcs hne
      | cons c rest =>
          rw [hcs] at hd hdec
          simp only [List.all_cons, Bool.and_eq_true] at hd
          have hneDash : c ≠ '-' := by intro h; subst h; simp [isAsciiDigit] at hd
          split
          · rename_i heq; cases heq; exact absurd rfl hneDash
          · rw [hdec]
  | negSucc n =>
      rw [String.toList_ofList, List.reverse_cons, List.reverse_append]
      simp only [List.reverse_cons, List.reverse_nil, List.nil_append,
                 List.cons_append, List.reverse_append, List.reverse_reverse]
      rw [parseDecChars_natToDecChars (n + 1)]

private theorem parseWgArrayCountCloseTok_ok (cnt : Nat) :
    parseWgArrayCountCloseTok (wgArrayCountCloseStr cnt) = some cnt := by
  unfold parseWgArrayCountCloseTok wgArrayCountCloseStr
  rw [String.toList_ofList, List.reverse_append]
  simp only [List.reverse_cons, List.reverse_nil, List.nil_append,
             List.cons_append, List.reverse_reverse]
  exact parseDecChars_natToDecChars cnt

private theorem wfWgslIdent_disjoint_from_prefix (nm : String) (h : wfWgslIdent nm = true) :
    nm ≠ "(" ∧ nm ≠ "select" ∧ nm ≠ "atomicLoad" ∧ nm ≠ "vec4<u32>" ∧
    parseUnOpTok nm = none ∧ parseBuiltinTok nm = none ∧
    parseU32LitTok nm = none ∧ parseI32LitTok nm = none := by
  unfold wfWgslIdent at h
  cases hcs : nm.toList with
  | nil => simp [hcs] at h
  | cons c rest =>
      simp only [hcs, Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true'] at h
      have hcAlpha : isAsciiAlpha c = true := h.1.1.1
      have hallAlnum : ∀ x ∈ rest, isAsciiAlnum x = true := h.1.1.2
      have hnotKw : wgslReservedKeywords.contains nm = false := h.1.2
      have hnotDigit : isAsciiDigit c = false := by
        unfold isAsciiAlpha at hcAlpha; unfold isAsciiDigit
        simp only [Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hcAlpha
        simp only [Bool.and_eq_false_iff, decide_eq_false_iff_not]
        have hlt : ∀ a b : Char, a ≤ b ↔ a.toNat ≤ b.toNat := fun _ _ => Iff.rfl
        simp only [hlt] at hcAlpha ⊢
        change ((97 ≤ c.toNat ∧ c.toNat ≤ 122) ∨ (65 ≤ c.toNat ∧ c.toNat ≤ 90)) ∨ c = '_' at hcAlpha
        change ¬(48 ≤ c.toNat) ∨ ¬(c.toNat ≤ 57)
        rcases hcAlpha with (⟨h1, h2⟩ | ⟨h1, h2⟩) | rfl
        · omega
        · omega
        · decide
      have hneOfBadHead : ∀ s : String, ∀ ch : Char, s.toList.head? = some ch → isAsciiAlpha ch = false → nm ≠ s := by
        intro s ch hs hna heq
        have : nm.toList.head? = some c := by rw [hcs]; rfl
        rw [heq, hs] at this; cases this; simp [hcAlpha] at hna
      have hneOfBadChar : ∀ s : String, ∀ ch : Char, ch ∈ s.toList → isAsciiAlnum ch = false → nm ≠ s := by
        intro s ch hmem hna heq
        rw [← heq, hcs, List.mem_cons] at hmem
        rcases hmem with rfl | hr
        · simp [isAsciiAlnum, hcAlpha] at hna
        · have := hallAlnum ch hr; simp [this] at hna
      have hneOfKw : ∀ s : String, wgslReservedKeywords.contains s = true → nm ≠ s := by
        intro s hs heq; rw [heq] at hnotKw; rw [hs] at hnotKw; cases hnotKw
      refine ⟨hneOfBadHead "(" '(' rfl rfl,
              hneOfKw "select" (by decide),
              hneOfKw "atomicLoad" (by decide),
              hneOfBadChar "vec4<u32>" '<' (by decide) rfl, ?_, ?_, ?_, ?_⟩
      · unfold parseUnOpTok
        simp only [beq_iff_eq,
          hneOfBadHead "-" '-' rfl rfl, hneOfBadHead "~" '~' rfl rfl,
          hneOfBadChar "bitcast<i32>" '<' (by decide) rfl,
          hneOfBadChar "bitcast<u32>" '<' (by decide) rfl,
          hneOfKw "u32" (by decide), hneOfKw "i32" (by decide),
          hneOfKw "countLeadingZeros" (by decide), hneOfKw "countOneBits" (by decide),
          ↓reduceIte]
      · unfold parseBuiltinTok
        simp only [beq_iff_eq,
          hneOfBadChar "gid.x" '.' (by decide) rfl, hneOfBadChar "gid.y" '.' (by decide) rfl,
          hneOfBadChar "gid.z" '.' (by decide) rfl, hneOfBadChar "lid.x" '.' (by decide) rfl,
          hneOfBadChar "lid.y" '.' (by decide) rfl, hneOfBadChar "lid.z" '.' (by decide) rfl,
          hneOfBadChar "wid.x" '.' (by decide) rfl, hneOfBadChar "wid.y" '.' (by decide) rfl,
          hneOfBadChar "wid.z" '.' (by decide) rfl, ↓reduceIte]
      · unfold parseU32LitTok
        cases hr : nm.toList.reverse with
        | nil => rfl
        | cons ch revD =>
            by_cases hch : ch = 'u'
            · subst hch
              have h1 : nm.toList = revD.reverse ++ ['u'] := by
                have := congrArg List.reverse hr; simpa using this
              rw [hcs] at h1
              change parseDecChars revD.reverse = none
              cases hrr : revD.reverse with
              | nil => rfl
              | cons d ds =>
                  rw [hrr] at h1; cases h1
                  simp [parseDecChars, parseDecCharsAux, hnotDigit]
            · split
              · rename_i heq; cases heq; exact absurd rfl hch
              · rfl
      · unfold parseI32LitTok
        cases hr : nm.toList.reverse with
        | nil => rfl
        | cons ch revR =>
            by_cases hch : ch = 'i'
            · subst hch
              have h1 : nm.toList = revR.reverse ++ ['i'] := by
                have := congrArg List.reverse hr; simpa using this
              rw [hcs] at h1
              cases hrr : revR.reverse with
              | nil =>
                  change (match revR.reverse with | '-' :: _ => _ | _ => _) = none
                  rw [hrr]; rfl
              | cons d ds =>
                  rw [hrr] at h1; cases h1
                  have hnotDash : c ≠ '-' := by intro heq; subst heq; simp [isAsciiAlpha] at hcAlpha
                  change (match revR.reverse with | '-' :: _ => _ | _ => _) = none
                  rw [hrr]
                  split
                  · rename_i rest' heq; cases heq; exact absurd rfl hnotDash
                  · simp [parseDecChars, parseDecCharsAux, hnotDigit]
            · split
              · rename_i heq; cases heq; exact absurd rfl hch
              · rfl

private theorem u32LitStr_disjoint (n : Nat) :
    u32LitStr n ≠ "(" ∧ u32LitStr n ≠ "select" ∧ u32LitStr n ≠ "atomicLoad" ∧
    u32LitStr n ≠ "vec4<u32>" ∧ parseUnOpTok (u32LitStr n) = none ∧
    parseBuiltinTok (u32LitStr n) = none := by
  have hd := natToDecChars_all_digits n
  have hne := natToDecChars_nonempty n
  cases hcs : natToDecChars n with
  | nil => exact absurd hcs hne
  | cons c rest =>
      have hc : isAsciiDigit c = true := by rw [hcs] at hd; simp at hd; exact hd.1
      have hfirst : (u32LitStr n).toList.head? = some c := by
        unfold u32LitStr; rw [String.toList_ofList, hcs]; rfl
      have hneChar : ∀ s : String, ∀ c0 : Char, s.toList.head? = some c0 → isAsciiDigit c0 = false →
          u32LitStr n ≠ s := by
        intro s c0 hs hnd heq
        rw [heq, hs] at hfirst; cases hfirst; simp [hc] at hnd
      refine ⟨hneChar "(" '(' rfl rfl, hneChar "select" 's' rfl rfl,
              hneChar "atomicLoad" 'a' rfl rfl, hneChar "vec4<u32>" 'v' rfl rfl, ?_, ?_⟩
      · unfold parseUnOpTok
        simp only [beq_iff_eq,
          hneChar "-" '-' rfl rfl, hneChar "~" '~' rfl rfl,
          hneChar "bitcast<i32>" 'b' rfl rfl, hneChar "bitcast<u32>" 'b' rfl rfl,
          hneChar "u32" 'u' rfl rfl, hneChar "i32" 'i' rfl rfl,
          hneChar "countLeadingZeros" 'c' rfl rfl, hneChar "countOneBits" 'c' rfl rfl,
          ↓reduceIte]
      · unfold parseBuiltinTok
        simp only [beq_iff_eq,
          hneChar "gid.x" 'g' rfl rfl, hneChar "gid.y" 'g' rfl rfl, hneChar "gid.z" 'g' rfl rfl,
          hneChar "lid.x" 'l' rfl rfl, hneChar "lid.y" 'l' rfl rfl, hneChar "lid.z" 'l' rfl rfl,
          hneChar "wid.x" 'w' rfl rfl, hneChar "wid.y" 'w' rfl rfl, hneChar "wid.z" 'w' rfl rfl,
          ↓reduceIte]

private theorem intToI32LitStr_disjoint (z : Int) :
    intToI32LitStr z ≠ "(" ∧ intToI32LitStr z ≠ "select" ∧ intToI32LitStr z ≠ "atomicLoad" ∧
    intToI32LitStr z ≠ "vec4<u32>" ∧ parseUnOpTok (intToI32LitStr z) = none ∧
    parseBuiltinTok (intToI32LitStr z) = none ∧ parseU32LitTok (intToI32LitStr z) = none := by
  have hlast : (intToI32LitStr z).toList.reverse.head? = some 'i' := by
    cases z <;> simp [intToI32LitStr, List.reverse_append]
  have hneLast : ∀ s : String, s.toList.reverse.head? ≠ some 'i' → intToI32LitStr z ≠ s := by
    intro s hs heq; rw [heq] at hlast; exact hs hlast
  have hparseU : parseU32LitTok (intToI32LitStr z) = none := by
    unfold parseU32LitTok
    cases hr : (intToI32LitStr z).toList.reverse with
    | nil => rfl
    | cons ch tl => rw [hr] at hlast; cases hlast; rfl
  refine ⟨hneLast "(" (by decide), hneLast "select" (by decide), hneLast "atomicLoad" (by decide),
          hneLast "vec4<u32>" (by decide), ?_, ?_, hparseU⟩
  · unfold parseUnOpTok
    simp only [beq_iff_eq,
      hneLast "-" (by decide), hneLast "~" (by decide),
      hneLast "bitcast<i32>" (by decide), hneLast "bitcast<u32>" (by decide),
      hneLast "u32" (by decide), hneLast "i32" (by decide),
      hneLast "countLeadingZeros" (by decide), hneLast "countOneBits" (by decide),
      ↓reduceIte]
  · unfold parseBuiltinTok
    simp only [beq_iff_eq,
      hneLast "gid.x" (by decide), hneLast "gid.y" (by decide), hneLast "gid.z" (by decide),
      hneLast "lid.x" (by decide), hneLast "lid.y" (by decide), hneLast "lid.z" (by decide),
      hneLast "wid.x" (by decide), hneLast "wid.y" (by decide), hneLast "wid.z" (by decide),
      ↓reduceIte]

def exprDepth : WgslExpr → Nat
  | .litU32 _ | .litI32 _ | .var _ | .builtin _ | .atomicLoad _ => 1
  | .index _ idx | .unop _ idx => exprDepth idx + 1
  | .binop _ a b => max (exprDepth a) (exprDepth b) + 1
  | .select f t c => max (exprDepth f) (max (exprDepth t) (exprDepth c)) + 1
  | .vec4Make a b c d => max (max (exprDepth a) (exprDepth b)) (max (exprDepth c) (exprDepth d)) + 1

private theorem exprDepth_le_len (e : WgslExpr) : exprDepth e ≤ (emitExprToks e).length := by
  induction e with
  | litU32 _ | litI32 _ | var _ | builtin _ | atomicLoad _ => simp [exprDepth, emitExprToks]
  | index _ idx ih | unop _ idx ih => simp [exprDepth, emitExprToks]; omega
  | binop _ a b iha ihb => simp [exprDepth, emitExprToks]; omega
  | select f t c ihf iht ihc => simp [exprDepth, emitExprToks]; omega
  | vec4Make a b c d iha ihb ihc ihd => simp [exprDepth, emitExprToks]; omega

private theorem parseExprFuel_emitExprToks (e : WgslExpr) (hwf : wfWgslExpr e = true)
    (rest : List String) (hrest : rest.head? ≠ some "[") :
    ∀ fuel, exprDepth e ≤ fuel →
      parseExprFuel fuel (emitExprToks e ++ rest) = some (e, rest) := by
  induction e generalizing rest with
  | litU32 n =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          have hd := u32LitStr_disjoint n
          unfold emitExprToks parseExprFuel
          simp only [List.singleton_append, beq_iff_eq, hd.1, hd.2.1, hd.2.2.1, hd.2.2.2.1,
                     ↓reduceIte, hd.2.2.2.2.1, hd.2.2.2.2.2, parseU32LitTok_u32LitStr]
  | litI32 z =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          have hd := intToI32LitStr_disjoint z
          unfold emitExprToks parseExprFuel
          simp only [List.singleton_append, beq_iff_eq, hd.1, hd.2.1, hd.2.2.1, hd.2.2.2.1,
                     ↓reduceIte, hd.2.2.2.2.1, hd.2.2.2.2.2.1, hd.2.2.2.2.2.2, parseI32LitTok_intToI32LitStr]
  | var nm =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          have hnm : wfWgslIdent nm = true := hwf
          have hd := wfWgslIdent_disjoint_from_prefix nm hnm
          unfold emitExprToks parseExprFuel
          simp only [List.singleton_append, beq_iff_eq, hd.1, hd.2.1, hd.2.2.1, hd.2.2.2.1,
                     ↓reduceIte, hd.2.2.2.2.1, hd.2.2.2.2.2.1, hd.2.2.2.2.2.2.1,
                     hd.2.2.2.2.2.2.2, hnm]
          cases rest with
          | nil => rfl
          | cons r0 rs =>
              have hne : r0 ≠ "[" := fun h => hrest (by rw [h]; rfl)
              split
              · rename_i _ heq; cases heq; exact absurd rfl hne
              · rfl
  | builtin b =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          cases b <;> rfl
  | index arr idx ih =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          simp only [wfWgslExpr, Bool.and_eq_true] at hwf
          have hd := wfWgslIdent_disjoint_from_prefix arr hwf.1
          have hrec := ih hwf.2 ("]" :: rest) (by simp) f' (by simp [exprDepth] at hf; omega)
          unfold emitExprToks parseExprFuel
          simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                     hd.1, hd.2.1, hd.2.2.1, hd.2.2.2.1, ↓reduceIte, hd.2.2.2.2.1,
                     hd.2.2.2.2.2.1, hd.2.2.2.2.2.2.1, hd.2.2.2.2.2.2.2, hwf.1, hrec]
  | unop op e ih =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          have hrec := ih hwf (")" :: rest) (by simp) f' (by simp [exprDepth] at hf; omega)
          cases op <;> (unfold emitExprToks parseExprFuel; simp [wgslUnOpTok, parseUnOpTok, hrec])
  | binop op a b iha ihb =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          simp only [wfWgslExpr, Bool.and_eq_true] at hwf
          have hopNe : wgslBinOpTok op ≠ "[" := by cases op <;> decide
          have hopParse : parseBinOpTok (wgslBinOpTok op) = some op := by cases op <;> rfl
          have ha := iha hwf.1 (wgslBinOpTok op :: (emitExprToks b ++ ")" :: rest))
            (by simp [hopNe]) f' (by simp [exprDepth] at hf; omega)
          have hb := ihb hwf.2 (")" :: rest) (by simp) f' (by simp [exprDepth] at hf; omega)
          unfold emitExprToks parseExprFuel
          simp only [List.append_assoc, List.cons_append, List.nil_append, beq_self_eq_true,
                     ↓reduceIte, ha, hopParse, hb]
  | select f t c ihf iht ihc =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          simp only [wfWgslExpr, Bool.and_eq_true] at hwf
          have h1 := ihf hwf.1.1 ("," :: (emitExprToks t ++ "," :: (emitExprToks c ++ ")" :: rest)))
            (by simp) f' (by simp [exprDepth] at hf; omega)
          have h2 := iht hwf.1.2 ("," :: (emitExprToks c ++ ")" :: rest))
            (by simp) f' (by simp [exprDepth] at hf; omega)
          have h3 := ihc hwf.2 (")" :: rest) (by simp) f' (by simp [exprDepth] at hf; omega)
          unfold emitExprToks parseExprFuel
          simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                     show ("select" : String) ≠ "(" by decide, ↓reduceIte, h1, h2, h3]
  | atomicLoad nm =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          have hnm : wfWgslIdent nm = true := hwf
          unfold emitExprToks parseExprFuel
          simp [hnm]
  | vec4Make a b c d iha ihb ihc ihd =>
      intro fuel hf
      cases fuel with
      | zero => simp [exprDepth] at hf
      | succ f' =>
          simp only [wfWgslExpr, Bool.and_eq_true] at hwf
          have h1 := iha hwf.1.1.1 ("," :: (emitExprToks b ++ "," :: (emitExprToks c ++ "," :: (emitExprToks d ++ ")" :: rest))))
            (by simp) f' (by simp [exprDepth] at hf; omega)
          have h2 := ihb hwf.1.1.2 ("," :: (emitExprToks c ++ "," :: (emitExprToks d ++ ")" :: rest)))
            (by simp) f' (by simp [exprDepth] at hf; omega)
          have h3 := ihc hwf.1.2 ("," :: (emitExprToks d ++ ")" :: rest))
            (by simp) f' (by simp [exprDepth] at hf; omega)
          have h4 := ihd hwf.2 (")" :: rest) (by simp) f' (by simp [exprDepth] at hf; omega)
          unfold emitExprToks parseExprFuel
          simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                     show ("vec4<u32>" : String) ≠ "(" by decide,
                     show ("vec4<u32>" : String) ≠ "select" by decide,
                     show ("vec4<u32>" : String) ≠ "atomicLoad" by decide,
                     ↓reduceIte, h1, h2, h3, h4]

private theorem wfWgslIdent_stmt_disjoint (nm : String) (h : wfWgslIdent nm = true) :
    nm ≠ "}" ∧ nm ≠ "let" ∧ nm ≠ "var" ∧ nm ≠ "atomicAdd" ∧ nm ≠ "atomicOr" ∧
    nm ≠ "workgroupBarrier();" ∧ nm ≠ "if" ∧ nm ≠ "for" ∧ nm ≠ "{" := by
  unfold wfWgslIdent at h
  cases hcs : nm.toList with
  | nil => simp [hcs] at h
  | cons c rest =>
      simp only [hcs, Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true'] at h
      have hcAlpha := h.1.1.1
      have hallAlnum := h.1.1.2
      have hnotKw := h.1.2
      have hneOfBadHead : ∀ s : String, ∀ ch : Char, s.toList.head? = some ch → isAsciiAlpha ch = false → nm ≠ s := by
        intro s ch hs hna heq
        have : nm.toList.head? = some c := by rw [hcs]; rfl
        rw [heq, hs] at this; cases this; simp [hcAlpha] at hna
      have hneOfBadChar : ∀ s : String, ∀ ch : Char, ch ∈ s.toList → isAsciiAlnum ch = false → nm ≠ s := by
        intro s ch hmem hna heq
        rw [← heq, hcs, List.mem_cons] at hmem
        rcases hmem with rfl | hr
        · simp [isAsciiAlnum, hcAlpha] at hna
        · have := hallAlnum ch hr; simp [this] at hna
      have hneOfKw : ∀ s : String, wgslReservedKeywords.contains s = true → nm ≠ s := by
        intro s hs heq; rw [heq] at hnotKw; rw [hs] at hnotKw; cases hnotKw
      exact ⟨hneOfBadHead "}" '}' rfl rfl,
             hneOfKw "let" (by decide), hneOfKw "var" (by decide),
             hneOfKw "atomicAdd" (by decide), hneOfKw "atomicOr" (by decide),
             hneOfBadChar "workgroupBarrier();" '(' (by decide) rfl,
             hneOfKw "if" (by decide), hneOfKw "for" (by decide),
             hneOfBadHead "{" '{' rfl rfl⟩

private theorem parseStmtsFuel_emitStmtList :
    ∀ (d : Nat) (ss : List WgslStmt),
      wfWgslStmtListFuel d ss = true →
      ∀ (rest : List String) (pf : Nat),
        (emitStmtListToksFuel d ss).length < pf →
        parseStmtsFuel pf (emitStmtListToksFuel d ss ++ "}" :: rest) = some (ss, "}" :: rest) := by
  intro d
  induction d with
  | zero => intro ss h; simp [wfWgslStmtListFuel] at h
  | succ d' ihd =>
      intro ss
      induction ss with
      | nil =>
          intro _ rest pf hpf
          cases pf with
          | zero => omega
          | succ pf' => rfl
      | cons s tl ihtl =>
          intro hwf rest pf hpf
          cases pf with
          | zero => omega
          | succ pf' =>
              simp only [wfWgslStmtListFuel, wfWgslStmtListWith, Bool.and_eq_true] at hwf
              simp only [emitStmtListToksFuel, emitStmtListWith] at hpf ⊢
              rw [List.append_assoc]
              cases s with
              | letBind nm ty v =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                  simp only [emitStmtWith] at hpf ⊢
                  have hty : parseTyTok (wgslTyTok ty) = some ty := by cases ty <;> rfl
                  have hvLen := exprDepth_le_len v
                  have hv := parseExprFuel_emitExprToks v hwf.1.2
                    (";" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest)) (by simp) (pf' + 1)
                    (by simp [List.length_append] at hpf; omega)
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel, List.length_append] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                             show ("let" : String) ≠ "}" by decide,
                             hwf.1.1, ↓reduceIte, hty, hv, emitStmtListToksFuel] at htl ⊢
                  rw [htl]
              | varBind nm ty v =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                  simp only [emitStmtWith] at hpf ⊢
                  have hty : parseTyTok (wgslTyTok ty) = some ty := by cases ty <;> rfl
                  have hvLen := exprDepth_le_len v
                  have hv := parseExprFuel_emitExprToks v hwf.1.2
                    (";" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest)) (by simp) (pf' + 1)
                    (by simp [List.length_append] at hpf; omega)
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel, List.length_append] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                             show ("var" : String) ≠ "}" by decide,
                             show ("var" : String) ≠ "let" by decide,
                             hwf.1.1, ↓reduceIte, hty, hv, emitStmtListToksFuel] at htl ⊢
                  rw [htl]
              | assignVar nm v =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                  simp only [emitStmtWith] at hpf ⊢
                  have hdis := wfWgslIdent_stmt_disjoint nm hwf.1.1
                  have hvLen := exprDepth_le_len v
                  have hv := parseExprFuel_emitExprToks v hwf.1.2
                    (";" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest)) (by simp) (pf' + 1)
                    (by simp [List.length_append] at hpf; omega)
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel, List.length_append] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                             hdis.1, hdis.2.1, hdis.2.2.1, hdis.2.2.2.1, hdis.2.2.2.2.1,
                             hdis.2.2.2.2.2.1, hdis.2.2.2.2.2.2.1, hdis.2.2.2.2.2.2.2.1,
                             hdis.2.2.2.2.2.2.2.2, hwf.1.1, ↓reduceIte, hv, emitStmtListToksFuel] at htl ⊢
                  rw [htl]
              | assignIndex arr idx v =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                  simp only [emitStmtWith] at hpf ⊢
                  have hdis := wfWgslIdent_stmt_disjoint arr hwf.1.1.1
                  have hiLen := exprDepth_le_len idx
                  have hvLen := exprDepth_le_len v
                  have hi := parseExprFuel_emitExprToks idx hwf.1.1.2
                    ("]" :: "=" :: (emitExprToks v ++ ";" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest)))
                    (by simp) (pf' + 1) (by simp [List.length_append] at hpf; omega)
                  have hv := parseExprFuel_emitExprToks v hwf.1.2
                    (";" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest))
                    (by simp) (pf' + 1) (by simp [List.length_append] at hpf; omega)
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel, List.length_append] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                             hdis.1, hdis.2.1, hdis.2.2.1, hdis.2.2.2.1, hdis.2.2.2.2.1,
                             hdis.2.2.2.2.2.1, hdis.2.2.2.2.2.2.1, hdis.2.2.2.2.2.2.2.1,
                             hdis.2.2.2.2.2.2.2.2, hwf.1.1.1, ↓reduceIte, hi, hv, emitStmtListToksFuel] at htl ⊢
                  rw [htl]
              | atomicAdd nm v =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                  simp only [emitStmtWith] at hpf ⊢
                  have hvLen := exprDepth_le_len v
                  have hv := parseExprFuel_emitExprToks v hwf.1.2
                    (")" :: ";" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest))
                    (by simp) (pf' + 1) (by simp [List.length_append] at hpf; omega)
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel, List.length_append] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                             show ("atomicAdd" : String) ≠ "}" by decide,
                             show ("atomicAdd" : String) ≠ "let" by decide,
                             show ("atomicAdd" : String) ≠ "var" by decide,
                             hwf.1.1, ↓reduceIte, hv, emitStmtListToksFuel] at htl ⊢
                  rw [htl]
              | atomicOr nm v =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                  simp only [emitStmtWith] at hpf ⊢
                  have hvLen := exprDepth_le_len v
                  have hv := parseExprFuel_emitExprToks v hwf.1.2
                    (")" :: ";" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest))
                    (by simp) (pf' + 1) (by simp [List.length_append] at hpf; omega)
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel, List.length_append] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                             show ("atomicOr" : String) ≠ "}" by decide,
                             show ("atomicOr" : String) ≠ "let" by decide,
                             show ("atomicOr" : String) ≠ "var" by decide,
                             show ("atomicOr" : String) ≠ "atomicAdd" by decide,
                             hwf.1.1, ↓reduceIte, hv, emitStmtListToksFuel] at htl ⊢
                  rw [htl]
              | workgroupBarrier =>
                  simp only [emitStmtWith] at hpf ⊢
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.singleton_append, beq_iff_eq,
                             show ("workgroupBarrier();" : String) ≠ "}" by decide,
                             show ("workgroupBarrier();" : String) ≠ "let" by decide,
                             show ("workgroupBarrier();" : String) ≠ "var" by decide,
                             show ("workgroupBarrier();" : String) ≠ "atomicAdd" by decide,
                             show ("workgroupBarrier();" : String) ≠ "atomicOr" by decide,
                             ↓reduceIte, emitStmtListToksFuel] at htl ⊢
                  rw [htl]
              | ifStmt c tb eb =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                  simp only [emitStmtWith] at hpf ⊢
                  have hcLen := exprDepth_le_len c
                  have hc := parseExprFuel_emitExprToks c hwf.1.1.1
                    (")" :: "{" :: (emitStmtListToksFuel d' tb ++ "}" :: "else" :: "{" ::
                      (emitStmtListToksFuel d' eb ++ "}" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest))))
                    (by simp) (pf' + 1) (by simp [List.length_append] at hpf; omega)
                  have htb := ihd tb hwf.1.1.2
                    ("else" :: "{" :: (emitStmtListToksFuel d' eb ++ "}" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest)))
                    pf' (by simp [List.length_append] at hpf; omega)
                  have heb := ihd eb hwf.1.2
                    (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest)
                    pf' (by simp [List.length_append] at hpf; omega)
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel, List.length_append] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                             show ("if" : String) ≠ "}" by decide,
                             show ("if" : String) ≠ "let" by decide,
                             show ("if" : String) ≠ "var" by decide,
                             show ("if" : String) ≠ "atomicAdd" by decide,
                             show ("if" : String) ≠ "atomicOr" by decide,
                             show ("if" : String) ≠ "workgroupBarrier();" by decide,
                             ↓reduceIte, hc, htb, heb, emitStmtListToksFuel] at htl ⊢
                  rw [htl]
              | forRange nm sE eE body =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at hwf
                  simp only [emitStmtWith] at hpf ⊢
                  have hsLen := exprDepth_le_len sE
                  have heLen := exprDepth_le_len eE
                  have hsE := parseExprFuel_emitExprToks sE hwf.1.1.1.2
                    (";" :: nm :: "<" :: (emitExprToks eE ++ ";" :: nm :: "=" :: nm :: "+" :: "1u" :: ")" :: "{" ::
                      (emitStmtListToksFuel d' body ++ "}" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest))))
                    (by simp) (pf' + 1) (by simp [List.length_append] at hpf; omega)
                  have heE := parseExprFuel_emitExprToks eE hwf.1.1.2
                    (";" :: nm :: "=" :: nm :: "+" :: "1u" :: ")" :: "{" ::
                      (emitStmtListToksFuel d' body ++ "}" :: (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest)))
                    (by simp) (pf' + 1) (by simp [List.length_append] at hpf; omega)
                  have hbd := ihd body hwf.1.2
                    (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest)
                    pf' (by simp [List.length_append] at hpf; omega)
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel, List.length_append] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                             show ("for" : String) ≠ "}" by decide,
                             show ("for" : String) ≠ "let" by decide,
                             show ("for" : String) ≠ "var" by decide,
                             show ("for" : String) ≠ "atomicAdd" by decide,
                             show ("for" : String) ≠ "atomicOr" by decide,
                             show ("for" : String) ≠ "workgroupBarrier();" by decide,
                             show ("for" : String) ≠ "if" by decide,
                             hwf.1.1.1.1, beq_self_eq_true, Bool.and_self, ↓reduceIte, hsE, heE, hbd, emitStmtListToksFuel] at htl ⊢
                  rw [htl]
              | block inner =>
                  simp only [wfWgslStmtWith] at hwf
                  simp only [emitStmtWith] at hpf ⊢
                  have hin := ihd inner hwf.1 (emitStmtListWith (emitStmtListToksFuel d') tl ++ "}" :: rest)
                    pf' (by simp [List.length_append] at hpf; omega)
                  have htl := ihtl hwf.2 rest pf' (by simp [emitStmtListToksFuel, List.length_append] at hpf ⊢; omega)
                  unfold parseStmtsFuel
                  simp only [List.append_assoc, List.cons_append, List.nil_append, beq_iff_eq,
                             show ("{" : String) ≠ "}" by decide,
                             show ("{" : String) ≠ "let" by decide,
                             show ("{" : String) ≠ "var" by decide,
                             show ("{" : String) ≠ "atomicAdd" by decide,
                             show ("{" : String) ≠ "atomicOr" by decide,
                             show ("{" : String) ≠ "workgroupBarrier();" by decide,
                             show ("{" : String) ≠ "if" by decide,
                             show ("{" : String) ≠ "for" by decide,
                             ↓reduceIte, hin, emitStmtListToksFuel] at htl ⊢
                  rw [htl]

private theorem parseStorageBindings_emit (sbs : List WgslStorageBinding)
    (hwf : sbs.all wfWgslStorageBinding = true) (tail : List String)
    (htail : tail.head? ≠ some "@group(") :
    ∀ fuel, sbs.length < fuel →
      parseStorageBindingsFuel fuel (sbs.flatMap emitStorageBindingToks ++ tail) = (sbs, tail) := by
  induction sbs with
  | nil =>
      intro fuel hf
      cases fuel with
      | zero => omega
      | succ f' =>
          cases tail with
          | nil => rfl
          | cons t0 ts =>
              have hne : t0 ≠ "@group(" := fun h => htail (by rw [h]; rfl)
              unfold parseStorageBindingsFuel
              simp [hne]
  | cons b rest ih =>
      intro fuel hf
      cases fuel with
      | zero => omega
      | succ f' =>
          simp only [List.all_cons, Bool.and_eq_true] at hwf
          have hacc : parseAccessCloseTok (wgslAccessTok b.access ++ ">") = some b.access := by
            cases b.access <;> rfl
          have hty : parseArrayTyTok ("array<" ++ wgslTyTok b.elemTy ++ ">") = some b.elemTy := by
            cases b.elemTy <;> rfl
          have hnm : wfWgslIdent b.name = true := hwf.1
          have hrec := ih hwf.2 f' (by simp at hf; omega)
          unfold parseStorageBindingsFuel
          simp only [List.flatMap_cons, emitStorageBindingToks, List.cons_append, List.nil_append,
                     beq_self_eq_true, ↓reduceIte, parseNatTok_natToDecStr, hacc, hty, hnm, hrec]

private theorem parseWorkgroupVars_emit (wgvs : List WgslWorkgroupVar)
    (hwf : wgvs.all wfWgslWorkgroupVar = true) (tail : List String)
    (htail : tail.head? ≠ some "var<workgroup>") :
    ∀ fuel, wgvs.length < fuel →
      parseWorkgroupVarsFuel fuel (wgvs.flatMap emitWorkgroupVarToks ++ tail) = (wgvs, tail) := by
  induction wgvs with
  | nil =>
      intro fuel hf
      cases fuel with
      | zero => omega
      | succ f' =>
          cases tail with
          | nil => rfl
          | cons t0 ts =>
              have hne : t0 ≠ "var<workgroup>" := fun h => htail (by rw [h]; rfl)
              unfold parseWorkgroupVarsFuel
              simp [hne]
  | cons w rest ih =>
      intro fuel hf
      cases fuel with
      | zero => omega
      | succ f' =>
          simp only [List.all_cons, Bool.and_eq_true] at hwf
          have hrec := ih hwf.2 f' (by simp at hf; omega)
          cases w with
          | atomicU32 nm =>
              unfold parseWorkgroupVarsFuel
              have hnm : wfWgslIdent nm = true := hwf.1
              simp only [List.flatMap_cons, emitWorkgroupVarToks, List.cons_append, List.nil_append,
                         beq_self_eq_true, ↓reduceIte, hnm, hrec]
          | arrayVar nm ty cnt =>
              simp only [wfWgslWorkgroupVar, Bool.and_eq_true] at hwf
              have hpfx : parseWgArrayPrefixTok ("array<" ++ wgslTyTok ty ++ ",") = some ty := by
                cases ty <;> rfl
              have hneAtom : "array<" ++ wgslTyTok ty ++ "," ≠ "atomic<u32>" := by
                cases ty <;> decide
              unfold parseWorkgroupVarsFuel
              simp only [List.flatMap_cons, emitWorkgroupVarToks, List.cons_append, List.nil_append,
                         beq_self_eq_true, beq_iff_eq, hneAtom, ↓reduceIte, hpfx,
                         parseWgArrayCountCloseTok_ok, hwf.1.1, hwf.1.2, Bool.and_self, hrec]

private theorem parseEntries_emit (es : List WgslEntryPoint)
    (hwf : es.all wfWgslEntryPoint = true) :
    ∀ fuel, es.length < fuel →
      parseEntriesFuel fuel (es.flatMap emitEntryPointToks) = some (es, []) := by
  induction es with
  | nil =>
      intro fuel hf
      cases fuel with
      | zero => omega
      | succ f' => rfl
  | cons e rest ih =>
      intro fuel hf
      cases fuel with
      | zero => omega
      | succ f' =>
          simp only [List.all_cons, Bool.and_eq_true] at hwf
          have he := hwf.1
          unfold wfWgslEntryPoint at he
          simp only [Bool.and_eq_true] at he
          have hrec := ih hwf.2 f' (by simp at hf; omega)
          have hbd := parseStmtsFuel_emitStmtList 32 e.body he.2
            (rest.flatMap emitEntryPointToks)
            ((emitStmtListToksFuel 32 e.body ++ "}" :: rest.flatMap emitEntryPointToks).length + 1)
            (by simp [List.length_append]; omega)
          unfold parseEntriesFuel
          simp only [List.flatMap_cons, emitEntryPointToks, List.append_assoc, List.cons_append,
                     List.nil_append, parseNatTok_natToDecStr, he.1.1.1.1, he.1.1.1.2, he.1.1.2,
                     he.1.2, Bool.and_self, ↓reduceIte, hbd, hrec]

private theorem flatMap_length_ge (xs : List α) (f : α → List β) (hpos : ∀ x ∈ xs, 1 ≤ (f x).length) :
    xs.length ≤ (xs.flatMap f).length := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
      simp only [List.flatMap_cons, List.length_append, List.length_cons]
      have h1 := hpos x (by simp)
      have h2 := ih (fun y hy => hpos y (List.mem_cons_of_mem x hy))
      omega

/-- **Theorem (`decode_emit_wgsl`)**:
    For EVERY well-formed pure-integer `WgslModule sh`, `decodeWgslText (emitWgslText sh) = some sh`! -/
theorem decode_emit_wgsl (sh : WgslModule) (hwf : wellFormedWgsl sh = true) :
    decodeWgslText (emitWgslText sh) = some sh := by
  have hclean := emitWgslTokens_clean sh hwf
  unfold decodeWgslText emitWgslText
  rw [wgslLex_joinSpaceChars (emitWgslTokens sh) (fun s hs => ⟨(hclean s hs).1, (hclean s hs).2.1⟩)]
  unfold wellFormedWgsl at hwf
  simp only [Bool.and_eq_true] at hwf
  unfold emitWgslTokens
  dsimp only
  rw [List.append_assoc]
  let toks := (sh.storageBindings.flatMap emitStorageBindingToks) ++
              ((sh.workgroupVars.flatMap emitWorkgroupVarToks) ++
              (sh.entries.flatMap emitEntryPointToks))
  have hlenSB : sh.storageBindings.length < toks.length + 1 := by
    have h1 := flatMap_length_ge sh.storageBindings emitStorageBindingToks (fun b _ => by simp [emitStorageBindingToks])
    simp only [toks, List.length_append]; omega
  have hlenWG : sh.workgroupVars.length < toks.length + 1 := by
    have h1 := flatMap_length_ge sh.workgroupVars emitWorkgroupVarToks (fun w _ => by cases w <;> simp [emitWorkgroupVarToks])
    simp only [toks, List.length_append]; omega
  have hlenEN : sh.entries.length < toks.length + 1 := by
    have h1 := flatMap_length_ge sh.entries emitEntryPointToks (fun e _ => by simp [emitEntryPointToks])
    simp only [toks, List.length_append]; omega
  have hheadWG : (sh.workgroupVars.flatMap emitWorkgroupVarToks ++ sh.entries.flatMap emitEntryPointToks).head? ≠ some "@group(" := by
    cases h1 : sh.workgroupVars with
    | nil =>
        cases h2 : sh.entries with
        | nil => simp
        | cons e _ => simp [emitEntryPointToks]
    | cons w _ => cases w <;> simp [emitWorkgroupVarToks]
  have hheadEN : (sh.entries.flatMap emitEntryPointToks).head? ≠ some "var<workgroup>" := by
    cases h2 : sh.entries with
    | nil => simp
    | cons e _ => simp [emitEntryPointToks]
  have h1 := parseStorageBindings_emit sh.storageBindings hwf.1.1
    (sh.workgroupVars.flatMap emitWorkgroupVarToks ++ sh.entries.flatMap emitEntryPointToks)
    hheadWG (toks.length + 1) hlenSB
  have h2 := parseWorkgroupVars_emit sh.workgroupVars hwf.1.2
    (sh.entries.flatMap emitEntryPointToks) hheadEN (toks.length + 1) hlenWG
  have h3 := parseEntries_emit sh.entries hwf.2 (toks.length + 1) hlenEN
  change (match parseStorageBindingsFuel (toks.length + 1) toks with
    | (sbs, rest1) =>
      match parseWorkgroupVarsFuel (toks.length + 1) rest1 with
      | (wgvs, rest2) =>
        match parseEntriesFuel (toks.length + 1) rest2 with
        | some (entries, []) => some { storageBindings := sbs, workgroupVars := wgvs, entries := entries }
        | _ => none)
    = some sh
  rw [show parseStorageBindingsFuel (toks.length + 1) toks = _ from h1]
  dsimp only
  rw [h2]
  dsimp only
  rw [h3]

/-! ## 6. Verified Lowering: `ParWgslModule` → `WgslModule` (Multi-Statement Blocks + Distinct `u`/`v`) -/

private def parColWordOff (lay : SoaLayout) (pfx : String) : Nat :=
  match lay.findCol pfx with
  | some c => c.off / 4
  | none => 0

private def declBinOpToWgsl : DeclBinOp → WgslBinOp
  | .add | .addSat => .add | .sub | .subSat => .sub | .mul | .mulSat => .mul
  | .bitAnd => .bitAnd | .bitOr => .bitOr | .bitXor => .bitXor
  | .shl => .shl | .shr => .shr | _ => .add

def typedExprToWgslExprFuel (lay : SoaLayout) (uVar vVar : String) : Nat → TypedExpr → WgslExpr
  | 0, _ => .litI32 0
  -- A word can exceed the WGSL signed literal range. Preserve its bits.
  | _, .lit _ _ _ _ n => .unop .bitcastI32 (.litU32 (n % 2^32))
  | _, .boolLit _ _ _ b => .litI32 (if b then 1 else 0)
  | _, .var _ _ _ _ nm =>
      if nm == uVar then .unop .bitcastI32 (.var "edge_u")
      else if nm == vVar then .unop .bitcastI32 (.var "edge_v")
      else .unop .bitcastI32 (.var "idx")
  | f + 1, .unop _ _ _ _ .prev inner => typedExprToWgslExprFuel lay uVar vVar f inner
  -- Modular negation includes the sign bit of i32.min.
  | f + 1, .unop _ _ _ _ .neg inner =>
      .unop .bitcastI32 (.binop .sub (.litU32 0)
        (.unop .bitcastU32 (typedExprToWgslExprFuel lay uVar vVar f inner)))
  | f + 1, .unop _ _ _ _ .bitNot inner => .unop .bitNot (typedExprToWgslExprFuel lay uVar vVar f inner)
  | f + 1, .binop _ _ _ _ op a b =>
      let ea := typedExprToWgslExprFuel lay uVar vVar f a
      let eb := typedExprToWgslExprFuel lay uVar vVar f b
      match op with
      | .shl | .shr => .binop (declBinOpToWgsl op) ea (.unop .castU32 eb)
      | _ => .binop (declBinOpToWgsl op) ea eb
  | f + 1, .indexGet _ _ _ _ base _ idxE =>
      let wOff := parColWordOff lay ("field." ++ base)
      let eIdx := typedExprToWgslExprFuel lay uVar vVar f idxE
      .unop .bitcastI32 (.index "seg_state" (.binop .add (.litU32 wOff) (.unop .castU32 eIdx)))
  | f + 1, .entityField _ _ _ _ ent _ idxE fld =>
      let wOff := parColWordOff lay ("entity." ++ ent ++ "." ++ fld)
      let eIdx := typedExprToWgslExprFuel lay uVar vVar f idxE
      .unop .bitcastI32 (.index "seg_state" (.binop .add (.litU32 wOff) (.unop .castU32 eIdx)))
  | _, _ => .unop .bitcastI32 (.index "seg_input" (.var "idx"))

def pureKernelToWgslExprFuel (lay : SoaLayout) : Nat → PureKernel → WgslExpr
  | 0, _ => .litI32 0
  | _, .constInt v => .unop .bitcastI32 (.litU32 (BitVec.ofInt 32 v).toNat)
  | _, .addConst c _ | _, .xorConst c _ => .unop .bitcastI32 (.litU32 (BitVec.ofInt 32 c).toNat)
  | _, .addCol pfx _ | _, .xorCol pfx _ =>
      .unop .bitcastI32 (.index "seg_state" (.binop .add (.litU32 (parColWordOff lay pfx)) (.var "idx")))
  | _, .reluClamp pfx _ _ _ =>
      .unop .bitcastI32 (.index "seg_state" (.binop .add (.litU32 (parColWordOff lay pfx)) (.var "idx")))
  | _, .varExpr _ expr _ => typedExprToWgslExprFuel lay "" "" 16 expr
  | _, .edgeExpr uVar vVar expr _ => typedExprToWgslExprFuel lay uVar vVar 16 expr
  | _, .observePixel _ _ _ _ => .litI32 255
  | _, .defectZero eps => .litI32 (Int.ofNat eps)
  | f + 1, .negKernel inner => .unop .neg (pureKernelToWgslExprFuel lay f inner)

def parStmtToWgslStmtsFuel (lay : SoaLayout) : Nat → ParStmt → List WgslStmt
  | 0, _ => [.workgroupBarrier]
  | _, .parShear dom _ tgt op rhs =>
      let card := spaceCard dom
      let wOff := parColWordOff lay tgt.colPrefix
      let rhsE := pureKernelToWgslExprFuel lay 8 rhs
      let binOp : WgslBinOp := match op with | .addEq => .add | .xorEq => .bitXor
      [.block [
        .letBind "idx" .u32 (.builtin .gidX),
        .ifStmt (.binop .lt (.var "idx") (.litU32 card)) [
          -- Shears are operations on words. Avoid signed overflow on hardware.
          .letBind "cur" .u32 (.index "seg_state" (.binop .add (.litU32 wOff) (.var "idx"))),
          .letBind "nxt" .u32 (.binop binOp (.var "cur") (.unop .bitcastU32 rhsE)),
          .assignIndex "seg_state" (.binop .add (.litU32 wOff) (.var "idx")) (.var "nxt")
        ] []
      ]]
  | _, .parMap dom _ _ outs kern =>
      let card := spaceCard dom
      let wOff := match outs.head? with | some c => parColWordOff lay c.colPrefix | none => 0
      let valE := pureKernelToWgslExprFuel lay 8 kern
      [.block [
        .letBind "idx" .u32 (.builtin .gidX),
        .ifStmt (.binop .lt (.var "idx") (.litU32 card)) [
          .assignIndex "seg_state" (.binop .add (.litU32 wOff) (.var "idx")) (.unop .bitcastU32 valE)
        ] []
      ]]
  | _, .parStencil topo _ src dst kern _ =>
      let card := spaceCard topo.space
      let sOff := parColWordOff lay src.colPrefix
      let dOff := parColWordOff lay dst.colPrefix
      [.block [
        .letBind "idx" .u32 (.builtin .gidX),
        .letBind "lid_x" .u32 (.builtin .lidX),
        .ifStmt (.binop .lt (.var "idx") (.litU32 card)) [
          .assignIndex "tile_sram" (.var "lid_x") (.index "seg_state" (.binop .add (.litU32 sOff) (.var "idx")))
        ] [],
        .workgroupBarrier,
        .ifStmt (.binop .lt (.var "idx") (.litU32 card)) [
          .letBind "c_val" .i32 (.unop .bitcastI32 (.index "tile_sram" (.var "lid_x"))),
          .letBind "res" .i32 (.binop .shr (.binop .mul (.litI32 kern.weightCenter) (.var "c_val")) (.litU32 kern.shift)),
          .assignIndex "seg_state" (.binop .add (.litU32 dOff) (.var "idx")) (.unop .bitcastU32 (.var "res"))
        ] []
      ]]
  | _, .parEdgeFlux topo fld amt =>
      let card := spaceCard topo.space
      let wOff := parColWordOff lay fld.colPrefix
      let amtE := pureKernelToWgslExprFuel lay 8 amt
      [.block [
        .ifStmt (.binop .eq (.builtin .gidX) (.litU32 0)) [
          .forRange "edge_u" (.litU32 0) (.litU32 card) [
            .letBind "edge_v" .u32 (.binop .add (.var "edge_u") (.litU32 1)),
            .ifStmt (.binop .lt (.var "edge_v") (.litU32 card)) [
              .letBind "delta" .i32 amtE,
              .letBind "vu" .i32 (.unop .bitcastI32 (.index "seg_state" (.binop .add (.litU32 wOff) (.var "edge_u")))),
              .letBind "vv" .i32 (.unop .bitcastI32 (.index "seg_state" (.binop .add (.litU32 wOff) (.var "edge_v")))),
              .assignIndex "seg_state" (.binop .add (.litU32 wOff) (.var "edge_u"))
                (.unop .bitcastU32 (.binop .sub (.var "vu") (.var "delta"))),
              .assignIndex "seg_state" (.binop .add (.litU32 wOff) (.var "edge_v"))
                (.unop .bitcastU32 (.binop .add (.var "vv") (.var "delta")))
            ] []
          ]
        ] []
      ]]
  | f + 1, .parSpeculate fast chk exact eps =>
      let synE := pureKernelToWgslExprFuel lay 8 chk
      let fastStmts := parStmtToWgslStmtsFuel lay f fast
      let exactStmts := parStmtToWgslStmtsFuel lay f exact
      [.block [
        .letBind "idx" .u32 (.builtin .gidX),
        .letBind "syn" .i32 synE,
        .letBind "miss" .u32 (.select (.litU32 1) (.litU32 0) (.binop .le (.var "syn") (.litI32 (Int.ofNat eps)))),
        .atomicOr "wg_ballot" (.var "miss"),
        .workgroupBarrier,
        .ifStmt (.binop .eq (.atomicLoad "wg_ballot") (.litU32 0)) fastStmts exactStmts
      ]]
  | f + 1, .clockGate _ body =>
      let inner := body.flatMap (fun s =>
        match s with
        | .snapshot [] [] => []
        | other => parStmtToWgslStmtsFuel lay f other)
      if inner.isEmpty then [.workgroupBarrier] else [.block inner]
  | _, _ => [.workgroupBarrier]

/-- A separate dispatch orders the tick update after all state writes. -/
def tickEntry : WgslEntryPoint :=
  { name := "advance_tick", wx := 1, wy := 1, wz := 1,
    body := [.assignIndex "seg_state" (.litU32 0)
      (.binop .add (.index "seg_state" (.litU32 0)) (.litU32 1))] }

def parWgslModuleToWgslIR (m : ParWgslModule) : WgslModule :=
  let bindings : List WgslStorageBinding := [
    { group := 0, binding := 0, access := .read, name := "seg_input", elemTy := .u32 },
    { group := 0, binding := 1, access := .readWrite, name := "seg_state", elemTy := .u32 },
    { group := 0, binding := 2, access := .readWrite, name := "seg_output", elemTy := .u32 },
    { group := 0, binding := 3, access := .read, name := "seg_table", elemTy := .u32 }
  ]
  let wgVars : List WgslWorkgroupVar := [
    .arrayVar "tile_sram" .u32 256,
    .atomicU32 "wg_ballot"
  ]
  let entries : List WgslEntryPoint := m.passes.zipIdx.map fun (ps, idx) =>
    { name := "pass_" ++ natToDecStr idx,
      wx := max 1 ps.workgroupSize,
      wy := 1,
      wz := 1,
      body := parStmtToWgslStmtsFuel m.sourceProg.layout 8 ps.sourceStmt }
  { storageBindings := bindings, workgroupVars := wgVars,
    entries := entries ++ (if m.sourceProg.advanceTick then [tickEntry] else []) }

private theorem typedExprToWgslExprFuel_wf (lay : SoaLayout) (uVar vVar : String) :
    ∀ (f : Nat) (e : TypedExpr), wfWgslExpr (typedExprToWgslExprFuel lay uVar vVar f e) = true := by
  intro f
  induction f with
  | zero => intro _; rfl
  | succ f' ih =>
      intro e
      cases e with
      | lit _ _ _ _ _ | boolLit _ _ _ _ => rfl
      | var _ _ _ _ nm =>
          unfold typedExprToWgslExprFuel
          by_cases h1 : (nm == uVar) = true
          · simp [h1, wfWgslExpr, wfWgslIdent, wgslReservedKeywords, wgslTokZeroFloat,
                  wgslForbiddenFloatPats, listContainsSublist, listStartsWith,
                  isAsciiAlpha, isAsciiAlnum, isAsciiDigit]
          · by_cases h2 : (nm == vVar) = true
            · simp [h1, h2, wfWgslExpr, wfWgslIdent, wgslReservedKeywords, wgslTokZeroFloat,
                    wgslForbiddenFloatPats, listContainsSublist, listStartsWith,
                    isAsciiAlpha, isAsciiAlnum, isAsciiDigit]
            · simp [h1, h2, wfWgslExpr, wfWgslIdent, wgslReservedKeywords, wgslTokZeroFloat,
                    wgslForbiddenFloatPats, listContainsSublist, listStartsWith,
                    isAsciiAlpha, isAsciiAlnum, isAsciiDigit]
      | unop _ _ _ _ op inner =>
          cases op with
          | prev | bitNot => exact ih inner
          | neg => simp [typedExprToWgslExprFuel, wfWgslExpr, ih inner]
          | not | hold => unfold typedExprToWgslExprFuel; decide
      | binop _ _ _ _ op a b =>
          unfold typedExprToWgslExprFuel
          cases op <;> simp [wfWgslExpr, ih a, ih b]
      | indexGet _ _ _ _ _ _ idxE | entityField _ _ _ _ _ _ idxE _ =>
          unfold typedExprToWgslExprFuel
          simp [wfWgslExpr, ih idxE]; decide
      | _ => rfl

private theorem pureKernelToWgslExprFuel_wf (lay : SoaLayout) :
    ∀ (f : Nat) (k : PureKernel), wfWgslExpr (pureKernelToWgslExprFuel lay f k) = true := by
  intro f
  induction f with
  | zero => intro _; rfl
  | succ f' ih =>
      intro k
      cases k with
      | constInt _ | addConst _ _ | xorConst _ _ | observePixel _ _ _ _ | defectZero _ => rfl
      | addCol _ _ | xorCol _ _ | reluClamp _ _ _ _ =>
          unfold pureKernelToWgslExprFuel
          simp [wfWgslExpr, wfWgslIdent, wgslReservedKeywords, wgslTokZeroFloat,
                wgslForbiddenFloatPats, listContainsSublist, listStartsWith,
                isAsciiAlpha, isAsciiAlnum, isAsciiDigit]
      | varExpr _ expr _ => exact typedExprToWgslExprFuel_wf lay "" "" 16 expr
      | edgeExpr uVar vVar expr _ => exact typedExprToWgslExprFuel_wf lay uVar vVar 16 expr
      | negKernel inner => exact ih inner

private theorem wfWgslStmtListFuel_append (d : Nat) (a b : List WgslStmt)
    (ha : wfWgslStmtListFuel d a = true) (hb : wfWgslStmtListFuel d b = true) :
    wfWgslStmtListFuel d (a ++ b) = true := by
  cases d with
  | zero => simp [wfWgslStmtListFuel] at ha
  | succ d' =>
      induction a with
      | nil => exact hb
      | cons hd tl ih =>
          simp only [wfWgslStmtListFuel, wfWgslStmtListWith, List.cons_append, Bool.and_eq_true] at ha ⊢
          exact ⟨ha.1, ih ha.2⟩

private theorem wfWgslStmtListFuel_mono :
    ∀ (d1 d2 : Nat), d1 ≤ d2 → ∀ ss, wfWgslStmtListFuel d1 ss = true → wfWgslStmtListFuel d2 ss = true := by
  intro d1
  induction d1 with
  | zero => intro _ _ ss h; simp [wfWgslStmtListFuel] at h
  | succ d1' ih =>
      intro d2 hle ss h
      cases d2 with
      | zero => omega
      | succ d2' =>
          induction ss with
          | nil => rfl
          | cons s rest ihr =>
              simp only [wfWgslStmtListFuel, wfWgslStmtListWith, Bool.and_eq_true] at h ⊢
              refine ⟨?_, ihr h.2⟩
              cases s with
              | letBind _ _ _ | varBind _ _ _ | assignVar _ _ | assignIndex _ _ _
              | atomicAdd _ _ | atomicOr _ _ | workgroupBarrier => exact h.1
              | ifStmt c tb eb =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at h ⊢
                  exact ⟨⟨h.1.1.1, ih d2' (by omega) tb h.1.1.2⟩, ih d2' (by omega) eb h.1.2⟩
              | forRange nm sE eE bd =>
                  simp only [wfWgslStmtWith, Bool.and_eq_true] at h ⊢
                  exact ⟨h.1.1, ih d2' (by omega) bd h.1.2⟩
              | block inner => exact ih d2' (by omega) inner h.1

private theorem passName_wf (n : Nat) : wfWgslIdent ("pass_" ++ natToDecStr n) = true := by
  have hd := natToDecChars_all_digits n
  have hlist : ("pass_" ++ natToDecStr n).toList = 'p' :: 'a' :: 's' :: 's' :: '_' :: natToDecChars n := by
    unfold natToDecStr; simp [String.toList_append, String.toList_ofList]
  have hallAlnum : ('a' :: 's' :: 's' :: '_' :: natToDecChars n).all isAsciiAlnum = true := by
    simp only [List.all_cons, Bool.and_eq_true]
    refine ⟨by decide, by decide, by decide, by decide, ?_⟩
    rw [List.all_eq_true] at hd ⊢
    intro c hc; simp [isAsciiAlnum, hd c hc]
  have hnotKw : wgslReservedKeywords.contains ("pass_" ++ natToDecStr n) = false := by
    have htake : ("pass_" ++ natToDecStr n).toList.take 5 = ['p', 'a', 's', 's', '_'] := by rw [hlist]; rfl
    have hneKw : ∀ s : String, s.toList.take 5 ≠ ['p', 'a', 's', 's', '_'] → ("pass_" ++ natToDecStr n) ≠ s := by
      intro s hs heq; rw [heq] at htake; exact hs htake
    unfold wgslReservedKeywords
    simp only [List.contains_cons, List.contains_nil, Bool.or_false, Bool.or_eq_false_iff,
               beq_eq_false_iff_ne]
    repeat (first | constructor | exact hneKw _ (by decide))
  have hzf : wgslTokZeroFloat ("pass_" ++ natToDecStr n) = true := by
    have hno : ∀ ch : Char,
        ch = 'f' ∨ ch = 'v' ∨ ch = 'm' ∨ ch = 'c' →
        ∀ c ∈ ('p' :: 'a' :: 's' :: 's' :: '_' :: natToDecChars n), c ≠ ch := by
      intro ch hch c hc
      simp only [List.mem_cons] at hc
      rcases hc with rfl | rfl | rfl | rfl | rfl | hdig
      all_goals try (rcases hch with rfl | rfl | rfl | rfl <;> decide)
      have hcd := List.all_eq_true.mp hd c hdig
      unfold isAsciiDigit at hcd; simp only [Bool.and_eq_true, decide_eq_true_eq] at hcd
      rcases hch with rfl | rfl | rfl | rfl <;> (intro heq; subst heq; simp at hcd)
    have hnoDig : ∀ ch : Char, ch = 's' ∨ ch = 'p' → ∀ c ∈ natToDecChars n, c ≠ ch := by
      intro ch hch c hc heq; subst heq
      have hcd := List.all_eq_true.mp hd c hc
      rcases hch with rfl | rfl <;> simp [isAsciiDigit] at hcd
    have hs1 : listContainsSublist ('p' :: 'a' :: 's' :: 's' :: '_' :: natToDecChars n) ['s', 'i', 'n', '('] = false := by
      have ht := listContainsSublist_false_of_head_absent (natToDecChars n) 's' ['i', 'n', '('] (hnoDig 's' (Or.inl rfl))
      simp [listContainsSublist, listStartsWith, ht]
    have hs2 : listContainsSublist ('p' :: 'a' :: 's' :: 's' :: '_' :: natToDecChars n) ['s', 'q', 'r', 't', '('] = false := by
      have ht := listContainsSublist_false_of_head_absent (natToDecChars n) 's' ['q', 'r', 't', '('] (hnoDig 's' (Or.inl rfl))
      simp [listContainsSublist, listStartsWith, ht]
    have hp1 : listContainsSublist ('p' :: 'a' :: 's' :: 's' :: '_' :: natToDecChars n) ['p', 'o', 'w', '('] = false := by
      have ht := listContainsSublist_false_of_head_absent (natToDecChars n) 'p' ['o', 'w', '('] (hnoDig 'p' (Or.inr rfl))
      simp [listContainsSublist, listStartsWith, ht]
    have hf1 := listContainsSublist_false_of_head_absent _ 'f' ['3', '2'] (hno 'f' (by simp))
    have hf2 := listContainsSublist_false_of_head_absent _ 'f' ['1', '6'] (hno 'f' (by simp))
    have hf3 := listContainsSublist_false_of_head_absent _ 'f' ['6', '4'] (hno 'f' (by simp))
    have hv1 := listContainsSublist_false_of_head_absent _ 'v' ['e', 'c', '2', '<', 'f'] (hno 'v' (by simp))
    have hv2 := listContainsSublist_false_of_head_absent _ 'v' ['e', 'c', '3', '<', 'f'] (hno 'v' (by simp))
    have hv3 := listContainsSublist_false_of_head_absent _ 'v' ['e', 'c', '4', '<', 'f'] (hno 'v' (by simp))
    have hm1 := listContainsSublist_false_of_head_absent _ 'm' ['a', 't', '2', 'x'] (hno 'm' (by simp))
    have hm2 := listContainsSublist_false_of_head_absent _ 'm' ['a', 't', '3', 'x'] (hno 'm' (by simp))
    have hm3 := listContainsSublist_false_of_head_absent _ 'm' ['a', 't', '4', 'x'] (hno 'm' (by simp))
    have hc1 := listContainsSublist_false_of_head_absent _ 'c' ['o', 's', '('] (hno 'c' (by simp))
    unfold wgslTokZeroFloat wgslForbiddenFloatPats
    rw [hlist]
    simp [hf1, hf2, hf3, hv1, hv2, hv3, hm1, hm2, hm3, hs1, hc1, hs2, hp1]
  unfold wfWgslIdent
  rw [hlist]
  simp only [isAsciiAlpha, hallAlnum, hnotKw, hzf]
  rfl

private theorem parStmtToWgslStmtsFuel_wf (lay : SoaLayout) :
    ∀ (f : Nat) (st : ParStmt),
      wfWgslStmtListFuel (2 * f + 6) (parStmtToWgslStmtsFuel lay f st) = true := by
  intro f
  induction f with
  | zero => intro _; rfl
  | succ f' ih =>
      intro st
      cases st with
      | parShear dom _ tgt op rhs =>
          have hr := pureKernelToWgslExprFuel_wf lay 8 rhs
          unfold parStmtToWgslStmtsFuel
          simp [wfWgslStmtListFuel, wfWgslStmtListWith, wfWgslStmtWith, wfWgslExpr, wfWgslIdent,
                wgslReservedKeywords, wgslTokZeroFloat, wgslForbiddenFloatPats, listContainsSublist,
                listStartsWith, isAsciiAlpha, isAsciiAlnum, isAsciiDigit, hr]
      | parMap dom _ _ outs kern =>
          have hk := pureKernelToWgslExprFuel_wf lay 8 kern
          unfold parStmtToWgslStmtsFuel
          simp [wfWgslStmtListFuel, wfWgslStmtListWith, wfWgslStmtWith, wfWgslExpr, wfWgslIdent,
                wgslReservedKeywords, wgslTokZeroFloat, wgslForbiddenFloatPats, listContainsSublist,
                listStartsWith, isAsciiAlpha, isAsciiAlnum, isAsciiDigit, hk]
      | parStencil topo _ src dst kern _ =>
          unfold parStmtToWgslStmtsFuel
          simp [wfWgslStmtListFuel, wfWgslStmtListWith, wfWgslStmtWith, wfWgslExpr, wfWgslIdent,
                wgslReservedKeywords, wgslTokZeroFloat, wgslForbiddenFloatPats, listContainsSublist,
                listStartsWith, isAsciiAlpha, isAsciiAlnum, isAsciiDigit]
      | parEdgeFlux topo fld amt =>
          have ha := pureKernelToWgslExprFuel_wf lay 8 amt
          unfold parStmtToWgslStmtsFuel
          simp [wfWgslStmtListFuel, wfWgslStmtListWith, wfWgslStmtWith, wfWgslExpr, wfWgslIdent,
                wgslReservedKeywords, wgslTokZeroFloat, wgslForbiddenFloatPats, listContainsSublist,
                listStartsWith, isAsciiAlpha, isAsciiAlnum, isAsciiDigit, ha]
      | parSpeculate fast chk exact eps =>
          have hc := pureKernelToWgslExprFuel_wf lay 8 chk
          have hfst := ih fast
          have hex := ih exact
          unfold parStmtToWgslStmtsFuel
          rw [show 2 * (f' + 1) + 6 = (2 * f' + 7) + 1 by omega]
          unfold wfWgslStmtListFuel wfWgslStmtListWith wfWgslStmtWith
          rw [show 2 * f' + 7 = (2 * f' + 6) + 1 by omega]
          conv => lhs; unfold wfWgslStmtListFuel
          simp only [wfWgslStmtListWith, wfWgslStmtWith, wfWgslExpr, wfWgslIdent,
                     wgslReservedKeywords, wgslTokZeroFloat, wgslForbiddenFloatPats,
                     isAsciiAlpha, hc, hfst, hex]
          rfl
      | clockGate _ body =>
          have hflat : ∀ ss : List ParStmt,
              wfWgslStmtListFuel (2 * f' + 6)
                (ss.flatMap (fun s => match s with | .snapshot [] [] => [] | other => parStmtToWgslStmtsFuel lay f' other)) = true := by
            intro ss
            induction ss with
            | nil => rfl
            | cons s tl ihl =>
                simp only [List.flatMap_cons]
                apply wfWgslStmtListFuel_append
                · cases s with
                  | snapshot scs dcs =>
                      cases scs with
                      | nil =>
                          cases dcs with
                          | nil => rfl
                          | cons _ _ => exact ih (.snapshot [] (_ :: _))
                      | cons _ _ => exact ih (.snapshot (_ :: _) dcs)
                  | _ => exact ih _
                · exact ihl
          unfold parStmtToWgslStmtsFuel
          dsimp only
          split
          · rfl
          · have h1 := wfWgslStmtListFuel_mono (2 * f' + 6) (2 * (f' + 1) + 5) (by omega) _ (hflat body)
            rw [show 2 * (f' + 1) + 6 = (2 * (f' + 1) + 5) + 1 by omega]
            unfold wfWgslStmtListFuel
            simp only [wfWgslStmtListWith, wfWgslStmtWith, h1]
            rfl
      | snapshot _ _ | parReduce _ _ _ _ _ | parScan _ _ _ _ _ | parScatter _ _ _ _ _
      | parTopK _ _ _ _ | parLinearOp _ _ _ _ | coldSlabRead _ _ _ _ | seqKernel _ => rfl

/-- **Theorem (`parWgslModuleToWgslIR_wf`)**:
    Every `ParWgslModule` lowers to a strictly `wellFormedWgsl` multi-entry `WgslModule`! -/
theorem parWgslModuleToWgslIR_wf (m : ParWgslModule) :
    wellFormedWgsl (parWgslModuleToWgslIR m) = true := by
  unfold parWgslModuleToWgslIR wellFormedWgsl
  simp only [Bool.and_eq_true, List.all_eq_true]
  refine ⟨⟨by decide, by decide⟩, ?_⟩
  intro e he
  rcases List.mem_append.mp he with he | he
  case inr =>
    split at he
    · simp only [List.mem_singleton] at he
      subst e
      decide
    · contradiction
  simp only [List.mem_map] at he
  rcases he with ⟨⟨ps, idx⟩, _, rfl⟩
  unfold wfWgslEntryPoint
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  have hst := wfWgslStmtListFuel_mono 22 32 (by decide) _ (parStmtToWgslStmtsFuel_wf m.sourceProg.layout 8 ps.sourceStmt)
  exact ⟨⟨⟨⟨passName_wf idx, Nat.le_max_left 1 ps.workgroupSize⟩, by decide⟩, by decide⟩, hst⟩

/-! ## 7. Concrete Multi-Entry 3D Workgroup + Atomics + Builtins Round-Trip Witness -/

private def witnessWgslMultiEntryMod : WgslModule :=
  { storageBindings := [
      { group := 0, binding := 0, access := .read, name := "seg_state", elemTy := .u32 },
      { group := 0, binding := 1, access := .readWrite, name := "seg_output", elemTy := .u32 },
      { group := 0, binding := 2, access := .read, name := "tile_vecs", elemTy := .vec4u32 }
    ],
    workgroupVars := [
      .arrayVar "tile_sram" .u32 4096,
      .atomicU32 "wg_ballot"
    ],
    entries := [
      { name := "observe_cone_pass", wx := 8, wy := 8, wz := 1,
        body := [
          .letBind "px" .u32 (.builtin .gidX),
          .letBind "py" .u32 (.builtin .gidY),
          .letBind "mask" .u32 (.index "seg_state" (.var "px")),
          .letBind "lz" .u32 (.unop .countLeadingZeros (.var "mask")),
          .letBind "pop" .u32 (.unop .countOneBits (.var "mask")),
          .letBind "chosen" .u32 (.select (.var "lz") (.var "pop") (.binop .lt (.var "py") (.litU32 64))),
          .letBind "packed" .vec4u32 (.vec4Make (.var "px") (.var "py") (.var "lz") (.var "pop")),
          .atomicAdd "wg_ballot" (.var "chosen"),
          .atomicOr "wg_ballot" (.litU32 1),
          .workgroupBarrier,
          .assignIndex "seg_output" (.var "px") (.atomicLoad "wg_ballot")
        ] },
      { name := "physics_step_pass", wx := 256, wy := 1, wz := 1,
        body := [
          .block [
            .letBind "idx" .u32 (.builtin .gidX),
            .forRange "k" (.litU32 0) (.litU32 4) [
              .assignIndex "tile_sram" (.var "k") (.binop .add (.var "idx") (.var "k"))
            ],
            .workgroupBarrier
          ]
        ] }
    ] }

theorem witness_wgslCodec_multi_entry_and_observe :
    wellFormedWgsl witnessWgslMultiEntryMod = true ∧
    decodeWgslText (emitWgslText witnessWgslMultiEntryMod) = some witnessWgslMultiEntryMod ∧
    wgslTextZeroFloatAudit (emitWgslText witnessWgslMultiEntryMod) = true := by
  have hwf : wellFormedWgsl witnessWgslMultiEntryMod = true := by decide
  exact ⟨hwf, decode_emit_wgsl witnessWgslMultiEntryMod hwf, wgsl_text_zero_float witnessWgslMultiEntryMod hwf⟩

end WrelaBackends
