/-
  WrelaCore.Diag — Structured Spanned Diagnostics with Zero Proof Overhead (Phase 33).

  Provides `Span`, `Diag`, `CheckM α := Except Diag α`, `CheckM.toOption`,
  and `CheckM.ok_iff` so soundness theorems match `.ok v` without reasoning
  about diagnostic message strings.

  ZERO forbidden TCB tokens.
-/
namespace WrelaCore

/-- Inclusive-start, exclusive-end byte span in a `.Wrela` source buffer. -/
structure Span where
  byteStart : Nat
  byteEnd : Nat
  deriving DecidableEq, Repr, Inhabited

namespace Span

def empty : Span := { byteStart := 0, byteEnd := 0 }

def merge (a b : Span) : Span :=
  { byteStart := min a.byteStart b.byteStart
    byteEnd := max a.byteEnd b.byteEnd }

theorem merge_comm (a b : Span) : a.merge b = b.merge a := by
  unfold merge
  simp [Nat.min_comm, Nat.max_comm]

theorem merge_assoc (a b c : Span) : (a.merge b).merge c = a.merge (b.merge c) := by
  unfold merge
  simp [Nat.min_assoc, Nat.max_assoc]

end Span

/-- Attached to an unsupported lowering. The producer supplies the
    operation and the enclosing pass supplies the schedule context. -/
structure LoweringSite where
  node : String
  operation : String
  typeName : String
  mode : String
  path : String := ""
  kernel : String := ""
  dynamics : String := ""
  deriving DecidableEq, Repr, Inhabited

/-- Structured compiler error record with exact byte span, error code, message, and optional fix hint. -/
structure Diag where
  code : String
  span : Span
  message : String
  hint : Option String := none
  site : Option LoweringSite := none
  deriving DecidableEq, Repr, Inhabited

/-- Compiler check monad with structured spanned diagnostics. -/
abbrev CheckM (α : Type) := Except Diag α

namespace CheckM

def toOption {α : Type} : CheckM α → Option α
  | .ok v => some v
  | .error _ => none

/-- **Zero-Proof-Overhead Theorem (`CheckM.ok_iff`)**:
    matching `m.toOption = some v` is logically equivalent to `m = .ok v`,
    so soundness proofs never inspect diagnostic strings. -/
@[simp] theorem ok_iff {α : Type} (m : CheckM α) (v : α) :
    m.toOption = some v ↔ m = .ok v := by
  cases m with
  | ok a => simp [toOption]
  | error e => simp [toOption]

@[simp] theorem toOption_ok {α : Type} (v : α) :
    CheckM.toOption (.ok v) = some v := rfl

@[simp] theorem toOption_error {α : Type} (e : Diag) :
    CheckM.toOption (.error e : CheckM α) = none := rfl

def ofOption {α : Type} (d : Diag) : Option α → CheckM α
  | some v => .ok v
  | none => .error d

@[simp] theorem ofOption_ok_iff {α : Type} (d : Diag) (o : Option α) (v : α) :
    ofOption d o = .ok v ↔ o = some v := by
  cases o <;> simp [ofOption]

def ensure (cond : Bool) (d : Diag) : CheckM Unit :=
  if cond then .ok () else .error d

@[simp] theorem ensure_ok_iff (cond : Bool) (d : Diag) :
    ensure cond d = .ok () ↔ cond = true := by
  cases cond <;> simp [ensure]

def fail {α : Type} (code : String) (span : Span) (message : String)
    (hint : Option String := none) : CheckM α :=
  .error { code := code, span := span, message := message, hint := hint }

theorem bind_ok_iff {α β : Type} (m : CheckM α) (f : α → CheckM β) (b : β) :
    (m >>= f) = .ok b ↔ ∃ a, m = .ok a ∧ f a = .ok b := by
  cases m with
  | ok a => simp [Bind.bind, Except.bind]
  | error e => simp [Bind.bind, Except.bind]

theorem map_ok_iff {α β : Type} (f : α → β) (m : CheckM α) (b : β) :
    (f <$> m) = .ok b ↔ ∃ a, m = .ok a ∧ f a = b := by
  cases m with
  | ok a => simp [Functor.map, Except.map]
  | error e => simp [Functor.map, Except.map]

end CheckM

end WrelaCore
