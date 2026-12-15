import WrelaBackends.LineTile
import Std.Data.HashSet.Basic

/- Keep large, closed, resident kernels reusable across immediate edits.
   Every argument is a fresh word from this compilation. The device
   receives no controller state or hidden inputs through this binding. -/
namespace WrelaBackends.TileArgs
open WrelaCore WrelaIR

def binding : WgslStorageBinding :=
  {group := 0, binding := 5, access := .read, name := "tile_words", elemTy := .u32}

structure Package where
  code : WgslModule
  words : Array Nat := #[]

def Package.bytes (p : Package) : ByteArray :=
  ByteArray.mk (p.words.toList.flatMap (encodeLEBytes 4)).toArray

/-- The same traversal visits both arms and every nested loop body.
    The depth matches the audited WGSL codec. -/
def rewrite {m : Type → Type} [Monad m] (leaf : WgslStmt → m WgslStmt) :
    Nat → List WgslStmt → m (List WgslStmt)
  | 0, xs => pure xs
  | n+1, xs => xs.mapM fun
    | .ifStmt c yes no => do return .ifStmt c (← rewrite leaf n yes) (← rewrite leaf n no)
    | .forRange i a b body => do return .forRange i a b (← rewrite leaf n body)
    | .block body => do return .block (← rewrite leaf n body)
    | s => leaf s

def entries {m : Type → Type} [Monad m] (leaf : WgslStmt → m WgslStmt)
    (sh : WgslModule) : m (List WgslEntryPoint) :=
  sh.entries.mapM fun e => do return {e with body := ← rewrite leaf 32 e.body}

def reference (name : String) (j : Nat) : WgslStmt :=
  .letBind name .u32 (.index "tile_words" (.litU32 j))

/-- A lane block already has its own exact instruction certificate. Do
    not parameterize any of its registers, even in a different pass. -/
def keep (rs : List WordRegion) : Std.HashSet String := Id.run do
  let mut names : Std.HashSet String := ∅
  for r in rs do
    for b in r.blocks do
      for i in [b.start:b.start+b.count] do
        names := names.insert s!"r{i}"
  return names

def liftWord (protectedNames : Std.HashSet String) (s : WgslStmt) : StateM (Array Nat) WgslStmt := do
  let .letBind name .u32 (.litU32 v) := s | return s
  if protectedNames.contains name then return s
  let j := (← get).size
  modify (·.push v)
  return reference name j

def loadWord (words : Array Nat) (s : WgslStmt) : StateT Nat Option WgslStmt := fun pos =>
  match s with
  | .letBind name .u32 (.index "tile_words" (.litU32 j)) =>
    if j == pos then words[j]?.map fun v => (.letBind name .u32 (.litU32 v),j+1)
    else none
  | _ => some (s,pos)

/-- Specialize only ordered, in-bounds operand reads. No missing, extra
    or aliased values, including under control flow. -/
def specialize (p : Package) : Option WgslModule := do
  let (es,endAt) ← (entries (loadWord p.words) p.code).run 0
  guard (endAt == p.words.size)
  let raw := p.code.storageBindings.take 5
  guard (raw.length == 5 && decide (p.code.storageBindings = raw ++ [binding]))
  return {p.code with storageBindings := raw, entries := es}

def valid (original : WgslModule) (p : Package) : Bool :=
  match specialize p with
  | none => false
  | some m => p.words.size > 0 && p.words.size < 2^30 && p.words.all (· < 2^32) &&
      wellFormedWgsl original && wellFormedWgsl p.code && wellFormedWgsl m &&
      emitWgslTokens m == emitWgslTokens original

def candidate (rs : List WordRegion) (original : WgslModule) : Package :=
  let (es,words) := (entries (liftWord (keep rs)) original).run #[]
  ⟨{original with storageBindings := original.storageBindings ++ [binding], entries := es},words⟩

def eligible (m : WgslModule) : Bool :=
  m.storageBindings.length == 5 && m.entries.any fun e =>
    e.body.any fun
      | .forRange "pair_step" (.litU32 0) (.litU32 2) _ => true
      | _ => false

def prepare (rs : List WordRegion) (m : WgslModule) : CheckM Package := do
  if !eligible m then return ⟨m,#[]⟩
  let p := candidate rs m
  if p.words.isEmpty then return ⟨m,#[]⟩
  unless valid m p do
    CheckM.fail "E9113" (rs.head?.map (·.span) |>.getD default) "Unverified resident operands"
  return p

end WrelaBackends.TileArgs
