import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule
import WrelaLang.DeclElab

/-! Canonical checked Delta read/write law fingerprints. A compiler's
    opt-in packed diagnostic depends on these exact source shapes. The
    reference is not a second executable forward or backward program:
    authoritatively emit the checked program only after matching it. -/
namespace WrelaLang.DeltaReadContract

open WrelaCore

abbrev dotShift : Nat := 12
abbrev writeShift : Nat := 14
abbrev decayShift : Nat := 15
abbrev dotRadix : Int := 4096
abbrev writeRadix : Int := 16384
abbrev decayRadix : Int := 32768
abbrev decayMultiplier : Int := 32400
abbrev stateRail : Int := 16384
abbrev fullWordFloor : Int := -32768
abbrev fullWordCeil : Int := 32767
abbrev resetMask : Nat := 256

private def pinnedSteps (module : String) (source : ByteArray) : Option (List StepDecl) := do
  let .ok (unit, _) := declSpanParseUnit module source | none
  let [m] := unit.modules.filter (fun m => m.name == module) | none
  return m.items.filterMap fun
    | .stepDecl st => some { st with body := st.body.eraseSpans, span := WrelaCore.Span.empty }
    | _ => none

private def forwardLawNames : List String :=
  ["deltanet_episode_dot_shift", "deltanet_episode_write_shift", "deltanet_episode_clear",
    "deltanet_episode_read", "deltanet_episode_error", "deltanet_episode_write"]

-- Same source constants as the model, checked using the real Wrela parser.
-- Only names, signatures and erased ASTs of these six steps participate.
-- This is a drift guard, not executable alternative model logic.
private def forwardSource : String :=
  s!"  step deltanet_episode_dot_shift() -> i32 \{ {dotShift} }\n" ++
  s!"  step deltanet_episode_write_shift() -> i32 \{ {writeShift} }\n" ++
  s!"  step deltanet_episode_clear(control: i32) -> i32 \{ control & {resetMask} }\n" ++
  s!"  step deltanet_episode_read(dot_q12: i32) -> i32 \{ clamp(dot_q12, -{stateRail}, {stateRail}) }\n" ++
  s!"  step deltanet_episode_error(v: i32, dot_q12: i32) -> i32 \{\n" ++
  s!"    let pred = clamp(dot_q12, {fullWordFloor}, {fullWordCeil});\n" ++
  s!"    clamp(v - pred, -{stateRail}, {stateRail})\n" ++
  "  }\n" ++
  s!"  step deltanet_episode_write(state_cell: i32, correction_q12: i32) -> i32 \{\n" ++
  s!"    let decay = (state_cell * {decayMultiplier}) >> {decayShift};\n" ++
  s!"    clamp(decay + clamp(correction_q12, {fullWordFloor}, {fullWordCeil}), -{stateRail}, {stateRail})\n" ++
  "  }\n"

/-- Bridge from real, current standard source bytes. Resolve the canonical
    MindTrainer definitions and reject same-name overrides in ByteLatentMind
    because the live ParAD resolver checks that module first. -/
def liveSourceMatches (mindTrainer byteLatent : ByteArray) : Bool :=
  match pinnedSteps "MindTrainer" mindTrainer, pinnedSteps "MindTrainer" ("module MindTrainer {\n" ++ forwardSource ++ "}\n").toUTF8,
      pinnedSteps "ByteLatentMind" byteLatent with
  | some actual, some expected, some latent =>
      let select := fun (s : List StepDecl) => s.filter (fun st => forwardLawNames.contains st.name)
      expected.length == forwardLawNames.length && (select actual == expected) && (select latent).isEmpty
  | _, _, _ => false

private def creditSource : String :=
  "  step deltanet_episode_read_credit(dot_q12: i32, dy: i32) -> i32 {\n" ++
  "    let safe = clamp(dot_q12, -2147483647, 2147483646);\n" ++
  "    let mid = deltanet_episode_read(safe);\n" ++
  "    let lo = deltanet_episode_read(safe - 1);\n" ++
  "    let hi = deltanet_episode_read(safe + 1);\n" ++
  "    if lo == mid - 1 && hi == mid + 1 { dy } else { 0 }\n" ++
  "  }\n" ++
  "  step deltanet_episode_clip_credit(dy: i32, clipped: i32, rail: i32) -> i32 {\n" ++
  "    if rail > 0 && clipped > -rail && clipped < rail { dy } else { 0 }\n" ++
  "  }\n"

private def allNames := forwardLawNames ++
  ["deltanet_episode_read_credit", "deltanet_episode_clip_credit"]

private def candidateName (name : String) : Bool :=
  allNames.any fun base => name == base || name.endsWith ("__" ++ base)

private def eraseStepSpans (st : StepDecl) : StepDecl :=
  { st with body := st.body.eraseSpans, span := Span.empty }

private def expectedLinked (mirror : Bool) : CheckM (List StepDecl) := do
  let rootPath := "DeltaReadContract.Wrela"
  let modulePath := "std/mind_trainer.Wrela"
  let mirrorPath := "std/byte_latent_mind.Wrela"
  let importTrainer := "import \"std/mind_trainer.Wrela\" as MindTrainer; "
  let importMirror := "import \"std/byte_latent_mind.Wrela\" as ByteLatentMind; "
  let rootSrc := importTrainer ++ (if mirror then importMirror else "") ++ "world DeltaReadContract {}"
  let modSrc := "module MindTrainer {\n" ++ forwardSource ++ creditSource ++ "}\n"
  let (root,_) ← declSpanParseUnit rootPath rootSrc.toUTF8
  let (stdlib,_) ← declSpanParseUnit modulePath modSrc.toUTF8 (rootSrc.utf8ByteSize+1)
  let units ← if mirror then
    let (u,_) ← declSpanParseUnit mirrorPath (importTrainer ++ "module ByteLatentMind {}").toUTF8
      (rootSrc.utf8ByteSize + modSrc.utf8ByteSize + 2)
    pure [root,stdlib,u]
    else pure [root,stdlib]
  let linked ← monomorphizeWorld {entryPath:=rootPath, units}
  return linked.items.filterMap fun | .stepDecl step => some step | _ => none

/-- Admit only the canonical qualified checked steps and their exact copy
    from ByteLatentMind's ordinary nested import, when present. An independent
    same-role declaration fails closed even when shadowed.
    The emitted typed declaration is re-elaborated from the admitted linked
    source; a caller cannot substitute a different typed body after checking. -/
def diagnosticSourceMismatch (p : TypedDeclProg) : Option String := Id.run do
  let raw := p.raw.items.filterMap fun
    | .stepDecl step => if candidateName step.name then some step else none
    | _ => none
  let typed := p.steps.filter (candidateName ·.name)
  let mirror := raw.any (·.name.startsWith "ByteLatentMind__MindTrainer__")
  let expected ← match expectedLinked mirror with
    | .error d => return some s!"contract normalization failed: {d.code}: {d.message}"
    | .ok laws => pure laws
  unless expected.length == allNames.length * (if mirror then 2 else 1) &&
      raw.length == expected.length &&
      typed.length == expected.length do
    return some "missing, repeated, or alternate-qualified Delta declaration"
  for witness in expected do
    let some step := raw.find? (·.name == witness.name)
      | return some s!"missing qualified declaration {witness.name}"
    let some actual := typed.find? (·.name == witness.name)
      | return some s!"missing typed declaration {witness.name}"
    unless eraseStepSpans step == eraseStepSpans witness do
      return some s!"different linked law body or signature: {witness.name}"
    let .ok checked := elabStepDecl p.env step
      | return some s!"cannot re-elaborate checked law {witness.name}"
    unless checked == actual do
      return some s!"typed Delta declaration drift: {witness.name}"
  return none

end WrelaLang.DeltaReadContract
