/- No-input checked contact learning. Run from spec/:
     lake env lean -j1 --run WrelaLocalResponseSmoke.lean -/
import WrelaLang.DeclSpanParse
import WrelaLang.DeclModule
import WrelaLang.DeclEval
import WrelaIR.WordRegion
import WrelaIR.WordEval
import WrelaVerify.ActuatorEgress
import WrelaVerify.ExecutionPlan
import WrelaVerify.WordRegionHistory

open WrelaCore WrelaLang WrelaIR WrelaVerify

private def demand (b : Bool) (msg : String) : IO Unit :=
  unless b do throw (IO.userError s!"local response: {msg}")

private def checked (stage : String) (r : CheckM α) : IO α :=
  match r with
  | .ok v => pure v
  | .error d => throw (IO.userError s!"{stage}: {d.code} {d.message}")

private def entry := "bench_v2/local_contact_learning.Wrela"
private def deps : List String := ["std/body_21.Wrela", "std/material_contacts.Wrela", "std/local_response_model.Wrela"]

private structure Fixture where
  source : TypedDeclProg
  layout : SoaLayout
  schedule : List WordRegion

private def compile (src : String) : IO Fixture := do
  let (root, _) ← checked entry (declSpanParseUnit entry src.toUTF8)
  let mut units := [root]
  let mut off := src.utf8ByteSize + 1
  for key in deps do
    let data ← IO.FS.readBinFile ("../cartridges/" ++ key)
    let (dep,_) ← checked key (declSpanParseUnit key data off)
    units := dep :: units
    off := off + data.size + 1
  let world ← checked "link" (monomorphizeWorld {entryPath := entry, units})
  let p ← checked "elaborate" (elabDeclProg world)
  let some l := buildSoaLayout p | throw (IO.userError "no contact layout")
  demand l.channels.isEmpty "world has a host input"
  let egress := WrelaVerify.ActuatorEgress.listed p l
  demand (egress.contains "native_cmd" && egress.contains "native_force" && egress.length == 2)
    s!"native intent lost its single own-lane writer: {egress}"
  let schedule ← checked "WordRegion lowering" (WordRegion.lowerProgram (lowerToParIR p l))
  pure ⟨p,l,schedule⟩

private def read (f : Fixture) (m : Mem) (key : String) (a : Nat) :=
  readColU32 f.layout m ("field." ++ key) a

private def runTick (f : Fixture) (m : Mem) : IO Mem := do
  let .ok actual := WordRegion.executeSchedule f.schedule m
    | throw (IO.userError "WordRegion failed")
  let ref := (evalDeclStep f.source f.layout m).1
  demand (actual.state == ref.state && actual.input == ref.input && actual.output == ref.output)
    "complete-frame parity failed"
  demand ((evalLaws f.source f.layout actual).all (·.2)) "paid work/dissipation ledger failed"
  for a in [:5] do
    let drive := read f actual "settled_force" a
    let response := read f actual "load_work" a - read f m "load_work" a
    demand (read f actual "proprio_force" a == drive &&
      read f actual "local_gauge" a == read f actual "load_work" a &&
      response ≤ drive && (drive == 0 || read f actual "paid_mj" a == 2 + drive))
      s!"unearned action or sensor delivery for {a}"
  pure actual

private def fixtureLimit (src : String) (limit : Nat) : IO String := do
  let old := "step force_limit() -> i32 { 3 }"
  demand ((src.splitOn old).length == 2) "staging fixture's physical force limit changed"
  pure (src.replace old ("step force_limit() -> i32 { " ++ toString limit ++ " }"))

private def physicalPress (src : String) (limit : Nat) : IO (List Nat) := do
  let f ← compile (← fixtureLimit src limit)
  let m ← runTick f (initDeclMem f.source f.layout)
  demand ((List.range 5).all (fun a => read f m "settled_force" a == limit))
    s!"adaptive policy did not select the highest information first stroke at limit {limit}"
  pure ((List.range 5).map (fun a => read f m "local_gauge" a))

-- Independent scorer for the declared model prior. It never writes a label
-- to the learner. Actual labels come from the alternate paid executions.
private def hypotheses (mask : Nat) : List Nat :=
  (List.range 20).filter (fun h => mask.testBit h)

private def priorPredict (h drive : Nat) : Nat :=
  min (drive - h / 5) (h % 5)

private def bounds (models : List Nat) (force : Nat) : Nat × Nat :=
  let responses := models.map (fun h => priorPredict h force)
  (responses.foldl min 4, responses.foldl max 0)

-- Finite physical countermodels, pinned below to four independently paid
-- force exposures. Both geometries have zero deadband and a stop of two;
-- only the separation of the compliant support at the high press differs.
private def mechanicalResponse (release : Bool) (drive : Nat) : Nat :=
  if release && drive == 4 then 0 else min 2 drive

private abbrev ContactJournal := List (Nat × Nat × Nat) -- drive, price, work
private def localTrace (release : Bool) (policy : ContactJournal → Option (Fin 3)) :
    Nat → ContactJournal → ContactJournal
  | 0, mem => mem
  | fuel + 1, mem =>
    match policy mem with
    | none => mem
    | some allowed =>
      let drive := allowed.val + 1
      localTrace release policy fuel ((drive, 2 + drive, mechanicalResponse release drive) :: mem)

private theorem localTrace_same (policy : ContactJournal → Option (Fin 3)) (n : Nat)
    (mem : ContactJournal) : localTrace false policy n mem = localTrace true policy n mem := by
  induction n generalizing mem with
  | zero => rfl
  | succ n ih =>
    cases h : policy mem with
    | none => simp [localTrace, h]
    | some d =>
      have hd : d.val ≠ 3 := by have := d.isLt; omega
      simpa [localTrace, h, mechanicalResponse, hd] using
        (ih ((d.val + 1, 2 + (d.val + 1), min 2 (d.val + 1)) :: mem))

-- No exact drive-4 predictor of any length based on any adaptive policy
-- with only legal settled forces 1–3 is correct for both physical models.
-- This is not a bound on computers; it is an experimental identifiability cut.
private theorem blindExactPointImpossible (policy : ContactJournal → Option (Fin 3))
    (predict : ContactJournal → Nat) (n : Nat) :
    ¬ (predict (localTrace false policy n []) = mechanicalResponse false 4 ∧
       predict (localTrace true policy n []) = mechanicalResponse true 4) := by
  rw [localTrace_same policy n []]
  simp [mechanicalResponse]
  omega

private def observed (evidence drive : Nat) : Nat :=
  (evidence >>> (3 * (drive - 1))) &&& 7

private def discloseHigh (src : String) : IO (Fixture × Mem × Mem) := do
  let f ← compile (← fixtureLimit src 4)
  let before ← runTick f (initDeclMem f.source f.layout)
  demand ((List.range 5).all (fun a => read f before "settled_force" a == 4 &&
      read f before "paid_mj" a == 6 && observed (read f before "exact_evidence" a) 4 == 0))
    "independent high-force disclosure must be a real paid press, not prior evidence"
  let after ← runTick f before
  demand ((List.range 5).all (fun a =>
      observed (read f after "exact_evidence" a) 4 == 1 + read f before "local_gauge" a))
    "paid response did not become exact-drive evidence only after delivery"
  pure (f,before,after)

def main : IO Unit := do
  let src ← IO.FS.readFile ("../cartridges/" ++ entry)
  let f ← compile src
  let start := initDeclMem f.source f.layout
  let t1 ← runTick f start
  let t2 ← runTick f t1
  let mut states := [t2,t1]
  let mut done := t2
  for _ in [:6] do
    done ← runTick f done
    states := done :: states
  demand ((List.range 5).all (fun a => read f done "max_seen_force" a == 3 &&
      read f done "native_cmd" a == 0 && read f done "models" a != 0))
    "learner used the held-out force, retained no evidence, or didn't stop at no-information"
  demand ((states.map (fun m => read f m "settled_force" 0)).any (· == 2) &&
      read f t2 "models" 0 != read f done "models" 0)
    "policy did not act on the ambiguous real first sample"

  let plan ← checked "production execution plan" (ExecutionPlan.build f.source f.layout)
  demand (plan.route == .wordRegions) "fixture did not take the checked kernel route"
  demand (states.all (fun m => ["models","native_cmd","native_force","paid_mj","local_gauge","exact_evidence"].all
      (fun key => read f m key 1 == read f m key 4)))
    "hidden compliant mounting leaked before it had an observed effect"
  let some sched := plan.executable? | throw (IO.userError "production executable missing")
  demand sched.references.isEmpty "fixture delegated a reference kernel to the decoded replay"
  let some code := WrelaBackends.decodeAuditWasmV2 (WrelaBackends.encodeWasmV2 plan.wasm)
    | throw (IO.userError "could not decode emitted AuditWasm")
  let .ok replay := WrelaVerify.History.checkCommitTrace f.source f.layout sched code plan.loopBudget start
      (List.replicate states.length start.input)
    | throw (IO.userError "decoded AuditWasm/checked schedule replay diverged")
  demand (replay == states.reverse) "emitted execution did not preserve the actual learning trace"
  let p1 ← physicalPress src 1
  let p2 ← physicalPress src 2
  let p3 ← physicalPress src 3
  let legal := [p1,p2,p3]
  for d in [:3] do
    for a in [:5] do
      let attempted := states.any (fun m => read f m "settled_force" a == d + 1)
      let expected := if attempted then 1 + legal[d]![a]! else 0
      demand (observed (read f done "exact_evidence" a) (d + 1) == expected)
        s!"evidence slot {d+1} was not the exact paid response or absence for {a}"
  demand ((List.range 5).all (fun a => observed (read f done "exact_evidence" a) 4 == 0))
    "claimed exact-drive evidence without measuring the held-out drive"
  demand (bounds (hypotheses (read f done "models" 1)) 4 == (2, 2) &&
      bounds (hypotheses (read f done "models" 4)) 4 == (2, 2))
    "lost diagnostic prior prediction on the two indistinguishable lanes"
  IO.println "Before disclosure: ideal prior predicts [2,2] on both twins, but exact drive-4 evidence refuses both."
  -- These values are not loaded/scored until the training trace and the
  -- contrary conditional prior point forecasts are frozen above.
  let (high, measured, learnedHigh) ← discloseHigh src
  let held := (List.range 5).map (fun a => read high measured "local_gauge" a)
  let tables := [p1,p2,p3,held]
  for d in [:4] do
    let row := tables[d]!
    demand (row[1]! == mechanicalResponse false (d + 1) &&
        row[4]! == mechanicalResponse true (d + 1))
      s!"force {d+1} did not link paid measurements to the theorem's countermodels"
  let conditioned := fun a => (hypotheses (read f done "models" a)).filter
    (fun h => priorPredict h 4 == held[a]!)
  demand ((conditioned 4).isEmpty && !(conditioned 1).isEmpty &&
      observed (read high learnedHigh "exact_evidence" 4) 4 == 1 &&
      observed (read high learnedHigh "exact_evidence" 1) 4 == 3)
    "family contradiction, measured zero, and measured positive work were conflated"
  IO.println "After independently paid disclosure: connected measures 2; releasing measures 0. A future publishable safety claim is still unsupported."

  -- Negative intervention: deliberately splice the two real sample values
  -- into the same owner/drive key, violating setup custody. This does not
  -- claim the real fixture rerigged itself; it tests the conflict behavior
  -- of the exact same Wrela owner store under both report orderings.
  for (a, other) in [(1,4),(4,1)] do
    let prior := read high learnedHigh "prior_gauge" a
    let altered := writeColU32 high.layout learnedHigh "field.local_gauge" a (prior + held[other]!)
    let altered := writeColU32 high.layout altered "field.proprio_force" a 4
    let conflicted ← runTick high altered
    demand (observed (read high conflicted "exact_evidence" a) 4 == 6)
      "contradictory same-drive reports published an exact measurement"
    let third := writeColU32 high.layout conflicted "field.proprio_force" a 4
    let third := writeColU32 high.layout third "field.local_gauge" a
      (read high conflicted "prior_gauge" a + held[a]!)
    let sticky ← runTick high third
    demand (observed (read high sticky "exact_evidence" a) 4 == 6)
      "subsequent matching report cleared the disputed evidence"
  for a in [:5] do
    let ceiling := (List.range 20).filter (fun h =>
      priorPredict h 1 == p1[a]! && priorPredict h 2 == p2[a]! && priorPredict h 3 == p3[a]!)
    let oneShot := (List.range 20).filter (fun h => priorPredict h 3 == p3[a]!)
    let learned := hypotheses (read f done "models" a)
    demand (learned == ceiling) s!"did not match all-legal-force information ceiling for lane {a}"
    let learnedBound := bounds learned 4
    let singleBound := bounds oneShot 4
    let realized := held[a]!
    if a < 2 then
      demand (learnedBound == (realized,realized) && singleBound.1 < singleBound.2)
        s!"could not identify held-out paid response for connected lane {a}"
    else if a != 4 then
      demand (learnedBound.1 ≤ realized && realized ≤ learnedBound.2)
        s!"uncertainty did not cover partly identified/gapped lane {a}"
    else
      demand (learnedBound.1 > realized)
        "held-out compliant mount should falsify the fixed-response prior"
    let experimentCost := states.foldl (fun cost m =>
      if read f m "settled_force" a == 0 then cost else cost + read f m "paid_mj" a) 0
    demand (experimentCost ≤ 12) "adaptive fixture exceeded the three equal-access probe ceiling"
    IO.println s!"lane {a}: held-out {realized}, learned {learnedBound}, one-shot {singleBound}, paid probe mJ {experimentCost}/12"

  let depleted := writeColU32 f.layout start "field.available" 0 0
  let depleted := writeColU32 f.layout depleted "field.heat" 0 64
  let rejected ← runTick f depleted
  let noEvidence ← runTick f rejected
  demand (read f noEvidence "models" 0 == 1048575 && read f noEvidence "paid_mj" 0 == 0 &&
      read f noEvidence "load_work" 0 == 0 && read f noEvidence "exact_evidence" 0 == 0)
    "unpaid request was credited as self-supervised contact evidence"
  IO.println "Local response fixture: each paid tick matches the full checked frame; no host input, task output, or production admission."
