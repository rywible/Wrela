/- Small finite-contract checker. Run scripts/v2_discriminate.py for live evidence. -/
import Lean.Data.Json
import WrelaVerify.Discrimination

open Lean WrelaCore WrelaVerify.History.Discrimination

private structure Input where
  ticks : Nat
  probes : List String
  available : List Nat
  contract : List (String × String × Signals)
  readings : List (String × Signals)
  deriving FromJson

private def solve (i : Input) : Except String (List String) := do
  let g : Goal := ⟨i.contract.map (fun (n,c,s) => ⟨⟨n,s⟩,c⟩),i.ticks,i.probes.length,i.available⟩
  let data := i.readings.map fun (n,s) => Reading.mk n s
  unless i.probes.length ≤ 12 && i.probes.all (· != "") && decide i.probes.Nodup &&
      wellFormed g && live g do
    throw "invalid or inactive contract (expect distinct labels, 1–12 probes, complete ticks)"
  unless decide (data = g.cases.map Case.expected) do
    throw "readings differ from the ordered contract"
  let keys := (choices g.available).mergeSort (fun a b => a.length ≤ b.length)
  let some key := keys.find? (separates g) | do
    -- When invariance matters only probes stable within each class are legal.
    let stable := g.available.filter fun j => g.cases.all fun a => g.cases.all fun b =>
      decide (a.claim ≠ b.claim ∨ observe [j] a = observe [j] b)
    for a in g.cases do
      for b in g.cases do
        if a.claim != b.claim && decide (observe stable a = observe stable b) then
          let names := stable.filterMap (i.probes[·]?)
          throw s!"collision {a.expected.name} vs {b.expected.name} on {names} at ticks 1..{g.ticks}: {repr (observe stable a)}"
    throw "no exact observation set"
  let t : Trial := ⟨g,data⟩
  unless (applyCertified t key).toOption.isSome do throw "certificate rejected"
  return key.filterMap (i.probes[·]?)

def main : IO UInt32 := do
  let raw ← (← IO.getStdin).getLine
  match Json.parse raw >>= fromJson? >>= solve with
  | .error msg =>
    IO.eprintln msg
    return 1
  | .ok answer =>
    IO.println (toJson answer).compress
    return 0
