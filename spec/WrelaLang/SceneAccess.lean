import WrelaLang.StepGraph
import Std.Data.HashMap.Basic

/- Geometry is a world capability. A pure helper is still a route
   into the scene if any of its callees can sample the world. -/
namespace WrelaLang.SceneAccess
open WrelaCore

mutual
def sites : DynStmt → List (Span × String)
  | .letS _ _ e | .store _ _ _ e | .shear _ _ _ e | .flux _ _ _ _ e
  | .spawn _ _ e | .pushChan _ _ e => collectExprSites e
  | .forEach _ _ _ body | .forEdge _ _ _ _ body => blockSites body
  | .retire .. | .popChan .. => []

def blockSites : List DynStmt → List (Span × String)
  | [] => []
  | s::ss => sites s ++ blockSites ss
end

def privateSites (items : List WorldItem) : List (Span × String) :=
  items.flatMap fun
    | .dynamicsDecl d => if d.blanket.isSome then blockSites d.body else []
    | _ => []

def geometry (items : List WorldItem) : List String :=
  "sdf_raymarch" :: "sdf_luma8" :: items.filterMap fun
    | .shapeDecl d => some d.name
    | .stepDecl d => if d.snapshot then some d.name else none
    | _ => none

abbrev Graph := List (String × Span × List String)
abbrev Paths := Std.HashMap String (List String)

def reverseEdges (g : Graph) : Paths :=
  g.foldl (fun rev node => node.2.2.foldl (fun acc v =>
    acc.insert v (node.1 :: acc.getD v [])) rev) {}

/-- Traverse each reverse adjacency list at most once. Retain paths
    for diagnostics. Check closure on the forward graph separately. -/
def mark (rev : Paths) : Nat → List (String × List String) → Paths → Paths
  | fuel+1,(v,route)::rest,seen =>
    if seen.contains v then mark rev fuel rest seen
    else
      let chain := v :: route
      let parents := (rev.getD v []).map (·,chain)
      mark rev fuel (parents ++ rest) (seen.insert v chain)
  | _,_,seen => seen

def paths (g : Graph) (roots : List String) :=
  let budget := g.foldl (fun n e => n + e.2.2.length) roots.length
  mark (reverseEdges g) budget (roots.map (·,[])) {}

def closed (g : Graph) (roots : List String) (blocked : String → Bool) :=
  roots.all blocked && g.all fun e =>
    blocked e.1 || e.2.2.all fun v => !blocked v

def Safe (items : List WorldItem) : Prop :=
  ∀ use ∈ privateSites items, ∀ v ∈ geometry items,
    use.2 ≠ v ∧ ¬StepCallPath (stepGraphFromItems items) use.2 v

def check (items : List WorldItem) : CheckM Unit :=
  let calls := privateSites items
  if calls.isEmpty then .ok ()
  else
    let roots := geometry items
    let graph := stepGraphFromItems items
    let routes := paths graph roots
    let blocked := fun n => routes.contains n
    if closed graph roots blocked then
      match calls.find? (fun site => blocked site.2) with
      | none => .ok ()
      | some (sp,fn) =>
        let route := String.intercalate " → " (routes.getD fn [fn])
        CheckM.fail "E3005" sp s!"blanket cannot query scene geometry through {route}"
          (some "Sample the body’s physical sensors outside the blanket and deliver a sensor packet.")
    else CheckM.fail "E3005" Span.empty "could not establish scene isolation"

theorem path_blocked {g : Graph} {roots : List String} {blocked : String → Bool}
    (ok : closed g roots blocked) {u v : String} (path : StepCallPath g u v)
    (last : blocked v) : blocked u := by
  have edge {x y : String} (step : stepDirectCalls g x y) (hit : blocked y) : blocked x := by
    obtain ⟨sp,children,found,mem⟩ := step
    have node := List.mem_of_find?_eq_some found
    have h := List.all_eq_true.mp (Bool.and_eq_true_iff.mp ok).2 _ node
    rcases Bool.or_eq_true_iff.mp h with hx | clean
    · exact hx
    · have bad := List.all_eq_true.mp clean _ mem
      simp [hit] at bad
  induction path with
  | single e => exact edge e last
  | step e _ ih => exact edge e (ih last)

theorem safe_of_closed {items : List WorldItem} {blocked : String → Bool}
    (closure : closed (stepGraphFromItems items) (geometry items) blocked)
    (noneFound : (privateSites items).find? (fun site => blocked site.2) = none) :
    Safe items := by
  intro site hsite v hv
  have clean := List.find?_eq_none.mp noneFound site hsite
  have target := List.all_eq_true.mp (Bool.and_eq_true_iff.mp closure).1 v hv
  exact ⟨fun eq => clean (eq.symm ▸ target), fun path => clean (path_blocked closure path target)⟩

theorem check_sound {items : List WorldItem} (ok : check items = .ok ()) : Safe items := by
  simp only [check] at ok
  split at ok
  · rename_i empty
    intro site mem
    rw [List.isEmpty_iff.mp empty] at mem
    contradiction
  · split at ok <;> try contradiction
    rename_i closure
    split at ok <;> try contradiction
    exact safe_of_closed closure (by assumption)

end WrelaLang.SceneAccess
