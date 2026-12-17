/- Exact one-row projection of the eight-row SubgoalPlan square.
   The algebra is independent of graph values and of the row product.
   The source specialization accepts only the two executable source forms below. -/
import WrelaLang.DeclRender

namespace WrelaVerify.SubgoalReach

abbrev Rows := Fin 8 → BitVec 32

def clampIndex (i : Int) : Fin 8 :=
  ⟨(max 0 (min i 7)).toNat, by
    have h0 : 0 ≤ max 0 (min i 7) := by omega
    have h7 : max 0 (min i 7) ≤ 7 := by omega
    omega⟩

/-- The branch tree in `SubgoalPlan.row_at`. The caller clamps before it. -/
def rowAt (m : Rows) (i : Int) : BitVec 32 :=
  if i < 4 then
    if i < 2 then if i == 0 then m 0 else m 1
    else if i == 2 then m 2 else m 3
  else if i < 6 then if i == 4 then m 4 else m 5
  else if i == 6 then m 6 else m 7

private theorem rowAt_exact (m : Rows) (i : Fin 8) :
    rowAt m (Int.ofNat i.val) = m i := by
  unfold rowAt
  repeat' first | split | contradiction
  all_goals
    apply congrArg m
    apply Fin.ext
    simp_all <;> omega

def bitAt (w : BitVec 32) (i : Fin 8) : Bool :=
  ((w.sshiftRight i.val) &&& 1#32) == 1#32

def fullSquare (rowProduct : BitVec 32 → Rows → BitVec 32) (m : Rows) : Rows :=
  fun i => rowProduct (m i) m

def baseline (rowProduct : BitVec 32 → Rows → BitVec 32) (m : Rows) (src dst : Int) : Bool :=
  bitAt (rowAt (fullSquare rowProduct m) (Int.ofNat (clampIndex src).val)) (clampIndex dst)

def selected (rowProduct : BitVec 32 → Rows → BitVec 32) (m : Rows) (src dst : Int) : Bool :=
  bitAt (rowProduct (rowAt m (Int.ofNat (clampIndex src).val)) m) (clampIndex dst)

/-- Specialize a pure square to the one queried row without changing the
    result for any incoming matrix or signed query, including both clamps.
    There is no cache or assumption that a later query has the same graph. -/
theorem selected_exact (rowProduct : BitVec 32 → Rows → BitVec 32)
    (m : Rows) (src dst : Int) :
    selected rowProduct m src dst = baseline rowProduct m src dst := by
  simp only [selected,baseline,rowAt_exact m (clampIndex src),
    rowAt_exact (fullSquare rowProduct m) (clampIndex src),fullSquare]

open WrelaLang WrelaCore

/-- Version 1 pins the executable syntax used by the algebraic law, not
    an input-dependent hash or an editable caller-supplied implementation.
    Both arms use the same pure initializer and product. Pin those
    too so a constant or otherwise edited graph family is not admitted. -/
private def relationSource := r#"
world ReachLaw {
  step Plan__reach_init(adj: fiber8<i32>) -> fiber8<i32> {
    pack8_i32(
      (lane8_i32(adj, 0) & 255) | 1, (lane8_i32(adj, 1) & 255) | 2,
      (lane8_i32(adj, 2) & 255) | 4, (lane8_i32(adj, 3) & 255) | 8,
      (lane8_i32(adj, 4) & 255) | 16, (lane8_i32(adj, 5) & 255) | 32,
      (lane8_i32(adj, 6) & 255) | 64, (lane8_i32(adj, 7) & 255) | 128)
  }
  step Plan__reach_row_mul(row: i32, mat: fiber8<i32>) -> i32 {
    (if (row & 1) != 0 { lane8_i32(mat, 0) } else { 0 }) |
    (if (row & 2) != 0 { lane8_i32(mat, 1) } else { 0 }) |
    (if (row & 4) != 0 { lane8_i32(mat, 2) } else { 0 }) |
    (if (row & 8) != 0 { lane8_i32(mat, 3) } else { 0 }) |
    (if (row & 16) != 0 { lane8_i32(mat, 4) } else { 0 }) |
    (if (row & 32) != 0 { lane8_i32(mat, 5) } else { 0 }) |
    (if (row & 64) != 0 { lane8_i32(mat, 6) } else { 0 }) |
    (if (row & 128) != 0 { lane8_i32(mat, 7) } else { 0 })
  }
  step Plan__reach_square(mat: fiber8<i32>) -> fiber8<i32> {
    pack8_i32(
      Plan__reach_row_mul(lane8_i32(mat, 0), mat),
      Plan__reach_row_mul(lane8_i32(mat, 1), mat),
      Plan__reach_row_mul(lane8_i32(mat, 2), mat),
      Plan__reach_row_mul(lane8_i32(mat, 3), mat),
      Plan__reach_row_mul(lane8_i32(mat, 4), mat),
      Plan__reach_row_mul(lane8_i32(mat, 5), mat),
      Plan__reach_row_mul(lane8_i32(mat, 6), mat),
      Plan__reach_row_mul(lane8_i32(mat, 7), mat))
  }
  step Plan__row_at(mat: fiber8<i32>, src: i32) -> i32 {
    if src < 4 {
      if src < 2 { if src == 0 { lane8_i32(mat, 0) } else { lane8_i32(mat, 1) } }
      else { if src == 2 { lane8_i32(mat, 2) } else { lane8_i32(mat, 3) } }
    } else {
      if src < 6 { if src == 4 { lane8_i32(mat, 4) } else { lane8_i32(mat, 5) } }
      else { if src == 6 { lane8_i32(mat, 6) } else { lane8_i32(mat, 7) } }
    }
  }
  step Plan__backward_reachable(reach: fiber8<i32>, src: i32, dst: i32) -> bool {
    let si = clamp(src, 0, 7);
    let di = clamp(dst, 0, 7);
    ((Plan__row_at(reach, si) >> di) & 1) == 1
  }
  step Plan__reach_selected(mat: fiber8<i32>, src: i32, dst: i32) -> bool {
    let si = clamp(src, 0, 7);
    let di = clamp(dst, 0, 7);
    let row = Plan__reach_row_mul(Plan__row_at(mat, si), mat);
    ((row >> di) & 1) == 1
  }
}
"#

private def stepItems (p : DeclProg) : List StepDecl :=
  p.items.filterMap fun | .stepDecl s => some s | _ => none

private def relationMatches (p : DeclProg) : Bool := Id.run do
  let .ok (expected, _) := declSpanParse relationSource.toUTF8 | return false
  let expected := stepItems expected.eraseSpans
  if expected.length != 6 then return false
  let actual := stepItems p
  return expected.all fun s =>
    ((actual.filter (·.name == s.name)).map fun d =>
      {d with body := d.body.eraseSpans, span := Span.empty}) == [s]

private def query (body : List DynStmt) : Option (List DynStmt) :=
  match body with
  | .letS _ "r1" (.call _ "Plan__reach_square" [init@(.call _ "Plan__reach_init" [.var _ "adj"])]) ::
    .letS s "reachable" (.call cs "Plan__backward_reachable"
      [.var _ "r1", src@(.var _ "cur_state"), dst@(.var _ "goal_state")]) :: rest =>
    some (.letS s "reachable" (.call cs "Plan__reach_selected" [init,src,dst]) :: rest)
  | stmt :: rest => (query rest).map (stmt :: ·)
  | [] => none

/-- A single source candidate, tied to the exact row projection law. This
    is not a claim about arbitrary compiler rewrites or all binary executions. -/
structure SourceCandidate where
  program : DeclProg
  rowProjection : ∀ (product : BitVec 32 → Rows → BitVec 32) (m : Rows) (src dst : Int),
    selected product m src dst = baseline product m src dst

/-- Replace exactly one ephemeral square in the current owner lane. Keep
    declarations, arguments and all other statements untouched. Token count
    conservatively rejects any other use, binder or name collision for r1. -/
def specializeSource (p : DeclProg) : Except String SourceCandidate := do
  unless p.name == "FrontierWorld" do throw "unsupportedSource"
  unless relationMatches p do throw "sourceLawShapeChanged"
  let [d] := p.items.filterMap (fun | .dynamicsDecl d => if d.name == "policy" then some d else none | _ => none)
    | throw "missingUniquePolicy"
  let [.forEach s "a" "Agent" body] := d.body | throw "ownerLaneShapeChanged"
  unless d.blanket == some "a" &&
      (renderDynStmtListToks body 0).count (.ident "r1") == 2 do
    throw "squareBindingReused"
  let some next := query body | throw "reachQueryShapeChanged"
  let items := p.items.map fun
    | .dynamicsDecl other => if other.name == "policy" then
        .dynamicsDecl {d with body := [.forEach s "a" "Agent" next]}
      else .dynamicsDecl other
    | other => other
  return ⟨{p with items}, selected_exact⟩

end WrelaVerify.SubgoalReach
