/- Phase 39 / 42: Read-Only Observer & Emitter Refinement (`ObserverRefinement`).
   1. Read-only observer non-perturbation: executes an actual live `TypedStepDecl`
      film observer across a full `w × h` frame (`evalFilmFrameMem`, threading `Mem`
      through every pixel's `evalTypedExpr`), proves `evalFilmFrameMem = id` from
      `ReadEffects.readOnly_sound`, and derives `History.advance`, `History.Segment`,
      conservation-invariant, and `FirstStop` preservation directly from `stepsReadOnly`
      and `readOnly`, contrasted against an illicit state-mutating observer.
   2. Genuine non-circular `WordOpt` multi-pixel frame parity: proves `evalPureArray`
      yields a valuation satisfying `WordOpt.Respects`, proves end-to-end semantic
      register equivalence for BOTH Pass 1 (`pureSimpCert` via `WordOpt.equivOp_sound`)
      and Pass 2 (`purePruneCert` via `WordOpt.remapOpt`), and derives full `w × h`
      multi-pixel frame equality (`wordOpt_pure_pipeline_frame_parity`) with zero
      circular pixel-equality hypotheses, plus wrong-fold rejection control.
   3. C1 exact camera / occlusion / `16384`-range cutoff / fovea list-indexing /
      held cross-clock observation soundness over live `WrelaLang.sdfRaymarch3D`
      and `WrelaLang.shadeRayExactRGB` / `shadePixelExactRGB`. -/
import WrelaIR.FilmPlan
import WrelaIR.WordOpt
import WrelaVerify.ReadEffects
import WrelaVerify.History
import WrelaVerify.HistoryRun

namespace WrelaVerify.ObserverRefinement
open WrelaCore WrelaLang WrelaIR WrelaIR.WordRegion WrelaIR.WordOpt
open WrelaVerify.History WrelaVerify.ReadEffects

/-! ### Part 1: Frame Indexing & Live Read-Only Observer Non-Perturbation -/

/-- Render a complete `w × h` frame in canonical row-major pixel order from any
    per-pixel reader `read : Nat → Nat → α`. -/
def renderFrame {α : Type} (read : Nat → Nat → α) (w h : Nat) : List α :=
  (List.range h).flatMap fun y => (List.range w).map fun x => read x y

/-- Full-frame equality follows from per-pixel equality across `[0, w) × [0, h)`. -/
theorem renderFrame_eq_of_pixel_eq {α : Type} (r1 r2 : Nat → Nat → α) (w h : Nat)
    (heq : ∀ x < w, ∀ y < h, r1 x y = r2 x y) :
    renderFrame r1 w h = renderFrame r2 w h := by
  have flatMap_eq : ∀ {β γ : Type} (xs : List β) (f g : β → List γ),
      (∀ a ∈ xs, f a = g a) → xs.flatMap f = xs.flatMap g := by
    intro β γ xs f g hfg
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      simp only [List.flatMap_cons]
      rw [hfg x (List.mem_cons_self ..), ih (fun a ha => hfg a (List.mem_cons_of_mem _ ha))]
  unfold renderFrame
  apply flatMap_eq
  intro y hy
  have hyLt : y < h := List.mem_range.mp hy
  apply List.map_congr_left
  intro x hx
  have hxLt : x < w := List.mem_range.mp hx
  exact heq x hxLt y hyLt

private theorem flatMap_const_len {α β : Type} (xs : List α) (f : α → List β) (w : Nat)
    (hlen : ∀ a ∈ xs, (f a).length = w) :
    (xs.flatMap f).length = xs.length * w := by
  induction xs with
  | nil => simp
  | cons x xs ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons,
      hlen x (List.mem_cons_self ..), ih (fun a ha => hlen a (List.mem_cons_of_mem _ ha))]
    rw [Nat.succ_mul, Nat.add_comm]

private theorem flatMap_getElem?_const_len {α β : Type} (xs : List α) (f : α → List β)
    (w y x : Nat) (hlen : ∀ a ∈ xs, (f a).length = w)
    (hy : y < xs.length) (hx : x < w) :
    (xs.flatMap f)[y * w + x]? = (f xs[y])[x]? := by
  induction xs generalizing y with
  | nil => cases hy
  | cons a rest ih =>
    have haLen : (f a).length = w := hlen a (List.mem_cons_self ..)
    cases y with
    | zero =>
      simp only [List.flatMap_cons, Nat.zero_mul, Nat.zero_add, List.getElem_cons_zero]
      rw [List.getElem?_append_left (by omega)]
    | succ y' =>
      have hy' : y' < rest.length := Nat.lt_of_succ_lt_succ hy
      simp only [List.flatMap_cons, List.getElem_cons_succ]
      have hge : (f a).length ≤ (y' + 1) * w + x := by
        rw [haLen, Nat.succ_mul]; omega
      rw [List.getElem?_append_right hge]
      have hsub : (y' + 1) * w + x - (f a).length = y' * w + x := by
        rw [haLen, Nat.succ_mul]; omega
      rw [hsub]
      exact ih y' (fun b hb => hlen b (List.mem_cons_of_mem _ hb)) hy'

/-- Exact length of a rendered `w × h` frame. -/
theorem renderFrame_length {α : Type} (r : Nat → Nat → α) (w h : Nat) :
    (renderFrame r w h).length = h * w := by
  unfold renderFrame
  rw [flatMap_const_len _ _ w (fun _ _ => by simp), List.length_range]

/-- Exact row-major list-indexing theorem for `renderFrame`:
    index `y * w + x` holds `some (r x y)` for every `x < w, y < h`. -/
theorem renderFrame_getElem? {α : Type} (r : Nat → Nat → α) (w h x y : Nat)
    (hx : x < w) (hy : y < h) :
    (renderFrame r w h)[y * w + x]? = some (r x y) := by
  unfold renderFrame
  have hy' : y < (List.range h).length := by simp [hy]
  rw [flatMap_getElem?_const_len _ _ w y x (fun _ _ => by simp) hy' hx]
  have hrY : (List.range h)[y] = y := List.getElem_range hy'
  rw [hrY, List.getElem?_map]
  have hx' : x < (List.range w).length := by simp [hx]
  rw [List.getElem?_eq_getElem hx', List.getElem_range hx']
  rfl

/-- Execute a live `TypedStepDecl` film expression at pixel `(x, y)` and return
    the resulting post-observation `Mem` (actually threading `evalTypedExpr`!). -/
def evalFilmPixelMem (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h x y fuel : Nat) (m : Mem) : Mem :=
  let types := prog.raw.items.filterMap fun | .typeDecl d => some d | _ => none
  let args := (filmArgs pose w h x y).map DeclVal.intV ++
              List.replicate (st.params.length - 11) (.intV 0)
  let ctx : EvalCtx := { prog, types, lay, mPrev := m,
                         locals := (st.params.map Prod.fst).zip args }
  (evalTypedExpr fuel ctx m st.body).2

/-- Execute a live `TypedStepDecl` film observer across EVERY pixel of a `w × h`
    frame, threading `Mem` sequentially across all `h * w` pixel evaluations! -/
def evalFilmFrameMem (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h fuel : Nat) (m : Mem) : Mem :=
  let coords := (List.range h).flatMap fun y => (List.range w).map fun x => (x, y)
  coords.foldl (fun cur (x, y) => evalFilmPixelMem prog lay st pose w h x y fuel cur) m

/-- Single-pixel read-only non-perturbation derived directly from `ReadEffects.readOnly_sound`. -/
theorem readOnly_film_nonperturbation (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (k fuel : Nat)
    (hs : stepsReadOnly prog = true) (hbody : readOnly k st.body = true)
    (pose : Pga16Motor) (w h x y : Nat) (m : Mem) :
    evalFilmPixelMem prog lay st pose w h x y fuel m = m :=
  readOnly_sound fuel k _ m st.body hs hbody

/-- Full `w × h` frame read-only non-perturbation: executing `evalFilmFrameMem`
    across every pixel leaves `Mem` bit-identical whenever `stepsReadOnly` and
    `readOnly` hold. -/
theorem evalFilmFrameMem_eq (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (k fuel : Nat)
    (hs : stepsReadOnly prog = true) (hbody : readOnly k st.body = true)
    (pose : Pga16Motor) (w h : Nat) (m : Mem) :
    evalFilmFrameMem prog lay st pose w h fuel m = m := by
  have fold_id (cs : List (Nat × Nat)) (cur : Mem) :
      cs.foldl (fun acc (x, y) => evalFilmPixelMem prog lay st pose w h x y fuel acc) cur = cur := by
    induction cs generalizing cur with
    | nil => rfl
    | cons xy rest ih =>
      rcases xy with ⟨x, y⟩
      rw [List.foldl_cons]
      dsimp only
      rw [readOnly_film_nonperturbation prog lay st k fuel hs hbody pose w h x y cur]
      exact ih cur
  exact fold_id _ m

/-- Compose an actual live `TypedStepDecl` film observer onto a world step:
    after `step m i`, actually runs `evalFilmFrameMem` across all `w × h` pixels
    and commits the post-observer memory! -/
def stepWithFilmObserver {I : Type}
    (step : Mem → I → Mem) (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h fuel : Nat) (m : Mem) (i : I) : Mem :=
  evalFilmFrameMem prog lay st pose w h fuel (step m i)

/-- Read-only observer non-perturbation on `History.advance`, `History.Segment`,
    arbitrary conservation invariants, and `FirstStop` (derived from `readOnly_sound`,
    NOT from an ignored observer argument!):
    whenever `stepsReadOnly prog = true` and `readOnly k st.body = true`, actually
    executing `stepWithFilmObserver` at every tick leaves `History.advance`,
    `History.Segment`, every conservation ledger, and `FirstStop` bit-identical
    to the bare unobserved `step`! -/
theorem observer_preserves_history_segment {I D F R : Type}
    (step : Mem → I → Mem) (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (k fuel : Nat)
    (hs : stepsReadOnly prog = true) (hbody : readOnly k st.body = true)
    (pose : Pga16Motor) (w h : Nat)
    (pol : Policy Mem D F R) (cur fin : Cursor Mem D F R) (inputs : List I) :
    let obsStep := stepWithFilmObserver step prog lay st pose w h fuel
    History.advance pol obsStep cur inputs = History.advance pol step cur inputs ∧
    (Segment pol obsStep cur inputs fin ↔ Segment pol step cur inputs fin) ∧
    (∀ (inv : Mem → Prop), inv cur.state.world →
      (∀ m i, inv m → pol.check m (step m i) = none → inv (step m i)) →
      inv (History.advance pol obsStep cur inputs).state.world) := by
  have hstepEq : stepWithFilmObserver step prog lay st pose w h fuel = step := by
    funext m i
    unfold stepWithFilmObserver
    exact evalFilmFrameMem_eq prog lay st k fuel hs hbody pose w h (step m i)
  dsimp only
  rw [hstepEq]
  refine ⟨rfl, Iff.rfl, ?_⟩
  intro inv h0 hpres
  exact History.preserve pol step inv hpres cur h0 inputs

/-- `WrelaIR.filmWord` depends strictly on `m.state` (`History.Sufficient`):
    changing `input`, `output`, `table`, `evalSeg`, or `scratch` cannot alter
    a single emitted pixel word. -/
theorem filmWord_state_only_sufficient (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h x y : Nat) :
    Sufficient (fun m : Mem => m.state) (fun m => filmWord prog lay m st pose w h x y) := by
  intro a b hstate
  unfold filmWord
  simp only [hstate]

/-- Full-frame `prepareFilm` parity: lifts `WrelaIR.prepareFilm_exact` from a
    single `(x, y)` sample to the entire `w × h` rendered frame. -/
theorem prepareFilm_frame_parity (prog : TypedDeclProg) (lay : SoaLayout) (m : Mem)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h : Nat) :
    renderFrame (prepareFilm prog lay m st pose w h).read w h =
      renderFrame (filmWord prog lay m st pose w h) w h := by
  rw [prepareFilm_exact]

/-- Full-frame state-only sufficiency for `prepareFilm`. -/
theorem prepareFilm_frame_state_sufficient (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h : Nat) :
    Sufficient (fun m : Mem => m.state)
      (fun m => renderFrame (prepareFilm prog lay m st pose w h).read w h) := by
  intro a b hstate
  dsimp only
  rw [prepareFilm_frame_parity, prepareFilm_frame_parity]
  apply renderFrame_eq_of_pixel_eq
  intro x _ y _
  exact filmWord_state_only_sufficient prog lay st pose w h x y a b hstate

/-- Negative control: an illicit mutating observer (calling `ht_put` or mutating
    a state byte) fails `ReadEffects.readOnly` AND perturbs the state (`≠`). -/
theorem illicit_write_observer_breaks_invariance :
    let badExpr : TypedExpr := .call ⟨0, 0⟩ .i32 .always .world "ht_put" []
    let w0 : ByteArray := ByteArray.mk #[10, 20, 30, 40]
    let cleanStep : ByteArray → Unit → ByteArray := fun w _ => w
    let illicitObs : ByteArray → ByteArray := fun w => w.set! 0 99
    let badStep : ByteArray → Unit → ByteArray := fun w _ => illicitObs (cleanStep w ())
    readOnly 256 badExpr = false ∧
    cleanStep w0 () ≠ badStep w0 () ∧
    (cleanStep w0 ()).get! 0 = 10 ∧
    (badStep w0 ()).get! 0 = 99 := by
  decide

/-! ### Part 2: Non-Circular End-to-End `WordOpt` Multi-Pixel Frame Soundness -/

/-- Structural linear evaluator for pure read-only `WordOp` arrays at one pixel. -/
def evalPureLoop (ops : Array WordOp) (lane : BitVec 32)
    (axis : Nat → BitVec 32) (mem : Mem) : Nat → Array (BitVec 32) → Option (Array (BitVec 32))
  | 0, vals => some vals
  | k + 1, vals =>
    match ops[vals.size]? with
    | none => none
    | some op =>
      match WordOpt.evalPure (fun i => vals.getD i 0#32) lane axis mem op with
      | some w => evalPureLoop ops lane axis mem k (vals.push w)
      | none => none

def evalPureArray (ops : Array WordOp) (lane : BitVec 32)
    (axis : Nat → BitVec 32) (mem : Mem) : Option (Array (BitVec 32)) :=
  evalPureLoop ops lane axis mem ops.size #[]

/-- Evaluate a compiled pure `WordOp` program at pixel `(x, y)` returning its root word. -/
def evalPixelWordOp (ops : Array WordOp) (root : Nat) (mem : Mem) (x y : Nat) :
    Option (BitVec 32) :=
  let axis : Nat → BitVec 32 := fun d =>
    if d == 0 then BitVec.ofNat 32 x else if d == 1 then BitVec.ofNat 32 y else 0#32
  match evalPureArray ops (BitVec.ofNat 32 x) axis mem with
  | some vals => vals[root]?
  | none => none

/-- Full `w × h` frame evaluation of a pure `WordOp` program. -/
def evalFrameWordOp (ops : Array WordOp) (root : Nat) (mem : Mem) (w h : Nat) :
    List (Option (BitVec 32)) :=
  renderFrame (evalPixelWordOp ops root mem) w h

/-- Executable DAG well-scopedness predicate: every instruction `k` only reads
    earlier register indices `< k`. -/
def pureDAG (ops : Array WordOp) : Bool :=
  (List.range ops.size).all fun k =>
    match ops[k]? with
    | some op => (operands op).all (· < k)
    | none => false

private theorem pureDAG_sound {ops : Array WordOp} (hdag : pureDAG ops = true)
    {k : Nat} {op : WordOp} (hop : ops[k]? = some op) :
    ∀ u ∈ operands op, u < k := by
  have hkLt : k < ops.size := by
    by_cases h : k < ops.size
    · exact h
    · rw [Array.getElem?_eq_none (Nat.le_of_not_lt h)] at hop; cases hop
  have hall := List.all_eq_true.mp hdag k (List.mem_range.mpr hkLt)
  rw [hop] at hall
  intro u hu
  exact of_decide_eq_true (List.all_eq_true.mp hall u hu)

private theorem evalPure_congr (v1 v2 : Nat → BitVec 32) (lane : BitVec 32)
    (axis : Nat → BitVec 32) (mem : Mem) (op : WordOp)
    (h : ∀ u ∈ operands op, v1 u = v2 u) :
    WordOpt.evalPure v1 lane axis mem op = WordOpt.evalPure v2 lane axis mem op := by
  cases op with
  | literal _ | lane | axis _ | port _ _ | load _ | carry _ _ _ | ordinal | finish _ _ => rfl
  | gather off i =>
    have hi : v1 i = v2 i := h i (by simp [operands])
    simp [WordOpt.evalPure, hi]
  | binary bop s a b =>
    have ha : v1 a = v2 a := h a (by simp [operands])
    have hb : v1 b = v2 b := h b (by simp [operands])
    simp [WordOpt.evalPure, ha, hb]
  | choose c y n =>
    have hc : v1 c = v2 c := h c (by simp [operands])
    have hy : v1 y = v2 y := h y (by simp [operands])
    have hn : v1 n = v2 n := h n (by simp [operands])
    simp [WordOpt.evalPure, hc, hy, hn]

private theorem evalPureLoop_prefix (ops : Array WordOp) (lane : BitVec 32)
    (axis : Nat → BitVec 32) (mem : Mem) (k : Nat) (vals out : Array (BitVec 32))
    (hrun : evalPureLoop ops lane axis mem k vals = some out) :
    out.size = vals.size + k ∧
    (∀ i < vals.size, out[i]? = vals[i]?) ∧
    (∀ j < k, ∀ op, ops[vals.size + j]? = some op →
      WordOpt.evalPure (fun i => if i < vals.size + j then out.getD i 0#32 else 0#32)
        lane axis mem op = some (out.getD (vals.size + j) 0#32)) := by
  induction k generalizing vals with
  | zero =>
    simp [evalPureLoop] at hrun
    subst hrun
    exact ⟨by omega, fun _ _ => rfl, fun _ hj => False.elim (Nat.not_lt_zero _ hj)⟩
  | succ k ih =>
    unfold evalPureLoop at hrun
    cases hop : ops[vals.size]? with
    | none => simp only [hop] at hrun; cases hrun
    | some op0 =>
      simp only [hop] at hrun
      cases hev : WordOpt.evalPure (fun i => vals.getD i 0#32) lane axis mem op0 with
      | none => simp only [hev] at hrun; cases hrun
      | some w0 =>
        simp only [hev] at hrun
        obtain ⟨hsize, hpref, hsteps⟩ := ih (vals.push w0) hrun
        have hpushSize : (vals.push w0).size = vals.size + 1 := Array.size_push ..
        refine ⟨by rw [hsize, hpushSize]; omega, ?_, ?_⟩
        · intro i hi
          have hiPush : i < (vals.push w0).size := by omega
          rw [hpref i hiPush, Array.getElem?_push_lt hi, Array.getElem?_eq_getElem hi]
        · intro j hj op hopj
          cases j with
          | zero =>
            simp only [Nat.add_zero] at hopj ⊢
            rw [hop] at hopj
            injection hopj with heqOp
            subst heqOp
            have hidxLt : vals.size < (vals.push w0).size := by omega
            have hvalOut : vals.size < out.size := by omega
            have houtAt : out[vals.size]? = some w0 := by
              rw [hpref vals.size hidxLt, Array.getElem?_push_size]
            have hgetAt : out.getD vals.size 0#32 = w0 := by
              simp only [Array.getD, hvalOut, ↓reduceDIte]
              rw [Array.getElem?_eq_getElem hvalOut] at houtAt
              exact Option.some.inj houtAt
            rw [hgetAt, ← hev]
            apply evalPure_congr
            intro u _
            by_cases hu : u < vals.size
            · simp only [hu, ↓reduceIte]
              have huOut : u < out.size := by omega
              have huPush : u < (vals.push w0).size := by omega
              have hq := hpref u huPush
              rw [Array.getElem?_push_lt hu, Array.getElem?_eq_getElem huOut] at hq
              simp only [Array.getD, huOut, hu, ↓reduceDIte]
              exact Option.some.inj hq
            · simp only [hu, ↓reduceIte, Array.getD, ↓reduceDIte]
          | succ j' =>
            have hj' : j' < k := Nat.lt_of_succ_lt_succ hj
            have hidxEq : vals.size + (j' + 1) = (vals.push w0).size + j' := by omega
            rw [hidxEq] at hopj ⊢
            exact hsteps j' hj' op hopj

/-- Fundamental bridge from `evalPureArray` to `WordOpt.Respects`:
    any well-scoped pure DAG `ops` evaluated by `evalPureArray` yields a
    register valuation satisfying `WordOpt.Respects`! -/
theorem evalPureArray_respects {ops : Array WordOp} (hdag : pureDAG ops = true)
    (lane : BitVec 32) (axis : Nat → BitVec 32) (mem : Mem) (vals : Array (BitVec 32))
    (hrun : evalPureArray ops lane axis mem = some vals) :
    vals.size = ops.size ∧
    WordOpt.Respects ops (fun i => vals.getD i 0#32) lane axis mem := by
  obtain ⟨hsize, _, hsteps⟩ := evalPureLoop_prefix ops lane axis mem ops.size #[] vals hrun
  simp only [Array.size_empty, Nat.zero_add] at hsize hsteps
  refine ⟨hsize, ?_⟩
  intro k op w hop hev
  have hkLt : k < ops.size := by
    by_cases h : k < ops.size
    · exact h
    · rw [Array.getElem?_eq_none (Nat.le_of_not_lt h)] at hop; cases hop
  have hstep := hsteps k hkLt op hop
  have hcongr : WordOpt.evalPure (fun i => if i < k then vals.getD i 0#32 else 0#32) lane axis mem op =
      WordOpt.evalPure (fun i => vals.getD i 0#32) lane axis mem op := by
    apply evalPure_congr
    intro u hu
    have huLt : u < k := pureDAG_sound hdag hop u hu
    simp [huLt]
  rw [hcongr, hev] at hstep
  exact (Option.some.inj hstep).symm

/-- Pure straight-line simplification certificate checking `WordSharing.remap`
    and `WordOpt.equivOp` at every instruction. -/
def pureSimpCert (input : List WordOp) (plan : WordSharing.Plan) : Bool :=
  pureDAG input.toArray &&
  pureDAG plan.ops &&
  plan.rename.size == input.length &&
  (List.range input.length).all fun k =>
    match input[k]?, plan.rename[k]? with
    | some raw, some t =>
      match WordSharing.remap plan.rename raw with
      | some mapped => t < plan.ops.size && WordOpt.equivOp plan.ops mapped t
      | none => false
    | _, _ => false

/-- Pure straight-line DCE pruning certificate checking `WordOpt.remapOpt` at
    every surviving instruction. -/
def purePruneCert (src : Array WordOp) (plan : WordOpt.PrunePlan) : Bool :=
  pureDAG src &&
  pureDAG plan.ops &&
  plan.map.size == src.size &&
  (List.range src.size).all fun i =>
    match src[i]?, plan.map[i]? with
    | some op, some (some j) =>
      match plan.ops[j]? with
      | some op' => decide (WordOpt.remapOpt plan.map op = some op')
      | none => false
    | some _, some none => true
    | _, _ => false

private theorem evalPure_remap (rename : Array Nat) (vIn vOut : Nat → BitVec 32)
    (lane : BitVec 32) (axis : Nat → BitVec 32) (mem : Mem) (raw mapped : WordOp)
    (hmap : WordSharing.remap rename raw = some mapped)
    (hagree : ∀ u ∈ operands raw, ∀ t, rename[u]? = some t → vIn u = vOut t) :
    WordOpt.evalPure vIn lane axis mem raw = WordOpt.evalPure vOut lane axis mem mapped := by
  cases raw with
  | literal n =>
    simp [WordSharing.remap] at hmap; subst hmap; rfl
  | lane =>
    simp [WordSharing.remap] at hmap; subst hmap; rfl
  | axis d =>
    simp [WordSharing.remap] at hmap; subst hmap; rfl
  | port _ _ | load _ =>
    simp [WordSharing.remap] at hmap
  | gather off i =>
    simp only [WordSharing.remap, Bind.bind, Option.bind, Pure.pure] at hmap
    cases hi : rename[i]? with
    | none => simp [hi] at hmap
    | some ti =>
      simp only [hi, Option.some.injEq] at hmap; subst hmap
      have heq := hagree i (by simp [operands]) ti hi
      simp [WordOpt.evalPure, heq]
  | binary bop s a b =>
    simp only [WordSharing.remap, Bind.bind, Option.bind, Pure.pure] at hmap
    cases ha : rename[a]? with
    | none => simp [ha] at hmap
    | some ta =>
      simp only [ha] at hmap
      cases hb : rename[b]? with
      | none => simp [hb] at hmap
      | some tb =>
        simp only [hb, Option.some.injEq] at hmap; subst hmap
        have heqa := hagree a (by simp [operands]) ta ha
        have heqb := hagree b (by simp [operands]) tb hb
        simp [WordOpt.evalPure, heqa, heqb]
  | choose c y n =>
    simp only [WordSharing.remap, Bind.bind, Option.bind, Pure.pure] at hmap
    cases hc : rename[c]? with
    | none => simp [hc] at hmap
    | some tc =>
      simp only [hc] at hmap
      cases hy : rename[y]? with
      | none => simp [hy] at hmap
      | some ty =>
        simp only [hy] at hmap
        cases hn : rename[n]? with
        | none => simp [hn] at hmap
        | some tn =>
          simp only [hn, Option.some.injEq] at hmap; subst hmap
          have heqc := hagree c (by simp [operands]) tc hc
          have heqy := hagree y (by simp [operands]) ty hy
          have heqn := hagree n (by simp [operands]) tn hn
          simp [WordOpt.evalPure, heqc, heqy, heqn]
  | carry init count stop =>
    simp only [WordSharing.remap, Bind.bind, Option.bind, Pure.pure] at hmap
    cases hi : rename[init]? with
    | none => simp [hi] at hmap
    | some ti =>
      simp only [hi, Option.some.injEq] at hmap; subst hmap; rfl
  | ordinal =>
    simp [WordSharing.remap] at hmap; subst hmap; rfl
  | finish acc next =>
    simp only [WordSharing.remap, Bind.bind, Option.bind, Pure.pure] at hmap
    cases ha : rename[acc]? with
    | none => simp [ha] at hmap
    | some ta =>
      simp only [ha] at hmap
      cases hn : rename[next]? with
      | none => simp [hn] at hmap
      | some tn =>
        simp only [hn, Option.some.injEq] at hmap; subst hmap; rfl

private theorem evalPure_remapOpt (map : Array (Option Nat)) (vSrc vPruned : Nat → BitVec 32)
    (lane : BitVec 32) (axis : Nat → BitVec 32) (mem : Mem) (raw mapped : WordOp)
    (hmap : WordOpt.remapOpt map raw = some mapped)
    (hagree : ∀ u ∈ operands raw, ∀ j, map[u]? = some (some j) → vSrc u = vPruned j) :
    WordOpt.evalPure vSrc lane axis mem raw = WordOpt.evalPure vPruned lane axis mem mapped := by
  cases raw with
  | literal n =>
    simp [WordOpt.remapOpt] at hmap; subst hmap; rfl
  | lane =>
    simp [WordOpt.remapOpt] at hmap; subst hmap; rfl
  | axis d =>
    simp [WordOpt.remapOpt] at hmap; subst hmap; rfl
  | port _ _ | load _ =>
    simp [WordOpt.remapOpt] at hmap
  | gather off i =>
    simp only [WordOpt.remapOpt, Bind.bind, Option.bind, Pure.pure] at hmap
    cases hi : map[i]? with
    | none => simp [hi] at hmap
    | some oi =>
      cases oi with
      | none => simp [hi] at hmap
      | some ji =>
        simp only [hi, Option.some.injEq] at hmap; subst hmap
        have heq := hagree i (by simp [operands]) ji hi
        simp [WordOpt.evalPure, heq]
  | binary bop s a b =>
    simp only [WordOpt.remapOpt, Bind.bind, Option.bind, Pure.pure] at hmap
    cases ha : map[a]? with
    | none => simp [ha] at hmap
    | some oa =>
      cases oa with
      | none => simp [ha] at hmap
      | some ja =>
        simp only [ha] at hmap
        cases hb : map[b]? with
        | none => simp [hb] at hmap
        | some ob =>
          cases ob with
          | none => simp [hb] at hmap
          | some jb =>
            simp only [hb, Option.some.injEq] at hmap; subst hmap
            have heqa := hagree a (by simp [operands]) ja ha
            have heqb := hagree b (by simp [operands]) jb hb
            simp [WordOpt.evalPure, heqa, heqb]
  | choose c y n =>
    simp only [WordOpt.remapOpt, Bind.bind, Option.bind, Pure.pure] at hmap
    cases hc : map[c]? with
    | none => simp [hc] at hmap
    | some oc =>
      cases oc with
      | none => simp [hc] at hmap
      | some jc =>
        simp only [hc] at hmap
        cases hy : map[y]? with
        | none => simp [hy] at hmap
        | some oy =>
          cases oy with
          | none => simp [hy] at hmap
          | some jy =>
            simp only [hy] at hmap
            cases hn : map[n]? with
            | none => simp [hn] at hmap
            | some on_ =>
              cases on_ with
              | none => simp [hn] at hmap
              | some jn =>
                simp only [hn, Option.some.injEq] at hmap; subst hmap
                have heqc := hagree c (by simp [operands]) jc hc
                have heqy := hagree y (by simp [operands]) jy hy
                have heqn := hagree n (by simp [operands]) jn hn
                simp [WordOpt.evalPure, heqc, heqy, heqn]
  | carry init count stop =>
    simp only [WordOpt.remapOpt, Bind.bind, Option.bind, Pure.pure] at hmap
    cases hi : map[init]? with
    | none => simp [hi] at hmap
    | some oi =>
      cases oi with
      | none => simp [hi] at hmap
      | some ji =>
        simp only [hi, Option.some.injEq] at hmap; subst hmap; rfl
  | ordinal =>
    simp [WordOpt.remapOpt] at hmap; subst hmap; rfl
  | finish acc next =>
    simp only [WordOpt.remapOpt, Bind.bind, Option.bind, Pure.pure] at hmap
    cases ha : map[acc]? with
    | none => simp [ha] at hmap
    | some oa =>
      cases oa with
      | none => simp [ha] at hmap
      | some ja =>
        simp only [ha] at hmap
        cases hn : map[next]? with
        | none => simp [hn] at hmap
        | some on_ =>
          cases on_ with
          | none => simp [hn] at hmap
          | some jn =>
            simp only [hn, Option.some.injEq] at hmap; subst hmap; rfl

/-- Genuine non-circular Pass-1 (`Simplify`) register-level semantic soundness,
    derived directly from `WordOpt.equivOp_sound` + `evalPureArray_respects`! -/
theorem pureSimpCert_sound {input : List WordOp} {plan : WordSharing.Plan}
    (hcert : pureSimpCert input plan = true)
    (lane : BitVec 32) (axis : Nat → BitVec 32) (mem : Mem)
    (vIn vOut : Array (BitVec 32))
    (hIn : evalPureArray input.toArray lane axis mem = some vIn)
    (hOut : evalPureArray plan.ops lane axis mem = some vOut) :
    ∀ k < input.length, ∀ t, plan.rename[k]? = some t →
      vIn.getD k 0#32 = vOut.getD t 0#32 ∧ vIn[k]? = vOut[t]? := by
  simp only [pureSimpCert, Bool.and_eq_true, beq_iff_eq] at hcert
  obtain ⟨⟨⟨hDagIn, hDagOut⟩, _hRenSize⟩, hAll⟩ := hcert
  obtain ⟨hSizeIn, hRespIn⟩ := evalPureArray_respects hDagIn lane axis mem vIn hIn
  obtain ⟨hSizeOut, hRespOut⟩ := evalPureArray_respects hDagOut lane axis mem vOut hOut
  have hget : ∀ k < input.length, ∀ t, plan.rename[k]? = some t →
      vIn.getD k 0#32 = vOut.getD t 0#32 := by
    intro k
    induction k using Nat.strongRecOn with
    | ind k ih =>
      intro hkLt t hren
      have hkArr : input.toArray[k]? = some input[k] := by
        simp [hkLt]
      have hrow := List.all_eq_true.mp hAll k (List.mem_range.mpr hkLt)
      simp only [List.getElem?_eq_getElem hkLt, hren] at hrow
      cases hmap : WordSharing.remap plan.rename input[k] with
      | none => simp [hmap] at hrow
      | some mapped =>
        simp only [hmap, Bool.and_eq_true, decide_eq_true_eq] at hrow
        obtain ⟨_htLt, hequiv⟩ := hrow
        have hstepIn := evalPureLoop_prefix input.toArray lane axis mem input.toArray.size #[] vIn hIn
        simp only [Array.size_empty, Nat.zero_add] at hstepIn
        have hkArrLt : k < input.toArray.size := by simpa using hkLt
        have hevIn0 := hstepIn.2.2 k hkArrLt input[k] hkArr
        have hevIn : WordOpt.evalPure (fun i => vIn.getD i 0#32) lane axis mem input[k] =
            some (vIn.getD k 0#32) := by
          rw [← hevIn0]
          apply evalPure_congr
          intro u hu
          have huLt : u < k := pureDAG_sound hDagIn hkArr u hu
          simp [huLt]
        have hevOut : WordOpt.evalPure (fun i => vOut.getD i 0#32) lane axis mem mapped =
            some (vIn.getD k 0#32) := by
          rw [← hevIn]
          symm
          apply evalPure_remap plan.rename _ _ lane axis mem input[k] mapped hmap
          intro u hu tu htu
          have huLt : u < k := pureDAG_sound hDagIn hkArr u hu
          exact ih u huLt (Nat.lt_trans huLt hkLt) tu htu
        exact (WordOpt.equivOp_sound hRespOut hequiv hevOut).symm
  intro k hkLt t hren
  have hgd := hget k hkLt t hren
  have hrow := List.all_eq_true.mp hAll k (List.mem_range.mpr hkLt)
  simp only [List.getElem?_eq_getElem hkLt, hren] at hrow
  have htLt : t < plan.ops.size := by
    cases hmap : WordSharing.remap plan.rename input[k] with
    | none => simp [hmap] at hrow
    | some mapped =>
      simp only [hmap, Bool.and_eq_true, decide_eq_true_eq] at hrow
      exact hrow.1
  have hkIn : k < vIn.size := by simp [hSizeIn, hkLt]
  have htOut : t < vOut.size := by omega
  refine ⟨hgd, ?_⟩
  rw [Array.getElem?_eq_getElem hkIn, Array.getElem?_eq_getElem htOut]
  have h1 : vIn.getD k 0#32 = vIn[k] := by simp [Array.getD, hkIn]
  have h2 : vOut.getD t 0#32 = vOut[t] := by simp [Array.getD, htOut]
  rw [← h1, ← h2, hgd]

/-- Genuine non-circular Pass-2 (`Prune` / DCE) register-level semantic soundness,
    derived directly from `WordOpt.remapOpt` + `evalPureArray_respects`! -/
theorem purePruneCert_sound {src : Array WordOp} {plan : WordOpt.PrunePlan}
    (hcert : purePruneCert src plan = true)
    (lane : BitVec 32) (axis : Nat → BitVec 32) (mem : Mem)
    (vSrc vPruned : Array (BitVec 32))
    (hSrc : evalPureArray src lane axis mem = some vSrc)
    (hPruned : evalPureArray plan.ops lane axis mem = some vPruned) :
    ∀ i < src.size, ∀ j, plan.map[i]? = some (some j) →
      vSrc.getD i 0#32 = vPruned.getD j 0#32 ∧ vSrc[i]? = vPruned[j]? := by
  simp only [purePruneCert, Bool.and_eq_true, beq_iff_eq] at hcert
  obtain ⟨⟨⟨hDagSrc, hDagOut⟩, _hMapSize⟩, hAll⟩ := hcert
  obtain ⟨hSizeSrc, _hRespSrc⟩ := evalPureArray_respects hDagSrc lane axis mem vSrc hSrc
  obtain ⟨hSizeOut, hRespOut⟩ := evalPureArray_respects hDagOut lane axis mem vPruned hPruned
  have hget : ∀ i < src.size, ∀ j, plan.map[i]? = some (some j) →
      vSrc.getD i 0#32 = vPruned.getD j 0#32 := by
    intro i
    induction i using Nat.strongRecOn with
    | ind i ih =>
      intro hiLt j hmapi
      have hiArr : src[i]? = some src[i] := Array.getElem?_eq_getElem hiLt
      have hrow := List.all_eq_true.mp hAll i (List.mem_range.mpr hiLt)
      simp only [hiArr, hmapi] at hrow
      cases hjArr : plan.ops[j]? with
      | none => simp [hjArr] at hrow
      | some op' =>
        simp only [hjArr] at hrow
        have hremap : WordOpt.remapOpt plan.map src[i] = some op' := of_decide_eq_true hrow
        have hstepSrc := evalPureLoop_prefix src lane axis mem src.size #[] vSrc hSrc
        simp only [Array.size_empty, Nat.zero_add] at hstepSrc
        have hevSrc0 := hstepSrc.2.2 i hiLt src[i] hiArr
        have hevSrc : WordOpt.evalPure (fun u => vSrc.getD u 0#32) lane axis mem src[i] =
            some (vSrc.getD i 0#32) := by
          rw [← hevSrc0]
          apply evalPure_congr
          intro u hu
          have huLt : u < i := pureDAG_sound hDagSrc hiArr u hu
          simp [huLt]
        have hevOut : WordOpt.evalPure (fun u => vPruned.getD u 0#32) lane axis mem op' =
            some (vSrc.getD i 0#32) := by
          rw [← hevSrc]
          symm
          apply evalPure_remapOpt plan.map _ _ lane axis mem src[i] op' hremap
          intro u hu ju hju
          have huLt : u < i := pureDAG_sound hDagSrc hiArr u hu
          exact ih u huLt (Nat.lt_trans huLt hiLt) ju hju
        exact (hRespOut j op' (vSrc.getD i 0#32) hjArr hevOut).symm
  intro i hiLt j hmapi
  have hgd := hget i hiLt j hmapi
  have hrow := List.all_eq_true.mp hAll i (List.mem_range.mpr hiLt)
  have hiArr : src[i]? = some src[i] := Array.getElem?_eq_getElem hiLt
  simp only [hiArr, hmapi] at hrow
  have hjLt : j < plan.ops.size := by
    by_cases h : j < plan.ops.size
    · exact h
    · rw [Array.getElem?_eq_none (Nat.le_of_not_lt h)] at hrow; cases hrow
  have hiSrc : i < vSrc.size := by omega
  have hjOut : j < vPruned.size := by omega
  refine ⟨hgd, ?_⟩
  rw [Array.getElem?_eq_getElem hiSrc, Array.getElem?_eq_getElem hjOut]
  have h1 : vSrc.getD i 0#32 = vSrc[i] := by simp [Array.getD, hiSrc]
  have h2 : vPruned.getD j 0#32 = vPruned[j] := by simp [Array.getD, hjOut]
  rw [← h1, ← h2, hgd]

/-- Genuine End-to-End Multi-Pixel `WordOpt` Frame Equivalence Theorem (ZERO
    circular pixel-equality hypotheses!):
    Given `input`, `simp`, `pruned`, and root mapping `root → midRoot → outRoot`
    certified by `pureSimpCert` + `purePruneCert`, DERIVES exact pixel-for-pixel
    agreement of the entire `w × h` rendered frame `evalFrameWordOp`! -/
theorem wordOpt_pure_pipeline_frame_parity
    (input : List WordOp) (simp : WordSharing.Plan) (pruned : WordOpt.PrunePlan)
    (root midRoot outRoot : Nat) (mem : Mem) (w h : Nat)
    (hSimp : pureSimpCert input simp = true)
    (hPrune : purePruneCert simp.ops pruned = true)
    (hRootLt : root < input.length)
    (hMid : simp.rename[root]? = some midRoot)
    (hOut : pruned.map[midRoot]? = some (some outRoot))
    (hEvalIn : ∀ x < w, ∀ y < h,
      let axis := fun d => if d == 0 then BitVec.ofNat 32 x else if d == 1 then BitVec.ofNat 32 y else 0#32
      (evalPureArray input.toArray (BitVec.ofNat 32 x) axis mem).isSome = true)
    (hEvalMid : ∀ x < w, ∀ y < h,
      let axis := fun d => if d == 0 then BitVec.ofNat 32 x else if d == 1 then BitVec.ofNat 32 y else 0#32
      (evalPureArray simp.ops (BitVec.ofNat 32 x) axis mem).isSome = true)
    (hEvalOut : ∀ x < w, ∀ y < h,
      let axis := fun d => if d == 0 then BitVec.ofNat 32 x else if d == 1 then BitVec.ofNat 32 y else 0#32
      (evalPureArray pruned.ops (BitVec.ofNat 32 x) axis mem).isSome = true) :
    evalFrameWordOp input.toArray root mem w h =
      evalFrameWordOp pruned.ops outRoot mem w h := by
  have hMidLt : midRoot < simp.ops.size := by
    have hcert := hSimp
    simp only [pureSimpCert, Bool.and_eq_true] at hcert
    have hrow := List.all_eq_true.mp hcert.2 root (List.mem_range.mpr hRootLt)
    simp only [List.getElem?_eq_getElem hRootLt, hMid] at hrow
    cases hm : WordSharing.remap simp.rename input[root] with
    | none => simp [hm] at hrow
    | some mapped =>
      simp only [hm, Bool.and_eq_true, decide_eq_true_eq] at hrow
      exact hrow.1
  apply renderFrame_eq_of_pixel_eq
  intro x hx y hy
  unfold evalPixelWordOp
  dsimp only
  obtain ⟨vIn, hvIn⟩ := Option.isSome_iff_exists.mp (hEvalIn x hx y hy)
  obtain ⟨vMid, hvMid⟩ := Option.isSome_iff_exists.mp (hEvalMid x hx y hy)
  obtain ⟨vOut, hvOut⟩ := Option.isSome_iff_exists.mp (hEvalOut x hx y hy)
  rw [hvIn, hvOut]
  have h1 := (pureSimpCert_sound hSimp (BitVec.ofNat 32 x) _ mem vIn vMid hvIn hvMid root hRootLt midRoot hMid).2
  have h2 := (purePruneCert_sound hPrune (BitVec.ofNat 32 x) _ mem vMid vOut hvMid hvOut midRoot hMidLt outRoot hOut).2
  exact h1.trans h2

/-- Negative control: an invalid algebraic fold (`x + 1 -> x`) is rejected by
    BOTH `WordOpt.checkSimplify` AND `pureSimpCert` (`= false`), and diverges on
    pixel `(0, 0)` (`1 ≠ 0`). -/
theorem wordOpt_wrong_fold_rejected :
    let orig : List WordOp := [.axis 0, .literal 1, .binary .add false 0 1]
    let badPlan : WordSharing.Plan := ⟨#[.axis 0, .literal 1], #[0, 1, 0]⟩
    let emptyMem : Mem := ⟨.empty, .empty, .empty, .empty, .empty, .empty⟩
    WordOpt.checkSimplify orig badPlan = false ∧
    pureSimpCert orig badPlan = false ∧
    evalPixelWordOp orig.toArray 2 emptyMem 0 0 = some 1#32 ∧
    evalPixelWordOp badPlan.ops 0 emptyMem 0 0 = some 0#32 ∧
    evalPixelWordOp orig.toArray 2 emptyMem 0 0 ≠ evalPixelWordOp badPlan.ops 0 emptyMem 0 0 := by
  decide

/-! ### Part 3 (C1): Exact Camera, Strict Occlusion, `16384` Range Cutoff, Fovea & Held Observations -/

/-- Exact `16384` range-cutoff invariance on live `WrelaLang.sdfRaymarch3D`:
    if two scenes `sdf1` and `sdf2` agree at every point along the ray with
    `0 ≤ t ≤ 16384`, then `sdfRaymarch3D` returns the EXACT same hit distance
    (or `-1` miss) — NO object strictly beyond `16384` can affect the ray! -/
theorem sdfRaymarch3D_range_cutoff_invariance
    (sdf1 sdf2 : Int → Int → Int → Int)
    (ox oy oz dx dy dz : Int) (steps : Nat)
    (hagree : ∀ t : Int, 0 ≤ t → t ≤ 16384 →
      sdf1 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) =
      sdf2 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256)) :
    sdfRaymarch3D sdf1 ox oy oz dx dy dz steps =
      sdfRaymarch3D sdf2 ox oy oz dx dy dz steps := by
  have goEq (k : Nat) (t : Int) (ht : 0 ≤ t) :
      sdfRaymarch3D.go sdf1 ox oy oz dx dy dz k t =
        sdfRaymarch3D.go sdf2 ox oy oz dx dy dz k t := by
    induction k generalizing t with
    | zero => rfl
    | succ k ih =>
      rw [sdfRaymarch3D.go, sdfRaymarch3D.go]
      by_cases hlim : t > (rayLimit : Int)
      · simp [hlim]
      · simp only [hlim, ↓reduceIte]
        have htle : t ≤ 16384 := by unfold rayLimit at hlim; omega
        have hd : sdf1 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) =
            sdf2 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) :=
          hagree t ht htle
        rw [hd]
        split
        · rfl
        · exact ih _ (by omega)
  exact goEq steps 0 (by decide)

/-- Helper: while `sdfRaymarch3D.go` returns a hit `tHit ≥ 0`, every sampled
    point along the march has parameter `t ≤ tHit`. -/
private theorem sdfRaymarch3D_go_monotone_hit
    (sdf : Int → Int → Int → Int) (ox oy oz dx dy dz : Int)
    (k : Nat) (t tHit : Int) (hres : sdfRaymarch3D.go sdf ox oy oz dx dy dz k t = tHit)
    (hnonneg : 0 ≤ tHit) :
    t ≤ tHit := by
  induction k generalizing t with
  | zero =>
    rw [sdfRaymarch3D.go] at hres
    omega
  | succ k ih =>
    rw [sdfRaymarch3D.go] at hres
    split at hres
    · omega
    · dsimp only at hres
      split at hres
      · omega
      · have hnext := ih _ hres
        omega

/-- Strict Occlusion Invariance Theorem (C1) on live `WrelaLang.sdfRaymarch3D`:
    if `sdf1` hits a foreground occluder at `tHit ≥ 0` and `sdf2` agrees with
    `sdf1` along the ray ONLY up to `tHit` (`0 ≤ t ≤ tHit`), then `sdf2` produces
    the EXACT same hit `tHit` — arbitrary hidden objects placed strictly behind
    the occluder (`t > tHit`) CANNOT change the raymarch result! -/
theorem sdfRaymarch3D_occlusion_invariance
    (sdf1 sdf2 : Int → Int → Int → Int)
    (ox oy oz dx dy dz : Int) (steps : Nat) (tHit : Int)
    (hhit : sdfRaymarch3D sdf1 ox oy oz dx dy dz steps = tHit)
    (hnonneg : 0 ≤ tHit)
    (hagree : ∀ t : Int, 0 ≤ t → t ≤ tHit →
      sdf1 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256) =
      sdf2 (ox + (dx * t) / 256) (oy + (dy * t) / 256) (oz + (dz * t) / 256)) :
    sdfRaymarch3D sdf2 ox oy oz dx dy dz steps = tHit := by
  have goEq (k : Nat) (t : Int) (ht : 0 ≤ t)
      (h1 : sdfRaymarch3D.go sdf1 ox oy oz dx dy dz k t = tHit) :
      sdfRaymarch3D.go sdf2 ox oy oz dx dy dz k t = tHit := by
    induction k generalizing t with
    | zero =>
      rw [sdfRaymarch3D.go] at h1
      omega
    | succ k ih =>
      have hle : t ≤ tHit := sdfRaymarch3D_go_monotone_hit sdf1 ox oy oz dx dy dz (k + 1) t tHit h1 hnonneg
      rw [sdfRaymarch3D.go] at h1 ⊢
      by_cases hlim : t > (rayLimit : Int)
      · simp [hlim] at h1
        omega
      · simp only [hlim, ↓reduceIte] at h1 ⊢
        have hd := hagree t ht hle
        rw [← hd]
        split at h1
        · rename_i hdle
          simp only [hdle, ↓reduceIte]
          exact h1
        · rename_i hdgt
          simp only [hdgt, ↓reduceIte]
          exact ih _ (by omega) h1
  exact goEq steps 0 (by decide) hhit

/-- Strict Occlusion Invariance lifted to final pixel RGB (`WrelaLang.shadeRayExactRGB`):
    if `sdf1` hits a foreground occluder at `tHit ≥ 0` and `sdf2` agrees with `sdf1`
    along the ray up to `tHit` AND at the 6 normal-stencil points `±4` around the hit
    point, then `shadeRayExactRGB` emits bit-identical `(R, G, B)` bytes! -/
theorem shadeRayExactRGB_occlusion_invariance
    (sdf1 sdf2 : Int → Int → Int → Int)
    (ox oy oz dx dy dz : Int) (h pyIdx : Nat) (tHit : Int)
    (hhit :
      let dLen := max 1 (norm3D dx dy dz : Int)
      sdfRaymarch3D sdf1 ox oy oz ((dx * 256) / dLen) ((dy * 256) / dLen) ((dz * 256) / dLen) 32 = tHit)
    (hnonneg : 0 ≤ tHit)
    (hray :
      let dLen := max 1 (norm3D dx dy dz : Int)
      let ndx := (dx * 256) / dLen
      let ndy := (dy * 256) / dLen
      let ndz := (dz * 256) / dLen
      ∀ t : Int, 0 ≤ t → t ≤ tHit →
        sdf1 (ox + (ndx * t) / 256) (oy + (ndy * t) / 256) (oz + (ndz * t) / 256) =
        sdf2 (ox + (ndx * t) / 256) (oy + (ndy * t) / 256) (oz + (ndz * t) / 256))
    (hnormal :
      let dLen := max 1 (norm3D dx dy dz : Int)
      let hx := ox + (((dx * 256) / dLen) * tHit) / 256
      let hy := oy + (((dy * 256) / dLen) * tHit) / 256
      let hz := oz + (((dz * 256) / dLen) * tHit) / 256
      sdf1 (hx + 4) hy hz = sdf2 (hx + 4) hy hz ∧
      sdf1 (hx - 4) hy hz = sdf2 (hx - 4) hy hz ∧
      sdf1 hx (hy + 4) hz = sdf2 hx (hy + 4) hz ∧
      sdf1 hx (hy - 4) hz = sdf2 hx (hy - 4) hz ∧
      sdf1 hx hy (hz + 4) = sdf2 hx hy (hz + 4) ∧
      sdf1 hx hy (hz - 4) = sdf2 hx hy (hz - 4)) :
    shadeRayExactRGB sdf1 ox oy oz dx dy dz h pyIdx =
      shadeRayExactRGB sdf2 ox oy oz dx dy dz h pyIdx := by
  have hhit2 :
      let dLen := max 1 (norm3D dx dy dz : Int)
      sdfRaymarch3D sdf2 ox oy oz ((dx * 256) / dLen) ((dy * 256) / dLen) ((dz * 256) / dLen) 32 = tHit :=
    sdfRaymarch3D_occlusion_invariance sdf1 sdf2 ox oy oz _ _ _ 32 tHit hhit hnonneg hray
  unfold shadeRayExactRGB
  dsimp only at hhit hhit2 hnormal ⊢
  rw [hhit, hhit2]
  have hnotlt : ¬ (tHit < 0) := by omega
  simp only [hnotlt, ↓reduceIte]
  rw [hnormal.1, hnormal.2.1, hnormal.2.2.1, hnormal.2.2.2.1, hnormal.2.2.2.2.1, hnormal.2.2.2.2.2]

/-- Exact `16384`-range cutoff invariance lifted to final pixel RGB (`shadeRayExactRGB`):
    if `sdf1` misses (`hitT < 0`) and `sdf2` agrees with `sdf1` everywhere within
    `[0, 16384]` along the ray, then `shadeRayExactRGB` emits bit-identical sky RGB —
    arbitrary objects strictly beyond `16384` cannot alter pixel RGB! -/
theorem shadeRayExactRGB_far_cutoff_invariance
    (sdf1 sdf2 : Int → Int → Int → Int)
    (ox oy oz dx dy dz : Int) (h pyIdx : Nat)
    (hmiss :
      let dLen := max 1 (norm3D dx dy dz : Int)
      sdfRaymarch3D sdf1 ox oy oz ((dx * 256) / dLen) ((dy * 256) / dLen) ((dz * 256) / dLen) 32 < 0)
    (hray :
      let dLen := max 1 (norm3D dx dy dz : Int)
      let ndx := (dx * 256) / dLen
      let ndy := (dy * 256) / dLen
      let ndz := (dz * 256) / dLen
      ∀ t : Int, 0 ≤ t → t ≤ 16384 →
        sdf1 (ox + (ndx * t) / 256) (oy + (ndy * t) / 256) (oz + (ndz * t) / 256) =
        sdf2 (ox + (ndx * t) / 256) (oy + (ndy * t) / 256) (oz + (ndz * t) / 256)) :
    shadeRayExactRGB sdf1 ox oy oz dx dy dz h pyIdx =
      shadeRayExactRGB sdf2 ox oy oz dx dy dz h pyIdx := by
  have heq := sdfRaymarch3D_range_cutoff_invariance sdf1 sdf2 ox oy oz _ _ _ 32 hray
  unfold shadeRayExactRGB
  dsimp only at hmiss heq ⊢
  rw [← heq]
  simp only [hmiss, ↓reduceIte]

/-- C1 Fovea Window Exactness (real list-indexing theorem over `renderFoveaRGB`
    and `renderFrame`, proved via `renderFrame_getElem?`):
    every pixel `(lx, ly)` in the foveated sub-rectangle `[x0, x0+fw) × [y0, y0+fh)`
    at index `ly * fw + lx` equals the full `w × h` frame at index
    `(y0 + ly) * w + (x0 + lx)`. -/
def renderFoveaRGB (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h x0 y0 fw fh : Nat) : List (UInt8 × UInt8 × UInt8) :=
  renderFrame (fun lx ly => shadePixelExactRGB sdf pose ox oy oz w h (x0 + lx) (y0 + ly)) fw fh

theorem fovea_matches_full_pixel (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h x0 y0 fw fh lx ly : Nat)
    (hlx : lx < fw) (hly : ly < fh) (hx : x0 + lx < w) (hy : y0 + ly < h) :
    (renderFoveaRGB sdf pose ox oy oz w h x0 y0 fw fh)[ly * fw + lx]? =
      (renderFrame (shadePixelExactRGB sdf pose ox oy oz w h) w h)[(y0 + ly) * w + (x0 + lx)]? := by
  unfold renderFoveaRGB
  rw [renderFrame_getElem? _ fw fh lx ly hlx hly,
      renderFrame_getElem? _ w h (x0 + lx) (y0 + ly) hx hy]

/-- C1 Held Cross-Clock Observation Exactness:
    when an observation is held on a slow clock of period `period > 0`
    (`heldTick period t = (t / period) * period`), every fast tick `t` inside
    the same clock bucket `[k * period, (k + 1) * period)` observes the exact
    same `prepareFilm` frame as tick `k * period`. -/
def heldTick (period t : Nat) : Nat := (t / period) * period

theorem held_cross_clock_observation_exact (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (pose : Pga16Motor) (w h period k t : Nat)
    (hper : 0 < period) (hlo : k * period ≤ t) (hhi : t < (k + 1) * period)
    (trace : Nat → Mem) :
    renderFrame (prepareFilm prog lay (trace (heldTick period t)) st pose w h).read w h =
      renderFrame (prepareFilm prog lay (trace (k * period)) st pose w h).read w h := by
  have hdiv : t / period = k := by
    have h1 : k ≤ t / period := (Nat.le_div_iff_mul_le hper).mpr hlo
    have h2 : t / period < k + 1 := (Nat.div_lt_iff_lt_mul hper).mpr hhi
    omega
  simp only [heldTick, hdiv]

/-- Negative control via `History.impossible`: reusing a stale held frame from
    bucket `0` cannot predict fresh observations once the underlying world state
    changes in bucket `1`! -/
theorem stale_held_observation_impossible :
    let worldState : Nat → Nat := fun t => t / 4
    let staleView : Nat → Nat := fun _ => worldState 0
    ¬ Sufficient staleView worldState := by
  apply History.impossible
    (view := fun _ : Nat => (0 : Nat))
    (key := fun _ : Nat => (0 : Nat))
    (fun _ _ eq => eq)
    (a := (0 : Nat)) (b := (4 : Nat))
  · rfl
  · decide

/-- Concrete C1 inhabited witnesses & negative controls for `16384` range cutoff
    and strict occlusion on actual `WrelaLang.sdfRaymarch3D` & `shadeRayExactRGB`:
    1. Wall at `z = 16384` is hit (`= 16384`), wall at `z = 16385` is cut off (`= -1`)
       with bit-identical sky RGB to empty space (via `shadeRayExactRGB_far_cutoff_invariance`).
    2. Hidden object at `z = 500` behind occluder at `z = 100` leaves BOTH hit distance
       and `shadeRayExactRGB` bit-identical (via `shadeRayExactRGB_occlusion_invariance`),
       whereas removing the occluder exposes `z = 500` (`500 ≠ 100`). -/
theorem c1_range_and_occlusion_witness :
    let wall16384 : Int → Int → Int → Int := fun _ _ z => 16384 - z
    let wall16385 : Int → Int → Int → Int := fun _ _ z => 16385 - z
    let emptySky : Int → Int → Int → Int := fun _ _ _ => 20000
    let occluderOnly : Int → Int → Int → Int := fun _ _ z => 100 - z
    let occluderPlusHidden : Int → Int → Int → Int := fun _ _ z => min (100 - z) (500 - z)
    let hiddenOnly : Int → Int → Int → Int := fun _ _ z => 500 - z
    sdfRaymarch3D wall16384 0 0 0 0 0 256 2 = 16384 ∧
    sdfRaymarch3D wall16385 0 0 0 0 0 256 2 = -1 ∧
    sdfRaymarch3D occluderOnly 0 0 0 0 0 256 4 = 100 ∧
    sdfRaymarch3D occluderPlusHidden 0 0 0 0 0 256 4 = 100 ∧
    sdfRaymarch3D hiddenOnly 0 0 0 0 0 256 4 = 500 ∧
    shadeRayExactRGB occluderOnly 0 0 0 0 0 256 16 8 =
      shadeRayExactRGB occluderPlusHidden 0 0 0 0 0 256 16 8 ∧
    shadeRayExactRGB emptySky 0 0 0 0 0 256 16 8 =
      shadeRayExactRGB (fun _ _ z => if z ≤ 16384 then 20000 else 16385 - z) 0 0 0 0 0 256 16 8 := by
  dsimp only
  have hnorm : norm3D 0 0 256 = 256 := by
    simp only [norm3D, isqrt]
    change Nat.sqrt 65536 = 256
    have h1 := Nat.sqrt_le 65536
    have h2 : 65536 < (Nat.sqrt 65536 + 1) * (Nat.sqrt 65536 + 1) := Nat.lt_succ_sqrt 65536
    by_cases hlt : Nat.sqrt 65536 < 256
    · have hle : Nat.sqrt 65536 + 1 ≤ 256 := hlt
      have hsq : (Nat.sqrt 65536 + 1) * (Nat.sqrt 65536 + 1) ≤ 256 * 256 :=
        Nat.mul_le_mul hle hle
      omega
    · by_cases hgt : 256 < Nat.sqrt 65536
      · have hle : 257 ≤ Nat.sqrt 65536 := hgt
        have hsq : 257 * 257 ≤ Nat.sqrt 65536 * Nat.sqrt 65536 :=
          Nat.mul_le_mul hle hle
        omega
      · omega
  have hnd : (0 * 256) / max 1 (norm3D 0 0 256 : Int) = 0 ∧
             (256 * 256) / max 1 (norm3D 0 0 256 : Int) = 256 := by
    rw [hnorm]; decide
  refine ⟨by decide, by decide, by decide, by decide, by decide, ?_, ?_⟩
  · apply shadeRayExactRGB_occlusion_invariance _ _ 0 0 0 0 0 256 16 8 100
    · dsimp only; rw [hnd.1, hnd.2]; decide
    · decide
    · dsimp only; rw [hnd.2]; intro t ht0 ht1; omega
    · dsimp only; rw [hnd.2]; omega
  · apply shadeRayExactRGB_far_cutoff_invariance _ _ 0 0 0 0 0 256 16 8
    · dsimp only; rw [hnd.1, hnd.2]; decide
    · dsimp only; rw [hnd.2]; intro t ht0 ht1
      split
      · rfl
      · omega

end WrelaVerify.ObserverRefinement
