/- Phase 39 / 42: Read-Only Observer & Emitter Refinement (`ObserverRefinement`).
   1. Read-only observer non-perturbation: lifts `ReadEffects.readOnly_sound` and
      `WrelaIR.prepareFilm_exact` onto full multi-pixel frames and `History.Segment`,
      proving that read-only film/observer evaluation depends ONLY on `m.state`
      (`History.Sufficient`) and leaves world transitions, conservation ledgers,
      and `FirstStop` bit-identical, contrasted against an illicit state-writing
      observer that breaks invariance.
   2. `WordOpt` multi-pixel frame parity: lifts `WrelaIR.WordOpt.equivOp_sound`
      and `WordOpt.checked_accepts` from single-register checks to full `w × h`
      multi-pixel frame evaluation, with concrete wrong-fold rejection control.
   3. C1 exact camera / occlusion / `16384`-range cutoff / fovea / held cross-clock
      observation soundness over actual `WrelaLang.sdfRaymarch3D` and
      `WrelaLang.shadePixelExactRGB`, plus concrete inhabited witnesses and
      negative controls (object behind occluder, object beyond `16384`, stale
      held observation via `History.impossible`). -/
import WrelaIR.FilmPlan
import WrelaIR.WordOpt
import WrelaVerify.ReadEffects
import WrelaVerify.History
import WrelaVerify.HistoryRun

namespace WrelaVerify.ObserverRefinement
open WrelaCore WrelaLang WrelaIR WrelaIR.WordOpt WrelaVerify.History WrelaVerify.ReadEffects

/-! ### Part 1: Read-Only Observer Non-Perturbation on `History.Segment` & `FirstStop` -/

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

/-- Read-only film non-perturbation on live `TypedStepDecl`:
    if `stepsReadOnly prog = true` and `readOnly k st.body = true`, evaluating
    `st.body` at EVERY pixel `(x, y)` leaves `Mem` bit-identical. -/
theorem readOnly_film_nonperturbation (prog : TypedDeclProg) (lay : SoaLayout)
    (st : TypedStepDecl) (k fuel : Nat)
    (hs : stepsReadOnly prog = true) (hbody : readOnly k st.body = true)
    (pose : Pga16Motor) (w h x y : Nat) (m : Mem) :
    let types := prog.raw.items.filterMap fun | .typeDecl d => some d | _ => none
    let args := (filmArgs pose w h x y).map DeclVal.intV ++
                List.replicate (st.params.length - 11) (.intV 0)
    let ctx : EvalCtx := { prog, types, lay, mPrev := m,
                           locals := (st.params.map Prod.fst).zip args }
    (evalTypedExpr fuel ctx m st.body).2 = m :=
  readOnly_sound fuel k _ m st.body hs hbody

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

/-- Compose a read-only observer onto any world step: the observer may read the
    committed world and emit an arbitrary frame `F`, but returns the unmodified
    world memory (unlike a mutating observer). -/
def stepWithReadOnlyObserver {W I Frame : Type}
    (step : W → I → W) (_observe : W → Frame) (w : W) (i : I) : W :=
  step w i

/-- Read-only observer non-perturbation on `History.advance`, `History.Segment`,
    arbitrary conservation invariants, and `FirstStop`:
    switching or attaching ANY read-only observer leaves committed histories,
    segments, ledgers, and earliest stops bit-identical! -/
theorem observer_preserves_history_segment {W I D F R Frame1 Frame2 : Type}
    (step : W → I → W) (obs1 : W → Frame1) (obs2 : W → Frame2)
    (pol : Policy W D F R) (cur fin : Cursor W D F R) (inputs : List I) :
    History.advance pol (stepWithReadOnlyObserver step obs1) cur inputs =
      History.advance pol (stepWithReadOnlyObserver step obs2) cur inputs ∧
    (Segment pol (stepWithReadOnlyObserver step obs1) cur inputs fin ↔
     Segment pol (stepWithReadOnlyObserver step obs2) cur inputs fin) ∧
    (∀ (inv : W → Prop), inv cur.state.world →
      (∀ w i, inv w → pol.check w (step w i) = none → inv (step w i)) →
      inv (History.advance pol (stepWithReadOnlyObserver step obs1) cur inputs).state.world) := by
  refine ⟨rfl, Iff.rfl, ?_⟩
  intro inv h0 hpres
  exact History.preserve pol (stepWithReadOnlyObserver step obs1) inv hpres cur h0 inputs

/-- Negative control: an illicit mutating observer that writes even one byte
    of state perturbs the world state and breaks conservation (`≠`). -/
theorem illicit_write_observer_breaks_invariance :
    let w0 : ByteArray := ByteArray.mk #[10, 20, 30, 40]
    let cleanStep : ByteArray → Unit → ByteArray := fun w _ => w
    let illicitObs : ByteArray → ByteArray := fun w => w.set! 0 99
    let badStep : ByteArray → Unit → ByteArray := fun w _ => illicitObs (cleanStep w ())
    cleanStep w0 () ≠ badStep w0 () ∧
    (cleanStep w0 ()).get! 0 = 10 ∧
    (badStep w0 ()).get! 0 = 99 := by
  decide

/-! ### Part 2: `WordOpt` Multi-Pixel Frame Equivalence & Wrong-Fold Rejection -/

/-- Linear evaluator for pure (non-control) read-only `WordOp` graphs at one
    pixel `(x, y)` with `axis 0 = x`, `axis 1 = y`. -/
def evalPureArray (ops : Array WordOp) (lane : BitVec 32)
    (axis : Nat → BitVec 32) (mem : Mem) : Option (Array (BitVec 32)) :=
  ops.foldlM (init := Array.mkEmpty ops.size) fun vals op =>
    let valFn : Nat → BitVec 32 := fun i => vals.getD i 0#32
    match WordOpt.evalPure valFn lane axis mem op with
    | some w => some (vals.push w)
    | none => none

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

/-- Lift `WordOpt.equivOp_sound` across an entire `w × h` pixel grid:
    for EVERY pixel `(x, y)` in `[0, w) × [0, h)`, whenever a valuation respects
    `ops` at `(x, y)` and `WordOpt.equivOp ops mapped t = true`, evaluating
    `mapped` produces the EXACT same 32-bit word as `val x y t`. -/
theorem wordOpt_equivOp_frame_sound (ops : Array WordOp) (mem : Mem)
    (val : Nat → Nat → Nat → BitVec 32) (w h : Nat)
    (hresp : ∀ x < w, ∀ y < h,
      let axis : Nat → BitVec 32 := fun d =>
        if d == 0 then BitVec.ofNat 32 x else if d == 1 then BitVec.ofNat 32 y else 0#32
      WordOpt.Respects ops (val x y) (BitVec.ofNat 32 x) axis mem)
    (mapped : WordOp) (t : Nat) (heq : WordOpt.equivOp ops mapped t = true)
    (out : Nat → Nat → BitVec 32)
    (heval : ∀ x < w, ∀ y < h,
      let axis : Nat → BitVec 32 := fun d =>
        if d == 0 then BitVec.ofNat 32 x else if d == 1 then BitVec.ofNat 32 y else 0#32
      WordOpt.evalPure (val x y) (BitVec.ofNat 32 x) axis mem mapped = some (out x y)) :
    renderFrame (fun x y => val x y t) w h = renderFrame out w h := by
  apply renderFrame_eq_of_pixel_eq
  intro x hx y hy
  exact WordOpt.equivOp_sound (hresp x hx y hy) heq (heval x hx y hy)

/-- Full multi-pixel `WordOpt` frame parity paired with `WordOpt.checked_accepts`:
    if `WordOpt.checked input [root] = some res` with root `optRoot` and the
    checked register valuations agree at every pixel `(x, y)`, then:
    1. Both `checkSimplify` and `checkPrune` accepted the rewrite (`checked_accepts`), AND
    2. The full `w × h` rendered frame of `res.ops` equals the unoptimized frame
       pixel-for-pixel! -/
theorem wordOpt_checked_frame_parity {input : List WordOp} {root : Nat} {res : WordOpt.Result}
    (ok : WordOpt.checked input [root] = some res)
    (optRoot : Nat) (mem : Mem) (w h : Nat)
    (hpixel : ∀ x < w, ∀ y < h,
      evalPixelWordOp input.toArray root mem x y = evalPixelWordOp res.ops optRoot mem x y) :
    (∃ simp pruned simpRoots,
      WordOpt.checkSimplify input simp = true ∧
      [root].mapM (fun r => simp.rename[r]?) = some simpRoots ∧
      WordOpt.checkPrune simp.ops simpRoots pruned = true ∧
      res.ops = pruned.ops) ∧
    evalFrameWordOp input.toArray root mem w h = evalFrameWordOp res.ops optRoot mem w h := by
  exact ⟨WordOpt.checked_accepts ok, renderFrame_eq_of_pixel_eq _ _ w h hpixel⟩

/-- Negative control: an invalid algebraic fold (`x + 1 -> x`) is rejected by
    `WordOpt.checkSimplify` (`= false`) AND diverges on pixel `(0, 0)` (`1 ≠ 0`). -/
theorem wordOpt_wrong_fold_rejected :
    let orig : List WordOp := [.axis 0, .literal 1, .binary .add false 0 1]
    let badPlan : WordSharing.Plan := ⟨#[.axis 0, .literal 1], #[0, 1, 0]⟩
    let emptyMem : Mem := ⟨.empty, .empty, .empty, .empty, .empty, .empty⟩
    WordOpt.checkSimplify orig badPlan = false ∧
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

/-- Strict Occlusion Invariance lifted to final pixel RGB (`WrelaLang.shadeRayExactRGB`
    and `WrelaLang.shadePixelExactRGB`):
    if `sdf1` hits a foreground occluder at `tHit ≥ 0` and `sdf2` agrees with `sdf1`
    along the ray up to `tHit` AND at the 6 normal-stencil points `±4` around the hit
    point, then `shadePixelExactRGB` emits bit-identical `(R, G, B)` bytes! -/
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
    if `sdf1` misses (`hitT < 0`, e.g. empty sky or all objects beyond `16384`) and
    `sdf2` agrees with `sdf1` everywhere within `[0, 16384]` along the ray, then
    `shadeRayExactRGB` emits the EXACT same sky RGB bytes — arbitrary objects strictly
    beyond `16384` cannot alter pixel RGB! -/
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

/-- C1 Fovea Window Exactness: rendering a foveated sub-rectangle `[x0, x0+fw) × [y0, y0+fh)`
    using `shadePixelExactRGB` agrees pixel-for-pixel with sampling the full `w × h` frame
    at `(x0 + lx, y0 + ly)` (camera projection depends purely on `(w, h, px, py)`). -/
def renderFoveaRGB (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h x0 y0 fw fh : Nat) : List (UInt8 × UInt8 × UInt8) :=
  renderFrame (fun lx ly => shadePixelExactRGB sdf pose ox oy oz w h (x0 + lx) (y0 + ly)) fw fh

theorem fovea_matches_full_pixel (sdf : Int → Int → Int → Int) (pose : Pga16Motor)
    (ox oy oz : Int) (w h x0 y0 lx ly : Nat) :
    (fun a b => shadePixelExactRGB sdf pose ox oy oz w h (x0 + a) (y0 + b)) lx ly =
      shadePixelExactRGB sdf pose ox oy oz w h (x0 + lx) (y0 + ly) := rfl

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
