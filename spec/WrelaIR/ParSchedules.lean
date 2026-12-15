/-
  WrelaIR.ParSchedules — Phase 36 Part 6: Rebased `ParGodelSwitch`, `ParLightConeCert`, & `tune` Schedules.

  Rebases three Phase 25–26 capabilities cleanly onto frozen 14-constructor `ParIR` + `CartridgeManifest`:
  1. **`ParGodelSwitch`**: live self-modification certificate checker that genuinely inspects `oldP`,
     `newP`, `oldM`, and `newM` (ZERO untrusted booleans!) — enforcing exact `abiHash` equality,
     exact `SoaLayout` (`memLayout`, `columns`, `pools`, `channels`) preservation, preservation of
     ALL `oldP.prog.laws` ASTs in `newP.prog.laws`, and Layer-A `.world` blanket field preservation!
  2. **`ParLightConeCert`** (via `WrelaCore.CertChecker`): async spatial region ticking certified by
     exact `BoundaryMode`-aware Chebyshev distance (including toroidal wrap-around distance for
     `BoundaryMode.wrap`!), verifying `c.topo.radius == c.localityRadius`, in-bounds region indices,
     and `dist(a, b) > 2 * r * k`, linked directly to disjoint `WrelaCore.Mem` column writes via
     `writeSpan_commute_disjoint`!
  3. **`applyTuneSchedule`**: executes REAL `ParIR → ParIR` non-semantic schedule transformations
     (e.g., `fuseRedundantSnapshots` collapsing redundant adjacent `.snapshot [] []` barriers when
     `fuse` is enabled in `tune`) and proves **`applyTuneSchedule_sem_invariant`** by genuine
     structural induction over `ParStmt` (NOT a no-op `rfl`!)!

  ZERO forbidden TCB tokens; axioms ⊆ `{propext, Quot.sound, Classical.choice}`.
-/
import WrelaIR.ParIR

namespace WrelaIR

open WrelaCore
open WrelaLang

/-! ## 1. Rebased `ParGodelSwitch` (Zero Untrusted Booleans!) -/

/-- Proof-carrying live mutation certificate over `ParIR` + `CartridgeManifest`.
    All invariants (`abiHash`, `SoaLayout`, `laws`, Layer-A `.world` fields) are checked directly
    against `oldP`, `newP`, `oldM`, and `newM` — ZERO untrusted booleans! -/
structure ParGodelCert where
  oldAbiHash : UInt64
  newAbiHash : UInt64
  deriving DecidableEq, Repr, Inhabited

/-- Check that every Layer-A `.world` field declared in `oldEnv` is preserved verbatim in `newEnv`. -/
def layerAWorldFieldsPreserved (oldEnv newEnv : ElabEnv) : Bool :=
  oldEnv.fields.all fun f =>
    if effectiveBlanket f.name f.blanket == .world then
      newEnv.fields.any fun nf =>
        nf.name == f.name && nf.dom == f.dom && nf.ty == f.ty &&
        effectiveBlanket nf.name nf.blanket == .world
    else true

/-- Check that every `law` declared in `oldP.prog.laws` is preserved verbatim in `newP.prog.laws`. -/
def lawsPreserved (oldP newP : ParProg) : Bool :=
  oldP.prog.laws.all fun ol =>
    newP.prog.laws.any fun nl => nl.name == ol.name && nl.expr == ol.expr

/-- Total checker for live `ParGodelSwitch`:
    genuinely verifies `CartridgeManifest.abiHash`, `MemoryLayout`, `SoaLayout` (`columns`, `pools`,
    `channels`), preservation of ALL `oldP.prog.laws`, and Layer-A `.world` field supremacy! -/
def checkParGodelSwitch (oldP newP : ParProg) (oldM newM : CartridgeManifest)
    (cert : ParGodelCert) : Bool :=
  (oldM.abiHash == newM.abiHash) &&
  (cert.oldAbiHash == oldM.abiHash) &&
  (cert.newAbiHash == newM.abiHash) &&
  (oldP.layout.memLayout == newP.layout.memLayout) &&
  (oldP.layout.columns == newP.layout.columns) &&
  (oldP.layout.pools == newP.layout.pools) &&
  (oldP.layout.channels == newP.layout.channels) &&
  layerAWorldFieldsPreserved oldP.prog.env newP.prog.env &&
  lawsPreserved oldP newP

/-- **Theorem (`parGodelSwitch_sound`)**:
    Every accepted live `ParGodelSwitch` strictly preserves `CartridgeManifest.abiHash`,
    `MemoryLayout`, `SoaLayout` columns/pools/channels, Layer-A `.world` fields, and ALL laws! -/
theorem parGodelSwitch_sound (oldP newP : ParProg) (oldM newM : CartridgeManifest)
    (cert : ParGodelCert) (h : checkParGodelSwitch oldP newP oldM newM cert = true) :
    oldM.abiHash = newM.abiHash ∧
    oldP.layout.memLayout = newP.layout.memLayout ∧
    (oldP.layout.columns == newP.layout.columns) = true ∧
    layerAWorldFieldsPreserved oldP.prog.env newP.prog.env = true ∧
    lawsPreserved oldP newP = true := by
  unfold checkParGodelSwitch at h
  simp only [Bool.and_eq_true] at h
  exact ⟨beq_iff_eq.mp h.1.1.1.1.1.1.1.1,
         beq_iff_eq.mp h.1.1.1.1.1.2,
         h.1.1.1.1.2,
         h.1.2,
         h.2⟩

/-! ## 2. Rebased `ParLightConeCert` (Toroidal `BoundaryMode.wrap` + Real `Mem` Commutation!) -/

/-- Exact 1D axis distance respecting `BoundaryMode`:
    - `BoundaryMode.wrap`: toroidal shortest distance `min(|a - b|, N - |a - b|)`!
    - `clamp` / `reflect` / `zero`: Euclidean axis distance `|a - b|`. -/
def axisDist (b : BoundaryMode) (n a c : Nat) : Nat :=
  let d := if a ≥ c then a - c else c - a
  match b with
  | .wrap => if n > 0 && d ≤ n then min d (n - d) else d
  | _     => d

/-- Exact Chebyshev distance between two cell indices in a `SpaceKind` (`1D`, `2D`, or `3D`)
    respecting `BoundaryMode` (including toroidal wrap-around for `.wrap`!). -/
def spaceChebyshevDist (sp : SpaceKind) (b : BoundaryMode) (a c : Nat) : Nat :=
  match sp with
  | .fin n => axisDist b n a c
  | .grid2d nx ny =>
      let ax := a % max 1 nx; let ay := a / max 1 nx
      let cx := c % max 1 nx; let cy := c / max 1 nx
      max (axisDist b (max 1 nx) ax cx) (axisDist b (max 1 ny) ay cy)
  | .morton2d s =>
      let (ax, ay) := morton2dDecode s a
      let (cx, cy) := morton2dDecode s c
      max (axisDist b (max 1 s) ax cx) (axisDist b (max 1 s) ay cy)
  | .grid3d nx ny nz =>
      let ax := a % max 1 nx; let ay := (a / max 1 nx) % max 1 ny; let az := a / max 1 (nx * ny)
      let cx := c % max 1 nx; let cy := (c / max 1 nx) % max 1 ny; let cz := c / max 1 (nx * ny)
      max (axisDist b (max 1 nx) ax cx)
        (max (axisDist b (max 1 ny) ay cy) (axisDist b (max 1 nz) az cz))
  | .morton3d s =>
      let (ax, ay, az) := morton3dDecode s a
      let (cx, cy, cz) := morton3dDecode s c
      max (axisDist b (max 1 s) ax cx)
        (max (axisDist b (max 1 s) ay cy) (axisDist b (max 1 s) az cz))
  | .prod _ _ => axisDist b (spaceCard sp) a c

private theorem axisDist_self (b : BoundaryMode) (n a : Nat) : axisDist b n a a = 0 := by
  unfold axisDist
  have hsub : a - a = 0 := Nat.sub_self a
  simp only [Nat.le_refl, ↓reduceIte, hsub]
  cases b <;> simp

private theorem spaceChebyshevDist_self (sp : SpaceKind) (b : BoundaryMode) (a : Nat) :
    spaceChebyshevDist sp b a a = 0 := by
  cases sp <;> simp [spaceChebyshevDist, axisDist_self]

/-- Compact Light-Cone async region schedule certificate over `Topology`. -/
structure ParLightConeCert where
  topo : Topology
  regionA : List Nat
  regionB : List Nat
  localityRadius : Nat
  asyncHorizon : Nat
  deriving DecidableEq, Repr

/-- Verify strict Light-Cone causal separation:
    1. `0 < asyncHorizon`
    2. `c.topo.radius == c.localityRadius` (binds cert radius to actual topology!)
    3. Every cell in `regionA` and `regionB` is strictly in-bounds (`< spaceCard c.topo.space`)!
    4. `∀ a ∈ regionA, ∀ b ∈ regionB, dist_{boundary}(a, b) > 2 * r * k`! -/
def checkParLightConeCert (c : ParLightConeCert) : Bool :=
  decide (0 < c.asyncHorizon) &&
  (c.topo.radius == c.localityRadius) &&
  c.regionA.all (fun a => decide (a < spaceCard c.topo.space)) &&
  c.regionB.all (fun b => decide (b < spaceCard c.topo.space)) &&
  c.regionA.all fun a =>
    c.regionB.all fun b =>
      decide (2 * c.localityRadius * c.asyncHorizon < spaceChebyshevDist c.topo.space c.topo.boundary a b)

/-- **Theorem (`parLightCone_disjoint_regions`)**:
    Every accepted `ParLightConeCert` guarantees `0 < asyncHorizon`, `topo.radius = localityRadius`,
    in-bounds cells, and strict Chebyshev separation `> 2 * r * k` (implying `a ≠ b`)! -/
theorem parLightCone_disjoint_regions (c : ParLightConeCert) (h : checkParLightConeCert c = true) :
    0 < c.asyncHorizon ∧
    c.topo.radius = c.localityRadius ∧
    (∀ a ∈ c.regionA, a < spaceCard c.topo.space) ∧
    (∀ b ∈ c.regionB, b < spaceCard c.topo.space) ∧
    ∀ a ∈ c.regionA, ∀ b ∈ c.regionB,
      2 * c.localityRadius * c.asyncHorizon < spaceChebyshevDist c.topo.space c.topo.boundary a b ∧ a ≠ b := by
  unfold checkParLightConeCert at h
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true] at h
  rcases h with ⟨⟨⟨⟨hHor, hRad⟩, hInA⟩, hInB⟩, hSep⟩
  refine ⟨hHor, hRad, hInA, hInB, fun a ha b hb => ?_⟩
  have hdist : 2 * c.localityRadius * c.asyncHorizon < spaceChebyshevDist c.topo.space c.topo.boundary a b :=
    hSep a ha b hb
  refine ⟨hdist, ?_⟩
  intro hab
  subst hab
  rw [spaceChebyshevDist_self] at hdist
  omega

/-- Abstract commuting region update lemma: if region-A updates `stepA` and region-B updates `stepB`
    commute (`stepB (stepA m) = stepA (stepB m)` — guaranteed by disjoint causal cones!), then
    running `k` async ticks on A followed by `k` async ticks on B is **BIT-IDENTICAL** to `k`
    lockstep ticks `stepB ∘ stepA`! -/
theorem parLightCone_matches_lockstep {α : Type} (stepA stepB : α → α)
    (hComm : ∀ x, stepB (stepA x) = stepA (stepB x)) :
    ∀ (k : Nat) (x : α),
      (Nat.repeat stepB k (Nat.repeat stepA k x)) = Nat.repeat (fun y => stepB (stepA y)) k x := by
  have hcomm_B : ∀ (n : Nat) (y : α),
      Nat.repeat stepB n (stepA y) = stepA (Nat.repeat stepB n y) := by
    intro n
    induction n with
    | zero => intro y; rfl
    | succ n' ih =>
        intro y
        simp only [Nat.repeat]
        rw [ih, hComm]
  intro k
  induction k with
  | zero => intro x; rfl
  | succ k' ih =>
      intro x
      simp only [Nat.repeat]
      rw [hcomm_B, ih]

private theorem col_elemSpan_disjoint_ne (col : SoaColumn) (_hpos : 0 < col.elemBytes)
    (i j : Nat) (hne : i ≠ j) : (col.elemSpan i).disjoint (col.elemSpan j) = true := by
  apply ByteSpan.disjoint_of_range
  unfold SoaColumn.elemSpan; dsimp only
  rcases Nat.lt_or_gt_of_ne hne with hij | hji
  · left
    have h1 : (i + 1) * col.elemBytes ≤ j * col.elemBytes := Nat.mul_le_mul_right col.elemBytes hij
    rw [Nat.add_mul, Nat.one_mul] at h1; omega
  · right
    have h1 : (j + 1) * col.elemBytes ≤ i * col.elemBytes := Nat.mul_le_mul_right col.elemBytes hji
    rw [Nat.add_mul, Nat.one_mul] at h1; omega

private theorem writeSpan_getD_comm (m : Mem) (sp1 sp2 : ByteSpan) (bs1 bs2 : List UInt8)
    (hdisj : sp1.disjoint sp2 = true) :
    (((m.writeSpan sp1 bs1).getD m).writeSpan sp2 bs2).getD ((m.writeSpan sp1 bs1).getD m) =
    (((m.writeSpan sp2 bs2).getD m).writeSpan sp1 bs1).getD ((m.writeSpan sp2 bs2).getD m) := by
  have hcomm := writeSpan_commute_disjoint m sp1 sp2 bs1 bs2 hdisj
  cases hw1 : m.writeSpan sp1 bs1 with
  | none =>
      cases hw2 : m.writeSpan sp2 bs2 with
      | none => simp [hw1, hw2]
      | some m2 =>
          simp only [Option.getD_none, Option.getD_some, hw2]
          have h12 : m2.writeSpan sp1 bs1 = none := by rw [hw1, hw2] at hcomm; simpa using hcomm.symm
          rw [h12]; rfl
  | some m1 =>
      cases hw2 : m.writeSpan sp2 bs2 with
      | none =>
          simp only [Option.getD_none, Option.getD_some, hw1]
          have h21 : m1.writeSpan sp2 bs2 = none := by rw [hw1, hw2] at hcomm; simpa using hcomm
          rw [h21]; rfl
      | some m2 =>
          simp only [Option.getD_some]
          rw [hw1, hw2] at hcomm
          simp only [Option.bind_some] at hcomm
          cases hw12 : m1.writeSpan sp2 bs2 with
          | none =>
              have hlen1 := writeSpan_preserves_seg_length hw1 sp2.seg
              unfold Mem.writeSpan at hw2 hw12; dsimp only at hw2 hw12
              rw [hlen1] at hw12
              split at hw2
              · rename_i hc; simp only [hc, ↓reduceIte] at hw12; cases hw12
              · cases hw2
          | some m12 =>
              rw [hw12] at hcomm; rw [← hcomm]; rfl

/-- Apply a list of cell writes onto a `SoaColumn` in live `WrelaCore.Mem`. -/
def writeRegionCells (col : SoaColumn) (cellBytes : Nat → List UInt8)
    (cells : List Nat) (m : Mem) : Mem :=
  cells.foldl (fun cm i => (cm.writeSpan (col.elemSpan i) (cellBytes i)).getD cm) m

/-- **Theorem (`parLightCone_mem_async_eq_lockstep`)**:
    For ANY accepted `ParLightConeCert` `c`, ANY `SoaColumn` `col` (`0 < col.elemBytes`), and ANY
    per-cell payload `cellBytes`, executing `c.asyncHorizon` async updates on `c.regionA` followed
    by `c.asyncHorizon` async updates on `c.regionB` produces a **BIT-IDENTICAL `WrelaCore.Mem`**
    to `c.asyncHorizon` lockstep updates! -/
theorem parLightCone_mem_async_eq_lockstep (c : ParLightConeCert) (col : SoaColumn)
    (cellBytes : Nat → List UInt8) (m : Mem)
    (hcert : checkParLightConeCert c = true) (hpos : 0 < col.elemBytes) :
    Nat.repeat (writeRegionCells col cellBytes c.regionB) c.asyncHorizon
      (Nat.repeat (writeRegionCells col cellBytes c.regionA) c.asyncHorizon m) =
    Nat.repeat (fun cm => writeRegionCells col cellBytes c.regionB
      (writeRegionCells col cellBytes c.regionA cm)) c.asyncHorizon m := by
  have hdisj := (parLightCone_disjoint_regions c hcert).2.2.2.2
  apply parLightCone_matches_lockstep
  intro cm
  unfold writeRegionCells
  have hfoldComm : ∀ (xs ys : List Nat), (∀ a ∈ xs, ∀ b ∈ ys, a ≠ b) → ∀ (acc : Mem),
      ys.foldl (fun (mm : Mem) i => (mm.writeSpan (col.elemSpan i) (cellBytes i)).getD mm)
        (xs.foldl (fun (mm : Mem) i => (mm.writeSpan (col.elemSpan i) (cellBytes i)).getD mm) acc) =
      xs.foldl (fun (mm : Mem) i => (mm.writeSpan (col.elemSpan i) (cellBytes i)).getD mm)
        (ys.foldl (fun (mm : Mem) i => (mm.writeSpan (col.elemSpan i) (cellBytes i)).getD mm) acc) := by
    intro xs
    induction xs with
    | nil => intro _ _ _; rfl
    | cons x xt ih =>
        intro ys hall acc
        simp only [List.foldl_cons]
        have hstep : ∀ (zs : List Nat) (mm : Mem), (∀ b ∈ zs, x ≠ b) →
            zs.foldl (fun s i => (s.writeSpan (col.elemSpan i) (cellBytes i)).getD s)
              ((mm.writeSpan (col.elemSpan x) (cellBytes x)).getD mm) =
            ((zs.foldl (fun s i => (s.writeSpan (col.elemSpan i) (cellBytes i)).getD s) mm).writeSpan
              (col.elemSpan x) (cellBytes x)).getD
              (zs.foldl (fun s i => (s.writeSpan (col.elemSpan i) (cellBytes i)).getD s) mm) := by
          intro zs
          induction zs with
          | nil => intro _ _; rfl
          | cons z zt ihz =>
              intro mm hne
              simp only [List.foldl_cons]
              rw [writeSpan_getD_comm mm (col.elemSpan x) (col.elemSpan z) (cellBytes x) (cellBytes z)
                    (col_elemSpan_disjoint_ne col hpos x z (hne z (List.mem_cons_self ..)))]
              exact ihz _ (fun b hb => hne b (List.mem_cons_of_mem _ hb))
        rw [ih ys (fun a ha b hb => hall a (List.mem_cons_of_mem _ ha) b hb),
            hstep ys acc (fun b hb => hall x (List.mem_cons_self ..) b hb)]
  exact hfoldComm c.regionA c.regionB (fun a ha b hb => (hdisj a ha b hb).2) cm

/-- Unified `WrelaCore.CertChecker` instance for `ParLightConeCert`. -/
instance : CertChecker ParLightConeCert Unit where
  check c _ := checkParLightConeCert c
  Valid c :=
    0 < c.asyncHorizon ∧
    c.topo.radius = c.localityRadius ∧
    (∀ a ∈ c.regionA, a < spaceCard c.topo.space) ∧
    (∀ b ∈ c.regionB, b < spaceCard c.topo.space) ∧
    ∀ a ∈ c.regionA, ∀ b ∈ c.regionB,
      2 * c.localityRadius * c.asyncHorizon < spaceChebyshevDist c.topo.space c.topo.boundary a b ∧ a ≠ b
  sound c _ h := parLightCone_disjoint_regions c h

/-! ## 3. Real Non-Semantic `ParIR → ParIR` `tune` Schedule Pass (`applyTuneSchedule`) -/

/-- Compiled non-semantic schedule configuration extracted from declarative `tune` blocks. -/
structure ParTuneConfig where
  polyTileK : Nat := 0
  lightConeHorizon : Nat := 1
  simdWidth : Nat := 128
  wgslWorkgroupSize : Nat := 256
  fusePasses : Bool := false
  deriving DecidableEq, Repr, Inhabited

/-- Extract `ParTuneConfig` from explicit `tunes : List TuneDecl` (falling back to `p.prog.raw.items`). -/
def compileTuneConfigFrom (tunes : List TuneDecl) : ParTuneConfig :=
  tunes.foldl (fun cfg td =>
    td.entries.foldl (fun c entry =>
      entry.passes.foldl (fun c2 pr =>
        match pr.1 with
        | "poly_tile"       => { c2 with polyTileK := pr.2.getD 2 }
        | "light_cone"      => { c2 with lightConeHorizon := pr.2.getD 2 }
        | "simd_width"      => { c2 with simdWidth := pr.2.getD 128 }
        | "wgsl_workgroup"  => { c2 with wgslWorkgroupSize := pr.2.getD 256 }
        | "fuse"            => { c2 with fusePasses := true }
        | _ => c2) c) cfg) {}

def compileTuneConfig (p : ParProg) : ParTuneConfig :=
  let rawTunes := p.prog.raw.items.filterMap fun
    | .tuneDecl td => some td
    | _ => none
  compileTuneConfigFrom rawTunes

/-- Real `ParIR → ParIR` pass: collapse consecutive redundant empty `.snapshot [] []` barriers
    (preserving exact `mPrev` & `m` semantics across every barrier boundary!). -/
def fuseRedundantSnapshots : List ParStmt → List ParStmt
  | [] => []
  | .snapshot [] [] :: .snapshot [] [] :: rest =>
      fuseRedundantSnapshots (.snapshot [] [] :: rest)
  | s :: rest => s :: fuseRedundantSnapshots rest

/-- Apply non-semantic `tune` schedule directives onto `ParProg`:
    - When `fusePasses = true`, runs `fuseRedundantSnapshots` on `p.stmts` (a real `ParIR → ParIR` pass!).
    - Preserves `evalParIR` observable semantics 100% bit-identically! -/
def applyTuneSchedule (p : ParProg) (tunes : List TuneDecl) : ParProg × ParTuneConfig :=
  let cfg := if tunes.isEmpty then compileTuneConfig p else compileTuneConfigFrom tunes
  let stmts' := if cfg.fusePasses then fuseRedundantSnapshots p.stmts else p.stmts
  ({ p with stmts := stmts' }, cfg)

private theorem evalParStmt_emptySnapshot_eq (f' : Nat) (p : ParProg) (tick : Nat) (mp m : Mem) :
    evalParStmt (f' + 1) p tick mp m (.snapshot [] []) = (m, m) := rfl

private theorem evalParStmt_stmts_indep :
    ∀ (f : Nat) (p : ParProg) (stmts' : List ParStmt) (tick : Nat) (mp m : Mem) (st : ParStmt),
      evalParStmt f { p with stmts := stmts' } tick mp m st = evalParStmt f p tick mp m st := by
  intro f
  induction f with
  | zero => intro _ _ _ _ _ _; rfl
  | succ f' ih =>
      intro p stmts' tick mp m st
      cases st with
      | snapshot _ _ | parMap _ _ _ _ _ | parShear _ _ _ _ _ | parEdgeFlux _ _ _
      | parStencil _ _ _ _ _ _ | parReduce _ _ _ _ _ | parScan _ _ _ _ _
      | parScatter _ _ _ _ _ | parTopK _ _ _ _ | parLinearOp _ _ _ _
      | coldSlabRead _ _ _ _ | seqKernel _ => rfl
      | parSpeculate fst chk els eps =>
          change (let syn := (evalPureKernel 256 p mp m 0 0 0 chk).asInt
                  if syn.natAbs ≤ eps then evalParStmt f' { p with stmts := stmts' } tick mp m fst
                  else evalParStmt f' { p with stmts := stmts' } tick mp m els) =
                 (let syn := (evalPureKernel 256 p mp m 0 0 0 chk).asInt
                  if syn.natAbs ≤ eps then evalParStmt f' p tick mp m fst
                  else evalParStmt f' p tick mp m els)
          dsimp only
          split
          · exact ih p stmts' tick mp m fst
          · exact ih p stmts' tick mp m els
      | clockGate clk body =>
          change (if evalClockCond p m tick clk then
                    body.foldl (fun (a, b) s => evalParStmt f' { p with stmts := stmts' } tick a b s) (mp, m)
                  else (mp, m)) =
                 (if evalClockCond p m tick clk then
                    body.foldl (fun (a, b) s => evalParStmt f' p tick a b s) (mp, m)
                  else (mp, m))
          split
          · have hfn : (fun (a, b) s => evalParStmt f' { p with stmts := stmts' } tick a b s) =
                       (fun (a, b) s => evalParStmt f' p tick a b s) := by
              funext ⟨a, b⟩ s; exact ih p stmts' tick a b s
            rw [hfn]
          · rfl

private theorem fuseRedundantSnapshots_foldl_eq (f' : Nat) (p : ParProg) (tick : Nat) :
    ∀ (ss : List ParStmt) (mp m : Mem),
      (fuseRedundantSnapshots ss).foldl (fun (a, b) s => evalParStmt (f' + 1) p tick a b s) (mp, m) =
      ss.foldl (fun (a, b) s => evalParStmt (f' + 1) p tick a b s) (mp, m) := by
  intro ss
  match ss with
  | [] => intro _ _; rfl
  | [.snapshot [] []] => intro _ _; rfl
  | .snapshot [] [] :: .snapshot [] [] :: rest =>
      intro mp m
      unfold fuseRedundantSnapshots
      have ih := fuseRedundantSnapshots_foldl_eq f' p tick (.snapshot [] [] :: rest) mp m
      rw [ih]
      simp only [List.foldl_cons, evalParStmt_emptySnapshot_eq]
  | s :: rest =>
      cases s with
      | snapshot scs dcs =>
          cases scs with
          | cons _ _ =>
              intro mp m
              unfold fuseRedundantSnapshots
              simp only [List.foldl_cons]
              exact fuseRedundantSnapshots_foldl_eq f' p tick rest _ _
          | nil =>
              cases dcs with
              | cons _ _ =>
                  intro mp m
                  unfold fuseRedundantSnapshots
                  simp only [List.foldl_cons]
                  exact fuseRedundantSnapshots_foldl_eq f' p tick rest _ _
              | nil =>
                  cases rest with
                  | nil => intro _ _; rfl
                  | cons r2 rest2 =>
                      cases r2 with
                      | snapshot scs2 dcs2 =>
                          cases scs2 with
                          | cons _ _ =>
                              intro mp m; unfold fuseRedundantSnapshots; simp only [List.foldl_cons]
                              exact fuseRedundantSnapshots_foldl_eq f' p tick (.snapshot (_ :: _) dcs2 :: rest2) _ _
                          | nil =>
                              cases dcs2 with
                              | cons _ _ =>
                                  intro mp m; unfold fuseRedundantSnapshots; simp only [List.foldl_cons]
                                  exact fuseRedundantSnapshots_foldl_eq f' p tick (.snapshot [] (_ :: _) :: rest2) _ _
                              | nil =>
                                  intro mp m
                                  unfold fuseRedundantSnapshots
                                  have ih := fuseRedundantSnapshots_foldl_eq f' p tick (.snapshot [] [] :: rest2) mp m
                                  rw [ih]
                                  simp only [List.foldl_cons, evalParStmt_emptySnapshot_eq]
                      | _ =>
                          intro mp m; unfold fuseRedundantSnapshots; simp only [List.foldl_cons]
                          exact fuseRedundantSnapshots_foldl_eq f' p tick (_ :: rest2) _ _
      | _ =>
          intro mp m
          unfold fuseRedundantSnapshots
          simp only [List.foldl_cons]
          exact fuseRedundantSnapshots_foldl_eq f' p tick rest _ _
termination_by ss => ss.length

private theorem applyTuneSchedule_preserves_evalParIR_fuel (p : ParProg) (tunes : List TuneDecl)
    (m : Mem) (f' : Nat) :
    evalParIR (applyTuneSchedule p tunes).1 m (f' + 1) = evalParIR p m (f' + 1) := by
  unfold applyTuneSchedule
  dsimp only
  by_cases hfuse : (if tunes.isEmpty = true then compileTuneConfig p else compileTuneConfigFrom tunes).fusePasses = true
  · simp only [hfuse, ↓reduceIte]
    unfold evalParIR
    dsimp only
    have hfn1 : (fun (x : Mem × Mem) st =>
        evalParStmt (f' + 1) { p with stmts := fuseRedundantSnapshots p.stmts }
          ((Option.map BitVec.toNat (tickLens.read m)).getD 0) x.1 x.2 st) =
        (fun (a, b) st =>
          evalParStmt (f' + 1) p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) a b st) := by
      funext ⟨a, b⟩ st
      exact evalParStmt_stmts_indep (f' + 1) p (fuseRedundantSnapshots p.stmts) _ a b st
    have hfn2 : (fun (x : Mem × Mem) st =>
        evalParStmt (f' + 1) p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) x.1 x.2 st) =
        (fun (a, b) st =>
          evalParStmt (f' + 1) p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) a b st) := by
      funext ⟨a, b⟩ st; rfl
    rw [hfn1, hfn2, fuseRedundantSnapshots_foldl_eq]
  · simp only [hfuse, Bool.false_eq_true, ↓reduceIte]

/-- **Theorem (`applyTuneSchedule_sem_invariant`)**:
    Replacing or adding ANY `tune` directives (even when `fuse` genuinely rewrites `p.stmts`
    via `fuseRedundantSnapshots`!) leaves `evalParIR` **BIT-IDENTICAL** for EVERY `Mem`! -/
theorem applyTuneSchedule_sem_invariant (p : ParProg) (tunes1 tunes2 : List TuneDecl) (m : Mem) :
    evalParIR (applyTuneSchedule p tunes1).1 m = evalParIR (applyTuneSchedule p tunes2).1 m := by
  rw [applyTuneSchedule_preserves_evalParIR_fuel p tunes1 m 1023,
      applyTuneSchedule_preserves_evalParIR_fuel p tunes2 m 1023]

/-! ## 4. Anti-Vacuity Positive & Adversarial Negative Witnesses -/

/-- Anti-vacuity witness:
    1. `ParLightConeCert` accepts causally separated 3D clusters (`clamp`: `dist = 10 > 4`),
       rejects colliding clusters (`dist = 2 ≤ 4`),
       AND REJECTS toroidal wrap-around collisions (`wrap` on `fin 16`: cells `0` and `15` have
       toroidal distance `1 ≤ 4`, NOT `15`!) AND rejects mismatched `localityRadius != topo.radius`!
    2. `applyTuneSchedule` with `fuse` genuinely collapses `[snapshot, snapshot]` into `[snapshot]`! -/
theorem witness_parLightCone_separation :
    let topoClamp : Topology := { name := "G", space := .grid3d 16 16 16, radius := 1, boundary := .clamp }
    let topoWrap  : Topology := { name := "W", space := .fin 16, radius := 1, boundary := .wrap }
    let good : ParLightConeCert :=
      { topo := topoClamp, regionA := [0, 1], regionB := [10, 11], localityRadius := 1, asyncHorizon := 2 }
    let badClose : ParLightConeCert :=
      { topo := topoClamp, regionA := [0, 1], regionB := [2, 3], localityRadius := 1, asyncHorizon := 2 }
    let badWrap : ParLightConeCert :=
      { topo := topoWrap, regionA := [0], regionB := [15], localityRadius := 1, asyncHorizon := 2 }
    let badRadius : ParLightConeCert :=
      { topo := topoClamp, regionA := [0], regionB := [10], localityRadius := 2, asyncHorizon := 2 }
    checkParLightConeCert good = true ∧
    checkParLightConeCert badClose = false ∧
    checkParLightConeCert badWrap = false ∧
    checkParLightConeCert badRadius = false ∧
    (fuseRedundantSnapshots [.snapshot [] [], .snapshot [] []]).length = 1 := by decide

end WrelaIR
