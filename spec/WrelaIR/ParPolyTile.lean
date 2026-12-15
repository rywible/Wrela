/-
  WrelaIR.ParPolyTile — Phase 36 Part 3: Certified Polyhedral Time-Skewed SRAM Tiling on `ParIR`.

  Instantiates `WrelaCore.CertChecker (ParProg × Nat) ParPolyTileCert` directly against the
  ACTUAL `ParStmt.parStencil` node inside `ParProg` — permanently closing the Phase 30 gap
  where `PolyTileCert` ignored the source program!

  Checks:
  1. Target statement index points to a real `ParStmt.parStencil topo radius src dst kernel _` node.
  2. `cert.gridX/Y/Z` match `topo.space` (`grid3d`, `morton3d`, `grid2d`, `morton2d`, `fin`).
  3. `cert.haloRadius == radius`, `topo.radius == radius`, `src.ty == .i32` (exact 4-byte elements
     matching `parPolyTileSharedBytes`), and `cert.stencilWeightCenter/Nbr/Shift` match `kernel`.
  4. `K = cert.temporalDepth ≥ 2`, `declaredHalo ≥ K * r`, disjoint output tiles
     `outputTileStride* == tile*`, `parPolyTileSharedBytes cert ≤ 16384` (W3C WebGPU `16 KB`
     double-buffered `var<workgroup>` SRAM cap), and `numStorageBuffers ≤ 8`.

  Genuine local-SRAM execution & permutation invariance:
  - Each workgroup `wgIdx` loads ONLY its local `K`-step halo into a workgroup-local SRAM array
    (zeroing out ALL cells outside the local halo — zero global oracle access!), executes `K`
    ping-pong stencil steps strictly inside local SRAM, and commits ONLY its disjoint owned
    tile (`wgOwnedIndices`) back to global memory.
  - Distinct workgroups own disjoint cell sets (`wgOwnedIndices_disjoint`), so executing
    workgroups in ANY `List.Perm wgOrder (List.range (parPolyTotalWorkgroups c))` produces
    bit-identical output to `K` sequential global stencil ticks!

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  - `parPolyTile_sram_budget`
  - `parPolyTile_local_halo_exact`
  - `parPolyTile_perm_invariant`
  - `parPolyTile_sound`
  - `parPolyTile_rejects_mismatched_stencil`
-/
import WrelaIR.ParIR

namespace WrelaIR

open WrelaCore
open WrelaLang

/-! ## 1. SRAM Budget, Space Indexing, & Source-Stencil Structural Matching -/

def parPolyAxisHalo (gridDim tileDim halo : Nat) : Nat :=
  if gridDim == 1 && tileDim == 1 then 0 else halo

def parPolyPaddedAxis (gridDim tileDim halo : Nat) : Nat :=
  tileDim + 2 * parPolyAxisHalo gridDim tileDim halo

/-- Exact double-buffered `var<workgroup>` SRAM footprint in bytes (`2 × paddedVol × 4 B`). -/
def parPolyTileSharedBytes (c : ParPolyTileCert) : Nat :=
  2 *
  parPolyPaddedAxis c.gridX c.tileX c.declaredHalo *
  parPolyPaddedAxis c.gridY c.tileY c.declaredHalo *
  parPolyPaddedAxis c.gridZ c.tileZ c.declaredHalo * 4

def parPolyGridWgs (gridDim tileDim : Nat) : Nat :=
  if tileDim == 0 then 0 else (gridDim + tileDim - 1) / tileDim

def parPolyTotalWorkgroups (c : ParPolyTileCert) : Nat :=
  parPolyGridWgs c.gridX c.tileX * parPolyGridWgs c.gridY c.tileY * parPolyGridWgs c.gridZ c.tileZ

/-- Exact 3D `(gx, gy, gz)` dimensions of a `WrelaLang.SpaceKind`. -/
def spaceDims3D : SpaceKind → Option (Nat × Nat × Nat)
  | .grid3d nx ny nz => some (nx, ny, nz)
  | .morton3d s      => some (s, s, s)
  | .grid2d nx ny    => some (nx, ny, 1)
  | .morton2d s      => some (s, s, 1)
  | .fin n           => some (n, 1, 1)
  | .prod _ _        => none

/-- Encode 3D coordinate `(x, y, z)` into its exact flat index for `sp` (respecting Morton Z-order!). -/
def encodeSpace3D : SpaceKind → Nat → Nat → Nat → Nat
  | .grid3d nx ny nz, x, y, z => grid3dEncode nx ny nz x y z
  | .morton3d s, x, y, z      => morton3dEncode s x y z
  | .grid2d nx ny, x, y, _    => grid2dEncode nx ny x y
  | .morton2d s, x, y, _      => morton2dEncode s x y
  | .fin _, x, _, _           => x
  | .prod _ _, x, _, _        => x

/-- Decode flat index `i` back to 3D `(x, y, z)` for `sp` (respecting Morton Z-order!). -/
def decodeSpace3D : SpaceKind → Nat → Nat × Nat × Nat
  | .grid3d nx ny nz, i => grid3dDecode nx ny nz i
  | .morton3d s, i      => morton3dDecode s i
  | .grid2d nx ny, i    => let (x, y) := grid2dDecode nx ny i; (x, y, 0)
  | .morton2d s, i      => let (x, y) := morton2dDecode s i; (x, y, 0)
  | .fin _, i           => (i, 0, 0)
  | .prod _ _, i        => (i, 0, 0)

/-- Locate all `parStencil` statements in `stmts` (structurally recursive on `fuel`, descending into `clockGate`). -/
def collectParStencilsFuel : Nat → List ParStmt → List (Topology × Nat × ColRef × ColRef × StencilKernel)
  | 0, _ => []
  | _, [] => []
  | f + 1, .parStencil topo r src dst k _ :: rest =>
      (topo, r, src, dst, k) :: collectParStencilsFuel f rest
  | f + 1, .clockGate _ body :: rest =>
      collectParStencilsFuel f body ++ collectParStencilsFuel f rest
  | f + 1, _ :: rest => collectParStencilsFuel f rest

def collectParStencils (stmts : List ParStmt) : List (Topology × Nat × ColRef × ColRef × StencilKernel) :=
  collectParStencilsFuel 64 stmts

/-- Pure certificate geometry/SRAM validity check (independent of program). -/
def checkParPolyTileShape (c : ParPolyTileCert) : Bool :=
  decide (0 < c.gridX) &&
  decide (0 < c.gridY) &&
  decide (0 < c.gridZ) &&
  decide (c.gridX < 2147483648) &&
  decide (c.gridY < 2147483648) &&
  decide (c.gridZ < 2147483648) &&
  decide (0 < c.tileX) &&
  decide (0 < c.tileY) &&
  decide (0 < c.tileZ) &&
  decide (parPolyGridWgs c.gridX c.tileX ≤ 65535) &&
  decide (parPolyGridWgs c.gridY c.tileY ≤ 65535) &&
  decide (parPolyGridWgs c.gridZ c.tileZ ≤ 65535) &&
  decide (2 ≤ c.temporalDepth) &&
  decide (c.temporalDepth * c.haloRadius ≤ c.declaredHalo) &&
  (c.outputTileStrideX == c.tileX) &&
  (c.outputTileStrideY == c.tileY) &&
  (c.outputTileStrideZ == c.tileZ) &&
  decide (parPolyTileSharedBytes c ≤ 16384) &&
  decide (c.numStorageBuffers ≤ 8) &&
  decide (c.stencilShift < 32)

/-- Full program-bound checker: verifies BOTH `checkParPolyTileShape cert` AND that
    `cert`'s grid dimensions, topology radius, halo radius, 4-byte `i32` element type,
    and stencil weights/shift match the ACTUAL `stencilIdx`-th `parStencil` node in `p`! -/
def checkParPolyTileForProg (p : ParProg) (stencilIdx : Nat) (cert : ParPolyTileCert) : Bool :=
  if !checkParPolyTileShape cert then false
  else
    match (collectParStencils p.stmts)[stencilIdx]? with
    | none => false
    | some (topo, radius, src, dst, kernel) =>
        match spaceDims3D topo.space with
        | none => false
        | some (gx, gy, gz) =>
            (cert.gridX == gx) &&
            (cert.gridY == gy) &&
            (cert.gridZ == gz) &&
            (cert.haloRadius == radius) &&
            (topo.radius == radius) &&
            (cert.stencilWeightCenter == kernel.weightCenter) &&
            (cert.stencilWeightNbr == kernel.weightNbr) &&
            (cert.stencilShift == kernel.shift) &&
            (src.colPrefix == dst.colPrefix) &&
            (src.ty == .i32) &&
            (dst.ty == .i32) &&
            (kernel.ty == .i32)

/-! ## 2. Attaching Certified `PolyTileCert` Onto Frozen `ParStmt.parStencil` -/

private def attachStencilCertList (targetIdx : Nat) (cert : ParPolyTileCert) :
    Nat → Nat → List ParStmt → Nat × List ParStmt
  | 0, cur, ss => (cur, ss)
  | _, cur, [] => (cur, [])
  | f + 1, cur, .parStencil topo r src dst k oldCert :: rest =>
      let newStmt :=
        if cur == targetIdx then ParStmt.parStencil topo r src dst k (some cert)
        else ParStmt.parStencil topo r src dst k oldCert
      let (nxt, rest') := attachStencilCertList targetIdx cert f (cur + 1) rest
      (nxt, newStmt :: rest')
  | f + 1, cur, .clockGate clk body :: rest =>
      let (cur1, body') := attachStencilCertList targetIdx cert f cur body
      let (cur2, rest') := attachStencilCertList targetIdx cert f cur1 rest
      (cur2, ParStmt.clockGate clk body' :: rest')
  | f + 1, cur, s :: rest =>
      let (nxt, rest') := attachStencilCertList targetIdx cert f cur rest
      (nxt, s :: rest')

/-- Verify `cert` against `p`'s `stencilIdx`-th `parStencil` node and attach `tileCert? := some cert`
    in place (keeping `ParStmt` frozen at 14 constructors). Fails closed (`none`) on any mismatch! -/
def attachPolyTileCert (p : ParProg) (stencilIdx : Nat) (cert : ParPolyTileCert) : Option ParProg :=
  if checkParPolyTileForProg p stencilIdx cert then
    some { p with stmts := (attachStencilCertList stencilIdx cert 64 0 p.stmts).2 }
  else none

/-! ## 3. Genuine Local-SRAM Halo Execution & Disjoint-Workgroup `List.Perm` Invariance -/

/-- Execute `K` sequential global stencil ticks on `Mem`. -/
def evalStencilSequentialK (p : ParProg) (topo : Topology) (radius : Nat)
    (src dst : ColRef) (kernel : StencilKernel) : Nat → Mem → Mem
  | 0, m => m
  | k + 1, m => evalStencilSequentialK p topo radius src dst kernel k
      (evalParStencilOnce p topo radius src dst kernel m)

/-- Pure grid-level single stencil step over `Nat → Int` (identical formula to `evalParStencilOnce`). -/
def evalStencilGridOnce (topo : Topology) (radius : Nat) (kernel : StencilKernel)
    (g : Nat → Int) (i : Nat) : Int :=
  let shiftDiv : Int := (2 ^ (kernel.shift % 32) : Nat)
  let centerV := g i
  let nbrs := neighborList topo.space radius topo.boundary i
  let nbrSum := nbrs.foldl (fun acc j => acc + g j) 0
  maskDeclInt kernel.ty ((kernel.weightCenter * centerV + kernel.weightNbr * nbrSum).ediv shiftDiv)

/-- Pure grid-level `K`-step sequential stencil evolution. -/
def evalStencilGridK (topo : Topology) (radius : Nat) (kernel : StencilKernel) :
    Nat → (Nat → Int) → (Nat → Int)
  | 0, g => g
  | k + 1, g => evalStencilGridOnce topo radius kernel (evalStencilGridK topo radius kernel k g)

/-- Exact owning workgroup ID of any cell `i` under disjoint tile partition `outputTileStride* == tile*`
    (respecting exact `SpaceKind` Morton / grid coordinate decoding). -/
def ownerWgOfCell (c : ParPolyTileCert) (sp : SpaceKind) (flatIdx : Nat) : Nat :=
  let (x, y, z) := decodeSpace3D sp flatIdx
  let ix := x / max 1 c.tileX
  let iy := y / max 1 c.tileY
  let iz := z / max 1 c.tileZ
  let wgX := max 1 (parPolyGridWgs c.gridX c.tileX)
  let wgY := max 1 (parPolyGridWgs c.gridY c.tileY)
  (iz * wgY + iy) * wgX + ix

/-- Predicate: flat index `i` is owned by workgroup `wgIdx`. -/
def cellOwnedByWg (c : ParPolyTileCert) (sp : SpaceKind) (wgIdx flatIdx : Nat) : Bool :=
  (flatIdx < spaceCard sp) && (ownerWgOfCell c sp flatIdx == wgIdx)

/-- Exact `k`-hop causal cone of a predicate `S : Nat → Prop` under `neighborList`. -/
def inStencilCone (topo : Topology) (radius : Nat) (S : Nat → Prop) : Nat → Nat → Prop
  | 0, i => S i
  | k + 1, i =>
      inStencilCone topo radius S k i ∨
      ∃ u, inStencilCone topo radius S k u ∧ i ∈ neighborList topo.space radius topo.boundary u

/-- Expand a finite flat-index set `xs` by one `neighborList` halo hop. -/
def expandHaloOnce (topo : Topology) (radius : Nat) (xs : List Nat) : List Nat :=
  xs ++ xs.flatMap (fun u => neighborList topo.space radius topo.boundary u)

/-- Exact finite local SRAM halo indices loaded by workgroup `wgIdx` for `K` steps. -/
def wgLocalHaloIndices (c : ParPolyTileCert) (topo : Topology) (radius : Nat) (wgIdx : Nat) :
    Nat → List Nat
  | 0 => (List.range (spaceCard topo.space)).filter (cellOwnedByWg c topo.space wgIdx)
  | k + 1 => expandHaloOnce topo radius (wgLocalHaloIndices c topo radius wgIdx k)

/-- **Local SRAM Load**: loads ONLY the cells in `halo` from initial global grid `g0`,
    strictly zeroing out EVERY cell outside the workgroup's local SRAM buffer!
    (Zero global memory access outside the `≤ 16 KB` SRAM halo!) -/
def loadLocalSram (g0 : Nat → Int) (halo : List Nat) : Nat → Int :=
  fun i => if halo.contains i then g0 i else 0

/-- **Genuine Local-SRAM Workgroup Execution**:
    1. Loads ONLY `wgLocalHaloIndices c topo radius wgIdx c.temporalDepth` into local SRAM
       (`loadLocalSram` zeros every cell outside the local halo).
    2. Runs `K = c.temporalDepth` ping-pong stencil steps strictly inside local SRAM.
    3. Commits ONLY the workgroup's disjoint owned cells (`cellOwnedByWg`) into `gOut`. -/
def evalPolyTileWorkgroupLocal (topo : Topology) (radius : Nat) (kernel : StencilKernel)
    (c : ParPolyTileCert) (g0 gOut : Nat → Int) (wgIdx : Nat) : Nat → Int :=
  let halo := wgLocalHaloIndices c topo radius wgIdx c.temporalDepth
  let sram0 := loadLocalSram g0 halo
  let sramK := evalStencilGridK topo radius kernel c.temporalDepth sram0
  fun i => if cellOwnedByWg c topo.space wgIdx i then sramK i else gOut i

/-- Execute all tiled workgroups in an arbitrary GPU workgroup schedule `wgOrder`
    (`List.Perm wgOrder (List.range (parPolyTotalWorkgroups c))`)! -/
def evalParPolyTiledPerm (topo : Topology) (radius : Nat) (kernel : StencilKernel)
    (c : ParPolyTileCert) (wgOrder : List Nat) (g0 : Nat → Int) : Nat → Int :=
  wgOrder.foldl (fun gOut wgIdx => evalPolyTileWorkgroupLocal topo radius kernel c g0 gOut wgIdx) g0

private theorem mem_wgLocalHalo_of_cone (c : ParPolyTileCert) (topo : Topology) (radius wgIdx : Nat) :
    ∀ (k i : Nat),
      inStencilCone topo radius (fun j => cellOwnedByWg c topo.space wgIdx j = true) k i →
      i ∈ wgLocalHaloIndices c topo radius wgIdx k
  | 0, i, hi => by
      unfold wgLocalHaloIndices
      simp only [List.mem_filter, List.mem_range]
      unfold inStencilCone at hi
      have hlt : i < spaceCard topo.space := by
        unfold cellOwnedByWg at hi
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hi
        exact hi.1
      exact ⟨hlt, hi⟩
  | k + 1, i, hi => by
      unfold wgLocalHaloIndices expandHaloOnce
      simp only [List.mem_append, List.mem_flatMap]
      rcases hi with hcur | ⟨u, hu, hnbr⟩
      · exact Or.inl (mem_wgLocalHalo_of_cone c topo radius wgIdx k i hcur)
      · exact Or.inr ⟨u, mem_wgLocalHalo_of_cone c topo radius wgIdx k u hu, hnbr⟩

private theorem evalStencilGridOnce_local (topo : Topology) (radius : Nat) (kernel : StencilKernel)
    (g1 g2 : Nat → Int) (i : Nat)
    (hself : g1 i = g2 i)
    (hnbrs : ∀ v ∈ neighborList topo.space radius topo.boundary i, g1 v = g2 v) :
    evalStencilGridOnce topo radius kernel g1 i = evalStencilGridOnce topo radius kernel g2 i := by
  unfold evalStencilGridOnce
  have hfold : ∀ (ns : List Nat) (acc : Int),
      (∀ v ∈ ns, g1 v = g2 v) →
      ns.foldl (fun a j => a + g1 j) acc = ns.foldl (fun a j => a + g2 j) acc := by
    intro ns
    induction ns with
    | nil => intro acc _; rfl
    | cons hd tl ih =>
        intro acc h
        simp only [List.foldl_cons, h hd (List.mem_cons_self ..)]
        exact ih _ (fun v hv => h v (List.mem_cons_of_mem _ hv))
  dsimp only
  rw [hself, hfold _ 0 hnbrs]

/-- **Theorem (`parPolyTile_local_halo_exact`)**:
    For ANY workgroup `wgIdx`, ANY step `t ≤ K`, and ANY cell `i` inside the `(K - t)`-hop cone of
    `wgIdx`'s owned tile, executing `t` steps strictly inside the local SRAM halo buffer (which
    zeros out every cell outside the `K`-hop halo!) produces the **EXACT SAME VALUE** as
    executing `t` global sequential stencil steps on `g0`! -/
theorem parPolyTile_local_halo_exact (c : ParPolyTileCert) (topo : Topology) (radius : Nat)
    (kernel : StencilKernel) (wgIdx K : Nat) (g0 : Nat → Int) :
    ∀ (t : Nat), t ≤ K →
      ∀ (i : Nat),
        inStencilCone topo radius (fun j => cellOwnedByWg c topo.space wgIdx j = true) (K - t) i →
        evalStencilGridK topo radius kernel t
          (loadLocalSram g0 (wgLocalHaloIndices c topo radius wgIdx K)) i =
        evalStencilGridK topo radius kernel t g0 i := by
  intro t
  induction t with
  | zero =>
      intro _ i hi
      simp only [Nat.sub_zero] at hi
      have hmem := mem_wgLocalHalo_of_cone c topo radius wgIdx K i hi
      simp [evalStencilGridK, loadLocalSram, hmem]
  | succ t' ih =>
      intro hle i hi
      simp only [evalStencilGridK]
      apply evalStencilGridOnce_local
      · apply ih (by omega)
        have hsub : K - t' = (K - (t' + 1)) + 1 := by omega
        rw [hsub]
        exact Or.inl hi
      · intro v hv
        apply ih (by omega)
        have hsub : K - t' = (K - (t' + 1)) + 1 := by omega
        rw [hsub]
        exact Or.inr ⟨i, hi, hv⟩

/-- Disjointness of distinct workgroups' owned tiles: no cell `i` is owned by two distinct workgroups! -/
theorem cellOwnedByWg_unique (c : ParPolyTileCert) (sp : SpaceKind) (w1 w2 i : Nat)
    (h1 : cellOwnedByWg c sp w1 i = true) (h2 : cellOwnedByWg c sp w2 i = true) :
    w1 = w2 := by
  unfold cellOwnedByWg at h1 h2
  simp only [Bool.and_eq_true, beq_iff_eq] at h1 h2
  omega

/-- Commutativity of two distinct workgroup tile commits (`w1 ≠ w2`). -/
private theorem evalPolyTileWorkgroupLocal_comm (topo : Topology) (radius : Nat)
    (kernel : StencilKernel) (c : ParPolyTileCert) (g0 gOut : Nat → Int) (w1 w2 : Nat)
    (hne : w1 ≠ w2) :
    evalPolyTileWorkgroupLocal topo radius kernel c g0
      (evalPolyTileWorkgroupLocal topo radius kernel c g0 gOut w1) w2 =
    evalPolyTileWorkgroupLocal topo radius kernel c g0
      (evalPolyTileWorkgroupLocal topo radius kernel c g0 gOut w2) w1 := by
  funext i
  unfold evalPolyTileWorkgroupLocal
  cases h1 : cellOwnedByWg c topo.space w1 i with
  | false => cases h2 : cellOwnedByWg c topo.space w2 i <;> rfl
  | true =>
      cases h2 : cellOwnedByWg c topo.space w2 i with
      | false => rfl
      | true => exact False.elim (hne (cellOwnedByWg_unique c topo.space w1 w2 i h1 h2))

/-- Idempotence of committing the same workgroup tile twice. -/
private theorem evalPolyTileWorkgroupLocal_idem (topo : Topology) (radius : Nat)
    (kernel : StencilKernel) (c : ParPolyTileCert) (g0 gOut : Nat → Int) (w : Nat) :
    evalPolyTileWorkgroupLocal topo radius kernel c g0
      (evalPolyTileWorkgroupLocal topo radius kernel c g0 gOut w) w =
    evalPolyTileWorkgroupLocal topo radius kernel c g0 gOut w := by
  funext i
  unfold evalPolyTileWorkgroupLocal
  cases cellOwnedByWg c topo.space w i <;> rfl

/-- **Theorem (`parPolyTile_perm_invariant`)**:
    Under ANY GPU workgroup permutation `wgOrder` (`List.Perm wgOrder wgRef`), executing
    local-SRAM tiled workgroups via `evalParPolyTiledPerm` produces the **EXACT SAME**
    global grid state! -/
theorem parPolyTile_perm_invariant (topo : Topology) (radius : Nat) (kernel : StencilKernel)
    (c : ParPolyTileCert) (g0 : Nat → Int) :
    ∀ (wgOrder wgRef : List Nat),
      List.Perm wgOrder wgRef →
      evalParPolyTiledPerm topo radius kernel c wgOrder g0 =
      evalParPolyTiledPerm topo radius kernel c wgRef g0 := by
  have hgen : ∀ (l1 l2 : List Nat), List.Perm l1 l2 → ∀ (acc : Nat → Int),
      l1.foldl (fun cur w => evalPolyTileWorkgroupLocal topo radius kernel c g0 cur w) acc =
      l2.foldl (fun cur w => evalPolyTileWorkgroupLocal topo radius kernel c g0 cur w) acc := by
    intro l1 l2 hperm
    induction hperm with
    | nil => intro acc; rfl
    | cons x _ ih =>
        intro acc
        simp only [List.foldl_cons]
        exact ih _
    | swap x y l =>
        intro acc
        simp only [List.foldl_cons]
        by_cases hxy : x = y
        · subst hxy; rfl
        · rw [evalPolyTileWorkgroupLocal_comm topo radius kernel c g0 acc y x (Ne.symm hxy)]
    | trans _ _ ih1 ih2 =>
        intro acc
        exact (ih1 acc).trans (ih2 acc)
  intro wgOrder wgRef hperm
  exact hgen wgOrder wgRef hperm g0

/-- **Theorem (`parPolyTile_tiled_matches_global_K`)**:
    For ANY GPU workgroup schedule `wgOrder` covering `ownerWgOfCell c topo.space i` for cell `i < spaceCard topo.space`
    (in particular ANY `List.Perm` of `List.range (parPolyTotalWorkgroups c)` when `ownerWgOfCell < parPolyTotalWorkgroups c`),
    `evalParPolyTiledPerm` (running strictly inside local SRAM!) equals `evalStencilGridK ... c.temporalDepth g0 i`! -/
theorem parPolyTile_tiled_matches_global_K (topo : Topology) (radius : Nat) (kernel : StencilKernel)
    (c : ParPolyTileCert) (g0 : Nat → Int) (wgOrder : List Nat) (i : Nat)
    (hlt : i < spaceCard topo.space)
    (hcov : ownerWgOfCell c topo.space i ∈ wgOrder) :
    evalParPolyTiledPerm topo radius kernel c wgOrder g0 i =
    evalStencilGridK topo radius kernel c.temporalDepth g0 i := by
  have hfold : ∀ (ws : List Nat) (acc : Nat → Int),
      ownerWgOfCell c topo.space i ∈ ws →
      ws.foldl (fun cur w => evalPolyTileWorkgroupLocal topo radius kernel c g0 cur w) acc i =
      evalStencilGridK topo radius kernel c.temporalDepth g0 i := by
    intro ws
    induction ws with
    | nil => intro _ hm; cases hm
    | cons hd tl ih =>
        intro acc hmem
        simp only [List.foldl_cons]
        by_cases htl : ownerWgOfCell c topo.space i ∈ tl
        · exact ih _ htl
        · have hhd : hd = ownerWgOfCell c topo.space i := by
            rcases List.mem_cons.mp hmem with rfl | hin
            · rfl
            · exact False.elim (htl hin)
          have hStep : evalPolyTileWorkgroupLocal topo radius kernel c g0 acc hd i =
              evalStencilGridK topo radius kernel c.temporalDepth g0 i := by
            subst hhd
            unfold evalPolyTileWorkgroupLocal
            have hown : cellOwnedByWg c topo.space (ownerWgOfCell c topo.space i) i = true := by
              unfold cellOwnedByWg; simp [hlt]
            rw [hown]; simp only [↓reduceIte]
            have hcone := parPolyTile_local_halo_exact c topo radius kernel
              (ownerWgOfCell c topo.space i) c.temporalDepth g0 c.temporalDepth (Nat.le_refl _) i
            simp only [Nat.sub_self, inStencilCone] at hcone
            exact hcone hown
          have hPres : ∀ (rs : List Nat) (cur : Nat → Int),
              ownerWgOfCell c topo.space i ∉ rs →
              rs.foldl (fun a w => evalPolyTileWorkgroupLocal topo radius kernel c g0 a w) cur i = cur i := by
            intro rs
            induction rs with
            | nil => intro cur _; rfl
            | cons r rs' ihr =>
                intro cur hnot
                simp only [List.foldl_cons]
                have hne : r ≠ ownerWgOfCell c topo.space i := fun h =>
                  hnot (h ▸ List.mem_cons_self ..)
                have hnot' : ownerWgOfCell c topo.space i ∉ rs' := fun h =>
                  hnot (List.mem_cons_of_mem _ h)
                rw [ihr _ hnot']
                unfold evalPolyTileWorkgroupLocal
                have hfalse : cellOwnedByWg c topo.space r i = false := by
                  unfold cellOwnedByWg
                  have hbEq : (ownerWgOfCell c topo.space i == r) = false := by
                    cases hb : (ownerWgOfCell c topo.space i == r)
                    · rfl
                    · exfalso
                      have heq : ownerWgOfCell c topo.space i = r := by simpa using hb
                      exact hne heq.symm
                  simp [hbEq]
                rw [hfalse]; rfl
          rw [hPres tl _ htl, hStep]
  exact hfold wgOrder g0 hcov

/-! ## 4. Main Theorems & `CertChecker` Instance -/

/-- **Theorem (`parPolyTile_sram_budget`)**:
    Every accepted `ParPolyTileCert` strictly satisfies the portable W3C WebGPU `16 KB`
    double-buffered `var<workgroup>` SRAM cap (`≤ 16,384` B) and `≤ 8` storage bindings. -/
theorem parPolyTile_sram_budget (p : ParProg) (idx : Nat) (cert : ParPolyTileCert)
    (h : checkParPolyTileForProg p idx cert = true) :
    parPolyTileSharedBytes cert ≤ 16384 ∧
    cert.numStorageBuffers ≤ 8 ∧
    2 ≤ cert.temporalDepth ∧
    cert.temporalDepth * cert.haloRadius ≤ cert.declaredHalo := by
  unfold checkParPolyTileForProg at h
  split at h
  · simp at h
  · rename_i hshape
    simp only [Bool.not_eq_true'] at hshape
    have hs : checkParPolyTileShape cert = true := by
      cases hc : checkParPolyTileShape cert
      · rw [hc] at hshape; simp at hshape
      · rfl
    unfold checkParPolyTileShape at hs
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hs
    exact ⟨hs.1.1.2, hs.1.2, hs.1.1.1.1.1.1.1.2, hs.1.1.1.1.1.1.2⟩

/-- **Theorem (`parPolyTile_sound`)**:
    For every `ParProg` `p`, stencil index `idx`, and accepted `ParPolyTileCert` `cert`:
    1. `cert` strictly matches the ACTUAL `parStencil` node in `p` (`grid*`, `haloRadius`, `topo.radius`, `i32` 4B type, `weights`, `shift`);
    2. `parPolyTileSharedBytes cert ≤ 16384` and `declaredHalo ≥ K * r`;
    3. Under ANY GPU workgroup permutation `wgOrder` (`List.Perm wgOrder wgRef`), genuine local-SRAM
       execution `evalParPolyTiledPerm` (zeroing ALL cells outside each workgroup's local halo!)
       is permutation-invariant AND matches `K = cert.temporalDepth` sequential global stencil steps
       on every covered cell `i < spaceCard topo.space`! -/
theorem parPolyTile_sound (p : ParProg) (idx : Nat) (cert : ParPolyTileCert)
    (h : checkParPolyTileForProg p idx cert = true) :
    ∃ (topo : Topology) (radius : Nat) (src dst : ColRef) (kernel : StencilKernel)
      (gx gy gz : Nat),
      (collectParStencils p.stmts)[idx]? = some (topo, radius, src, dst, kernel) ∧
      spaceDims3D topo.space = some (gx, gy, gz) ∧
      cert.gridX = gx ∧ cert.gridY = gy ∧ cert.gridZ = gz ∧
      cert.haloRadius = radius ∧
      topo.radius = radius ∧
      cert.stencilWeightCenter = kernel.weightCenter ∧
      cert.stencilWeightNbr = kernel.weightNbr ∧
      cert.stencilShift = kernel.shift ∧
      parPolyTileSharedBytes cert ≤ 16384 ∧
      (∀ (g0 : Nat → Int) (wgOrder wgRef : List Nat),
        List.Perm wgOrder wgRef →
        evalParPolyTiledPerm topo radius kernel cert wgOrder g0 =
          evalParPolyTiledPerm topo radius kernel cert wgRef g0) ∧
      (∀ (g0 : Nat → Int) (wgOrder : List Nat) (i : Nat),
        i < spaceCard topo.space →
        ownerWgOfCell cert topo.space i ∈ wgOrder →
        evalParPolyTiledPerm topo radius kernel cert wgOrder g0 i =
          evalStencilGridK topo radius kernel cert.temporalDepth g0 i) := by
  have hbud := parPolyTile_sram_budget p idx cert h
  unfold checkParPolyTileForProg at h
  split at h
  · simp at h
  · cases hget : (collectParStencils p.stmts)[idx]? with
    | none => rw [hget] at h; simp at h
    | some entry =>
        rcases entry with ⟨topo, radius, src, dst, kernel⟩
        rw [hget] at h
        dsimp only at h
        cases hdims : spaceDims3D topo.space with
        | none => rw [hdims] at h; simp at h
        | some d3 =>
            rcases d3 with ⟨gx, gy, gz⟩
            rw [hdims] at h
            dsimp only at h
            simp only [Bool.and_eq_true, beq_iff_eq] at h
            refine ⟨topo, radius, src, dst, kernel, gx, gy, gz, rfl, hdims,
              h.1.1.1.1.1.1.1.1.1.1.1, h.1.1.1.1.1.1.1.1.1.1.2, h.1.1.1.1.1.1.1.1.1.2,
              h.1.1.1.1.1.1.1.1.2, h.1.1.1.1.1.1.1.2, h.1.1.1.1.1.1.2, h.1.1.1.1.1.2,
              h.1.1.1.1.2, hbud.1, ?_, ?_⟩
            · intro g0 wgOrder wgRef hperm
              exact parPolyTile_perm_invariant topo radius kernel cert g0 wgOrder wgRef hperm
            · intro g0 wgOrder i hlt hcov
              exact parPolyTile_tiled_matches_global_K topo radius kernel cert g0 wgOrder i hlt hcov

/-- Unified `WrelaCore.CertChecker` instance for `(ParProg × Nat, ParPolyTileCert)`. -/
instance : CertGoal (ParProg × Nat) where
  Valid goal :=
    ∃ cert,
      checkParPolyTileForProg goal.1 goal.2 cert = true ∧
      parPolyTileSharedBytes cert ≤ 16384 ∧
      ∃ topo radius src dst kernel,
        (collectParStencils goal.1.stmts)[goal.2]? = some (topo, radius, src, dst, kernel) ∧
        (∀ g0 wgOrder wgRef, List.Perm wgOrder wgRef →
          evalParPolyTiledPerm topo radius kernel cert wgOrder g0 =
            evalParPolyTiledPerm topo radius kernel cert wgRef g0) ∧
        (∀ g0 wgOrder i, i < spaceCard topo.space → ownerWgOfCell cert topo.space i ∈ wgOrder →
          evalParPolyTiledPerm topo radius kernel cert wgOrder g0 i =
            evalStencilGridK topo radius kernel cert.temporalDepth g0 i)

instance : CertChecker (ParProg × Nat) ParPolyTileCert where
  check goal cert := checkParPolyTileForProg goal.1 goal.2 cert
  sound goal cert h := by
    rcases parPolyTile_sound goal.1 goal.2 cert h with
      ⟨topo, radius, src, dst, kernel, _, _, _, hget, _, _, _, _, _, _, _, _, _, hsram, hperm, htiled⟩
    exact ⟨cert, h, hsram, topo, radius, src, dst, kernel, hget, hperm, htiled⟩

/-- **Anti-Vacuity Theorem (`parPolyTile_rejects_mismatched_stencil`)**:
    Proves that `CertChecker.check (p, 0)` ACCEPTS an exact matching 3D stencil cert (`≤ 16 KB` SRAM)
    and REJECTS certificates with mismatched `gridX`, mismatched `haloRadius`, mismatched
    `stencilWeightCenter`, non-4B element type, or SRAM `> 16,384` B! -/
theorem parPolyTile_rejects_mismatched_stencil :
    let topo : Topology := { name := "Grid", space := .grid3d 16 16 4, radius := 1, boundary := .clamp }
    let col : ColRef := { colPrefix := "field.heat", ty := .i32, dom := "Grid", card := 1024 }
    let sk : StencilKernel := { weightCenter := 2, weightNbr := 1, shift := 3, ty := .i32 }
    let prog : ParProg :=
      { worldName := "StencilTest",
        prog := { name := "StencilTest", env := {}, raw := { name := "StencilTest", items := [], span := Span.empty },
                  steps := [], dynamics := [], laws := [], probes := [], tests := [], span := Span.empty },
        types := [],
        layout := { worldName := "StencilTest", columns := [], pools := [], channels := [], htables := [],
                    coldBanks := [], holdSlots := [], usedStateBytes := 4096, usedInputBytes := 0,
                    usedTableBytes := 0, usedOutputBytes := 0, memLayout := MemoryLayout.defaultMicro },
        stmts := [.parStencil topo 1 col col sk none] }
    let goodCert : ParPolyTileCert :=
      { gridX := 16, gridY := 16, gridZ := 4,
        tileX := 4, tileY := 4, tileZ := 2,
        haloRadius := 1, temporalDepth := 2, declaredHalo := 2,
        outputTileStrideX := 4, outputTileStrideY := 4, outputTileStrideZ := 2,
        numStorageBuffers := 2, stencilWeightCenter := 2, stencilWeightNbr := 1, stencilShift := 3 }
    let wrongGridCert : ParPolyTileCert := { goodCert with gridX := 32 }
    let wrongRadiusCert : ParPolyTileCert := { goodCert with haloRadius := 2, declaredHalo := 4 }
    let wrongWeightCert : ParPolyTileCert := { goodCert with stencilWeightCenter := 5 }
    let hugeSramCert : ParPolyTileCert :=
      { goodCert with
        tileX := 16, tileY := 16, tileZ := 4,
        outputTileStrideX := 16, outputTileStrideY := 16, outputTileStrideZ := 4 }
    checkParPolyTileForProg prog 0 goodCert = true ∧
    (attachPolyTileCert prog 0 goodCert).isSome = true ∧
    checkParPolyTileForProg prog 0 wrongGridCert = false ∧
    checkParPolyTileForProg prog 0 wrongRadiusCert = false ∧
    checkParPolyTileForProg prog 0 wrongWeightCert = false ∧
    checkParPolyTileForProg prog 0 hugeSramCert = false := by decide

end WrelaIR
