/- W1–W3 multi-region unique ownership, 3D boundary face adjacency,
   coarse-to-fine quadtree subface partitioning, parent-to-subface encoding
   round-trip, and global once-only exchange conservation across arbitrary
   wake/sleep schedules. -/
import WrelaVerify.RegionExchange
import WrelaVerify.HistoryExchange
import WrelaVerify.Apportion

namespace WrelaVerify.RegionPartition
open WrelaVerify.RegionExchange WrelaVerify.History

/-! ### W1–W2: Unique multi-region cell ownership -/

/-- Canonical 3D page coordinate via mathematical floor division by `k > 0`. -/
structure PageCoord where
  px : Int
  py : Int
  pz : Int
  deriving Repr, DecidableEq

structure CellCoord where
  x : Int
  y : Int
  z : Int
  deriving Repr, DecidableEq

/-- A page `p` of stride `k > 0` owns cell `c` iff each coordinate lies in
    `[k * p_i, k * (p_i + 1))`. -/
def Owns (k : Int) (p : PageCoord) (c : CellCoord) : Prop :=
  k * p.px ≤ c.x ∧ c.x < k * (p.px + 1) ∧
  k * p.py ≤ c.y ∧ c.y < k * (p.py + 1) ∧
  k * p.pz ≤ c.z ∧ c.z < k * (p.pz + 1)

def ownerOf (k : Int) (c : CellCoord) : PageCoord :=
  ⟨c.x / k, c.y / k, c.z / k⟩

def localOffset (k : Int) (c : CellCoord) : Int × Int × Int :=
  (c.x % k, c.y % k, c.z % k)

/-- Global unique ownership theorem (W2): for every stride `k > 0` and every
    signed 3D cell `c`, `ownerOf k c` owns `c`, and NO other page owns `c`.
    Covers all negative coordinates and page boundaries without wrap. -/
theorem unique_ownership (k : Int) (pos : 0 < k) (c : CellCoord) :
    Owns k (ownerOf k c) c ∧
    ∀ p, Owns k p c → p = ownerOf k c := by
  obtain ⟨hx0, hx1, _, _, _⟩ := address c.x k pos
  obtain ⟨hy0, hy1, _, _, _⟩ := address c.y k pos
  obtain ⟨hz0, hz1, _, _, _⟩ := address c.z k pos
  refine ⟨⟨hx0, hx1, hy0, hy1, hz0, hz1⟩, ?_⟩
  intro p hp
  obtain ⟨hpx, _⟩ := unique c.x p.px k pos hp.1 hp.2.1
  obtain ⟨hpy, _⟩ := unique c.y p.py k pos hp.2.2.1 hp.2.2.2.1
  obtain ⟨hpz, _⟩ := unique c.z p.pz k pos hp.2.2.2.2.1 hp.2.2.2.2.2
  cases p
  simp only [ownerOf, PageCoord.mk.injEq] at *
  exact ⟨hpx, hpy, hpz⟩

/-- Bijective decomposition of global 3D coordinates into `(page, local offset)`. -/
theorem coord_reconstruct (k : Int) (pos : 0 < k) (c : CellCoord) :
    let p := ownerOf k c
    let o := localOffset k c
    k * p.px + o.1 = c.x ∧ k * p.py + o.2.1 = c.y ∧ k * p.pz + o.2.2 = c.z ∧
    0 ≤ o.1 ∧ o.1 < k ∧ 0 ≤ o.2.1 ∧ o.2.1 < k ∧ 0 ≤ o.2.2 ∧ o.2.2 < k := by
  obtain ⟨_, _, hx0, hx1, hxe⟩ := address c.x k pos
  obtain ⟨_, _, hy0, hy1, hye⟩ := address c.y k pos
  obtain ⟨_, _, hz0, hz1, hze⟩ := address c.z k pos
  exact ⟨hxe, hye, hze, hx0, hx1, hy0, hy1, hz0, hz1⟩

/-- Disjointness of distinct pages: distinct pages share zero cells. -/
theorem pages_disjoint (k : Int) (pos : 0 < k) {p q : PageCoord} (ne : p ≠ q) (c : CellCoord) :
    ¬ (Owns k p c ∧ Owns k q c) := by
  rintro ⟨hp, hq⟩
  have u := (unique_ownership k pos c).2
  exact ne ((u p hp).trans (u q hq).symm)

/-- 1D boundary-crossing helper: stepping +1 from the upper boundary (`x % k = k - 1`)
    enters the exact next page (`x / k + 1`) at local offset `0`, and stepping -1
    from local offset `0` enters the exact previous page (`x / k - 1`) at `k - 1`. -/
theorem boundary_step_pos (x k : Int) (pos : 0 < k) (edge : x % k = k - 1) :
    (x + 1) / k = x / k + 1 ∧ (x + 1) % k = 0 := by
  obtain ⟨_, _, _, _, hre⟩ := address x k pos
  have hd1 : k * (x / k + 1) = k * (x / k) + k := by rw [Int.mul_add, Int.mul_one]
  have hd2 : k * (x / k + 1 + 1) = k * (x / k) + k + k := by rw [Int.mul_add, Int.mul_one, hd1]
  have hlo : k * (x / k + 1) ≤ x + 1 := by omega
  have hhi : x + 1 < k * (x / k + 1 + 1) := by omega
  obtain ⟨hq, hr⟩ := unique (x + 1) (x / k + 1) k pos hlo hhi
  exact ⟨hq.symm, by omega⟩

theorem boundary_step_neg (x k : Int) (pos : 0 < k) (edge : x % k = 0) :
    (x - 1) / k = x / k - 1 ∧ (x - 1) % k = k - 1 := by
  obtain ⟨_, _, _, _, hre⟩ := address x k pos
  have hd1 : k * (x / k - 1) = k * (x / k) - k := by rw [Int.mul_sub, Int.mul_one]
  have hd2 : k * (x / k - 1 + 1) = k * (x / k) := by
    have : x / k - 1 + 1 = x / k := by omega
    rw [this]
  have hlo : k * (x / k - 1) ≤ x - 1 := by omega
  have hhi : x - 1 < k * (x / k - 1 + 1) := by omega
  obtain ⟨hq, hr⟩ := unique (x - 1) (x / k - 1) k pos hlo hhi
  exact ⟨hq.symm, by omega⟩

/-- 3D shared-face adjacency (W1–W2): a cell on the `+x` face of page `p`
    (`localOffset.1 = k - 1`) has its `+x` neighbor on the `-x` face (`localOffset.1 = 0`)
    of page `(p.px + 1, p.py, p.pz)`, with identical `(py, pz)` and `(oy, oz)`. -/
theorem boundary_cell_neighbor_x (k : Int) (pos : 0 < k) (c : CellCoord)
    (edge : (localOffset k c).1 = k - 1) :
    let p := ownerOf k c
    let c' : CellCoord := ⟨c.x + 1, c.y, c.z⟩
    ownerOf k c' = ⟨p.px + 1, p.py, p.pz⟩ ∧
    localOffset k c' = (0, (localOffset k c).2.1, (localOffset k c).2.2) := by
  obtain ⟨hq, hr⟩ := boundary_step_pos c.x k pos edge
  simp [ownerOf, localOffset, hq, hr]

/-- 2D coarse-to-fine quadtree subface ownership (W2):
    Every cell owned by coarse page `(cx, cy)` at stride `2 * k` (`k > 0`) is
    owned by a unique fine child page `(2 * cx + bx, 2 * cy + by_)` with
    `bx, by_ ∈ {0, 1}` at stride `k`, and conversely every fine child page lies
    inside its parent coarse page. -/
theorem quadtree_subface_partition (k : Int) (_pos : 0 < k) (cx cy x y : Int) :
    (2 * k * cx ≤ x ∧ x < 2 * k * (cx + 1) ∧
     2 * k * cy ≤ y ∧ y < 2 * k * (cy + 1)) ↔
    ∃ bx by_ : Int, (bx = 0 ∨ bx = 1) ∧ (by_ = 0 ∨ by_ = 1) ∧
      k * (2 * cx + bx) ≤ x ∧ x < k * (2 * cx + bx + 1) ∧
      k * (2 * cy + by_) ≤ y ∧ y < k * (2 * cy + by_ + 1) := by
  have hcx0 : k * (2 * cx) = 2 * k * cx := by rw [← Int.mul_assoc, Int.mul_comm k 2]
  have hcx1 : k * (2 * cx + 1) = 2 * k * cx + k := by rw [Int.mul_add, Int.mul_one, hcx0]
  have hcx_span : 2 * k * (cx + 1) = 2 * k * cx + 2 * k := by rw [Int.mul_add, Int.mul_one]
  have hcx2 : k * (2 * cx + 1 + 1) = 2 * k * (cx + 1) := by
    rw [Int.mul_add, Int.mul_one, hcx1, hcx_span]; omega
  have hcy0 : k * (2 * cy) = 2 * k * cy := by rw [← Int.mul_assoc, Int.mul_comm k 2]
  have hcy1 : k * (2 * cy + 1) = 2 * k * cy + k := by rw [Int.mul_add, Int.mul_one, hcy0]
  have hcy_span : 2 * k * (cy + 1) = 2 * k * cy + 2 * k := by rw [Int.mul_add, Int.mul_one]
  have hcy2 : k * (2 * cy + 1 + 1) = 2 * k * (cy + 1) := by
    rw [Int.mul_add, Int.mul_one, hcy1, hcy_span]; omega
  constructor
  · rintro ⟨hx0, hx1, hy0, hy1⟩
    by_cases hxm : x < k * (2 * cx + 1)
    · by_cases hym : y < k * (2 * cy + 1)
      · exact ⟨0, 0, Or.inl rfl, Or.inl rfl, by simp only [Int.add_zero]; omega,
          by simp only [Int.add_zero]; omega, by simp only [Int.add_zero]; omega,
          by simp only [Int.add_zero]; omega⟩
      · exact ⟨0, 1, Or.inl rfl, Or.inr rfl, by simp only [Int.add_zero]; omega,
          by simp only [Int.add_zero]; omega, by omega, by omega⟩
    · by_cases hym : y < k * (2 * cy + 1)
      · exact ⟨1, 0, Or.inr rfl, Or.inl rfl, by omega, by omega,
          by simp only [Int.add_zero]; omega, by simp only [Int.add_zero]; omega⟩
      · exact ⟨1, 1, Or.inr rfl, Or.inr rfl, by omega, by omega, by omega, by omega⟩
  · rintro ⟨bx, by_, hbx, hby, hx0, hx1, hy0, hy1⟩
    rcases hbx with rfl | rfl <;> rcases hby with rfl | rfl <;>
      (try simp only [Int.add_zero] at hx0 hx1 hy0 hy1) <;> omega

/-- Uniqueness of the fine child subface `(bx, by_)` owning `(x, y)` at stride `k > 0`. -/
theorem quadtree_subface_unique (k : Int) (pos : 0 < k) (cx cy x y bx by_ bx' by_' : Int)
    (h1 : k * (2 * cx + bx) ≤ x ∧ x < k * (2 * cx + bx + 1) ∧
          k * (2 * cy + by_) ≤ y ∧ y < k * (2 * cy + by_ + 1))
    (h2 : k * (2 * cx + bx') ≤ x ∧ x < k * (2 * cx + bx' + 1) ∧
          k * (2 * cy + by_') ≤ y ∧ y < k * (2 * cy + by_' + 1)) :
    bx = bx' ∧ by_ = by_' := by
  obtain ⟨hx1, _⟩ := unique x (2 * cx + bx) k pos h1.1 h1.2.1
  obtain ⟨hx2, _⟩ := unique x (2 * cx + bx') k pos h2.1 h2.2.1
  obtain ⟨hy1, _⟩ := unique y (2 * cy + by_) k pos h1.2.2.1 h1.2.2.2
  obtain ⟨hy2, _⟩ := unique y (2 * cy + by_') k pos h2.2.2.1 h2.2.2.2
  omega

/-! ### W3: Face refinement and global once-only exchange across multi-region networks -/

/-- A multi-region network of independently addressed transfer lanes.
    Each lane `i` owns a distinct canonical subface key and capacity. -/
structure RegionNetwork where
  lanes : List Lane
  deriving DecidableEq

def netTotal (net : RegionNetwork) : Nat :=
  (net.lanes.map counted).sum

def netFits (net : RegionNetwork) : Prop :=
  ∀ l ∈ net.lanes, fits l

/-- A scheduled multi-region action targets exactly one lane index `idx`
    with either an offer or a ticketed receipt. Wake/sleep schedules may
    interleave lanes in arbitrary order, duplicate receipts, or issue stale keys. -/
structure NetAction where
  idx : Nat
  op : Transfer
  deriving DecidableEq

def applyAt (lanes : List Lane) (idx : Nat) (op : Transfer) : List Lane :=
  match lanes, idx with
  | [], _ => []
  | l :: ls, 0 => move l op :: ls
  | l :: ls, i + 1 => l :: applyAt ls i op

def stepNet (net : RegionNetwork) (act : NetAction) : RegionNetwork :=
  ⟨applyAt net.lanes act.idx act.op⟩

theorem applyAt_total_and_fits (lanes : List Lane) (idx : Nat) (op : Transfer)
    (hf : ∀ l ∈ lanes, fits l) :
    (∀ l ∈ applyAt lanes idx op, fits l) ∧
    ((applyAt lanes idx op).map counted).sum = (lanes.map counted).sum := by
  induction lanes generalizing idx with
  | nil => simp [applyAt]
  | cons l ls ih =>
    cases idx with
    | zero =>
      have hfitHead : fits l := hf l (List.mem_cons_self ..)
      obtain ⟨hfit, hcnt⟩ := move_safe l hfitHead op
      refine ⟨?_, ?_⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hmem
        · exact hfit
        · exact hf x (List.mem_cons_of_mem _ hmem)
      · simp [applyAt, hcnt]
    | succ i =>
      obtain ⟨hfitRest, hcntRest⟩ := ih i (fun x hx => hf x (List.mem_cons_of_mem _ hx))
      refine ⟨?_, ?_⟩
      · intro x hx
        rcases List.mem_cons.mp hx with rfl | hmem
        · exact hf x (List.mem_cons_self ..)
        · exact hfitRest x hmem
      · simp [applyAt, hcntRest]

/-- Single-step global conservation & capacity safety for any multi-region action. -/
theorem stepNet_safe (net : RegionNetwork) (hf : netFits net) (act : NetAction) :
    netFits (stepNet net act) ∧ netTotal (stepNet net act) = netTotal net :=
  applyAt_total_and_fits net.lanes act.idx act.op hf

/-- Global multi-region conservation lifted to `History.advance` over arbitrary
    policies, wake/sleep interleavings, duplicate receipts, and early stops. -/
theorem network_history_conserved {D F R : Type}
    (p : Policy RegionNetwork D F R) (s : Cursor RegionNetwork D F R)
    (before : netFits s.state.world) (acts : List NetAction) :
    let final := (History.advance p stepNet s acts).state.world
    netFits final ∧ netTotal final = netTotal s.state.world := by
  apply History.preserve p stepNet
    (fun w => netFits w ∧ netTotal w = netTotal s.state.world) _ s ⟨before, rfl⟩
  intro w act prior _
  obtain ⟨hf, ht⟩ := stepNet_safe w prior.1 act
  exact ⟨hf, ht.trans prior.2⟩

/-- Once-only delivery on any lane of a multi-region network:
    repeating the exact same receipt action immediately has zero additional effect. -/
theorem network_once_only (net : RegionNetwork) (idx key now : Nat) :
    stepNet (stepNet net ⟨idx, .receive key now⟩) ⟨idx, .receive key now⟩ =
    stepNet net ⟨idx, .receive key now⟩ := by
  suffices ∀ (ls : List Lane) (i : Nat),
      applyAt (applyAt ls i (.receive key now)) i (.receive key now) =
      applyAt ls i (.receive key now) by
    unfold stepNet
    exact congrArg RegionNetwork.mk (this net.lanes idx)
  intro ls
  induction ls with
  | nil => intro i; cases i <;> rfl
  | cons l ls ih =>
    intro i
    cases i with
    | zero =>
      simp only [applyAt, move]
      exact congrArg (· :: ls) (receipt l key now).2.2
    | succ i =>
      simp only [applyAt]
      exact congrArg (l :: ·) (ih i)

/-- Cross-lane isolation: an action targeting lane `idx` leaves every other
    lane `j ≠ idx` completely unchanged. -/
theorem network_cross_lane_isolation (net : RegionNetwork) (idx j : Nat)
    (op : Transfer) (ne : j ≠ idx) :
    (stepNet net ⟨idx, op⟩).lanes[j]? = net.lanes[j]? := by
  unfold stepNet
  suffices ∀ (ls : List Lane) (i j : Nat), j ≠ i →
      (applyAt ls i op)[j]? = ls[j]? from this net.lanes idx j ne
  intro ls
  induction ls with
  | nil => intro i j _; cases i <;> simp [applyAt]
  | cons l ls ih =>
    intro i j hne
    cases i with
    | zero =>
      cases j with
      | zero => exact False.elim (hne rfl)
      | succ j' => simp [applyAt]
    | succ i' =>
      cases j with
      | zero => simp [applyAt]
      | succ j' =>
        simp only [applyAt, List.getElem?_cons_succ]
        exact ih i' j' (fun h => hne (congrArg Nat.succ h))

/-- Restricted vs refined subface encoding matches `WorldRegions.encode_first`
    and `WorldRegions.decode_first`: exact round-trip and total conservation
    over 4 subfaces without losing any individual outlet. -/
def encodeQuad (restricted : Bool) (q : Quad) : Quad :=
  if restricted then ⟨restrict q, q.b, q.c, q.d⟩ else q

def decodeQuad (restricted : Bool) (q : Quad) : Quad :=
  if restricted then ⟨q.a - q.b - q.c - q.d, q.b, q.c, q.d⟩ else q

theorem face_refinement_roundtrip (restricted : Bool) (q : Quad) :
    decodeQuad restricted (encodeQuad restricted q) = q ∧
    restrict (decodeQuad restricted (encodeQuad restricted q)) = restrict q := by
  cases restricted with
  | false => simp [encodeQuad, decodeQuad]
  | true =>
    simp only [encodeQuad, decodeQuad, restrict, ↓reduceIte]
    have h : q.a + q.b + q.c + q.d - q.b - q.c - q.d = q.a := by omega
    rw [h]
    exact ⟨rfl, rfl⟩

/-- Unequal subface distribution impossibility via Wrela's unifying theory
    (`History.impossible`): restricting to the coarse total `restrict` alone
    is NOT sufficient for individual refined subface outlets. -/
theorem unequal_restriction_impossible :
    ¬ Sufficient restrict (fun q : Quad => q.c) := by
  apply History.impossible
    (view := restrict)
    (key := restrict)
    (fun _ _ eq => eq)
    (a := (⟨2, 0, 7, 1⟩ : Quad))
    (b := (⟨10, 0, 0, 0⟩ : Quad))
  · decide
  · decide

end WrelaVerify.RegionPartition
