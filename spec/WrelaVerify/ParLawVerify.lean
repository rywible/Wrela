/-
  The V2 law checker verifies modular sums on the typed world. Direct flux
  updates must conserve the designated word column. Independent scalar
  writes require a proof of byte separation. Farkas and LDLT checkers below
  establish arithmetic facts only and cannot certify a named law on their own.
-/
import WrelaCore.Cert
import WrelaIR.ParIR
import WrelaIR.ParLower

namespace WrelaVerify

open WrelaCore
open WrelaLang
open WrelaIR

/-! ## 1. Real `Mem`-Level 32-Bit Modular Column Sum & Multi-Tick `evalParIRSteps` -/

/-- Exact 32-bit unsigned word read from a 4-byte SoA column `c` at element `i`. -/
def readColWord32 (c : SoaColumn) (m : Mem) (i : Nat) : Nat :=
  match m.readSpan (c.elemSpan i) with
  | some bs => decodeLEBytes bs % 4294967296
  | none => 0

/-- Exact modular 32-bit sum `∑_{i=0}^{card-1} col[i] (mod 2^32)` over live `WrelaCore.Mem`! -/
def colSum32 (c : SoaColumn) (m : Mem) : Nat :=
  (List.range c.card).foldl (fun acc i => (acc + readColWord32 c m i) % 4294967296) 0

/-- Iterate `evalParIR` for `t : Nat` ticks on live `WrelaCore.Mem`. -/
def evalParIRSteps (p : ParProg) (m : Mem) : Nat → Mem
  | 0 => m
  | t + 1 =>
      match evalParIR p m with
      | some (m', _) => evalParIRSteps p m' t
      | none => m

private theorem leaf_elemSpan_disjoint4 (c : SoaColumn) (h4 : c.elemBytes = 4) (i j : Nat) (hne : i ≠ j) :
    (c.elemSpan i).disjoint (c.elemSpan j) = true := by
  apply ByteSpan.disjoint_of_range
  unfold SoaColumn.elemSpan; dsimp only; rw [h4]
  omega

private theorem writeSpan_disjoint_preserves_colSum32 (c : SoaColumn) (m m' : Mem)
    (sp : ByteSpan) (bs : List UInt8)
    (hw : m.writeSpan sp bs = some m')
    (hdisj : ∀ i < c.card, sp.disjoint (c.elemSpan i) = true) :
    colSum32 c m' = colSum32 c m := by
  unfold colSum32
  have hgen : ∀ (xs : List Nat) (acc : Nat),
      (∀ i ∈ xs, i < c.card) →
      xs.foldl (fun a i => (a + readColWord32 c m' i) % 4294967296) acc =
      xs.foldl (fun a i => (a + readColWord32 c m i) % 4294967296) acc := by
    intro xs
    induction xs with
    | nil => intro acc _; rfl
    | cons x rest ih =>
        intro acc hall
        simp only [List.foldl_cons]
        have hx : x < c.card := hall x (List.mem_cons_self ..)
        have hread : readColWord32 c m' x = readColWord32 c m x := by
          unfold readColWord32
          rw [readSpan_writeSpan_disjoint hw (hdisj x hx)]
        rw [hread]
        exact ih _ (fun i hi => hall i (List.mem_cons_of_mem _ hi))
  exact hgen (List.range c.card) 0 (fun i hi => List.mem_range.mp hi)

private theorem writeSpan_preserves_inBounds (c : SoaColumn) (m m' : Mem)
    (sp : ByteSpan) (bs : List UInt8)
    (hw : m.writeSpan sp bs = some m')
    (hb : c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length) :
    c.off + c.card * 4 ≤ (byteList (getSeg m' c.seg)).length := by
  rw [writeSpan_preserves_seg_length hw c.seg]
  exact hb

private theorem foldl_sum32_shift (xs : List Nat) (f : Nat → Nat) (a b : Nat) :
    xs.foldl (fun acc i => (acc + f i) % 4294967296) ((a + b) % 4294967296) =
    (a + xs.foldl (fun acc i => (acc + f i) % 4294967296) (b % 4294967296)) % 4294967296 := by
  induction xs generalizing b with
  | nil =>
      simp only [List.foldl_nil]
      rw [Nat.add_mod a (b % 4294967296), Nat.mod_mod, ← Nat.add_mod]
  | cons x rest ih =>
      simp only [List.foldl_cons]
      have h1 : ((a + b) % 4294967296 + f x) % 4294967296 = (a + (b + f x)) % 4294967296 := by
        rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod, Nat.add_assoc]
      have h2 : (b % 4294967296 + f x) % 4294967296 = (b + f x) % 4294967296 := by
        rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
      rw [h1, h2]
      exact ih (b + f x)

private theorem foldl_sum32_point_delta (xs : List Nat) (f g : Nat → Nat) (u : Nat) (delta : Nat)
    (hnd : xs.Nodup) (hu : u ∈ xs)
    (hother : ∀ i ∈ xs, i ≠ u → g i = f i)
    (hat : g u % 4294967296 = (f u + delta) % 4294967296) (acc : Nat) :
    xs.foldl (fun a i => (a + g i) % 4294967296) acc =
    (delta + xs.foldl (fun a i => (a + f i) % 4294967296) acc) % 4294967296 := by
  induction xs generalizing acc with
  | nil => cases hu
  | cons x rest ih =>
      simp only [List.foldl_cons]
      have hnd' := List.nodup_cons.mp hnd
      rcases List.mem_cons.mp hu with rfl | hrest
      · have heqRest : ∀ (zs : List Nat) (a : Nat),
            (∀ i ∈ zs, i ∈ u :: rest ∧ i ≠ u) →
            zs.foldl (fun s i => (s + g i) % 4294967296) a =
            zs.foldl (fun s i => (s + f i) % 4294967296) a := by
          intro zs
          induction zs with
          | nil => intro _ _; rfl
          | cons y yt ihy =>
              intro a hall
              simp only [List.foldl_cons]
              have hy := hall y (List.mem_cons_self ..)
              rw [hother y hy.1 hy.2]
              exact ihy _ (fun i hi => hall i (List.mem_cons_of_mem _ hi))
        rw [heqRest rest _ (fun i hi => ⟨List.mem_cons_of_mem _ hi, fun heq => hnd'.1 (heq ▸ hi)⟩)]
        have hstep : (acc + g u) % 4294967296 = (delta + (acc + f u)) % 4294967296 := by
          rw [Nat.add_mod acc (g u), hat, ← Nat.add_mod]
          congr 1; omega
        rw [hstep]
        exact foldl_sum32_shift rest f delta (acc + f u)
      · have hxne : x ≠ u := fun h => hnd'.1 (h ▸ hrest)
        rw [hother x (List.mem_cons_self ..) hxne]
        exact ih hnd'.2 hrest (fun i hi hne => hother i (List.mem_cons_of_mem _ hi) hne) _

private theorem write_elem_u32_sum32 (c : SoaColumn) (m : Mem) (idx : Nat) (newWord : Nat)
    (h4 : c.elemBytes = 4) (hidx : idx < c.card)
    (hb : c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length) :
    ∃ m1 : Mem,
      m.writeSpan (c.elemSpan idx) (encodeLEBytes 4 newWord) = some m1 ∧
      c.off + c.card * 4 ≤ (byteList (getSeg m1 c.seg)).length ∧
      (∀ k < c.card, k ≠ idx → readColWord32 c m1 k = readColWord32 c m k) ∧
      readColWord32 c m1 idx = newWord % 4294967296 := by
  have hlenBs : (encodeLEBytes 4 newWord).length = 4 := rfl
  have hfit : c.off + idx * 4 + 4 ≤ (byteList (getSeg m c.seg)).length := by
    have h1 : (idx + 1) * 4 ≤ c.card * 4 := Nat.mul_le_mul_right 4 hidx
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  have hcond : ((encodeLEBytes 4 newWord).length == (c.elemSpan idx).len &&
      decide ((c.elemSpan idx).off + (c.elemSpan idx).len ≤ (byteList (getSeg m (c.elemSpan idx).seg)).length)) = true := by
    unfold SoaColumn.elemSpan; dsimp only
    rw [h4, hlenBs]
    simp [hfit]
  let m1 := setSeg m c.seg (ofBytesList (spliceSlice (byteList (getSeg m c.seg)) (c.elemSpan idx).off (encodeLEBytes 4 newWord)))
  have hw : m.writeSpan (c.elemSpan idx) (encodeLEBytes 4 newWord) = some m1 := by
    unfold Mem.writeSpan
    simp only [hcond, ↓reduceIte]
    rfl
  refine ⟨m1, hw, writeSpan_preserves_inBounds c m m1 _ _ hw hb, ?_, ?_⟩
  · intro k _ hne
    unfold readColWord32
    rw [readSpan_writeSpan_disjoint hw (leaf_elemSpan_disjoint4 c h4 idx k (Ne.symm hne))]
  · unfold readColWord32
    rw [readSpan_writeSpan_same hw]
    dsimp only
    rw [decodeLEBytes_encodeLEBytes]
    have h256 : 256 ^ 4 = 4294967296 := by decide
    rw [h256, Nat.mod_mod]

private theorem fromTwosComp_mod32 (ty : DeclTy) (hty : ty = .u32 ∨ ty = .i32) (n : Nat) :
    ((fromTwosComp ty n).emod 4294967296).toNat = n % 4294967296 := by
  have h232 : (2 ^ 32 : Nat) = 4294967296 := by decide
  have h232i : (2 ^ 32 : Int) = 4294967296 := by decide
  have hnatMod : ∀ k : Nat, ((k : Int).emod 4294967296).toNat = k % 4294967296 := fun _ => rfl
  rcases hty with rfl | rfl
  · unfold fromTwosComp; dsimp only; rw [h232]
    change (((n % 4294967296 : Nat) : Int).emod 4294967296).toNat = n % 4294967296
    rw [hnatMod, Nat.mod_mod]
  · unfold fromTwosComp; dsimp only; rw [h232, h232i]
    split
    · have hsub : (((n % 4294967296 : Nat) : Int) - 4294967296).emod 4294967296 =
          ((n % 4294967296 : Nat) : Int).emod 4294967296 := by
        have : ((n % 4294967296 : Nat) : Int) - 4294967296 =
            ((n % 4294967296 : Nat) : Int) + 4294967296 * (-1) := by omega
        rw [this]
        exact Int.add_mul_emod_self_left _ 4294967296 (-1)
      rw [hsub, hnatMod, Nat.mod_mod]
    · rw [hnatMod, Nat.mod_mod]

private theorem evalBinOp_sub_add_mod32 (ty : DeclTy) (hty : ty = .u32 ∨ ty = .i32) (a b : Int) :
    ∃ zSub zAdd : Int,
      evalBinOp .sub ty (.intV a) (.intV b) = .intV zSub ∧
      evalBinOp .add ty (.intV a) (.intV b) = .intV zAdd ∧
      (zSub.emod 4294967296).toNat = ((a.emod 4294967296).toNat + (4294967296 - (b.emod 4294967296).toNat)) % 4294967296 ∧
      (zAdd.emod 4294967296).toNat = ((a.emod 4294967296).toNat + (b.emod 4294967296).toNat) % 4294967296 := by
  have h232i : (2 ^ 32 : Int) = 4294967296 := by decide
  have hnatMod : ∀ k : Nat, ((k : Int).emod 4294967296).toNat = k % 4294967296 := fun _ => rfl
  have hmask : ∀ z : Int, ((maskDeclInt ty z).emod 4294967296).toNat = (z.emod 4294967296).toNat := by
    intro z
    have hz0 : 0 ≤ z.emod 4294967296 := Int.emod_nonneg z (by decide)
    have hz1 : z.emod 4294967296 < 4294967296 := Int.emod_lt_of_pos z (by decide)
    have hlt : (z.emod 4294967296).toNat < 4294967296 := by omega
    rcases hty with rfl | rfl
    · unfold maskDeclInt; dsimp only; rw [h232i, hnatMod, Nat.mod_eq_of_lt hlt]
    · unfold maskDeclInt; dsimp only; rw [h232i]
      split
      · have h1 : ((z.emod 4294967296).toNat : Int) - 4294967296 =
            ((z.emod 4294967296).toNat : Int) + 4294967296 * (-1) := by omega
        rw [h1]
        have hmod : (((z.emod 4294967296).toNat : Int) + 4294967296 * (-1)).emod 4294967296 =
            ((z.emod 4294967296).toNat : Int).emod 4294967296 :=
          Int.add_mul_emod_self_left _ 4294967296 (-1)
        rw [hmod, hnatMod, Nat.mod_eq_of_lt hlt]
      · rw [hnatMod, Nat.mod_eq_of_lt hlt]
  have ha0 : 0 ≤ a.emod 4294967296 := Int.emod_nonneg a (by decide)
  have ha1 : a.emod 4294967296 < 4294967296 := Int.emod_lt_of_pos a (by decide)
  have hb0 : 0 ≤ b.emod 4294967296 := Int.emod_nonneg b (by decide)
  have hb1 : b.emod 4294967296 < 4294967296 := Int.emod_lt_of_pos b (by decide)
  refine ⟨maskDeclInt ty (a - b), maskDeclInt ty (a + b), ?_, ?_, ?_, ?_⟩
  · rcases hty with rfl | rfl <;> rfl
  · rcases hty with rfl | rfl <;> rfl
  · rw [hmask]
    have hsub : (a - b).emod 4294967296 = (a.emod 4294967296 + (4294967296 - b.emod 4294967296)).emod 4294967296 := by
      have h2 : (a - b) % 4294967296 = (a % 4294967296 - b % 4294967296) % 4294967296 := Int.sub_emod a b 4294967296
      have h3 : (a % 4294967296 - b % 4294967296) % 4294967296 =
          ((a % 4294967296 - b % 4294967296) + 4294967296 * 1) % 4294967296 :=
        (Int.add_mul_emod_self_left _ 4294967296 1).symm
      change (a - b) % 4294967296 = (a % 4294967296 + (4294967296 - b % 4294967296)) % 4294967296
      rw [h2, h3]
      congr 1; omega
    rw [hsub]
    have hnat : a.emod 4294967296 + (4294967296 - b.emod 4294967296) =
        (((a.emod 4294967296).toNat + (4294967296 - (b.emod 4294967296).toNat) : Nat) : Int) := by omega
    rw [hnat, hnatMod]
  · rw [hmask]
    have hadd : (a + b).emod 4294967296 = (a.emod 4294967296 + b.emod 4294967296).emod 4294967296 :=
      Int.add_emod a b 4294967296
    rw [hadd]
    have hnat : a.emod 4294967296 + b.emod 4294967296 =
        (((a.emod 4294967296).toNat + (b.emod 4294967296).toNat : Nat) : Int) := by omega
    rw [hnat, hnatMod]

/-- Single-edge flux step on live `WrelaCore.Mem`. -/
def stepEdgeFluxMem (types : List TypeDecl) (lay : SoaLayout) (fld : ColRef)
    (m : Mem) (u v : Nat) (va : DeclVal) : Mem :=
  let oldU := readSoaVal 16 types lay m fld.colPrefix fld.ty u
  let oldV := readSoaVal 16 types lay m fld.colPrefix fld.ty v
  let m1 := writeSoaVal 16 types lay m fld.colPrefix fld.ty u (evalBinOp .sub fld.ty oldU va)
  writeSoaVal 16 types lay m1 fld.colPrefix fld.ty v (evalBinOp .add fld.ty oldV va)

/-- **Real `Mem`-level single-edge flux conservation**:
    Subtracting `amt` from `fld[u]` and adding `amt` to `fld[v]` via `readSoaVal`/`writeSoaVal`
    on live `WrelaCore.Mem` (for ANY `u ≠ v`, `u, v < c.card`, `fld.ty ∈ {.u32, .i32}`) preserves
    `colSum32 c m` **EXACTLY modulo `2^32`**! -/
theorem parEdgeFlux_single_mem_conserves_sum32
    (types : List TypeDecl) (lay : SoaLayout) (c : SoaColumn)
    (fld : ColRef) (m : Mem) (u v : Nat) (amt : Int)
    (hfind : lay.findCol fld.colPrefix = some c)
    (hty : fld.ty = .u32 ∨ fld.ty = .i32)
    (h4 : c.elemBytes = 4)
    (hne : u ≠ v) (hu : u < c.card) (hv : v < c.card)
    (hb : c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length) :
    c.off + c.card * 4 ≤ (byteList (getSeg (stepEdgeFluxMem types lay fld m u v (.intV amt)) c.seg)).length ∧
    colSum32 c (stepEdgeFluxMem types lay fld m u v (.intV amt)) = colSum32 c m := by
  unfold stepEdgeFluxMem
  have hreadEq : ∀ (mem : Mem) (idx : Nat),
      ∃ z : Int,
        readSoaVal 16 types lay mem fld.colPrefix fld.ty idx = .intV z ∧
        (z.emod 4294967296).toNat = readColWord32 c mem idx := by
    intro mem idx
    rcases hty with htyU | htyI
    · rw [htyU]
      unfold readSoaVal; dsimp only; rw [hfind]; dsimp only
      cases hr : mem.readSpan (c.elemSpan idx) with
      | none =>
          refine ⟨0, rfl, ?_⟩; unfold readColWord32; rw [hr]; rfl
      | some bs =>
          refine ⟨fromTwosComp .u32 (decodeLEBytes bs), rfl, ?_⟩
          unfold readColWord32; rw [hr]
          exact fromTwosComp_mod32 .u32 (Or.inl rfl) (decodeLEBytes bs)
    · rw [htyI]
      unfold readSoaVal; dsimp only; rw [hfind]; dsimp only
      cases hr : mem.readSpan (c.elemSpan idx) with
      | none =>
          refine ⟨0, rfl, ?_⟩; unfold readColWord32; rw [hr]; rfl
      | some bs =>
          refine ⟨fromTwosComp .i32 (decodeLEBytes bs), rfl, ?_⟩
          unfold readColWord32; rw [hr]
          exact fromTwosComp_mod32 .i32 (Or.inr rfl) (decodeLEBytes bs)
  obtain ⟨zu, hru, hzuMod⟩ := hreadEq m u
  obtain ⟨zv, hrv, hzvMod⟩ := hreadEq m v
  obtain ⟨zSub, _, hsubEq, _, hsubMod, _⟩ := evalBinOp_sub_add_mod32 fld.ty hty zu amt
  obtain ⟨_, zAdd, _, haddEq, _, haddMod⟩ := evalBinOp_sub_add_mod32 fld.ty hty zv amt
  have hwriteEq : ∀ (mem : Mem) (idx : Nat) (z : Int),
      writeSoaVal 16 types lay mem fld.colPrefix fld.ty idx (.intV z) =
      (mem.writeSpan (c.elemSpan idx) (encodeLEBytes 4 (z.emod 4294967296).toNat)).getD mem := by
    intro mem idx z
    rcases hty with htyU | htyI
    · rw [htyU]; unfold writeSoaVal; dsimp only; rw [hfind]; rfl
    · rw [htyI]; unfold writeSoaVal; dsimp only; rw [hfind]; rfl
  dsimp only
  rw [hru, hrv, hsubEq, haddEq, hwriteEq m u zSub]
  obtain ⟨m1, hw1, hb1, hoth1, hat1⟩ := write_elem_u32_sum32 c m u (zSub.emod 4294967296).toNat h4 hu hb
  rw [hw1, Option.getD_some, hwriteEq m1 v zAdd]
  obtain ⟨m2, hw2, hb2, hoth2, hat2⟩ := write_elem_u32_sum32 c m1 v (zAdd.emod 4294967296).toNat h4 hv hb1
  rw [hw2, Option.getD_some]
  refine ⟨hb2, ?_⟩
  -- Compute colSum32 c m1 from colSum32 c m, then colSum32 c m2 from colSum32 c m1!
  let d := (amt.emod 4294967296).toNat
  let negD := 4294967296 - d
  have hsum1 : colSum32 c m1 = (negD + colSum32 c m) % 4294967296 := by
    unfold colSum32
    apply foldl_sum32_point_delta (List.range c.card) (readColWord32 c m) (readColWord32 c m1) u negD
      (List.nodup_range) (List.mem_range.mpr hu)
      (fun i hi hne' => hoth1 i (List.mem_range.mp hi) hne')
    · rw [hat1, hsubMod, hzuMod, Nat.mod_mod, Nat.mod_mod]
  have hsum2 : colSum32 c m2 = (d + colSum32 c m1) % 4294967296 := by
    unfold colSum32
    apply foldl_sum32_point_delta (List.range c.card) (readColWord32 c m1) (readColWord32 c m2) v d
      (List.nodup_range) (List.mem_range.mpr hv)
      (fun i hi hne' => hoth2 i (List.mem_range.mp hi) hne')
    · rw [hat2, haddMod, hzvMod, hoth1 v hv (Ne.symm hne), Nat.mod_mod, Nat.mod_mod]
  rw [hsum2, hsum1]
  have hdLe : d < 4294967296 := by
    have h0 : 0 ≤ amt.emod 4294967296 := Int.emod_nonneg amt (by decide)
    have h1 : amt.emod 4294967296 < 4294967296 := Int.emod_lt_of_pos amt (by decide)
    omega
  have hsumLt : colSum32 c m < 4294967296 := by
    unfold colSum32
    have hlt : ∀ (xs : List Nat) (acc : Nat), acc < 4294967296 →
        xs.foldl (fun a i => (a + readColWord32 c m i) % 4294967296) acc < 4294967296 := by
      intro xs
      induction xs with
      | nil => intro acc h; exact h
      | cons _ tl ih => intro acc _; exact ih _ (Nat.mod_lt _ (by decide))
    exact hlt (List.range c.card) 0 (by decide)
  have hcancel : (d + (negD + colSum32 c m) % 4294967296) % 4294967296 = colSum32 c m % 4294967296 := by
    rw [Nat.add_mod, Nat.mod_mod, ← Nat.add_mod]
    have hadd : d + (negD + colSum32 c m) = colSum32 c m + 4294967296 * 1 := by omega
    rw [hadd, Nat.add_mul_mod_self_left]
  rw [hcancel, Nat.mod_eq_of_lt hsumLt]

private theorem evalParStmt_parEdgeFlux_eq (f' : Nat) (p : ParProg) (tick : Nat) (mp m : Mem)
    (topo : Topology) (fld : ColRef) (amt : PureKernel) :
    (evalParStmt (f' + 1) p tick mp m (.parEdgeFlux topo fld amt)).2 =
    ((edgeList topo.space topo.radius topo.boundary).foldl (fun (cm, ei) (u, v) =>
      let activeOk := match p.layout.pools.find? (fun pd => pd.poolName == fld.dom) with
        | some pd => readBitset p.layout cm pd.activeMaskCol u && readBitset p.layout cm pd.activeMaskCol v
        | none => true
      if activeOk then
        let va := evalPureKernel 1022 p mp cm u v ei amt
        (stepEdgeFluxMem p.types p.layout fld cm u v va, ei + 1)
      else (cm, ei + 1)) (m, 0)).1 := rfl

private theorem evalParStmt_clockGate_eq (f' : Nat) (p : ParProg) (tick : Nat) (mp m : Mem)
    (clk : ClockCond) (body : List ParStmt) :
    evalParStmt (f' + 1) p tick mp m (.clockGate clk body) =
    if evalClockCond p m tick clk then
      body.foldl (fun (a, b) st => evalParStmt f' p tick a b st) (mp, m)
    else (mp, m) := rfl

private theorem evalParStmt_parSpeculate_eq (f' : Nat) (p : ParProg) (tick : Nat) (mp m : Mem)
    (fst : ParStmt) (chk : PureKernel) (els : ParStmt) (eps : Nat) :
    evalParStmt (f' + 1) p tick mp m (.parSpeculate fst chk els eps) =
    let syn := (evalPureKernel 256 p mp m 0 0 0 chk).asInt
    if syn.natAbs ≤ eps then evalParStmt f' p tick mp m fst
    else evalParStmt f' p tick mp m els := rfl

/-- Check the actual byte interval touched by a dense word operation.
    Different field names alone do not establish separation. -/
private def separateWords (lay : SoaLayout) (c : SoaColumn) (fld : ColRef) (n : Nat) : Bool :=
  match lay.findCol fld.colPrefix with
  | none => false
  | some d =>
    decide (fld.ty = .i32 ∨ fld.ty = .u32) && d.elemBytes == 4 && decide (n ≤ d.card) &&
      decide (d.off + n * 4 ≤ c.off ∨ c.off + c.card * 4 ≤ d.off)

private theorem independentWrite (p : ParProg) (c : SoaColumn) (fld : ColRef) (n : Nat)
    (h4 : c.elemBytes = 4) (sep : separateWords p.layout c fld n = true)
    (m : Mem) (i : Nat) (hi : i < n) (v : DeclVal)
    (hb : c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length) :
    let next := writeSoaVal 16 p.types p.layout m fld.colPrefix fld.ty i v
    c.off + c.card * 4 ≤ (byteList (getSeg next c.seg)).length ∧ colSum32 c next = colSum32 c m := by
  unfold separateWords at sep
  split at sep <;> try contradiction
  rename_i d hd
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at sep
  obtain ⟨⟨⟨ht, h4d⟩, _⟩, hs⟩ := sep
  have disj (j : Nat) (hj : j < c.card) : (d.elemSpan i).disjoint (c.elemSpan j) = true := by
    apply ByteSpan.disjoint_of_range
    simp only [SoaColumn.elemSpan, h4, h4d]
    omega
  have hw : writeSoaVal 16 p.types p.layout m fld.colPrefix fld.ty i v =
      (m.writeSpan (d.elemSpan i) (encodeLeafVal fld.ty v)).getD m := by
    rcases ht with ht | ht <;> rw [ht] <;> unfold writeSoaVal <;> dsimp only <;> rw [hd] <;> rfl
  rw [hw]
  cases eq : m.writeSpan (d.elemSpan i) (encodeLeafVal fld.ty v) with
  | none => exact ⟨hb, rfl⟩
  | some next => exact ⟨writeSpan_preserves_inBounds c m next _ _ eq hb,
                         writeSpan_disjoint_preserves_colSum32 c m next _ _ eq disj⟩

/-- Structural check: `st` either leaves `c` completely untouched (strictly disjoint byte spans
    or `.snapshot [] []`), OR modifies `c` STRICTLY via conserved `.parEdgeFlux` with
    in-bounds non-self-loop edges and matching scalar writes! -/
def parStmtConservesColFuel (lay : SoaLayout) (c : SoaColumn) : Nat → ParStmt → Bool
  | 0, _ => false
  | _ + 1, .parEdgeFlux topo fld _ =>
      if fld.colPrefix == c.colName then
        (match fld.ty with | .u32 | .i32 => true | _ => false) &&
        (edgeList topo.space topo.radius topo.boundary).all (fun (u, v) =>
          u != v && decide (u < c.card) && decide (v < c.card))
      else separateWords lay c fld (spaceCard topo.space) &&
        (edgeList topo.space topo.radius topo.boundary).all (fun (u,v) =>
          decide (u < spaceCard topo.space ∧ v < spaceCard topo.space))
  | _ + 1, .parShear dom none dst _ _ => separateWords lay c dst (spaceCard dom)
  | _ + 1, .snapshot scs dcs => scs.isEmpty && dcs.isEmpty
  | f + 1, .clockGate _ body => body.all (parStmtConservesColFuel lay c f)
  | f + 1, .parSpeculate fst _ els _ =>
      parStmtConservesColFuel lay c f fst && parStmtConservesColFuel lay c f els
  | _ + 1, _ => false

def parStmtConservesCol (lay : SoaLayout) (c : SoaColumn) (st : ParStmt) : Bool :=
  parStmtConservesColFuel lay c 64 st

/-- With scalar operands on the left, both writes use precisely the
    same integer projection of the computed transfer, including edgeExpr. -/
private theorem edgeAmount (types : List TypeDecl) (lay : SoaLayout) (c : SoaColumn)
    (fld : ColRef) (m : Mem) (u v : Nat) (va : DeclVal)
    (hfind : lay.findCol fld.colPrefix = some c) (hty : fld.ty = .u32 ∨ fld.ty = .i32) :
    stepEdgeFluxMem types lay fld m u v va =
      stepEdgeFluxMem types lay fld m u v (.intV va.asInt) := by
  have read (i : Nat) : ∃ z, readSoaVal 16 types lay m fld.colPrefix fld.ty i = .intV z := by
    rcases hty with ht | ht <;> rw [ht] <;> unfold readSoaVal <;> dsimp only <;>
      rw [hfind] <;> dsimp only <;> cases m.readSpan (c.elemSpan i) <;> exact ⟨_, rfl⟩
  obtain ⟨_, hu⟩ := read u
  obtain ⟨_, hv⟩ := read v
  unfold stepEdgeFluxMem
  rw [hu, hv]
  rfl

/-- **Theorem (`evalParStmt_conserves_colSum32`)**:
    Every `ParStmt` passing `parStmtConservesColFuel` preserves `colSum32 c m` and segment bounds
    under the REAL `evalParStmt` interpreter! -/
theorem evalParStmt_conserves_colSum32 (p : ParProg) (c : SoaColumn)
    (hfind : p.layout.findCol c.colName = some c)
    (h4 : c.elemBytes = 4) :
    ∀ (f k tick : Nat) (st : ParStmt) (mp m : Mem),
      parStmtConservesColFuel p.layout c k st = true →
      c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length →
      let m' := (evalParStmt f p tick mp m st).2
      c.off + c.card * 4 ≤ (byteList (getSeg m' c.seg)).length ∧
      colSum32 c m' = colSum32 c m := by
  intro f
  induction f with
  | zero =>
      intro _ _ _ _ m _ hb; exact ⟨hb, rfl⟩
  | succ f' ihf =>
      intro k tick st mp m hcons hb
      cases k with
      | zero => simp [parStmtConservesColFuel] at hcons
      | succ k' =>
          cases st with
          | parEdgeFlux topo fld amt =>
              unfold parStmtConservesColFuel at hcons
              suffices edge : ∃ allowed : Nat → Nat → Prop,
                  (∀ e ∈ edgeList topo.space topo.radius topo.boundary, allowed e.1 e.2) ∧
                  (∀ acc u v va, allowed u v →
                    c.off + c.card * 4 ≤ (byteList (getSeg acc c.seg)).length →
                    let next := stepEdgeFluxMem p.types p.layout fld acc u v va
                    c.off + c.card * 4 ≤ (byteList (getSeg next c.seg)).length ∧
                    colSum32 c next = colSum32 c acc) by
                obtain ⟨allowed, hedges, preserve⟩ := edge
                dsimp only
                rw [evalParStmt_parEdgeFlux_eq]
                have hedFold : ∀ (es : List (Nat × Nat)) (acc : Mem) (eIdx : Nat),
                    (∀ e ∈ es, allowed e.1 e.2) →
                    c.off + c.card * 4 ≤ (byteList (getSeg acc c.seg)).length →
                    let r := es.foldl (fun (cm, ei) (u, v) =>
                      let activeOk := match p.layout.pools.find? (fun pd => pd.poolName == fld.dom) with
                        | some pd => readBitset p.layout cm pd.activeMaskCol u && readBitset p.layout cm pd.activeMaskCol v
                        | none => true
                      if activeOk then
                        let va := evalPureKernel 1022 p mp cm u v ei amt
                        (stepEdgeFluxMem p.types p.layout fld cm u v va, ei + 1)
                      else (cm, ei + 1)) (acc, eIdx)
                    c.off + c.card * 4 ≤ (byteList (getSeg r.1 c.seg)).length ∧
                    colSum32 c r.1 = colSum32 c acc := by
                  intro es
                  induction es with
                  | nil => intro acc _ _ hba; exact ⟨hba, rfl⟩
                  | cons e rest ihe =>
                      intro acc ei hall hba
                      rcases e with ⟨u, v⟩
                      simp only [List.foldl_cons]
                      have he := hall (u, v) (List.mem_cons_self ..)
                      have hrest : ∀ e' ∈ rest, allowed e'.1 e'.2 :=
                        fun e' hm => hall e' (List.mem_cons_of_mem _ hm)
                      by_cases hact : (match p.layout.pools.find? (fun pd => pd.poolName == fld.dom) with
                        | some pd => readBitset p.layout acc pd.activeMaskCol u && readBitset p.layout acc pd.activeMaskCol v
                        | none => true) = true
                      · simp only [hact, ↓reduceIte]
                        have hstep := preserve acc u v (evalPureKernel 1022 p mp acc u v ei amt) he hba
                        have hrec := ihe _ (ei + 1) hrest hstep.1
                        exact ⟨hrec.1, hrec.2.trans hstep.2⟩
                      · simp only [hact, Bool.false_eq_true, ↓reduceIte]
                        exact ihe acc (ei + 1) hrest hba
                exact hedFold (edgeList topo.space topo.radius topo.boundary) m 0 hedges hb
              split at hcons
              · rename_i hnm
                have hnmEq : fld.colPrefix = c.colName := beq_iff_eq.mp hnm
                simp only [Bool.and_eq_true, List.all_eq_true,
                  bne_iff_ne, decide_eq_true_eq] at hcons
                rcases hcons with ⟨htyB, hedges⟩
                have hty : fld.ty = .u32 ∨ fld.ty = .i32 := by
                  cases hf : fld.ty <;> rw [hf] at htyB <;> first | exact Or.inl rfl | exact Or.inr rfl | cases htyB
                have hfindFld : p.layout.findCol fld.colPrefix = some c := by rw [hnmEq]; exact hfind
                refine ⟨fun u v => (u ≠ v ∧ u < c.card) ∧ v < c.card, hedges, ?_⟩
                intro acc u v va he ha
                rw [edgeAmount p.types p.layout c fld acc u v va hfindFld hty]
                exact parEdgeFlux_single_mem_conserves_sum32 p.types p.layout c fld acc u v va.asInt
                  hfindFld hty h4 he.1.1 he.1.2 he.2 ha
              · simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hcons
                let n := spaceCard topo.space
                refine ⟨fun u v => u < n ∧ v < n, hcons.2, ?_⟩
                intro acc u v va he ha
                let a := readSoaVal 16 p.types p.layout acc fld.colPrefix fld.ty u
                let b := readSoaVal 16 p.types p.layout acc fld.colPrefix fld.ty v
                have hu := independentWrite p c fld n h4 hcons.1 acc u he.1 (evalBinOp .sub fld.ty a va) ha
                have hv := independentWrite p c fld n h4 hcons.1 _ v he.2 (evalBinOp .add fld.ty b va) hu.1
                exact ⟨hv.1, hv.2.trans hu.2⟩
          | parShear dom mask fld op rhs =>
              cases mask with
              | some _ => simp [parStmtConservesColFuel] at hcons
              | none =>
                let step := fun (acc : Mem) (i : Nat) =>
                  let old := readSoaVal 16 p.types p.layout acc fld.colPrefix fld.ty i
                  let v := evalPureKernel 1022 p mp acc i 0 i rhs
                  writeSoaVal 16 p.types p.layout acc fld.colPrefix fld.ty i (evalShearOp op fld.ty old v)
                have fold (is : List Nat) (hi : ∀ i ∈ is, i < spaceCard dom)
                    (acc : Mem) (ha : c.off + c.card * 4 ≤ (byteList (getSeg acc c.seg)).length) :
                    let next := is.foldl step acc
                    c.off + c.card * 4 ≤ (byteList (getSeg next c.seg)).length ∧
                    colSum32 c next = colSum32 c acc := by
                  induction is generalizing acc with
                  | nil => exact ⟨ha,rfl⟩
                  | cons i rest ih =>
                    have hs := independentWrite p c fld (spaceCard dom) h4 hcons acc i (hi i (List.mem_cons_self ..))
                      (evalShearOp op fld.ty (readSoaVal 16 p.types p.layout acc fld.colPrefix fld.ty i)
                        (evalPureKernel 1022 p mp acc i 0 i rhs)) ha
                    have hr := ih (fun j hj => hi j (List.mem_cons_of_mem _ hj)) (step acc i) hs.1
                    exact ⟨hr.1,hr.2.trans hs.2⟩
                exact fold (List.range (spaceCard dom)) (fun _ hi => List.mem_range.mp hi) m hb
          | snapshot scs dcs =>
              unfold parStmtConservesColFuel at hcons
              simp only [Bool.and_eq_true, List.isEmpty_iff] at hcons
              rcases hcons with ⟨rfl, rfl⟩
              exact ⟨hb, rfl⟩
          | clockGate clk body =>
              unfold parStmtConservesColFuel at hcons
              simp only [List.all_eq_true] at hcons
              have hbody : ∀ (bs : List ParStmt) (p0 c0 : Mem),
                  (∀ b ∈ bs, parStmtConservesColFuel p.layout c k' b = true) →
                  c.off + c.card * 4 ≤ (byteList (getSeg c0 c.seg)).length →
                  let r := bs.foldl (fun (a, b) st => evalParStmt f' p tick a b st) (p0, c0)
                  c.off + c.card * 4 ≤ (byteList (getSeg r.2 c.seg)).length ∧
                  colSum32 c r.2 = colSum32 c c0 := by
                intro bs
                induction bs with
                | nil => intro _ _ _ hbc; exact ⟨hbc, rfl⟩
                | cons b rest ihb =>
                    intro p0 c0 hall hbc
                    simp only [List.foldl_cons]
                    have h1 := ihf k' tick b p0 c0 (hall b (List.mem_cons_self ..)) hbc
                    have h2 := ihb (evalParStmt f' p tick p0 c0 b).1 (evalParStmt f' p tick p0 c0 b).2
                      (fun x hx => hall x (List.mem_cons_of_mem _ hx)) h1.1
                    exact ⟨h2.1, h2.2.trans h1.2⟩
              dsimp only
              rw [evalParStmt_clockGate_eq]
              split
              · exact hbody body mp m hcons hb
              · exact ⟨hb, rfl⟩
          | parSpeculate fst chk els eps =>
              unfold parStmtConservesColFuel at hcons
              simp only [Bool.and_eq_true] at hcons
              dsimp only
              rw [evalParStmt_parSpeculate_eq]
              dsimp only
              by_cases hsyn : (evalPureKernel 256 p mp m 0 0 0 chk).asInt.natAbs ≤ eps
              · simp only [hsyn, ↓reduceIte]
                exact ihf k' tick fst mp m hcons.1 hb
              · simp only [hsyn, ↓reduceIte]
                exact ihf k' tick els mp m hcons.2 hb
          | _ => simp [parStmtConservesColFuel] at hcons

private theorem evalParIR_one_step_conserves_colSum32 (p : ParProg) (c : SoaColumn) (fuel : Nat)
    (hfind : p.layout.findCol c.colName = some c)
    (h4 : c.elemBytes = 4)
    (hNotTick : c.seg ≠ .state ∨ 4 ≤ c.off)
    (hNoHolds : p.refreshHolds = false)
    (hStmts : ∀ st ∈ p.stmts, parStmtConservesCol p.layout c st = true)
    (m : Mem) (hb : c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length) :
    match evalParIR p m fuel with
    | some (m', _) =>
        c.off + c.card * 4 ≤ (byteList (getSeg m' c.seg)).length ∧
        colSum32 c m' = colSum32 c m
    | none => True := by
  unfold evalParIR
  dsimp only
  rw [hNoHolds]
  have hfold : ∀ (ss : List ParStmt) (p0 c0 : Mem) (tick : Nat),
      (∀ st ∈ ss, parStmtConservesCol p.layout c st = true) →
      c.off + c.card * 4 ≤ (byteList (getSeg c0 c.seg)).length →
      let r := ss.foldl (fun (a, b) st => evalParStmt fuel p tick a b st) (p0, c0)
      c.off + c.card * 4 ≤ (byteList (getSeg r.2 c.seg)).length ∧
      colSum32 c r.2 = colSum32 c c0 := by
    intro ss
    induction ss with
    | nil => intro _ _ _ _ hbc; exact ⟨hbc, rfl⟩
    | cons s rest ih =>
        intro p0 c0 tick hall hbc
        simp only [List.foldl_cons]
        have h1 := evalParStmt_conserves_colSum32 p c hfind h4 fuel 64 tick s p0 c0
          (hall s (List.mem_cons_self ..)) hbc
        have h2 := ih (evalParStmt fuel p tick p0 c0 s).1 (evalParStmt fuel p tick p0 c0 s).2
          tick (fun x hx => hall x (List.mem_cons_of_mem _ hx)) h1.1
        exact ⟨h2.1, h2.2.trans h1.2⟩
  have hmAfter := hfold p.stmts m m ((tickLens.read m).map BitVec.toNat |>.getD 0) hStmts hb
  have hfnEq : (fun (x : Mem × Mem) st =>
      evalParStmt fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) x.1 x.2 st) =
      (fun (a, b) st =>
        evalParStmt fuel p ((Option.map BitVec.toNat (tickLens.read m)).getD 0) a b st) := by
    funext ⟨a, b⟩ st; rfl
  simp only [Bool.false_eq_true, ↓reduceIte]
  rw [hfnEq]
  cases hadv : p.advanceTick with
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte]
      exact hmAfter
  | true =>
      simp only [↓reduceIte]
      have htickDisj : ∀ i < c.card, tickLens.span.disjoint (c.elemSpan i) = true := by
        intro i _
        rcases hNotTick with hseg | hoff
        · unfold ByteSpan.disjoint SoaColumn.elemSpan tickLens MemLens.u32Lens
          dsimp only
          simp [hseg.symm]
        · apply ByteSpan.disjoint_of_range
          left
          unfold SoaColumn.elemSpan tickLens MemLens.u32Lens; dsimp only; omega
      unfold MemLens.write
      cases hw : (p.stmts.foldl (fun (a, b) st => evalParStmt fuel p ((tickLens.read m).map BitVec.toNat |>.getD 0) a b st) (m, m)).2.writeSpan
          tickLens.span (tickLens.encode (BitVec.ofNat 32 (((tickLens.read m).map BitVec.toNat |>.getD 0) + 1))) with
      | none => exact hmAfter
      | some mNext =>
          exact ⟨writeSpan_preserves_inBounds c _ mNext _ _ hw hmAfter.1,
                 (writeSpan_disjoint_preserves_colSum32 c _ mNext _ _ hw htickDisj).trans hmAfter.2⟩

/-- **Theorem (`evalParIR_conserves_colSum32_all_ticks`)**:
    For ANY `ParProg` whose statements satisfy `parStmtConservesCol`, with `c.seg ≠ .state ∨ 4 ≤ c.off`
    (disjoint from the 4-byte tick counter) and `p.refreshHolds = false`, executing `evalParIRSteps p m t`
    for **ANY number of ticks `t : Nat`** preserves `colSum32 c` **BIT-EXACTLY modulo `2^32`**! -/
theorem evalParIR_conserves_colSum32_all_ticks (p : ParProg) (c : SoaColumn)
    (hfind : p.layout.findCol c.colName = some c)
    (h4 : c.elemBytes = 4)
    (hNotTick : c.seg ≠ .state ∨ 4 ≤ c.off)
    (hNoHolds : p.refreshHolds = false)
    (hStmts : ∀ st ∈ p.stmts, parStmtConservesCol p.layout c st = true) :
    ∀ (t : Nat) (m : Mem),
      c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length →
      colSum32 c (evalParIRSteps p m t) = colSum32 c m := by
  intro t
  induction t with
  | zero => intro m _; rfl
  | succ t' ih =>
      intro m hb
      unfold evalParIRSteps
      have h1 := evalParIR_one_step_conserves_colSum32 p c 1024 hfind h4 hNotTick hNoHolds hStmts m hb
      cases hev : evalParIR p m with
      | none => rfl
      | some res =>
          rw [hev] at h1
          exact (ih res.1 h1.1).trans h1.2

/-! ## 2. Exact Integer `FarkasInductiveCert` (Zero Dropped Columns!) & `SosLyapunovCert` (`LDLT`) -/

/-- Exact padded dot product `∑_{j=0}^{len-1} a[j] * b[j]` (treating out-of-range entries as `0`). -/
def dotIntN (n : Nat) (a b : List Int) : Int :=
  (List.range n).foldl (fun acc j => acc + a.getD j 0 * b.getD j 0) 0

/-- Exact dot product of two integer lists up to `a.length`. -/
def dotIntPad (a b : List Int) : Int :=
  dotIntN a.length a b

/-- Exact dot product (legacy alias for SOS rows of exact dimension `dim`). -/
def dotInt (a b : List Int) : Int :=
  (List.zipWith (· * ·) a b).foldl (· + ·) 0

/-- Maximum column dimension across `targetCoeffs` and ALL `premiseRows` (prevents dropped columns!). -/
def farkasMaxDim (premiseRows : List (List Int × Int)) (targetCoeffs : List Int) : Nat :=
  premiseRows.foldl (fun mx (row, _) => max mx row.length) targetCoeffs.length

/-- Exact Farkas linear-programming inductive certificate:
    non-negative multipliers `lambdas ≥ 0` combining premise inequalities `A_i · x ≥ rhs_i`
    to prove target linear law `targetCoeffs · x ≥ targetRhs` across ALL `0..maxDim-1` columns! -/
structure ParFarkasCert where
  targetCols : List String := []
  lambdas : List Int
  premiseRows : List (List Int × Int)
  targetCoeffs : List Int
  targetRhs : Int
  deriving DecidableEq, Repr, Inhabited

def checkParFarkasCert (c : ParFarkasCert) : Bool :=
  (c.lambdas.length == c.premiseRows.length) &&
  c.lambdas.all (fun l => decide (0 ≤ l)) &&
  let combRhs : Int :=
    (List.zip c.lambdas c.premiseRows).foldl (fun acc (l, (_, r)) => acc + l * r) 0
  let dim := farkasMaxDim c.premiseRows c.targetCoeffs
  let coeffsOk := (List.range dim).all fun j =>
    let lhsJ := (List.zip c.lambdas c.premiseRows).foldl
      (fun acc (l, (row, _)) => acc + l * (row.getD j 0)) 0
    lhsJ == c.targetCoeffs.getD j 0
  coeffsOk && decide (c.targetRhs ≤ combRhs)

private theorem dotIntN_mono (a b : List Int) (n m : Nat) (hle : n ≤ m) (hsz : a.length ≤ n) :
    dotIntN m a b = dotIntN n a b := by
  have hstep : ∀ k : Nat, dotIntN (n + k) a b = dotIntN n a b := by
    intro k
    induction k with
    | zero => rfl
    | succ k' ih =>
        unfold dotIntN
        rw [← Nat.add_assoc, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
        have hout : a.getD (n + k') 0 = 0 := by
          unfold List.getD
          have hnone : a[n + k']? = none := List.getElem?_eq_none (by omega)
          rw [hnone]; rfl
        rw [hout, Int.zero_mul, Int.add_zero]
        exact ih
  have hmk : m = n + (m - n) := by omega
  rw [hmk]
  exact hstep (m - n)

private theorem farkasMaxDim_ge_target (rows : List (List Int × Int)) (t : List Int) :
    t.length ≤ farkasMaxDim rows t := by
  unfold farkasMaxDim
  have hgen : ∀ (rs : List (List Int × Int)) (init : Nat),
      init ≤ rs.foldl (fun mx (row, _) => max mx row.length) init := by
    intro rs
    induction rs with
    | nil => intro init; exact Nat.le_refl _
    | cons r rest ih =>
        intro init
        simp only [List.foldl_cons]
        exact Nat.le_trans (Nat.le_max_left init r.1.length) (ih _)
  exact hgen rows t.length

private theorem farkasMaxDim_ge_row (rows : List (List Int × Int)) (t : List Int) :
    ∀ pr ∈ rows, pr.1.length ≤ farkasMaxDim rows t := by
  unfold farkasMaxDim
  have hgen : ∀ (rs : List (List Int × Int)) (init : Nat),
      ∀ pr ∈ rs, pr.1.length ≤ rs.foldl (fun mx (row, _) => max mx row.length) init := by
    intro rs
    induction rs with
    | nil => intro _ _ hm; cases hm
    | cons r rest ih =>
        intro init pr hm
        simp only [List.foldl_cons]
        rcases List.mem_cons.mp hm with rfl | htl
        · have hge : ∀ (xs : List (List Int × Int)) (acc : Nat),
              acc ≤ xs.foldl (fun mx (row, _) => max mx row.length) acc := by
            intro xs
            induction xs with
            | nil => intro acc; exact Nat.le_refl _
            | cons x xt ihx =>
                intro acc; simp only [List.foldl_cons]
                exact Nat.le_trans (Nat.le_max_left _ _) (ihx _)
          exact Nat.le_trans (Nat.le_max_right init pr.1.length) (hge rest _)
        · exact ih _ pr htl
  exact hgen rows t.length

private theorem foldl_int_add_shift {α : Type} (xs : List α) (f : α → Int) (init : Int) :
    xs.foldl (fun acc a => acc + f a) init = init + xs.foldl (fun acc a => acc + f a) 0 := by
  induction xs generalizing init with
  | nil => simp
  | cons x rest ih =>
      simp only [List.foldl_cons, Int.zero_add]
      rw [ih (init + f x), ih (f x), Int.add_assoc]

private theorem dotIntN_linear_comb (dim : Nat) (x : List Int) :
    ∀ (ps : List (Int × (List Int × Int))),
      ps.foldl (fun acc (l, (row, _)) => acc + l * dotIntN dim row x) 0 =
      (List.range dim).foldl (fun acc j =>
        acc + (ps.foldl (fun a (l, (row, _)) => a + l * row.getD j 0) 0) * x.getD j 0) 0 := by
  induction dim with
  | zero =>
      intro ps
      simp only [dotIntN, List.range_zero, List.foldl_nil]
      have hfold0 : ∀ (qs : List (Int × (List Int × Int))) (a : Int),
          qs.foldl (fun acc (l, _) => acc + l * 0) a = a := by
        intro qs
        induction qs with
        | nil => intro a; rfl
        | cons q rest ihq =>
            intro a
            rw [List.foldl_cons]
            dsimp only
            rw [Int.mul_zero, Int.add_zero]
            exact ihq a
      exact hfold0 ps 0
  | succ d ih =>
      intro ps
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      rw [← ih ps]
      have hsplit : ∀ (qs : List (Int × (List Int × Int))),
          qs.foldl (fun acc (l, (row, _)) => acc + l * dotIntN (d + 1) row x) 0 =
          qs.foldl (fun acc (l, (row, _)) => acc + l * dotIntN d row x) 0 +
          (qs.foldl (fun a (l, (row, _)) => a + l * row.getD d 0) 0) * x.getD d 0 := by
        intro qs
        induction qs with
        | nil => simp
        | cons q rest ihq =>
            rcases q with ⟨l, row, r⟩
            simp only [List.foldl_cons, Int.zero_add]
            have hstep : dotIntN (d + 1) row x = dotIntN d row x + row.getD d 0 * x.getD d 0 := by
              unfold dotIntN
              rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
            have hfn1 : (fun acc (p : Int × (List Int × Int)) => acc + p.1 * dotIntN (d + 1) p.2.1 x) =
                (fun acc (l, (row, _)) => acc + l * dotIntN (d + 1) row x) := by funext _ ⟨_, _, _⟩; rfl
            have hfn2 : (fun acc (p : Int × (List Int × Int)) => acc + p.1 * dotIntN d p.2.1 x) =
                (fun acc (l, (row, _)) => acc + l * dotIntN d row x) := by funext _ ⟨_, _, _⟩; rfl
            have hfn3 : (fun acc (p : Int × (List Int × Int)) => acc + p.1 * p.2.1.getD d 0) =
                (fun a (l, (row, _)) => a + l * row.getD d 0) := by funext _ ⟨_, _, _⟩; rfl
            rw [← hfn1, ← hfn2, ← hfn3] at ihq ⊢
            rw [foldl_int_add_shift rest (fun p => p.1 * dotIntN (d + 1) p.2.1 x) (l * dotIntN (d + 1) row x),
                foldl_int_add_shift rest (fun p => p.1 * dotIntN d p.2.1 x) (l * dotIntN d row x),
                foldl_int_add_shift rest (fun p => p.1 * p.2.1.getD d 0) (l * row.getD d 0),
                ihq, hstep, Int.mul_add, Int.add_mul, Int.mul_assoc]
            omega
      exact hsplit ps

/-- **Theorem (`parFarkas_cert_sound`)**:
    For EVERY certified `ParFarkasCert` `fk` (`checkParFarkasCert fk = true`) and EVERY integer
    state vector `x : List Int`, whenever ALL premise linear inequalities `row · x ≥ rhs` hold,
    the EXACT target inequality **`fk.targetRhs ≤ dotIntPad fk.targetCoeffs x`** holds! -/
theorem parFarkas_cert_sound (fk : ParFarkasCert) (x : List Int)
    (hc : checkParFarkasCert fk = true)
    (hPrem : ∀ pr ∈ fk.premiseRows, pr.2 ≤ dotIntPad pr.1 x) :
    fk.targetRhs ≤ dotIntPad fk.targetCoeffs x := by
  unfold checkParFarkasCert at hc
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at hc
  have hLamNN : ∀ l ∈ fk.lambdas, 0 ≤ l := hc.1.2
  have hCoeffs : ∀ j ∈ List.range (farkasMaxDim fk.premiseRows fk.targetCoeffs),
      (List.zip fk.lambdas fk.premiseRows).foldl (fun acc (l, (row, _)) => acc + l * row.getD j 0) 0 =
      fk.targetCoeffs.getD j 0 := hc.2.1
  have hRhs : fk.targetRhs ≤
      (List.zip fk.lambdas fk.premiseRows).foldl (fun acc (l, (_, r)) => acc + l * r) 0 := hc.2.2
  let dim := farkasMaxDim fk.premiseRows fk.targetCoeffs
  have hTgtEq : dotIntPad fk.targetCoeffs x = dotIntN dim fk.targetCoeffs x :=
    (dotIntN_mono fk.targetCoeffs x fk.targetCoeffs.length dim (farkasMaxDim_ge_target _ _) (Nat.le_refl _)).symm
  rw [hTgtEq]
  have hDotEq : dotIntN dim fk.targetCoeffs x =
      (List.zip fk.lambdas fk.premiseRows).foldl (fun acc (l, (row, _)) => acc + l * dotIntN dim row x) 0 := by
    rw [dotIntN_linear_comb dim x (List.zip fk.lambdas fk.premiseRows)]
    unfold dotIntN
    have hfoldEq : ∀ (js : List Nat) (acc : Int),
        (∀ j ∈ js, j < dim) →
        js.foldl (fun a j => a + fk.targetCoeffs.getD j 0 * x.getD j 0) acc =
        js.foldl (fun a j => a + ((List.zip fk.lambdas fk.premiseRows).foldl
          (fun s (l, (row, _)) => s + l * row.getD j 0) 0) * x.getD j 0) acc := by
      intro js
      induction js with
      | nil => intro acc _; rfl
      | cons j rest ih =>
          intro acc hj
          simp only [List.foldl_cons]
          have hcj := hCoeffs j (List.mem_range.mpr (hj j (List.mem_cons_self ..)))
          rw [hcj]
          exact ih _ (fun k hk => hj k (List.mem_cons_of_mem _ hk))
    exact hfoldEq (List.range dim) 0 (fun j hj => List.mem_range.mp hj)
  rw [hDotEq]
  have hMono : ∀ (ps : List (Int × (List Int × Int))) (init1 init2 : Int),
      init1 ≤ init2 →
      (∀ p ∈ ps, 0 ≤ p.1 ∧ p.2.2 ≤ dotIntN dim p.2.1 x) →
      ps.foldl (fun acc (l, (_, r)) => acc + l * r) init1 ≤
      ps.foldl (fun acc (l, (row, _)) => acc + l * dotIntN dim row x) init2 := by
    intro ps
    induction ps with
    | nil => intro i1 i2 h _; exact h
    | cons p rest ih =>
        intro i1 i2 hle hall
        rcases p with ⟨l, row, r⟩
        simp only [List.foldl_cons]
        have hp := hall (l, (row, r)) (List.mem_cons_self ..)
        dsimp only at hp
        have hmul : l * r ≤ l * dotIntN dim row x := by
          have hdiff : 0 ≤ l * (dotIntN dim row x - r) := Int.mul_nonneg hp.1 (by omega)
          rw [Int.mul_sub] at hdiff
          omega
        exact ih _ _ (by omega) (fun q hq => hall q (List.mem_cons_of_mem _ hq))
  have hCombLe : (List.zip fk.lambdas fk.premiseRows).foldl (fun acc (l, (_, r)) => acc + l * r) 0 ≤
      (List.zip fk.lambdas fk.premiseRows).foldl (fun acc (l, (row, _)) => acc + l * dotIntN dim row x) 0 := by
    apply hMono _ 0 0 (Int.le_refl 0)
    intro p hp
    have hmem := List.of_mem_zip hp
    refine ⟨hLamNN p.1 hmem.1, ?_⟩
    have hrowEq : dotIntPad p.2.1 x = dotIntN dim p.2.1 x :=
      (dotIntN_mono p.2.1 x p.2.1.length dim (farkasMaxDim_ge_row _ _ p.2 hmem.2) (Nat.le_refl _)).symm
    rw [← hrowEq]
    exact hPrem p.2 hmem.2
  have hfnRhs : (fun acc (p : Int × (List Int × Int)) => acc + p.1 * p.2.2) =
      (fun acc (l, (_, r)) => acc + l * r) := by funext _ ⟨_, _, _⟩; rfl
  rw [← hfnRhs] at hRhs hCombLe
  omega

/-- Exact non-negativity of weighted linear combination of non-negative premises (`Farkas` helper). -/
theorem parFarkas_linear_comb_nonneg
    (pairs : List (Int × Int))
    (hLam : ∀ p ∈ pairs, 0 ≤ p.1)
    (hPrem : ∀ p ∈ pairs, 0 ≤ p.2) :
    0 ≤ pairs.foldl (fun acc p => acc + p.1 * p.2) 0 := by
  have hgen : ∀ (ps : List (Int × Int)) (init : Int),
      0 ≤ init → (∀ p ∈ ps, 0 ≤ p.1) → (∀ p ∈ ps, 0 ≤ p.2) →
      0 ≤ ps.foldl (fun acc p => acc + p.1 * p.2) init := by
    intro ps
    induction ps with
    | nil => intro init h0 _ _; exact h0
    | cons p rest ih =>
        intro init h0 hl hp
        simp only [List.foldl_cons]
        apply ih
        · have h1 := hl p (List.mem_cons_self ..)
          have h2 := hp p (List.mem_cons_self ..)
          have hmul : 0 ≤ p.1 * p.2 := Int.mul_nonneg h1 h2
          omega
        · intro q hq; exact hl q (List.mem_cons_of_mem _ hq)
        · intro q hq; exact hp q (List.mem_cons_of_mem _ hq)
  exact hgen pairs 0 (Int.le_refl 0) hLam hPrem

/-- Check that `L` is strictly `dim × dim` unit-lower-triangular (`L[i][i] = 1`, `L[i][j] = 0` for `j > i`). -/
def isUnitLowerTri (dim : Nat) (L : List (List Int)) : Bool :=
  (L.length == dim) &&
  (List.range dim).all fun i =>
    match L[i]? with
    | none => false
    | some row =>
        (row.length == dim) &&
        (row.getD i 0 == 1) &&
        (List.range dim).all fun j =>
          if j > i then row.getD j 0 == 0 else true

/-- Exact integer `LDLT` Sum-of-Squares Lyapunov PSD + decrease certificate:
    - `Q = L · diag(D) · Lᵀ ≽ 0` (`D_i ≥ 0`, unit-lower-triangular `L`) certifies `V(x) ≥ 0`;
    - `ΔQ = L_d · diag(D_d) · L_dᵀ ≽ 0` (`diffDiagD ≥ 0`, unit-lower-triangular `diffLowerL`)
      certifies Lyapunov decrease `V(x) - V(x') = xᵀ ΔQ x ≥ 0`! -/
structure ParSosLyapunovCert where
  targetCols : List String := []
  dim : Nat
  diagD : List Int
  lowerL : List (List Int)
  diffDiagD : List Int := []
  diffLowerL : List (List Int) := []
  energyBound : Int
  deriving DecidableEq, Repr, Inhabited

def checkParSosLyapunovCert (c : ParSosLyapunovCert) : Bool :=
  decide (0 < c.dim) &&
  (c.diagD.length == c.dim) &&
  isUnitLowerTri c.dim c.lowerL &&
  c.diagD.all (fun d => decide (0 ≤ d)) &&
  (if c.diffDiagD.isEmpty && c.diffLowerL.isEmpty then true
   else (c.diffDiagD.length == c.dim) &&
        isUnitLowerTri c.dim c.diffLowerL &&
        c.diffDiagD.all (fun d => decide (0 ≤ d))) &&
  decide (0 ≤ c.energyBound)

/-- Evaluate exact SOS quadratic form `∑_i D_i · (Lᵀ x)_i²` on state vector `x`. -/
def evalSosQuadratic (c : ParSosLyapunovCert) (x : List Int) : Int :=
  (List.zip c.diagD c.lowerL).foldl (fun acc (di, rowL) =>
    let y := dotInt rowL x
    acc + di * (y * y)) 0

/-- Evaluate exact Lyapunov decrease form `ΔV(x) = ∑_i D_d[i] · (L_dᵀ x)_i²` on state vector `x`. -/
def evalSosDecrease (c : ParSosLyapunovCert) (x : List Int) : Int :=
  (List.zip c.diffDiagD c.diffLowerL).foldl (fun acc (di, rowL) =>
    let y := dotInt rowL x
    acc + di * (y * y)) 0

private theorem sos_zip_nonneg (ds : List Int) (ls : List (List Int)) (x : List Int)
    (hD : ∀ d ∈ ds, 0 ≤ d) :
    0 ≤ (List.zip ds ls).foldl (fun acc (di, rowL) =>
      let y := dotInt rowL x
      acc + di * (y * y)) 0 := by
  have hgen : ∀ (ps : List (Int × List Int)) (init : Int),
      0 ≤ init → (∀ p ∈ ps, 0 ≤ p.1) →
      0 ≤ ps.foldl (fun acc (di, rowL) => acc + di * (dotInt rowL x * dotInt rowL x)) init := by
    intro ps
    induction ps with
    | nil => intro init h0 _; exact h0
    | cons p rest ih =>
        intro init h0 hp
        simp only [List.foldl_cons]
        apply ih
        · have hd := hp p (List.mem_cons_self ..)
          have hsq : 0 ≤ dotInt p.2 x * dotInt p.2 x := by
            rcases Int.le_total 0 (dotInt p.2 x) with hpos | hneg
            · exact Int.mul_nonneg hpos hpos
            · exact Int.mul_nonneg_of_nonpos_of_nonpos hneg hneg
          have hmul : 0 ≤ p.1 * (dotInt p.2 x * dotInt p.2 x) := Int.mul_nonneg hd hsq
          omega
        · intro q hq; exact hp q (List.mem_cons_of_mem _ hq)
  apply hgen _ 0 (Int.le_refl 0)
  intro p hp
  exact hD p.1 (List.of_mem_zip hp).1

/-- **Theorem (`parSosLyapunov_nonneg`)**:
    For EVERY certified `ParSosLyapunovCert` (`D_i ≥ 0`, unit-lower-triangular `L`) and EVERY
    integer state vector `x`, BOTH `0 ≤ evalSosQuadratic c x` AND `0 ≤ evalSosDecrease c x`! -/
theorem parSosLyapunov_nonneg (c : ParSosLyapunovCert) (x : List Int)
    (h : checkParSosLyapunovCert c = true) :
    0 ≤ evalSosQuadratic c x ∧ 0 ≤ evalSosDecrease c x := by
  unfold checkParSosLyapunovCert at h
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  rcases h with ⟨⟨⟨⟨⟨_, _⟩, _⟩, hD⟩, hDiff⟩, _⟩
  refine ⟨sos_zip_nonneg c.diagD c.lowerL x hD, ?_⟩
  unfold evalSosDecrease
  split at hDiff
  · rename_i hemp
    simp only [List.isEmpty_iff] at hemp
    rw [hemp.1, hemp.2]; exact Int.le_refl 0
  · simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hDiff
    exact sos_zip_nonneg c.diffDiagD c.diffLowerL x hDiff.2

/-! ## 3. Unified `ParLawCert` Bound Directly to `p.prog.laws`, `p.layout`, and `evalParIRSteps` -/

/-- Compact certificate verifying conservation of `colPrefix` across ALL ticks of `ParProg`. -/
structure ParFluxConservationCert where
  colPrefix : String
  initialSum : Int
  deriving DecidableEq, Repr, Inhabited

/-- Unified `ParIR` inductive law certificate covering all three families. -/
inductive ParLawCert where
  | fluxConservation (cert : ParFluxConservationCert)
  | farkasInductive  (cert : ParFarkasCert)
  | sosLyapunov      (cert : ParSosLyapunovCert)
  deriving DecidableEq, Repr


private theorem sumFold (types : List TypeDecl) (lay : SoaLayout) (c : SoaColumn)
    (m : Mem) (name : String) (hf : lay.findCol name = some c)
    (xs : List Nat) (a : Nat) :
    (xs.map (readSoaVal 16 types lay m name .i32)).foldl (evalSoacOp .add .i32)
        (.intV (maskDeclInt .i32 a)) =
    .intV (maskDeclInt .i32 (Int.ofNat (xs.foldl (fun z i => (z + readColWord32 c m i) % 4294967296) a))) := by
  induction xs generalizing a with
  | nil => rfl
  | cons i xs ih =>
    have hread : ∃ z : Int, readSoaVal 16 types lay m name .i32 i = .intV z ∧
        (z.emod 4294967296).toNat = readColWord32 c m i := by
      unfold readSoaVal
      dsimp only
      rw [hf]
      dsimp only
      cases hr : m.readSpan (c.elemSpan i) with
      | none => exact ⟨0, rfl, by unfold readColWord32; rw [hr]; rfl⟩
      | some bs =>
        refine ⟨fromTwosComp .i32 (decodeLEBytes bs), rfl, ?_⟩
        unfold readColWord32
        rw [hr]
        exact fromTwosComp_mod32 .i32 (Or.inr rfl) (decodeLEBytes bs)
    obtain ⟨z, hr, hz⟩ := hread
    simp only [List.map_cons, List.foldl_cons, hr]
    rw [← ih]
    congr 1
    change DeclVal.intV (maskDeclInt .i32 (maskDeclInt .i32 a + z)) = _
    rw [← hz]
    have modEq : ∀ x : Int, x.emod 4294967296 = x % 4294967296 := fun _ => rfl
    simp only [maskDeclInt, modEq, show (2 ^ 32 : Int) = 4294967296 by decide,
      show (2 ^ 31 : Nat) = 2147483648 by decide]
    congr 1
    repeat' first | omega | split

private structure SumGoal where
  column : String
  domain : String
  expected : Nat

private def sumGoal? : TypedExpr → Option SumGoal
  | .binop _ .bool _ _ .eq
      (.soacReduce _ .i32 _ _ .add (.lit _ .i32 _ _ 0)
        (.forExpr _ .i32 _ _ v dom (.indexGet _ .i32 _ _ fld d (.var _ _ _ _ i))))
      (.lit _ .i32 _ _ n) =>
    if v == i && dom == d then some ⟨"field." ++ fld, dom, n⟩ else none
  | _ => none

private theorem readIndex (f : Nat) (ctx : EvalCtx) (m : Mem) (v fld dom : String)
    (sp ip : Span) (ck ik : ClockId) (sc isc : BlanketScope) (it : DeclTy) (i : Nat)
    (hp : ctx.inPrev = false) :
    evalTypedExpr (f+2) (ctx.pushLocal v (.intV i)) m
      (.indexGet sp .i32 ck sc fld dom (.var ip it ik isc v)) =
    (readSoaVal 16 ctx.types ctx.lay m ("field." ++ fld) .i32 i, m) := by
  have h : (ctx.pushLocal v (.intV i)).findLocal v = some (.intV i) := by
    simp [EvalCtx.findLocal, EvalCtx.pushLocal]
  have hv : evalTypedExpr (f+1) ((ctx.pushLocal v (.intV i)).childHold "i") m
      (.var ip it ik isc v) = (.intV i, m) := by
    rw [evalTypedExpr]
    dsimp only
    change (match (ctx.pushLocal v (.intV i)).findLocal v with
      | some x => (x,m)
      | none => _) = _
    rw [h]
  change (readSoaVal 16 ctx.types ctx.lay (if ctx.inPrev then ctx.mPrev else
    (evalTypedExpr (f+1) ((ctx.pushLocal v (.intV i)).childHold "i") m (.var ip it ik isc v)).2)
    ("field." ++ fld) .i32
    (evalTypedExpr (f+1) ((ctx.pushLocal v (.intV i)).childHold "i") m (.var ip it ik isc v)).1.asInt.natAbs,
    (evalTypedExpr (f+1) ((ctx.pushLocal v (.intV i)).childHold "i") m (.var ip it ik isc v)).2) = _
  rw [hv, hp]
  rfl

private theorem evalSumFor (ctx : EvalCtx) (m : Mem) (sp sp' ip : Span) (ck ck' ik : ClockId)
    (sc sc' isc : BlanketScope) (v dom fld : String) (it : DeclTy) (n : Nat)
    (hp : ctx.inPrev = false)
    (hn : domainCardOf ctx.prog.env dom = some n)
    (hs : ctx.lay.pools.find? (fun pd => pd.poolName == dom) = none) :
    evalTypedExpr 1022 ctx m (.forExpr sp .i32 ck sc v dom
      (.indexGet sp' .i32 ck' sc' fld dom (.var ip it ik isc v))) =
      (.arrayV ((List.range n).map (readSoaVal 16 ctx.types ctx.lay m ("field." ++ fld) .i32)),m) := by
  rw [evalTypedExpr]
  dsimp only
  rw [hs, hn]
  dsimp only
  have h (xs : List Nat) (acc : List DeclVal) :
      xs.foldl (fun (vs,cm) (i : Nat) =>
        let c := { (ctx.childHold "b").pushLocal v (.intV i) with
          loopFlatIdx := ctx.loopFlatIdx * max 1 n + i }
        let r := evalTypedExpr 1021 c cm (.indexGet sp' .i32 ck' sc' fld dom (.var ip it ik isc v))
        (r.1 :: vs,r.2)) (acc,m) =
      ((xs.map (readSoaVal 16 ctx.types ctx.lay m ("field." ++ fld) .i32)).reverse ++ acc,m) := by
    induction xs generalizing acc with
    | nil => rfl
    | cons i xs ih =>
      have hi := readIndex 1019 { ctx.childHold "b" with loopFlatIdx := ctx.loopFlatIdx * max 1 n + i }
        m v fld dom sp' ip ck' ik sc' isc it i hp
      simp only [List.foldl_cons, List.map_cons, List.reverse_cons, List.append_assoc, List.singleton_append]
      simp only [EvalCtx.pushLocal, show 1019 + 2 = 1021 by decide] at hi ⊢
      rw [hi]
      exact ih _
  have he := congrArg (fun r : List DeclVal × Mem => (DeclVal.arrayV r.1.reverse, r.2)) (h (List.range n) [])
  simp only [List.append_nil, List.reverse_reverse] at he
  exact he

private theorem evalSumGoal (ctx : EvalCtx) (m : Mem) (e : TypedExpr) (g : SumGoal)
    (c : SoaColumn) (hg : sumGoal? e = some g)
    (hf : ctx.lay.findCol g.column = some c)
    (hn : domainCardOf ctx.prog.env g.domain = some c.card)
    (hs : ctx.lay.pools.find? (fun pd => pd.poolName == g.domain) = none)
    (hp : ctx.inPrev = false)
    (he : colSum32 c m = g.expected) :
    (evalTypedExpr 1024 ctx m e).1.asBool = true := by
  unfold sumGoal? at hg
  split at hg <;> try contradiction
  split at hg <;> try contradiction
  rename_i h
  obtain ⟨rfl, rfl⟩ := Bool.and_eq_true_iff.mp h |>.imp beq_iff_eq.mp beq_iff_eq.mp
  injection hg with eq
  subst g
  dsimp only at hf hn hs he
  rw [evalTypedExpr]
  dsimp only
  rw [evalTypedExpr]
  dsimp only
  rw [evalTypedExpr]
  dsimp only
  have hi (c0 : EvalCtx) (s : Span) (k : ClockId) (b : BlanketScope) :
      evalTypedExpr 1022 c0 m (.lit s .i32 k b 0) = (.intV (maskDeclInt .i32 0), m) := rfl
  rw [hi]
  dsimp only
  rw [evalSumFor ((ctx.childHold "l").childHold "s") m _ _ _ _ _ _ _ _ _ _ _ _ _ _ hp hn hs]
  dsimp only
  erw [sumFold ctx.types ctx.lay c m _ hf (List.range c.card) 0]
  unfold colSum32 at he
  rw [he]
  change (_ == (_ : Int)) = true
  exact beq_self_eq_true _


/-- The goal comes from the declaration. Arithmetic evidence is useful only
    once its premises and conclusion are derived from the same program. -/
def checkParLawCert (p : ParProg) (lawName : String) : ParLawCert → Bool
  | .farkasInductive _ | .sosLyapunov _ => false
  | .fluxConservation fc =>
    match p.prog.laws.filter (·.name == lawName) with
    | [law] =>
      match sumGoal? law.expr with
      | some g =>
        match p.layout.findCol g.column with
        | some c =>
          let m := initDeclMem p.prog p.layout
          g.column == fc.colPrefix && (g.expected : Int) == fc.initialSum &&
          c.elemBytes == 4 && c.elemTy == .i32 && c.card > 0 &&
          (domainCardOf p.prog.env g.domain == some c.card) &&
          (p.layout.pools.find? (fun pd => pd.poolName == g.domain)).isNone &&
          (c.seg != .state || decide (4 ≤ c.off)) && !p.refreshHolds &&
          decide (c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length) &&
          colSum32 c m == g.expected && p.stmts.all (parStmtConservesCol p.layout c)
        | none => false
      | none => false
    | _ => false

def ParLawCertValid (p : ParProg) (lawName : String) : Prop :=
  ∃ law, p.prog.laws.filter (·.name == lawName) = [law] ∧
    ∀ (t : Nat) (types : List TypeDecl) (path : String),
      let m := evalParIRSteps p (initDeclMem p.prog p.layout) t
      (evalTypedExpr 1024 { prog := p.prog, lay := p.layout, types := types, mPrev := m,
                             holdPath := path } m law.expr).1.asBool = true

theorem parLawCert_sound (p : ParProg) (lawName : String) (cert : ParLawCert)
    (h : checkParLawCert p lawName cert = true) : ParLawCertValid p lawName := by
  cases cert with
  | fluxConservation fc =>
    rw [checkParLawCert] at h
    split at h <;> try contradiction
    rename_i law hl
    split at h <;> try contradiction
    rename_i g hg
    split at h <;> try contradiction
    rename_i c hf
    simp only [Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne, beq_iff_eq,
      decide_eq_true_eq, Bool.not_eq_true', Option.isNone_iff_eq_none, List.all_eq_true] at h
    obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨_, _⟩, h4⟩, _⟩, _⟩, hn⟩, hp⟩, ht⟩, hh⟩, hb⟩, hi⟩, hs⟩ := h
    have hself : p.layout.findCol c.colName = some c := by
      have en : c.colName = g.column := beq_iff_eq.mp
        (List.find?_some (p := fun (x : SoaColumn) => x.colName == g.column) hf)
      rw [en, hf]
    refine ⟨law, hl, ?_⟩
    intro t types path
    exact evalSumGoal _ _ _ _ _ hg hf hn hp rfl
      ((evalParIR_conserves_colSum32_all_ticks p c hself h4 ht hh hs t _ hb).trans hi)
  | _ => cases h

def proveSumLaw (p : ParProg) (law : TypedLawDecl) : Bool :=
  match sumGoal? law.expr with
  | none => false
  | some g => checkParLawCert p law.name (.fluxConservation ⟨g.column, g.expected⟩)

/-- A projection of a world trace onto one named column. The trace may
    interleave arbitrary disjoint writes with ordered, colliding transfers.
    Showing that *all* source transitions are in this relation is a separate
    obligation of the whole-world checker. -/
inductive TransferTrace (p : ParProg) (c : SoaColumn) (field : ColRef) : Mem → Prop where
  | start : TransferTrace p c field (initDeclMem p.prog p.layout)
  | transfer {m u v} (prior : TransferTrace p c field m)
      (distinct : u ≠ v) (hu : u < c.card) (hv : v < c.card) (amount : Int) :
      TransferTrace p c field (stepEdgeFluxMem p.types p.layout field m u v (.intV amount))
  | frame {m next sp bytes} (prior : TransferTrace p c field m)
      (write : m.writeSpan sp bytes = some next)
      (disjoint : ∀ i < c.card, sp.disjoint (c.elemSpan i) = true) :
      TransferTrace p c field next

private def declaresFlux (p : ParProg) (column dom : String) : Bool :=
  p.prog.dynamics.any fun d => d.body.any fun
    | .forEdge _ _ _ u v _ base _ body =>
      base == dom && u != v && body.any fun
        | .flux _ _ _ name a b domain .i32 _ =>
          "field." ++ name == column && domain == dom &&
            ((a == u && b == v) || (a == v && b == u))
        | _ => false
    | _ => false

/-- Bind the projection to an actual typed sum and require both a matching
    flux declaration and a changing unit transfer on its initial memory. -/
def checkTransferComponent (p : ParProg) (law : TypedLawDecl) : Bool :=
  match sumGoal? law.expr with
  | none => false
  | some g =>
    match p.layout.findCol g.column with
    | none => false
    | some c =>
      let m := initDeclMem p.prog p.layout
      let field : ColRef := ⟨g.column,.i32,g.domain,c.card,.world⟩
      declaresFlux p g.column g.domain && c.elemBytes == 4 && c.elemTy == .i32 &&
        decide (1 < c.card) && domainCardOf p.prog.env g.domain == some c.card &&
        (p.layout.pools.find? (fun pd => pd.poolName == g.domain)).isNone &&
        decide (c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length) &&
        colSum32 c m == g.expected &&
        readColWord32 c (stepEdgeFluxMem p.types p.layout field m 0 1 (.intV 1)) 0 != readColWord32 c m 0

theorem transferComponent_sound (p : ParProg) (law : TypedLawDecl)
    (accepted : checkTransferComponent p law = true) :
    ∃ (c : SoaColumn) (field : ColRef),
      declaresFlux p field.colPrefix field.dom = true ∧
      (∃ m, TransferTrace p c field m ∧
        readColWord32 c m 0 ≠ readColWord32 c (initDeclMem p.prog p.layout) 0) ∧
      ∀ m, TransferTrace p c field m → ∀ li, evalLawAt p.prog p.layout p.types m law li = true := by
  unfold checkTransferComponent at accepted
  split at accepted <;> try contradiction
  rename_i g hg
  split at accepted <;> try contradiction
  rename_i c hf
  simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Option.isNone_iff_eq_none,
    bne_iff_ne] at accepted
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨decl,h4⟩,_⟩,hc⟩,hn⟩,hp⟩,hb⟩,hi⟩,changed⟩ := accepted
  let field : ColRef := ⟨g.column,.i32,g.domain,c.card,.world⟩
  refine ⟨c,field,decl,⟨_,.transfer .start (show 0 ≠ 1 by decide) (by omega) hc 1,changed⟩,?_⟩
  intro m trace li
  have maintained : c.off + c.card*4 ≤ (byteList (getSeg m c.seg)).length ∧
      colSum32 c m = g.expected := by
    induction trace with
    | start => exact ⟨hb,hi⟩
    | transfer prior distinct hu hv amount ih =>
      have step := parEdgeFlux_single_mem_conserves_sum32 p.types p.layout c field
        _ _ _ amount hf (.inr rfl) h4 distinct hu hv ih.1
      exact ⟨step.1,step.2.trans ih.2⟩
    | frame prior write disjoint ih =>
      exact ⟨writeSpan_preserves_inBounds _ _ _ _ _ write ih.1,
        (writeSpan_disjoint_preserves_colSum32 _ _ _ _ _ write disjoint).trans ih.2⟩
  unfold evalLawAt
  exact evalSumGoal _ _ _ _ _ hg hf hn hp rfl maintained.2

instance : CertGoal (ParProg × String) where
  Valid goal := ParLawCertValid goal.1 goal.2

instance : CertChecker (ParProg × String) ParLawCert where
  check goal cert := checkParLawCert goal.1 goal.2 cert
  sound goal cert h := parLawCert_sound goal.1 goal.2 cert h

private def witnessLawTopo : Topology := { name := "E", space := .fin 4, radius := 1 }
private def witnessLawCol : ColRef := { colPrefix := "field.mass", ty := .i32, dom := "E", card := 4 }
private def witnessLawLay : SoaLayout :=
  { worldName := "LawTest",
    columns := [{ colName := "field.mass", seg := .state, elemTy := .i32, elemBytes := 4, card := 4, off := 64, bytes := 16 }],
    pools := [], channels := [], htables := [], coldBanks := [], holdSlots := [],
    usedStateBytes := 128, usedInputBytes := 0, usedTableBytes := 0, usedOutputBytes := 0,
    memLayout := MemoryLayout.defaultMicro }

private def witnessLawDecls : List TypedLawDecl :=
  [ { name := "conserve_mass", clk := .always, expr := .lit Span.empty .bool .always .world 1, span := Span.empty },
    { name := "lyap",          clk := .always, expr := .lit Span.empty .bool .always .world 1, span := Span.empty },
    { name := "farkas",        clk := .always, expr := .lit Span.empty .bool .always .world 1, span := Span.empty } ]

private def witnessLawRaw : TypedDeclProg :=
  { name := "LawTest", env := {}, raw := { name := "LawTest", items := [], span := Span.empty },
    steps := [], dynamics := [], laws := witnessLawDecls, probes := [], tests := [], span := Span.empty }

private def witnessLawGoodP : ParProg :=
  { worldName := "LawTest", prog := witnessLawRaw, types := [], layout := witnessLawLay,
    stmts := [.parEdgeFlux witnessLawTopo witnessLawCol (.constInt 1)],
    refreshHolds := false }

private def witnessLawBadP : ParProg :=
  { witnessLawGoodP with stmts := [.parShear (.fin 4) none witnessLawCol .addEq (.addConst 5 .i32)] }

/-- Valid standalone arithmetic never certifies a law by name alone. -/
theorem witness_parLawVerify_accept_and_reject :
    let fc := ParLawCert.fluxConservation { colPrefix := "field.mass", initialSum := 100 }
    let goodSos := ParLawCert.sosLyapunov
      { targetCols := ["field.mass"], dim := 2, diagD := [3, 5], lowerL := [[1, 0], [2, 1]],
        diffDiagD := [1, 2], diffLowerL := [[1, 0], [1, 1]], energyBound := 100 }
    let badSosNeg := ParLawCert.sosLyapunov
      { targetCols := ["field.mass"], dim := 2, diagD := [3, -1], lowerL := [[1, 0], [2, 1]], energyBound := 100 }
    let badSosTri := ParLawCert.sosLyapunov
      { targetCols := ["field.mass"], dim := 2, diagD := [3, 5], lowerL := [[1, 7], [2, 1]], energyBound := 100 }
    let goodFk := ParLawCert.farkasInductive
      { targetCols := ["field.mass"], lambdas := [2, 1],
        premiseRows := [([1, 0], 3), ([0, 1], 4)], targetCoeffs := [2, 1], targetRhs := 10 }
    let badFkDroppedCol := ParLawCert.farkasInductive
      { targetCols := ["field.mass"], lambdas := [1],
        premiseRows := [([1, 5], 3)], targetCoeffs := [1], targetRhs := 3 }
    checkParLawCert witnessLawGoodP "conserve_mass" fc = false ∧
    checkParLawCert witnessLawBadP "conserve_mass" fc = false ∧
    checkParLawCert witnessLawGoodP "lyap" goodSos = false ∧
    checkParLawCert witnessLawGoodP "farkas" goodFk = false ∧
    (match goodSos with | .sosLyapunov c => checkParSosLyapunovCert c | _ => false) = true ∧
    (match badSosNeg with | .sosLyapunov c => checkParSosLyapunovCert c | _ => true) = false ∧
    (match badSosTri with | .sosLyapunov c => checkParSosLyapunovCert c | _ => true) = false ∧
    (match goodFk with | .farkasInductive c => checkParFarkasCert c | _ => false) = true ∧
    (match badFkDroppedCol with | .farkasInductive c => checkParFarkasCert c | _ => true) = false := by decide

end WrelaVerify
