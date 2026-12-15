/- Positive mathematical inventories over actual signed source fields.
   A key names one physical word. Aliases are rejected before accounting. -/
import WrelaVerify.Projection

namespace WrelaVerify.Ledger
open WrelaCore WrelaLang FieldEffects Projection

abbrev Key := String × Nat
abbrev ceiling : Int := 2147483647

def location (lay : SoaLayout) (k : Key) : ByteSpan :=
  match lay.findCol ("field." ++ k.1) with
  | some c => c.elemSpan k.2
  | none => ⟨.state,0,0⟩

def amount (lay : SoaLayout) (m : Mem) (k : Key) : Int :=
  match m.readSpan (location lay k) with
  | some bs => fromTwosComp .i32 (decodeLEBytes bs)
  | none => 0

def deposit (lay : SoaLayout) (m : Mem) (k : Key) (n : Int) : Mem :=
  (m.writeSpan (location lay k) (encodeLeafVal .i32 (.intV n))).getD m

def total (lay : SoaLayout) (m : Mem) (ks : List Key) : Int :=
  (ks.map (amount lay m)).sum

def view (lay : SoaLayout) (ks : List Key) : View := ks.map (location lay)

structure Valid (lay : SoaLayout) (ks : List Key) : Prop where
  once : ks.Nodup
  address : ∀ k ∈ ks, ∃ c, lay.findCol ("field." ++ k.1) = some c ∧
    c.elemTy = .i32 ∧ c.elemBytes = 4 ∧ k.2 < c.card
  distinct : ∀ k ∈ ks, ∀ j ∈ ks, k ≠ j → (location lay k).disjoint (location lay j) = true

def checked (lay : SoaLayout) (ks : List Key) : Bool :=
  decide ks.Nodup && ks.all (fun k =>
    (lay.findCol ("field." ++ k.1)).any (fun c =>
      decide (c.elemTy = .i32 ∧ c.elemBytes = 4 ∧ k.2 < c.card)) &&
    ks.all (fun j => decide (k = j) || (location lay k).disjoint (location lay j)))

theorem checked_sound {lay : SoaLayout} {ks : List Key}
    (ok : checked lay ks = true) : Valid lay ks := by
  simp only [checked,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq,
    Bool.or_eq_true,Option.any_eq_true] at ok
  exact ⟨ok.1, fun k h => (ok.2 k h).1, fun k h j hj ne => ((ok.2 k h).2 j hj).resolve_left ne⟩

def Fits (lay : SoaLayout) (ks : List Key) (m : Mem) : Prop :=
  ∀ k ∈ ks, (location lay k).inBounds m = true

theorem Fits.move {lay : SoaLayout} {ks : List Key} {a b : Mem} (h : Fits lay ks a)
    (size : SameSize a b) : Fits lay ks b := by
  intro k hk
  specialize h k hk
  unfold SameSize at size
  simp only [ByteSpan.inBounds, size] at h
  exact h

theorem mask_id {n : Int} (lo : 0 ≤ n) (hi : n ≤ ceiling) : maskDeclInt .i32 n = n := by
  simp only [maskDeclInt]
  have he : n.emod (2^32) = n := Int.emod_eq_of_lt lo (by unfold ceiling at hi; omega)
  rw [he]
  unfold ceiling at hi
  split <;> omega

theorem codec_id {n : Int} (lo : 0 ≤ n) (hi : n ≤ ceiling) :
    fromTwosComp .i32 (decodeLEBytes (encodeLeafVal .i32 (.intV n))) = n := by
  have eq := sat32_encode_decode_roundtrip n (by omega) hi
  exact DeclVal.intV.inj eq

theorem codec_injective {a b : Int} (ha : 0 ≤ a ∧ a ≤ ceiling) (hb : 0 ≤ b ∧ b ≤ ceiling)
    (eq : encodeLeafVal .i32 (.intV a) = encodeLeafVal .i32 (.intV b)) : a = b := by
  simpa only [codec_id ha.1 ha.2,codec_id hb.1 hb.2] using
    congrArg (fun bs => fromTwosComp .i32 (decodeLEBytes bs)) eq

variable {lay : SoaLayout} {ks : List Key} {k j : Key}

theorem read_field (valid : Valid lay ks) (hk : k ∈ ks) (m : Mem) (types : List TypeDecl) :
    readSoaVal 16 types lay m ("field." ++ k.1) .i32 k.2 = .intV (amount lay m k) := by
  obtain ⟨c,h,_⟩ := valid.address k hk
  rw [readSoaVal.eq_def]
  simp only [amount,location,h]
  cases m.readSpan (c.elemSpan k.2) <;> rfl

theorem read_indexed_field (valid : Valid lay ks) (hk : k ∈ ks) (m : Mem)
    (types : List TypeDecl) (env : ElabEnv) (dom : String) :
    readIndexed types env lay m ("field." ++ k.1) dom .i32 k.2 =
      .intV (amount lay m k) := by
  obtain ⟨c,found,_,_,bound⟩ := valid.address _ hk
  simp [readIndexed,found,bound,read_field valid hk m types]

theorem write_field (valid : Valid lay ks) (hk : k ∈ ks) (m : Mem) (types : List TypeDecl) (n : Int) :
    writeSoaVal 16 types lay m ("field." ++ k.1) .i32 k.2 (.intV n) = deposit lay m k n := by
  obtain ⟨c,h,_⟩ := valid.address k hk
  rw [writeSoaVal.eq_def]
  simp only [deposit,location,h]

theorem amount_here (valid : Valid lay ks) (hk : k ∈ ks) (m : Mem) (fits : Fits lay ks m)
    (n : Int) (lo : 0 ≤ n) (hi : n ≤ ceiling) : amount lay (deposit lay m k n) k = n := by
  obtain ⟨c,h,_,w,_⟩ := valid.address k hk
  have seen : (m.readSpan (location lay k)).isSome = true := by
    have ok := of_decide_eq_true (fits k hk)
    simp [Mem.readSpan,ok]
  have len : (encodeLeafVal .i32 (.intV n)).length = (location lay k).len := by
    simp [location,h,SoaColumn.elemSpan,w,encodeLeafVal,declLeafByteSize]
  simp only [amount,deposit,read_replace,len,beq_self_eq_true,seen,Bool.and_self,
    ite_true,codec_id lo hi]

theorem amount_else (valid : Valid lay ks) (hk : k ∈ ks) (hj : j ∈ ks) (ne : k ≠ j)
    (m : Mem) (n : Int) : amount lay (deposit lay m k n) j = amount lay m j := by
  unfold amount deposit
  cases e : m.writeSpan (location lay k) (encodeLeafVal .i32 (.intV n)) with
  | none => rfl
  | some a => simp only [Option.getD_some,readSpan_writeSpan_disjoint e (valid.distinct k hk j hj ne)]

theorem nonneg_total (m : Mem) (ok : ∀ k ∈ ks, 0 ≤ amount lay m k) : 0 ≤ total lay m ks := by
  induction ks with
  | nil => exact Int.le_refl 0
  | cons x xs ih =>
    have h := ih fun k hk => ok k (List.mem_cons_of_mem x hk)
    have g := ok x List.mem_cons_self
    change 0 ≤ amount lay m x + total lay m xs
    omega

theorem total_split (lay : SoaLayout) (m : Mem) (hk : k ∈ ks) :
    total lay m ks = amount lay m k + total lay m (ks.erase k) := by
  suffices ∀ xs ys, List.Perm xs ys → total lay m xs = total lay m ys from
    this _ _ (List.perm_cons_erase hk)
  intro xs ys perm
  induction perm with
  | nil => rfl
  | cons a _ ih => exact congrArg (amount lay m a + ·) ih
  | swap x y xs =>
    change amount lay m y + (amount lay m x + total lay m xs) =
      amount lay m x + (amount lay m y + total lay m xs)
    omega
  | trans _ _ h g => exact h.trans g

theorem total_update (valid : Valid lay ks) (hk : k ∈ ks) (m : Mem) (fits : Fits lay ks m)
    (n : Int) (lo : 0 ≤ n) (hi : n ≤ ceiling) :
    total lay (deposit lay m k n) ks = total lay m ks - amount lay m k + n := by
  rw [total_split _ _ hk, total_split lay m hk, amount_here valid hk m fits n lo hi]
  have g : total lay (deposit lay m k n) (ks.erase k) = total lay m (ks.erase k) := by
    apply congrArg List.sum
    exact List.map_congr_left fun j hj =>
      amount_else valid hk (List.mem_of_mem_erase hj)
        (fun e => valid.once.not_mem_erase (e.symm ▸ hj)) m n
  rw [g]
  omega

/-- Boundedness is stated over ℤ, including for the intermediate state
    after a debit and before the corresponding credit. -/
structure Safe (lay : SoaLayout) (ks : List Key) (m : Mem) : Prop where
  fits : Fits lay ks m
  nonneg : ∀ k ∈ ks, 0 ≤ amount lay m k
  cap : total lay m ks ≤ ceiling

theorem Safe.bounded {m : Mem} (s : Safe lay ks m) (hk : k ∈ ks) :
    amount lay m k ≤ total lay m ks := by
  have h : 0 ≤ total lay m (ks.erase k) :=
    nonneg_total m fun j hj => s.nonneg j (List.mem_of_mem_erase hj)
  rw [total_split lay m hk]
  omega

theorem Safe.write {m : Mem} (s : Safe lay ks m) (valid : Valid lay ks)
    (hk : k ∈ ks) (n : Int) (lo : 0 ≤ n)
    (hi : total lay m ks - amount lay m k + n ≤ ceiling) :
    Safe lay ks (deposit lay m k n) ∧
    total lay (deposit lay m k n) ks = total lay m ks - amount lay m k + n := by
  have bound := s.bounded hk
  have h : n ≤ ceiling := by omega
  have change := total_update valid hk m s.fits n lo h
  refine ⟨⟨s.fits.move (SameSize.write _ _ _).symm,?_,change ▸ hi⟩, change⟩
  intro j hj
  by_cases eq : k = j
  · subst j
    rw [amount_here valid hk m s.fits n lo h]
    exact lo
  · rw [amount_else valid hk hj eq]
    exact s.nonneg j hj

theorem Safe.congr {a b : Mem} (s : Safe lay ks a) (eq : Agrees (view lay ks) a b) :
    Safe lay ks b ∧ total lay b ks = total lay a ks := by
  have read (k : Key) (h : k ∈ ks) : amount lay b k = amount lay a k := by
    unfold amount
    rw [eq.get _ (List.mem_map_of_mem h)]
  have sum : total lay b ks = total lay a ks :=
    congrArg List.sum (List.map_congr_left read)
  exact ⟨⟨s.fits.move eq.size,fun k hk => (read k hk).symm ▸ s.nonneg k hk, sum ▸ s.cap⟩,sum⟩

/-- No lost credit, no wrapped debit, no alias. A successful transfer of
    q is small enough to be encoded even between the two ordered stores. -/
theorem Safe.transfer {m : Mem} (s : Safe lay ks m) (valid : Valid lay ks)
    (hk : k ∈ ks) (hj : j ∈ ks) (ne : k ≠ j) {q : Int}
    (lo : 0 ≤ q) (hi : q ≤ amount lay m k) :
    let debit := amount lay m k - q
    let credit := amount lay m j + q
    let mid := deposit lay m k debit
    let done := deposit lay mid j credit
    Safe lay ks mid ∧ total lay mid ks = total lay m ks - q ∧
      0 ≤ debit ∧ debit ≤ ceiling ∧ 0 ≤ credit ∧ credit ≤ ceiling ∧
      Safe lay ks done ∧ total lay done ks = total lay m ks ∧
      amount lay done k = debit ∧ amount lay done j = credit := by
  let mid := deposit lay m k (amount lay m k - q)
  have cap := s.cap
  have x := s.bounded hk
  have y := s.nonneg j hj
  have cost : 0 ≤ amount lay m k - q := by omega
  have gain : 0 ≤ amount lay m j + q := by omega
  obtain ⟨a,ea⟩ := s.write valid hk (amount lay m k - q) cost (by omega)
  have stable : amount lay mid j = amount lay m j := amount_else valid hk hj ne _ _
  change total lay mid ks = _ at ea
  have before : amount lay mid j ≤ total lay mid ks := a.bounded hj
  have room : total lay mid ks - amount lay mid j + (amount lay m j + q) ≤ ceiling := by omega
  have fit : amount lay m j + q ≤ ceiling := by omega
  obtain ⟨b,eb⟩ := a.write valid hj (amount lay m j + q) gain room
  change total lay _ ks = total lay mid ks - amount lay mid j + _ at eb
  refine ⟨a,ea.trans (by omega), cost, by omega, gain, fit, b,
    eb.trans (by omega), ?_, amount_here valid hj mid a.fits _ gain fit⟩
  exact (amount_else valid hj hk ne.symm _ _).trans
    (amount_here valid hk m s.fits _ cost (by omega))

end WrelaVerify.Ledger
