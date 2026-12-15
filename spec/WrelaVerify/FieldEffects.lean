/- Byte effects of ordered source statements. Prove disjointness on
   the actual SoA addresses, including strided payloads and every limb
   of a vector. Bounds depend on loop domains, never observed values. -/
import WrelaVerify.ParLawVerify
import WrelaVerify.ReadEffects

namespace WrelaVerify.FieldEffects
open WrelaLang WrelaCore WrelaIR

def Fits (c : SoaColumn) (m : Mem) : Prop :=
  c.off + c.card * 4 ≤ (byteList (getSeg m c.seg)).length

/-- Choose the observation being preserved. A byte observation permits
    no transfer within its span, even a balanced transfer. -/
inductive Watch where
  | sum (col : SoaColumn)
  | bytes (span : ByteSpan)

def Watch.region : Watch → ByteSpan
  | .sum c => ⟨c.seg,c.off,c.card * 4⟩
  | .bytes sp => sp

def Watch.widthOK : Watch → Prop
  | .sum c => c.elemBytes = 4
  | .bytes _ => True

def Watch.found (w : Watch) (lay : SoaLayout) : Prop :=
  match w with
  | .sum c => lay.findCol c.colName = some c
  | .bytes _ => True

def SameSize (a b : Mem) : Prop :=
  ∀ s, (byteList (getSeg a s)).length = (byteList (getSeg b s)).length

theorem SameSize.refl (m : Mem) : SameSize m m := fun _ => rfl

theorem SameSize.trans {a b c : Mem} (h : SameSize a b) (g : SameSize b c) :
    SameSize a c := fun s => (h s).trans (g s)

theorem SameSize.symm {a b : Mem} (h : SameSize a b) : SameSize b a := fun s => (h s).symm

theorem SameSize.write (m : Mem) (sp : ByteSpan) (bs : List UInt8) :
    SameSize ((m.writeSpan sp bs).getD m) m := by
  cases h : m.writeSpan sp bs with
  | none => exact .refl _
  | some _ => exact writeSpan_preserves_seg_length h

def Keeps (c : Watch) (m m' : Mem) : Prop :=
  match c with
  | .sum col => Fits col m → Fits col m' ∧ colSum32 col m' = colSum32 col m
  | .bytes sp => SameSize m' m ∧ m'.readSpan sp = m.readSpan sp

theorem Keeps.refl (c : Watch) (m : Mem) : Keeps c m m := by
  cases c with
  | sum _ => exact fun h => ⟨h,rfl⟩
  | bytes _ => exact ⟨.refl _,rfl⟩

theorem Keeps.trans {c : Watch} {m t m' : Mem} (a : Keeps c m t) (b : Keeps c t m') :
    Keeps c m m' := by
  cases c with
  | bytes _ => exact ⟨b.1.trans a.1, b.2.trans a.2⟩
  | sum _ =>
    intro h
    obtain ⟨ht,eq⟩ := a h
    obtain ⟨hb,eq'⟩ := b ht
    exact ⟨hb,eq'.trans eq⟩

def Outside (a b : ByteSpan) : Prop :=
  a.seg ≠ b.seg ∨ a.off + a.len ≤ b.off ∨ b.off + b.len ≤ a.off

theorem Outside.disjoint {a b : ByteSpan} (h : Outside a b) : a.disjoint b = true := by
  rcases h with h | h
  · exact ByteSpan.disjoint_of_ne_seg h
  · exact ByteSpan.disjoint_of_range h

theorem keepsWrite (c : Watch) (m : Mem) (span : ByteSpan) (data : List UInt8)
    (h4 : c.widthOK) (sep : Outside span c.region) :
    Keeps c m ((m.writeSpan span data).getD m) := by
  cases h : m.writeSpan span data with
  | none => exact .refl _ _
  | some t =>
    cases c with
    | bytes sp => exact ⟨writeSpan_preserves_seg_length h,readSpan_writeSpan_disjoint h sep.disjoint⟩
    | sum d =>
      intro hb
      refine ⟨writeSpan_preserves_inBounds d m t _ _ h hb,
        writeSpan_disjoint_preserves_colSum32 d m t _ _ h ?_⟩
      intro j hj
      apply Outside.disjoint
      change d.elemBytes = 4 at h4
      simp only [Outside,Watch.region,SoaColumn.elemSpan,h4] at sep ⊢
      rcases sep with h | h
      · exact Or.inl h
      · right; omega

/-- Certify an interval of possible writes with a known stride. -/
def apart (c : Watch) (d : SoaColumn) (n stride : Nat) : Bool :=
  decide (d.seg ≠ c.region.seg ∨ d.off + n * stride ≤ c.region.off ∨
    c.region.off + c.region.len ≤ d.off)

theorem apart_sound (c : Watch) (d : SoaColumn) (n stride i : Nat)
    (ha : apart c d n stride = true) (hi : i < n) :
    Outside ⟨d.seg,d.off+i*stride,stride⟩ c.region := by
  unfold apart at ha
  have bound := of_decide_eq_true ha
  have hi' := Nat.mul_le_mul_right stride (show i + 1 ≤ n from hi)
  rw [Nat.add_mul,Nat.one_mul] at hi'
  simp only [Outside]
  rcases bound with h | h
  · exact Or.inl h
  · right; omega

def separate (lay : SoaLayout) (c : Watch) (name : String) (n : Nat) : Bool :=
  match lay.findCol name with
  | none => false
  | some d => decide (n ≤ d.card) && apart c d n d.elemBytes

theorem separate_sound (lay : SoaLayout) (c : Watch) (d : SoaColumn) (name : String) (n i : Nat)
    (h4 : c.widthOK) (hs : separate lay c name n = true)
    (hd : lay.findCol name = some d) (hi : i < n) (m : Mem) (bs : List UInt8) :
    Keeps c m ((m.writeSpan (d.elemSpan i) bs).getD m) := by
  simp only [separate,hd,Bool.and_eq_true] at hs
  exact keepsWrite c m _ bs h4 (apart_sound c d n d.elemBytes i hs.2 hi)

theorem keepsU32 (lay : SoaLayout) (c : Watch) (name : String) (n i : Nat)
    (h4 : c.widthOK) (hs : separate lay c name n = true)
    (hi : i < n) (m : Mem) (v : Nat) :
    Keeps c m (writeColU32 lay m name i v) := by
  unfold writeColU32
  split
  · exact .refl _ _
  · exact separate_sound lay c _ name n i h4 hs (by assumption) hi m _

def leaf : DeclTy → Bool
  | .vec3 .. | .named .. => false
  | _ => true

theorem keepsLeaf (types : List TypeDecl) (lay : SoaLayout) (c : Watch) (name : String)
    (ty : DeclTy) (f n i : Nat) (h4 : c.widthOK)
    (ht : leaf ty = true) (hs : separate lay c name n = true)
    (hi : i < n) (m : Mem) (v : DeclVal) :
    Keeps c m (writeSoaVal (f+1) types lay m name ty i v) := by
  have e : writeSoaVal (f+1) types lay m name ty i v =
      (match lay.findCol name with
       | none => m
       | some d => (m.writeSpan (d.elemSpan i) (encodeLeafVal ty v)).getD m) := by
    cases ty <;> first | rfl | cases ht
  rw [e]
  split
  · exact .refl _ _
  · exact separate_sound lay c _ name n i h4 hs (by assumption) hi m _

def separateVal (lay : SoaLayout) (c : Watch) (name : String) (ty : DeclTy) (n : Nat) : Bool :=
  match ty with
  | .vec3 inner =>
    leaf inner && (lay.findCol name).isNone &&
      separate lay c (name ++ ".x") n && separate lay c (name ++ ".y") n &&
      separate lay c (name ++ ".z") n
  | _ => leaf ty && separate lay c name n

theorem keepsVal (types : List TypeDecl) (lay : SoaLayout) (c : Watch) (name : String)
    (ty : DeclTy) (f n i : Nat) (h4 : c.widthOK)
    (hs : separateVal lay c name ty n = true) (hi : i < n) (m : Mem) (v : DeclVal) :
    Keeps c m (writeSoaVal (f+2) types lay m name ty i v) := by
  unfold separateVal at hs
  split at hs
  · rename_i t
    simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hs
    obtain ⟨⟨⟨⟨ht,hbase⟩,hx⟩,hy⟩,hz⟩ := hs
    have xyz (x y z : Int) :=
      ((keepsLeaf types lay c _ t f n i h4 ht hx hi m (.intV x)).trans
        (keepsLeaf types lay c _ t f n i h4 ht hy hi _ (.intV y))).trans
        (keepsLeaf types lay c _ t f n i h4 ht hz hi _ (.intV z))
    cases v with
    | intV x => exact xyz x x x
    | vec3V x y z => exact xyz x y z
    | _ => rw [writeSoaVal.eq_def]; dsimp only; rw [hbase]; exact .refl _ _
  · obtain ⟨ht,hs⟩ := Bool.and_eq_true_iff.mp hs
    exact keepsLeaf types lay c name ty (f+1) n i h4 ht hs hi m v

/-- Disjoint transfers can have any value. For the conserved column
    itself both endpoints must be real and distinct, even on clamps. -/
def transferOK (lay : SoaLayout) (c : Watch) (name : String) (ty : DeclTy) (n : Nat) : Bool :=
  separateVal lay c name ty n ||
    match c with
    | .sum d => name == d.colName && decide ((ty = .u32 ∨ ty = .i32) ∧ n ≤ d.card)
    | .bytes _ => false

theorem transferOK_sound (types : List TypeDecl) (lay : SoaLayout) (c : Watch)
    (fld : ColRef) (n u v : Nat) (h4 : c.widthOK) (hf : c.found lay)
    (ok : transferOK lay c fld.colPrefix fld.ty n = true)
    (hu : u < n) (hv : v < n) (hne : u ≠ v) (m : Mem) (amt : DeclVal) :
    Keeps c m (stepEdgeFluxMem types lay fld m u v amt) := by
  rcases Bool.or_eq_true_iff.mp ok with sep | same
  · unfold stepEdgeFluxMem
    exact (keepsVal types lay c _ _ 14 n u h4 sep hu m _).trans
      (keepsVal types lay c _ _ 14 n v h4 sep hv _ _)
  cases c with
  | bytes _ => cases same
  | sum d =>
    obtain ⟨eq,h⟩ := Bool.and_eq_true_iff.mp same
    obtain ⟨ht,hc⟩ := of_decide_eq_true h
    have find : lay.findCol fld.colPrefix = some d := by rw [beq_iff_eq.mp eq]; exact hf
    rw [edgeAmount types lay d fld m u v amt find ht]
    exact parEdgeFlux_single_mem_conserves_sum32 types lay d fld m u v amt.asInt
      find ht h4 hne (Nat.lt_of_lt_of_le hu hc) (Nat.lt_of_lt_of_le hv hc)

end WrelaVerify.FieldEffects
