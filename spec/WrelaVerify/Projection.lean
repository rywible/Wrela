/- Equality on declared machine spans. Each tested update either replaces
   an observed span or misses it. No hashing, layout assumption, or appeal
   to successful observations in an unrelated execution. -/
import WrelaVerify.SourceSum

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects

abbrev View := List ByteSpan

structure Agrees (v : View) (a b : Mem) : Prop where
  size : SameSize a b
  get : ∀ sp ∈ v, a.readSpan sp = b.readSpan sp

theorem Agrees.refl (v : View) (a : Mem) : Agrees v a a :=
  ⟨.refl _,fun _ _ => rfl⟩

theorem Agrees.symm {v : View} {a b : Mem} (h : Agrees v a b) : Agrees v b a :=
  ⟨h.size.symm,fun sp mem => (h.get sp mem).symm⟩

theorem Agrees.trans {v : View} {a b c : Mem} (h : Agrees v a b) (k : Agrees v b c) :
    Agrees v a c :=
  ⟨h.size.trans k.size,fun sp mem => (h.get sp mem).trans (k.get sp mem)⟩

def equalOn (v : View) (a b : Mem) : Bool :=
  [.state,.input,.table,.output,.evalSeg,.scratch].all (fun s : Segment =>
    decide (segmentLength a s = segmentLength b s)) &&
  v.all fun sp => decide (a.readSpan sp = b.readSpan sp)

theorem equalOn_iff (v : View) (a b : Mem) :
    equalOn v a b = true ↔ Agrees v a b := by
  simp only [equalOn,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq]
  constructor
  · rintro ⟨hs,h⟩
    refine ⟨?_,h⟩
    intro s
    apply hs
    cases s <;> simp
  · intro h
    exact ⟨fun s _ => h.size s,h.get⟩

def aligned (v : View) (sp : ByteSpan) : Bool :=
  v.all fun q => decide (sp = q) || sp.disjoint q

theorem read_replace (m : Mem) (sp : ByteSpan) (bs : List UInt8) :
    ((m.writeSpan sp bs).getD m).readSpan sp =
      if bs.length == sp.len && (m.readSpan sp).isSome then some bs else m.readSpan sp := by
  cases h : m.writeSpan sp bs with
  | none =>
    simp only [Option.getD_none]
    unfold Mem.writeSpan at h
    dsimp only at h
    split at h <;> try contradiction
    rename_i bad
    simp only [Bool.and_eq_true,decide_eq_true_eq] at bad
    unfold Mem.readSpan
    dsimp only
    split
    · rename_i valid
      have ne : (bs.length == sp.len) ≠ true := fun e => bad ⟨e,valid⟩
      simp [Bool.eq_false_iff.mpr ne]
    · simp
  | some out =>
    simp only [Option.getD_some,readSpan_writeSpan_same h]
    unfold Mem.writeSpan at h
    dsimp only at h
    split at h <;> try contradiction
    rename_i good
    simp only [Bool.and_eq_true,decide_eq_true_eq] at good
    simp [Mem.readSpan,good.1,good.2]

theorem Agrees.replace {v : View} {a b : Mem} (h : Agrees v a b) (sp : ByteSpan)
    (bs : List UInt8) (ok : aligned v sp = true) :
    Agrees v ((a.writeSpan sp bs).getD a) ((b.writeSpan sp bs).getD b) := by
  refine ⟨(SameSize.write _ _ _).trans (h.size.trans (SameSize.write _ _ _).symm),?_⟩
  intro q mem
  rcases Bool.or_eq_true_iff.mp (List.all_eq_true.mp ok q mem) with same | disj
  · rw [of_decide_eq_true same,read_replace,read_replace,h.get q mem]
  · have frame (m : Mem) : ((m.writeSpan sp bs).getD m).readSpan q = m.readSpan q := by
      cases hw : m.writeSpan sp bs with
      | none => rfl
      | some out => exact readSpan_writeSpan_disjoint hw disj
    rw [frame,frame,h.get q mem]

def covers (v : View) (lay : SoaLayout) (name : String) (n : Nat) : Bool :=
  match lay.findCol name with
  | none => false
  | some d =>
    decide (n ≤ d.card) &&
    (List.range n).all fun i => decide (d.elemSpan i ∈ v) && aligned v (d.elemSpan i)

theorem covers_at {v : View} {lay : SoaLayout} {name : String} {n : Nat}
    (ok : covers v lay name n = true) (i : Nat) (hi : i < n) :
    ∃ d, lay.findCol name = some d ∧ d.elemSpan i ∈ v ∧ aligned v (d.elemSpan i) = true := by
  unfold covers at ok
  split at ok <;> try contradiction
  rename_i d hd
  have h := List.all_eq_true.mp (Bool.and_eq_true_iff.mp ok).2 i (List.mem_range.mpr hi)
  exact ⟨d,hd,of_decide_eq_true (Bool.and_eq_true_iff.mp h).1,(Bool.and_eq_true_iff.mp h).2⟩

theorem Agrees.word {v : View} {a b : Mem} (h : Agrees v a b)
    {lay : SoaLayout} {name : String} {n : Nat} (ok : covers v lay name n = true)
    (i : Nat) (hi : i < n) : readColU32 lay a name i = readColU32 lay b name i := by
  obtain ⟨d,hd,mem,_⟩ := covers_at ok i hi
  simp only [readColU32,hd,h.get _ mem]

theorem Agrees.writeWord {v : View} {a b : Mem} (h : Agrees v a b)
    {lay : SoaLayout} {name : String} {n : Nat} (ok : covers v lay name n = true)
    (i : Nat) (hi : i < n) (val : Nat) :
    Agrees v (writeColU32 lay a name i val) (writeColU32 lay b name i val) := by
  obtain ⟨d,hd,_,sep⟩ := covers_at ok i hi
  simp only [writeColU32,hd]
  exact h.replace _ _ sep

def cell (v : View) (lay : SoaLayout) (name : String) (i : Nat) : Bool :=
  match lay.findCol name with
  | none => false
  | some d => decide (i < d.card) && decide (d.elemSpan i ∈ v) && aligned v (d.elemSpan i)

theorem cell_sound {v : View} {lay : SoaLayout} {name : String} {i : Nat}
    (ok : cell v lay name i = true) :
    ∃ d, lay.findCol name = some d ∧ d.elemSpan i ∈ v ∧ aligned v (d.elemSpan i) = true := by
  unfold cell at ok
  split at ok <;> try contradiction
  simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
  exact ⟨_,by assumption,ok.1.2,ok.2⟩

theorem cell_of_covers {v : View} {lay : SoaLayout} {name : String} {n : Nat}
    (ok : covers v lay name n = true) (i : Nat) (hi : i < n) :
    cell v lay name i = true := by
  obtain ⟨d,hd,mem,sep⟩ := covers_at ok i hi
  simp only [covers,hd,Bool.and_eq_true,decide_eq_true_eq] at ok
  simp only [cell,hd,Bool.and_eq_true,decide_eq_true_eq]
  exact ⟨⟨Nat.lt_of_lt_of_le hi ok.1,mem⟩,sep⟩

theorem Agrees.read {v : View} {a b : Mem} (h : Agrees v a b)
    {lay : SoaLayout} {name : String} {i : Nat} (ok : cell v lay name i = true)
    (types : List TypeDecl) (ty : DeclTy) (ht : leaf ty = true)
    (k : Nat) :
    readSoaVal (k+1) types lay a name ty i = readSoaVal (k+1) types lay b name ty i := by
  obtain ⟨d,hd,mem,_⟩ := cell_sound ok
  have eq (m : Mem) : readSoaVal (k+1) types lay m name ty i =
      match lay.findCol name with
      | none => defaultDeclVal k types ty
      | some c =>
        match m.readSpan (c.elemSpan i) with
        | some bs => decodeLeafVal ty bs
        | none => defaultDeclVal k types ty := by
    cases ty <;> first | rfl | cases ht
  rw [eq,eq]
  simp only [hd,h.get _ mem]

theorem Agrees.write {v : View} {a b : Mem} (h : Agrees v a b)
    {lay : SoaLayout} {name : String} {i : Nat} (ok : cell v lay name i = true)
    (types : List TypeDecl) (ty : DeclTy) (ht : leaf ty = true)
    (k : Nat) (val : DeclVal) :
    Agrees v (writeSoaVal (k+1) types lay a name ty i val)
      (writeSoaVal (k+1) types lay b name ty i val) := by
  obtain ⟨d,hd,_,sep⟩ := cell_sound ok
  have eq (m : Mem) : writeSoaVal (k+1) types lay m name ty i val =
      match lay.findCol name with
      | none => m
      | some c => (m.writeSpan (c.elemSpan i) (encodeLeafVal ty val)).getD m := by
    cases ty <;> first | rfl | cases ht
  simp only [eq,hd]
  exact h.replace _ _ sep

end WrelaVerify.Projection
