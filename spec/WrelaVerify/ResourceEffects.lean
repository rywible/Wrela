/- Effects of active-slot allocation and input/output rings on a separate
   conserved column. Both empty/full cases and active writes are included. -/
import WrelaVerify.FieldEffects

namespace WrelaVerify.FieldEffects
open WrelaLang WrelaCore WrelaIR

def poolOK (lay : SoaLayout) (c : Watch) (pd : PoolLayoutDesc) : Bool :=
  separate lay c pd.countCol 1 && separate lay c pd.freeHeadCol 1 &&
  separate lay c pd.activeMaskCol (bitsetWords pd.maxCap) &&
  separate lay c pd.genCol pd.maxCap && separate lay c pd.freeNextCol pd.maxCap

private theorem active_keeps (lay : SoaLayout) (c : Watch) (pd : PoolLayoutDesc)
    (h4 : c.widthOK) (sep : separate lay c pd.activeMaskCol (bitsetWords pd.maxCap) = true)
    (i : Nat) (hi : i < pd.maxCap) (m : Mem) (flag : Bool) :
    Keeps c m (writeBitset lay m pd.activeMaskCol i flag) := by
  unfold writeBitset
  apply keepsU32 _ c _ _ _ h4 sep
  unfold bitsetWords
  omega

theorem spawn_keeps (lay : SoaLayout) (c : Watch) (pd : PoolLayoutDesc)
    (h4 : c.widthOK) (ok : poolOK lay c pd = true) (m : Mem) :
    Keeps c m (match poolSpawn lay m pd with | some (_,next) => next | none => m) := by
  simp only [poolOK,Bool.and_eq_true] at ok
  obtain ⟨⟨⟨⟨cnt,head⟩,mask⟩,gen⟩,_⟩ := ok
  unfold poolSpawn
  simp only [Bool.or_eq_true,decide_eq_true_eq]
  by_cases full : readColU32 lay m pd.countCol 0 ≥ pd.maxCap ∨
      readColU32 lay m pd.freeHeadCol 0 ≥ pd.maxCap
  · rw [ite_eq_left full]
    exact .refl _ _
  · rw [ite_eq_right full]
    have live := not_or.mp full
    let i := readColU32 lay m pd.freeHeadCol 0
    have hi : i < pd.maxCap := Nat.lt_of_not_ge live.2
    exact (((keepsU32 lay c _ 1 0 h4 cnt (by decide) m _).trans
      (keepsU32 lay c _ 1 0 h4 head (by decide) _ _)).trans
      (active_keeps lay c pd h4 mask i hi _ true)).trans
      (keepsU32 lay c _ _ i h4 gen hi _ _)

theorem retire_keeps (lay : SoaLayout) (c : Watch) (pd : PoolLayoutDesc)
    (h4 : c.widthOK) (ok : poolOK lay c pd = true) (m : Mem) (i : Nat) :
    Keeps c m (poolRetire lay m pd i) := by
  simp only [poolOK,Bool.and_eq_true] at ok
  obtain ⟨⟨⟨⟨cnt,head⟩,mask⟩,_⟩,free⟩ := ok
  unfold poolRetire
  split
  · exact .refl _ _
  · rename_i live
    simp only [Bool.or_eq_true,decide_eq_true_eq,not_or] at live
    have hi : i < pd.maxCap := Nat.lt_of_not_ge live.1
    exact (((active_keeps lay c pd h4 mask i hi m false).trans
      (keepsU32 lay c _ _ i h4 free hi _ _)).trans
      (keepsU32 lay c _ 1 0 h4 head (by decide) _ _)).trans
      (keepsU32 lay c _ 1 0 h4 cnt (by decide) _ _)

def separatePayload (lay : SoaLayout) (c : Watch) (name : String) (n : Nat) : Bool :=
  match lay.findCol (name ++ ".__payload") with
  | none => true
  | some d => decide (n ≤ d.card) && apart c d n (d.elemBytes * d.elemMult)

def enumOK (types : List TypeDecl) (lay : SoaLayout) (c : Watch)
    (name nm : String) (n : Nat) : Bool :=
  match lookupTypeDeclSoa types nm with
  | some (.enumT vs) =>
    (lay.findCol name).isNone && separate lay c (name ++ ".__tag") n &&
    ((enumMaxPayloadBytesSoa 15 types vs).getD 0 == 0 ||
      (lay.findCol (name ++ ".__payload")).isSome) && separatePayload lay c name n
  | _ => false

private theorem payload_keeps (lay : SoaLayout) (c : Watch) (d : SoaColumn) (name : String)
    (n i : Nat) (hi : i < n) (h4 : c.widthOK) (ok : separatePayload lay c name n = true)
    (find : lay.findCol (name ++ ".__payload") = some d) (m : Mem) (bs : List UInt8) :
    Keeps c m ((m.writeSpan (d.itemSpan i) bs).getD m) := by
  simp only [separatePayload,find,Bool.and_eq_true] at ok
  exact keepsWrite _ m _ bs h4 (apart_sound c d n _ i ok.2 hi)

theorem enum_keeps (types : List TypeDecl) (lay : SoaLayout) (c : Watch)
    (name nm : String) (f n i : Nat) (hi : i < n) (h4 : c.widthOK)
    (ok : enumOK types lay c name nm n = true) (m : Mem) (v : DeclVal) :
    Keeps c m (writeSoaVal (f+1) types lay m name (.named nm) i v) := by
  unfold enumOK at ok
  split at ok <;> try contradiction
  rename_i vs find
  simp only [Bool.and_eq_true,Option.isNone_iff_eq_none] at ok
  obtain ⟨⟨⟨base,tag⟩,_⟩,payload⟩ := ok
  cases v with
  | recordV => rw [writeSoaVal.eq_def]; dsimp only; rw [find]; exact .refl _ _
  | enumV k opt =>
    have tagged := keepsU32 lay c _ n i h4 tag hi m k
    rw [writeSoaVal.eq_def]
    dsimp only
    rw [find]
    dsimp only
    split
    · exact tagged
    · split
      · exact tagged.trans (payload_keeps lay c _ name n i hi h4 payload (by assumption) _ _)
      · exact tagged
  | _ => rw [writeSoaVal.eq_def]; dsimp only; rw [base]; exact .refl _ _

def ringOK (types : List TypeDecl) (lay : SoaLayout) (c : Watch)
    (cd : ChannelLayoutDesc) : Bool :=
  separate lay c cd.headCol 1 && separate lay c cd.tailCol 1 && separate lay c cd.countCol 1 &&
    match cd.ty with
    | .named nm => enumOK types lay c cd.ringPrefix nm cd.cap
    | ty => separateVal lay c cd.ringPrefix ty cd.cap

theorem push_keeps (types : List TypeDecl) (lay : SoaLayout) (c : Watch)
    (cd : ChannelLayoutDesc) (h4 : c.widthOK) (ok : ringOK types lay c cd = true)
    (m : Mem) (v : DeclVal) : Keeps c m (channelPush types lay m cd v) := by
  simp only [ringOK,Bool.and_eq_true] at ok
  obtain ⟨⟨⟨_,tail⟩,count⟩,val⟩ := ok
  unfold channelPush
  dsimp only
  split
  · exact .refl _ _
  · rename_i live
    simp only [Bool.or_eq_true,beq_iff_eq,not_or] at live
    let i := readColU32 lay m cd.tailCol 0 % cd.cap
    have hi : i < cd.cap := Nat.mod_lt _ (Nat.pos_of_ne_zero live.2)
    have hk : Keeps c m (writeSoaVal 16 types lay m cd.ringPrefix cd.ty i v) := by
      split at val
      · rename_i nm eq
        rw [eq]
        exact enum_keeps types lay c _ nm 15 cd.cap i hi h4 val m v
      · exact keepsVal types lay c _ _ 14 cd.cap i h4 val hi m v
    exact (hk.trans (keepsU32 lay c _ 1 0 h4 tail (by decide) _ _)).trans
      (keepsU32 lay c _ 1 0 h4 count (by decide) _ _)

theorem pop_keeps (types : List TypeDecl) (lay : SoaLayout) (c : Watch)
    (cd : ChannelLayoutDesc) (h4 : c.widthOK) (ok : ringOK types lay c cd = true)
    (m next : Mem) (v : DeclVal) (popped : channelPop types lay m cd = some (v,next)) :
    Keeps c m next := by
  simp only [ringOK,Bool.and_eq_true] at ok
  obtain ⟨⟨⟨head,_⟩,count⟩,_⟩ := ok
  unfold channelPop at popped
  dsimp only at popped
  split at popped <;> try contradiction
  cases popped
  exact (keepsU32 lay c _ 1 0 h4 head (by decide) m _).trans
    (keepsU32 lay c _ 1 0 h4 count (by decide) _ _)

end WrelaVerify.FieldEffects
