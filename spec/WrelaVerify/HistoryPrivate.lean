/- S4 across changing tapes. Only the producer's delivery at policy entry
   is compared. Initial owner bytes and each frame length are explicit. -/
import WrelaVerify.TwinReplay
import WrelaVerify.History

namespace WrelaVerify.History
open WrelaCore WrelaLang Projection

def snapshot (v : View) (m : Mem) :=
  ([.state,.input,.table,.output,.evalSeg,.scratch].map (segmentLength m), v.map m.readSpan)

theorem snapshot_eq (v : View) (a b : Mem) :
    snapshot v a = snapshot v b ↔ Agrees v a b := by
  unfold snapshot
  rw [Prod.mk.injEq,List.map_inj_left,List.map_inj_left]
  constructor
  · rintro ⟨sizes,bytes⟩
    refine ⟨?_,bytes⟩
    intro seg
    apply sizes
    cases seg <;> simp
  · exact fun h => ⟨fun seg _ => h.size seg,h.get⟩

theorem replace_input {v : View} (state : ∀ sp ∈ v, sp.seg = .state)
    {a b : Mem} (prior : Agrees v a b) (x y : ByteArray)
    (size : (byteList x).length = (byteList y).length) :
    Agrees v {a with input := x} {b with input := y} := by
  constructor
  · intro seg
    have h := prior.size seg
    cases seg <;> first | exact size | exact h
  · intro sp mem
    have eq := prior.get sp mem
    simp only [Mem.readSpan,state sp mem] at eq ⊢
    exact eq

variable (p : TypedDeclProg) (lay : SoaLayout) (owner : Nat)

abbrev Sample := Nat × List Nat × List (Option (List UInt8))

def deliveries (m : Mem) : List ByteArray → List Sample
  | [] => []
  | x :: xs =>
    let loaded := {m with input := x}
    let entry := atEntry p lay (policySlot p) loaded
    ((byteList x).length,snapshot (packets p lay owner) entry) ::
      deliveries (Twin.finish p lay loaded entry) xs

def ownedTrace (r : Mem × List ByteArray) :=
  (commitTrace (fun m => (evalDeclStep p lay m).1) r.1 r.2).map (snapshot (owned p lay owner))

def permitted (r : Mem × List ByteArray) :=
  (snapshot (owned p lay owner) r.1,deliveries p lay owner r.1 r.2)

/-- The key is sufficient for the complete sequence of private and intent
    views. Arbitrary initial states and unequal wire bytes are allowed. -/
theorem policy (ok : privateKernel p lay (policySlot p) owner = true)
    (state : ∀ sp ∈ owned p lay owner, sp.seg = .state) :
    Sufficient (permitted p lay owner) (ownedTrace p lay owner) := by
  rintro ⟨a,xs⟩ ⟨b,ys⟩ eq
  simp only [permitted,Prod.mk.injEq,snapshot_eq] at eq
  simp only [ownedTrace]
  induction xs generalizing a b ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons => simp [deliveries] at eq
  | cons x xs ih =>
    cases ys with
    | nil => simp [deliveries] at eq
    | cons y ys =>
      simp only [deliveries,List.cons.injEq,Prod.mk.injEq,Twin.finish_entry] at eq
      obtain ⟨prior,⟨size,pkt⟩,rest⟩ := eq
      have next := private_step p lay _ owner ok _ _ (replace_input state prior x y size)
        ((snapshot_eq _ _ _).mp pkt)
      rw [commitTrace,commitTrace,List.map_cons,List.map_cons,
        (snapshot_eq _ _ _).mpr next, ih _ _ _ ⟨next,rest⟩]

/-- A memo for a read-only, one-owner query. No whole-world memory is
    retained. The typed program, layout and owner are type indices. -/
abbrev Bytes := List Nat × List (Option (List UInt8))

def keyAt (m entry : Mem) :=
  (snapshot (owned p lay owner) m,snapshot (packets p lay owner) entry)

def query (m : Mem) := snapshot (owned p lay owner) (evalDeclStep p lay m).1

structure Memo where
  input : Bytes × Bytes
  output : Bytes
  origin : ∃ m, input = keyAt p lay owner m (atEntry p lay (policySlot p) m) ∧
    output = query p lay owner m

def remember (m : Mem) : Memo p lay owner :=
  let entry := atEntry p lay (policySlot p) m
  ⟨keyAt p lay owner m entry,snapshot (owned p lay owner) (Twin.finish p lay m entry),
    m,rfl,by rw [Twin.finish_entry]; rfl⟩

/-- A miss finishes the current schedule. The hit bit is host-only. -/
def lookup (memo : Memo p lay owner) (m : Mem) : Bool × Bytes :=
  let entry := atEntry p lay (policySlot p) m
  if privateKernel p lay (policySlot p) owner && decide (memo.input = keyAt p lay owner m entry)
  then (true,memo.output)
  else (false,snapshot (owned p lay owner) (Twin.finish p lay m entry))

theorem lookup_exact (memo : Memo p lay owner) (m : Mem) :
    (lookup p lay owner memo m).2 = query p lay owner m := by
  simp only [lookup]
  split
  · rename_i hit
    obtain ⟨ok,eq⟩ := Bool.and_eq_true_iff.mp hit
    obtain ⟨old,stored,result⟩ := memo.origin
    rw [stored] at eq
    have eq := of_decide_eq_true eq
    simp only [keyAt,Prod.mk.injEq,snapshot_eq] at eq
    rw [result]
    exact (snapshot_eq _ _ _).mpr (private_step _ _ _ _ ok _ _ eq.1 eq.2)
  · rw [Twin.finish_entry]
    rfl

end WrelaVerify.History
