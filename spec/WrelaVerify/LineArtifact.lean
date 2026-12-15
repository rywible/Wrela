/- From a successful paired line dispatch to its address certificate,
   physical workgroup count, shared storage, and the decoded module. -/
import WrelaVerify.LineAccess

namespace WrelaVerify.LineArtifact
open WrelaIR WrelaCore WrelaLang WrelaBackends WrelaBackends.WordCode

variable {p : ParProg} {rs : List WordRegion} {plan : LinePlan}

theorem outside {card off bytes i b : Nat} {cols : List Nat}
    (ok : lineOutside card cols off bytes) (pub : b ∈ cols)
    (within : i < bytes) : off+i < b ∨ b+4*card ≤ off+i := by
  simp only [lineOutside,List.all_eq_true,Bool.or_eq_true,decide_eq_true_eq] at ok
  have := ok b pub
  omega

theorem access {card off lanes : Nat} {cols : List Nat} {consumer : Bool}
    (ok : lineColumn p card cols consumer off lanes) :
    4 ≤ off ∧ off % 4 = 0 ∧ off+4*lanes ≤ p.layout.memLayout.stateBytes ∧
    ((∀ b ∈ cols, ∀ j < 4*lanes, off+j < b ∨ b+4*card ≤ off+j) ∨
      (consumer ∧ off ∈ cols ∧ lanes ≤ card)) := by
  simp only [lineColumn,Option.any_eq_true,Bool.and_eq_true,Bool.or_eq_true,
    decide_eq_true_eq,beq_iff_eq,List.contains_iff_mem] at ok
  obtain ⟨c,_,⟨⟨⟨pos,aligned⟩,fit⟩,limit⟩,sep⟩ := ok
  refine ⟨pos,aligned,by omega,?_⟩
  rcases sep with disjoint | ⟨⟨read,pub⟩,sz⟩
  · exact .inl (fun b hb j hj => outside disjoint hb (by omega))
  · exact .inr ⟨read,pub,by omega⟩

theorem checked_plan (ok : linePlan p rs = .ok plan) : LineAccess.valid plan.gather := by
  unfold linePlan at ok
  obtain ⟨c,_,good⟩ := (CheckM.bind_ok_iff _ _ _).mp ok
  split at good
  · cases good
    assumption
  · contradiction

theorem columns {card off b : Nat} {cols : List Nat}
    (ok : lineOutputs p card cols) (lhs : off ∈ cols) (rhs : b ∈ cols) (ne : off ≠ b) :
    cols.Nodup ∧ 4 ≤ off ∧ off % 4 = 0 ∧ off + 4*card ≤ p.layout.memLayout.stateBytes ∧
    (off + 4*card ≤ b ∨ b + 4*card ≤ off) := by
  simp only [lineOutputs,Bool.and_eq_true,Bool.or_eq_true,List.all_eq_true,beq_iff_eq,
    decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨pos,aligned⟩,bound⟩,sep⟩,_⟩ := ok.2 off lhs
  have := sep b rhs
  exact ⟨ok.1,pos,aligned,bound,by omega⟩

variable {sh : WgslModule} {groups : List (Nat × Nat)}

theorem module_entry (ok : lineProgram p plan = .ok (sh,groups)) :
    wellFormedWgsl sh ∧ sh.entries.head? = some (lineEntry plan) ∧
    groups.head? = some (wgCount256 plan.gather.card,4096*plan.gather.writes.length) := by
  unfold lineProgram at ok
  dsimp only at ok
  obtain ⟨⟨small,extra⟩,_,good⟩ := (CheckM.bind_ok_iff _ _ _).mp ok
  dsimp only at good
  split at good
  · cases good
    exact ⟨by assumption,rfl,by simp⟩
  · contradiction

open LineHalo LineRegs

/-- This certifies the checked schedule and the abstract banked register
    transformation together with the serialized program identity. Full
    execution of the shader still requires the statement refinement. -/
theorem emitted (line : rs.any (fun r => r.axes == 1 && r.card > 256))
    (ok : tiled p rs = .ok (sh,groups)) :
    decodeWgslText (emitWgslText sh) = some sh ∧
    wgslTextZeroFloatAudit (emitWgslText sh) ∧
    ∃ a, linePlan p rs = .ok a ∧ sh.entries.head? = some (lineEntry a) ∧
      groups.head? = some (wgCount256 a.gather.card,4096*a.gather.writes.length) ∧
      ∃ checked : LineAccess.valid a.gather,
        ∀ (B : Type) (observe : Nat → LineRegs.Columns → B) (initial : Row LineRegs.Columns)
          (stale other : Nat → Row LineRegs.Columns),
        let step := LineRegs.tick a.gather checked
        published a.gather.card (a.gather.width/2) step observe initial stale other =
          (version a.gather.card step observe initial,
           version a.gather.card step observe (step initial)) := by
  rw [tiled,ite_eq_left line] at ok
  obtain ⟨_,_,cont⟩ := (CheckM.bind_ok_iff _ _ _).mp ok
  obtain ⟨a,selected,result⟩ := (CheckM.bind_ok_iff _ _ _).mp cont
  obtain ⟨wf,entry,size⟩ := module_entry result
  have cert := checked_plan selected
  exact ⟨decode_emit_wgsl _ wf,wgsl_text_zero_float _ wf,a,selected,entry,size,cert,
         fun _ => line_publish _ cert⟩

end WrelaVerify.LineArtifact
