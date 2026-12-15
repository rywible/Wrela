/- Static conservation through the real source clock and statement
   interpreter. The law and initial sum are obtained from the declaration. -/
import WrelaVerify.ExecutionPlan
import WrelaVerify.HoldEffects

namespace WrelaVerify.FieldEffects
open WrelaLang WrelaCore WrelaIR ReadEffects

def checkDynamics (g : Guard) : Bool :=
  g.prog.dynamics.all (fun d => d.body.all (checkStmt g))

theorem tick_keeps (c : Watch) (m : Mem) (v : BitVec 32) (h4 : c.widthOK)
    (ht : c.region.seg ≠ .state ∨ 4 ≤ c.region.off) :
    Keeps c m ((tickLens.write m v).getD m) := by
  apply keepsWrite _ _ _ _ h4
  simp only [Outside,tickLens,MemLens.u32Lens]
  exact ht.imp Ne.symm fun h => Or.inl h

theorem step_keeps (g : Guard) (hg : g.Valid) (ht : g.col.region.seg ≠ .state ∨ 4 ≤ g.col.region.off)
    (hh : checkRefresh g = true) (hd : checkDynamics g = true) (m : Mem) (fuel : Nat) :
    Keeps g.col m (evalDeclStep g.prog g.lay m fuel).1 := by
  unfold evalDeclStep
  dsimp only
  apply Keeps.trans _ (tick_keeps _ _ _ hg.width ht)
  apply Keeps.trans _ (refresh_keeps g hg.width fuel _ false _ _ hh)
  apply fold_keeps g.col (β := Mem × Nat) (start := (m,0)) Prod.fst g.prog.dynamics
  rintro d hmem ⟨mm,di⟩
  dsimp only
  split
  · have hb := List.all_eq_true.mp hd d hmem
    exact body_keeps g .outer fuel d.body _ mm 0 ⟨rfl,rfl,rfl,True.intro⟩
      fun s h => checkStmt_sound g hg _ fuel (List.all_eq_true.mp hb s h)
  · exact .refl _ _

theorem steps_keep (g : Guard) (hg : g.Valid) (ht : g.col.region.seg ≠ .state ∨ 4 ≤ g.col.region.off)
    (hh : checkRefresh g = true) (hd : checkDynamics g = true) (m : Mem) (n : Nat) :
    Keeps g.col m (evalDeclSteps g.prog g.lay m n) := by
  induction n generalizing m with
  | zero => exact .refl _ _
  | succ n ih => exact (step_keeps g hg ht hh hd m 1024).trans (ih _)

def checkSum (p : TypedDeclProg) (lay : SoaLayout) (name : String) : Bool :=
  match p.laws.filter (·.name == name) with
  | [law] =>
    match sumGoal? law.expr with
    | some goal =>
      match lay.findCol goal.column with
      | some c =>
        let m := initDeclMem p lay
        c.elemBytes == 4 && c.elemTy == .i32 && c.card > 0 &&
          domainCardOf p.env goal.domain == some c.card &&
          (lay.pools.find? (fun pd => pd.poolName == goal.domain)).isNone &&
          (c.seg != .state || decide (4 ≤ c.off)) &&
          decide (c.off + c.card * 4 ≤ segmentLength m c.seg) &&
          colSum32 c m == goal.expected && stepsReadOnly p && checkRefresh ⟨p,lay,.sum c⟩ &&
          checkDynamics ⟨p,lay,.sum c⟩
      | none => false
    | none => false
  | _ => false

/-- Quantifies over every source tick including initialization and clock
    boundaries, with no premise about observed law values. -/
theorem checkSum_sound (p : TypedDeclProg) (lay : SoaLayout) (name : String)
    (ok : checkSum p lay name = true) :
    ∃ law, p.laws.filter (·.name == name) = [law] ∧
      ∀ (t : Nat) (types : List TypeDecl) (i : Nat),
        evalLawAt p lay types (evalDeclSteps p lay (initDeclMem p lay) t) law i = true := by
  unfold checkSum at ok
  split at ok <;> try contradiction
  rename_i law hl
  split at ok <;> try contradiction
  rename_i goal he
  split at ok <;> try contradiction
  rename_i c hc
  simp only [Bool.and_eq_true,Bool.or_eq_true,bne_iff_ne,beq_iff_eq,decide_eq_true_eq,
    Option.isNone_iff_eq_none] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h4,_⟩,_⟩,hn⟩,hpool⟩,ht⟩,hb⟩,hi⟩,hs⟩,hh⟩,hd⟩ := ok
  have hself : lay.findCol c.colName = some c := by
    have hname : c.colName = goal.column := beq_iff_eq.mp
      (List.find?_some (p := fun (x : SoaColumn) => x.colName == goal.column) hc)
    rw [hname,hc]
  refine ⟨law,hl,?_⟩
  intro t types i
  let g : Guard := ⟨p,lay,.sum c⟩
  have keep := steps_keep g ⟨hs,h4,hself⟩ ht hh hd (initDeclMem p lay) t hb
  unfold evalLawAt
  exact evalSumGoal _ _ _ _ _ he hc hn hpool rfl (keep.2.trans hi)

end WrelaVerify.FieldEffects

namespace WrelaVerify
open WrelaLang

def certifySum (p : TypedDeclProg) (lay : SoaLayout) (law : TypedLawDecl) : Bool :=
  proveSumLaw (WrelaIR.lowerToParIR p lay) law || FieldEffects.checkSum p lay law.name

/-- The exact disjunction used by the worker. Both paths imply a positive
    observation of the named law in the actual interpreter's query. -/
theorem certifySum_observed (p : TypedDeclProg) (lay : SoaLayout) (lw : TypedLawDecl)
    (h : certifySum p lay lw = true) (t : Nat) :
    (lw.name,true) ∈ evalLaws p lay (evalDeclSteps p lay (initDeclMem p lay) t) := by
  rcases Bool.or_eq_true_iff.mp h with had | hnew
  · unfold proveSumLaw at had
    split at had <;> try contradiction
    exact certifiedLaw_observed p lay lw.name _ had t
  · obtain ⟨law,hl,ok⟩ := FieldEffects.checkSum_sound _ _ _ hnew
    have hm : law ∈ p.laws.filter (·.name == lw.name) := by simp [hl]
    obtain ⟨mem,eq⟩ := List.mem_filter.mp hm
    rw [← List.zipIdx_map_fst 0 p.laws] at mem
    obtain ⟨⟨l,i⟩,hin,he⟩ := List.mem_map.mp mem
    change l = law at he
    subst l
    exact List.mem_map.mpr ⟨(law,i),hin,Prod.ext (beq_iff_eq.mp eq) (ok t _ i)⟩

end WrelaVerify
