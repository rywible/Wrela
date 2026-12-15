import WrelaBackends.WasmLoops

namespace WrelaBackends
open WrelaCore WrelaLang WrelaIR

private theorem foldSame (xs : List Nat) (m : Mem) {a b : Mem → Nat → Mem}
    (h : ∀ cm i, a cm i = b cm i) : xs.foldl a m = xs.foldl b m := by
  rw [show a = b from funext fun cm => funext (h cm)]

private theorem evalWasmStmt_eq_evalParStmt (p : ParProg) (budget : Nat) (hBud : 4097 ≤ budget) :
    ∀ (f : Nat) (st : ParStmt),
      wasmV2StmtExactFuel p.layout f st = true →
      ∀ (pf : Nat), f < pf →
      ∀ (ws : WasmStateV2) (mPrev : Mem) (tick : Nat),
        WFLayout p.layout.memLayout ws.mem →
        ws.ctrl = .normal → ws.stack = [] → 3 ≤ ws.locals.length →
        let ws' := evalWasmFuel p.layout.memLayout budget 4 (lowerParStmtToWasmFuel p.layout f st) ws
        ws'.ctrl = .normal ∧ ws'.stack = [] ∧ ws'.locals.length = ws.locals.length ∧
        WFLayout p.layout.memLayout ws'.mem ∧
        ws'.mem = (evalParStmt pf p tick mPrev ws.mem st).2 := by
  intro f
  induction f with
  | zero => intro st h; simp [wasmV2StmtExactFuel] at h
  | succ f' ih =>
      intro st hEx pf hpf ws mPrev tick hWf hC hS hL
      cases pf with
      | zero => omega
      | succ pf' =>
          cases st with
          | snapshot scs dcs =>
              cases scs with
              | nil =>
                  cases dcs with
                  | nil => exact ⟨hC, hS, rfl, hWf, rfl⟩
                  | cons _ _ => simp [wasmV2StmtExactFuel] at hEx
              | cons _ _ => simp [wasmV2StmtExactFuel] at hEx
          | parShear dom ap target op rhs =>
              cases ap with
              | some _ => simp [wasmV2StmtExactFuel] at hEx
              | none =>
                  unfold wasmV2StmtExactFuel at hEx
                  cases hFc : p.layout.findCol target.colPrefix with
                  | none => simp [hFc] at hEx
                  | some col =>
                      cases hRc : constRhsKernel? rhs with
                      | none => simp [hFc, hRc] at hEx
                      | some rhsC =>
                          simp only [hFc, hRc, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hEx
                          rcases hEx with ⟨⟨⟨⟨⟨hSeg, hTy0⟩, hEb⟩, hCard⟩, hBnd⟩, hSmall⟩
                          have hTy := declTy_i32_or_u32_of_beq target.ty hTy0
                          have hBase : segBaseOf p.layout.memLayout col.seg + col.off = col.off := by
                            rw [hSeg]; exact Nat.zero_add col.off
                          unfold lowerParStmtToWasmFuel
                          simp only [hFc, hRc, hBase]
                          have hRun := evalWasmShearSimdAndTail_eq p.types p.layout col target.colPrefix target.ty op rhsC
                            hFc hSeg hTy hEb (spaceCard dom) hCard hBnd hSmall ws hWf hC hL hS budget 4 (by omega) (by decide)
                          refine ⟨hRun.1, hRun.2.1, hRun.2.2.1, hRun.2.2.2.1, ?_⟩
                          rw [hRun.2.2.2.2]
                          change _ = (List.range (spaceCard dom)).foldl (fun cm i =>
                            writeSoaVal 16 p.types p.layout cm target.colPrefix target.ty i
                              (evalShearOp op target.ty (readSoaVal 16 p.types p.layout cm target.colPrefix target.ty i)
                                (evalPureKernel 1022 p mPrev cm i 0 i rhs))) ws.mem
                          apply foldSame; intro cm i
                          rcases readSoaVal_i32_u32_is_intV p.types p.layout cm target.colPrefix target.ty hTy i with ⟨z, hz⟩
                          rw [hz, evalPureKernel_of_constRhs 1022 (by decide) p mPrev cm i rhs rhsC hRc,
                              evalShearOp_mask_rhs op target.ty hTy z rhsC]
          | parMap dom ap _ outs kern =>
              cases ap with
              | some _ => simp [wasmV2StmtExactFuel] at hEx
              | none =>
                  cases outs with
                  | nil => simp [wasmV2StmtExactFuel] at hEx
                  | cons outCol restO =>
                      cases restO with
                      | cons _ _ => simp [wasmV2StmtExactFuel] at hEx
                      | nil =>
                          unfold wasmV2StmtExactFuel at hEx
                          cases hFc : p.layout.findCol outCol.colPrefix with
                          | none => simp [hFc] at hEx
                          | some col =>
                              cases hRc : constRhsKernel? kern with
                              | none => simp [hFc, hRc] at hEx
                              | some rhsC =>
                                  simp only [hFc, hRc, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hEx
                                  rcases hEx with ⟨⟨⟨⟨⟨hSeg, hTy0⟩, hEb⟩, hCard⟩, hBnd⟩, hSmall⟩
                                  have hTy := declTy_i32_or_u32_of_beq outCol.ty hTy0
                                  have hBase : segBaseOf p.layout.memLayout col.seg + col.off = col.off := by
                                    rw [hSeg]; exact Nat.zero_add col.off
                                  unfold lowerParStmtToWasmFuel
                                  simp only [hFc, hRc, hBase]
                                  have hRun := evalWasmMapConst_eq p.types p.layout col outCol.colPrefix outCol.ty rhsC
                                    hFc hSeg hTy hEb (spaceCard dom) hCard hBnd hSmall ws hWf hC hL hS budget 4 (by omega) (by decide)
                                  refine ⟨hRun.1, hRun.2.1, hRun.2.2.1, hRun.2.2.2.1, ?_⟩
                                  rw [hRun.2.2.2.2]
                                  change _ = (List.range (spaceCard dom)).foldl (fun cm i =>
                                    writeSoaVal 16 p.types p.layout cm outCol.colPrefix outCol.ty i
                                      (evalPureKernel 256 p mPrev cm i 0 i kern)) ws.mem
                                  apply foldSame; intro cm i
                                  rw [evalPureKernel_of_constRhs 256 (by decide) p mPrev cm i kern rhsC hRc]
          | clockGate clk body =>
              cases clk with
              | clk _ => simp [wasmV2StmtExactFuel] at hEx
              | always =>
                  simp only [wasmV2StmtExactFuel, List.all_eq_true] at hEx
                  unfold lowerParStmtToWasmFuel
                  have hBody : ∀ (bs : List ParStmt),
                      (∀ s ∈ bs, wasmV2StmtExactFuel p.layout f' s = true) →
                      ∀ (w0 : WasmStateV2) (mp0 : Mem),
                        WFLayout p.layout.memLayout w0.mem →
                        w0.ctrl = .normal → w0.stack = [] → 3 ≤ w0.locals.length →
                        let w' := evalWasmFuel p.layout.memLayout budget 4
                          (bs.flatMap (lowerParStmtToWasmFuel p.layout f')) w0
                        w'.ctrl = .normal ∧ w'.stack = [] ∧ w'.locals.length = w0.locals.length ∧
                        WFLayout p.layout.memLayout w'.mem ∧
                        w'.mem = (bs.foldl (fun (a, b) s => evalParStmt pf' p tick a b s) (mp0, w0.mem)).2 := by
                    intro bs
                    induction bs with
                    | nil => intro _ w0 mp0 hW hC0 hS0 _; simp [evalWasmFuel, evalWasmSeqWith, hC0, hS0, hW]
                    | cons s tl ihl =>
                        intro hall w0 mp0 hW hC0 hS0 hL0
                        simp only [List.flatMap_cons, List.foldl_cons]
                        have hsEx := hall s (by simp)
                        have hStep := ih s hsEx pf' (by omega) w0 mp0 tick hW hC0 hS0 hL0
                        have hSplit : evalWasmFuel p.layout.memLayout budget 4
                            (lowerParStmtToWasmFuel p.layout f' s ++ tl.flatMap (lowerParStmtToWasmFuel p.layout f')) w0 =
                            evalWasmFuel p.layout.memLayout budget 4 (tl.flatMap (lowerParStmtToWasmFuel p.layout f'))
                              (evalWasmFuel p.layout.memLayout budget 4 (lowerParStmtToWasmFuel p.layout f' s) w0) := by
                          unfold evalWasmFuel; exact evalWasmSeq_append _ _ _ _ _ w0
                        rw [hSplit]
                        let w1 := evalWasmFuel p.layout.memLayout budget 4 (lowerParStmtToWasmFuel p.layout f' s) w0
                        have hRec := ihl (fun x hx => hall x (List.mem_cons_of_mem s hx)) w1
                          (evalParStmt pf' p tick mp0 w0.mem s).1 hStep.2.2.2.1 hStep.1 hStep.2.1 (by exact hStep.2.2.1.symm ▸ hL0)
                        refine ⟨hRec.1, hRec.2.1, hRec.2.2.1.trans hStep.2.2.1, hRec.2.2.2.1, ?_⟩
                        rw [hRec.2.2.2.2, hStep.2.2.2.2]
                  exact hBody body hEx ws mPrev hWf hC hS hL
          | _ => simp [wasmV2StmtExactFuel] at hEx
/-- Multi-tick `ParIR` execution (`evalParIRSteps`). -/
def evalParIRSteps (p : ParProg) (m : Mem) : Nat → Mem
  | 0 => m
  | t + 1 =>
      match evalParIR p m 1024 with
      | some (m', _) => evalParIRSteps p m' t
      | none => m

private theorem lowerParStmtToWasmFuel_wf (lay : SoaLayout) :
    ∀ (f : Nat) (st : ParStmt),
      wasmV2StmtExactFuel lay f st = true →
      wfWasmInstrListFuel 4 (lowerParStmtToWasmFuel lay f st) = true := by
  intro f
  induction f with
  | zero => intro st h; simp [wasmV2StmtExactFuel] at h
  | succ f' ih =>
      intro st hEx
      cases st with
      | snapshot scs dcs =>
          cases scs with
          | nil =>
              cases dcs with
              | nil => rfl
              | cons _ _ => simp [wasmV2StmtExactFuel] at hEx
          | cons _ _ => simp [wasmV2StmtExactFuel] at hEx
      | parShear dom ap target op rhs =>
          cases ap with
          | some _ => simp [wasmV2StmtExactFuel] at hEx
          | none =>
              unfold wasmV2StmtExactFuel at hEx
              cases hFc : lay.findCol target.colPrefix with
              | none => simp [hFc] at hEx
              | some col =>
                  cases hRc : constRhsKernel? rhs with
                  | none => simp [hFc, hRc] at hEx
                  | some rhsC =>
                      simp only [hFc, hRc, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hEx
                      rcases hEx with ⟨⟨⟨⟨⟨hSeg, _⟩, _⟩, _⟩, _⟩, hSmall⟩
                      unfold lowerParStmtToWasmFuel
                      simp only [hFc, hRc, show segBaseOf lay.memLayout col.seg + col.off = col.off by rw [hSeg]; exact Nat.zero_add col.off]
                      exact emitWasmShear_wf col.off (spaceCard dom) op rhsC hSmall
      | parMap dom ap _ outs kern =>
          cases ap with
          | some _ => simp [wasmV2StmtExactFuel] at hEx
          | none =>
              cases outs with
              | nil => simp [wasmV2StmtExactFuel] at hEx
              | cons outCol restO =>
                  cases restO with
                  | cons _ _ => simp [wasmV2StmtExactFuel] at hEx
                  | nil =>
                      unfold wasmV2StmtExactFuel at hEx
                      cases hFc : lay.findCol outCol.colPrefix with
                      | none => simp [hFc] at hEx
                      | some col =>
                          cases hRc : constRhsKernel? kern with
                          | none => simp [hFc, hRc] at hEx
                          | some rhsC =>
                              simp only [hFc, hRc, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hEx
                              rcases hEx with ⟨⟨⟨⟨⟨hSeg, _⟩, _⟩, _⟩, _⟩, hSmall⟩
                              unfold lowerParStmtToWasmFuel
                              simp only [hFc, hRc, show segBaseOf lay.memLayout col.seg + col.off = col.off by rw [hSeg]; exact Nat.zero_add col.off]
                              exact emitWasmMap_wf col.off (spaceCard dom) rhsC hSmall
      | clockGate clk body =>
          cases clk with
          | clk _ => simp [wasmV2StmtExactFuel] at hEx
          | always =>
              simp only [wasmV2StmtExactFuel, List.all_eq_true] at hEx
              unfold lowerParStmtToWasmFuel
              induction body with
              | nil => rfl
              | cons s tl ihl =>
                  simp only [List.flatMap_cons]
                  exact wfWasmInstrListFuel_append 4 _ _ (ih s (hEx s (by simp)))
                    (ihl (fun x hx => hEx x (List.mem_cons_of_mem s hx)))
      | _ => simp [wasmV2StmtExactFuel] at hEx

/-- **Theorem (`lowerParToWasmV2_wf`)**:
    Every `ParProg` in `wasmV2ExactFrag` (within 16 MB code size) lowers to a `wfWasmV2` module
    passing `decode_encode_wasmV2` and `passesBinaryAuditV2`! -/
theorem lowerParToWasmV2_wf (p : ParProg) (hEx : wasmV2ExactFrag p = true)
    (hLen : (wasmEncInstrListFuel 32 (lowerParToWasmV2 p).body).length < 2 ^ 24) :
    wfWasmV2 (lowerParToWasmV2 p) = true := by
  unfold wasmV2ExactFrag at hEx
  simp only [Bool.and_eq_true, List.all_eq_true] at hEx
  have hStmtsWf : wfWasmInstrListFuel 4 (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8)) = true := by
    have hgo : ∀ ss : List ParStmt, (∀ s ∈ ss, wasmV2StmtExactFuel p.layout 8 s = true) →
        wfWasmInstrListFuel 4 (ss.flatMap (lowerParStmtToWasmFuel p.layout 8)) = true := by
      intro ss; induction ss with
      | nil => intro _; rfl
      | cons s tl ih =>
          intro hall; simp only [List.flatMap_cons]
          exact wfWasmInstrListFuel_append 4 _ _
            (lowerParStmtToWasmFuel_wf p.layout 8 s (hall s (by simp)))
            (ih (fun x hx => hall x (List.mem_cons_of_mem s hx)))
    exact hgo p.stmts hEx.2
  have hTickWf : wfWasmInstrListFuel 4 (if p.advanceTick then emitWasmAdvanceTick else []) = true := by
    cases p.advanceTick <;> rfl
  have hBodyWf4 : wfWasmInstrListFuel 4 (lowerParToWasmV2 p).body = true := by
    unfold lowerParToWasmV2
    exact wfWasmInstrListFuel_append 4 _ _ (wfWasmInstrListFuel_append 4 _ _ hStmtsWf hTickWf) rfl
  have hBodyWf32 : wfWasmInstrListFuel 32 (lowerParToWasmV2 p).body = true :=
    wfWasmInstrListFuel_mono 4 32 (by decide) _ hBodyWf4
  unfold wfWasmV2
  simp only [Bool.and_eq_true, decide_eq_true_eq, hBodyWf32, hLen]
  simp [lowerParToWasmV2, wfWasmName]
  all_goals first | omega | decide

private def noLocal0InstrWith (recCheck : List WasmInstrV2 → Bool) : WasmInstrV2 → Bool
  | .localSet 0 => false
  | .localTee 0 => false
  | .block b => recCheck b
  | .loop b => recCheck b
  | .ifElse tb eb => recCheck tb && recCheck eb
  | _ => true

private def noLocal0Fuel : Nat → List WasmInstrV2 → Bool
  | 0, [] => true
  | 0, _ => false
  | f + 1, is => is.all (noLocal0InstrWith (noLocal0Fuel f))

private theorem noLocal0Fuel_append (f : Nat) (xs ys : List WasmInstrV2)
    (hx : noLocal0Fuel f xs = true) (hy : noLocal0Fuel f ys = true) :
    noLocal0Fuel f (xs ++ ys) = true := by
  cases f with
  | zero =>
      cases xs with
      | nil => exact hy
      | cons _ _ => simp [noLocal0Fuel] at hx
  | succ f' =>
      simp only [noLocal0Fuel, List.all_append, Bool.and_eq_true]
      exact ⟨hx, hy⟩

private theorem noLocal0Fuel_mono : ∀ (f1 f2 : Nat), f1 ≤ f2 →
    ∀ is, noLocal0Fuel f1 is = true → noLocal0Fuel f2 is = true := by
  intro f1
  induction f1 with
  | zero =>
      intro f2 _ is h
      cases is with
      | nil => cases f2 <;> rfl
      | cons _ _ => simp [noLocal0Fuel] at h
  | succ f1' ih =>
      intro f2 hle is h
      cases f2 with
      | zero => omega
      | succ f2' =>
          simp only [noLocal0Fuel, List.all_eq_true] at h ⊢
          intro i hi
          have h1 := h i hi
          cases i with
          | block b => exact ih f2' (by omega) b h1
          | loop b => exact ih f2' (by omega) b h1
          | ifElse tb eb =>
              simp only [noLocal0InstrWith, Bool.and_eq_true] at h1 ⊢
              exact ⟨ih f2' (by omega) tb h1.1, ih f2' (by omega) eb h1.2⟩
          | localSet idx | localTee idx => cases idx <;> exact h1
          | _ => exact h1

private theorem evalWasmInstr_preserves_local0 (L : MemoryLayout)
    (sub loopF : List WasmInstrV2 → WasmStateV2 → WasmStateV2)
    (f : Nat)
    (hSub : ∀ bs st, noLocal0Fuel f bs = true → (sub bs st).locals.getD 0 (.i32 0#32) = st.locals.getD 0 (.i32 0#32))
    (hLoop : ∀ bs st, noLocal0Fuel f bs = true → (loopF bs st).locals.getD 0 (.i32 0#32) = st.locals.getD 0 (.i32 0#32))
    (i : WasmInstrV2) (hi : noLocal0InstrWith (noLocal0Fuel f) i = true) (st : WasmStateV2) :
    (evalWasmInstrWith L sub loopF st i).locals.getD 0 (.i32 0#32) = st.locals.getD 0 (.i32 0#32) := by
  cases i with
  | localSet idx =>
      cases idx with
      | zero => simp [noLocal0InstrWith] at hi
      | succ idx' =>
          unfold evalWasmInstrWith
          cases st.stack with
          | nil => rfl
          | cons v rest => exact listSetAt_getD_ne st.locals (idx' + 1) 0 v (.i32 0#32) (by omega)
  | localTee idx =>
      cases idx with
      | zero => simp [noLocal0InstrWith] at hi
      | succ idx' =>
          unfold evalWasmInstrWith
          cases st.stack with
          | nil => rfl
          | cons v rest => exact listSetAt_getD_ne st.locals (idx' + 1) 0 v (.i32 0#32) (by omega)
  | block b =>
      unfold evalWasmInstrWith; dsimp only
      have hb := hSub b st hi
      split <;> exact hb
  | loop b => exact hLoop b st hi
  | ifElse tb eb =>
      simp only [noLocal0InstrWith, Bool.and_eq_true] at hi
      unfold evalWasmInstrWith
      cases st.stack with
      | nil => rfl
      | cons v rest =>
          dsimp only
          by_cases hc : (v.asI32 != 0#32) = true
          · rw [ite_eq_left hc]; split <;> exact hSub tb { st with stack := rest } hi.1
          · rw [ite_eq_right hc]; split <;> exact hSub eb { st with stack := rest } hi.2
  | _ =>
      simp only [evalWasmInstrWith] <;> repeat' first | rfl | split

private theorem evalWasmFuel_preserves_local0 (L : MemoryLayout) (budget : Nat) :
    ∀ (d : Nat) (is : List WasmInstrV2) (st : WasmStateV2),
      noLocal0Fuel d is = true →
      (evalWasmFuel L budget d is st).locals.getD 0 (.i32 0#32) = st.locals.getD 0 (.i32 0#32) := by
  intro d
  induction d with
  | zero => intro _ _ _; rfl
  | succ d' ih =>
      have hLoop : ∀ (b : Nat) (body : List WasmInstrV2) (st : WasmStateV2),
          noLocal0Fuel d' body = true →
          (evalWasmLoopFuel L (evalWasmFuel L budget d') b body st).locals.getD 0 (.i32 0#32) =
          st.locals.getD 0 (.i32 0#32) := by
        intro b; induction b with
        | zero => intro _ _ _; rfl
        | succ b' ihb =>
            intro body st hbd
            unfold evalWasmLoopFuel; dsimp only
            have h1 := ih body st hbd
            cases hC : (evalWasmFuel L budget d' body st).ctrl with
            | branch n =>
                cases n with
                | zero =>
                    have h2 := ihb body { evalWasmFuel L budget d' body st with ctrl := .normal } hbd
                    exact h2.trans h1
                | succ _ => exact h1
            | normal => exact h1
            | returned => exact h1
      intro is
      induction is with
      | nil => intro _ _; rfl
      | cons i tl ihtl =>
          intro st hall
          simp only [noLocal0Fuel, List.all_cons, Bool.and_eq_true] at hall
          unfold evalWasmFuel evalWasmSeqWith
          split
          · rfl
          · have h1 := evalWasmInstr_preserves_local0 L (evalWasmFuel L budget d')
              (evalWasmLoopFuel L (evalWasmFuel L budget d') budget) d' ih (hLoop budget) i hall.1 st
            have h2 := ihtl (evalWasmInstrWith L (evalWasmFuel L budget d')
              (evalWasmLoopFuel L (evalWasmFuel L budget d') budget) st i) hall.2
            exact h2.trans h1

private theorem lowerParStmtToWasmFuel_noLocal0 (lay : SoaLayout) :
    ∀ (f : Nat) (st : ParStmt), noLocal0Fuel 4 (lowerParStmtToWasmFuel lay f st) = true := by
  intro f
  induction f with
  | zero => intro _; rfl
  | succ f' ih =>
      intro st
      cases st with
      | snapshot scs dcs =>
          cases scs <;> cases dcs <;> rfl
      | parShear dom ap target op rhs =>
          cases ap with
          | some _ => rfl
          | none =>
              unfold lowerParStmtToWasmFuel
              cases lay.findCol target.colPrefix with
              | none => rfl
              | some col =>
                  cases constRhsKernel? rhs with
                  | none => rfl
                  | some c =>
                      unfold emitWasmShearI32SimdAndTail
                      apply noLocal0Fuel_append 4
                      · split
                        · rfl
                        · cases op <;> rfl
                      · split
                        · rfl
                        · cases op <;> rfl
      | parMap dom ap _ outs kern =>
          cases ap with
          | some _ => rfl
          | none =>
              cases outs with
              | nil => rfl
              | cons outCol restO =>
                  cases restO with
                  | cons _ _ => rfl
                  | nil =>
                      unfold lowerParStmtToWasmFuel
                      cases lay.findCol outCol.colPrefix with
                      | none => rfl
                      | some col =>
                          cases constRhsKernel? kern with
                          | none => rfl
                          | some c =>
                              simp only [emitWasmMapConstI32]
                              split <;> rfl
      | clockGate clk body =>
          cases clk with
          | clk _ => rfl
          | always =>
              unfold lowerParStmtToWasmFuel
              induction body with
              | nil => rfl
              | cons s tl ihl =>
                  simp only [List.flatMap_cons]
                  exact noLocal0Fuel_append 4 _ _ (ih s) ihl
      | _ => rfl

private theorem lowerParStmts_noLocal0 (lay : SoaLayout) (ss : List ParStmt) :
    noLocal0Fuel 4 (ss.flatMap (lowerParStmtToWasmFuel lay 8)) = true := by
  induction ss with
  | nil => rfl
  | cons s tl ih =>
      simp only [List.flatMap_cons]
      exact noLocal0Fuel_append 4 _ _ (lowerParStmtToWasmFuel_noLocal0 lay 8 s) ih

private theorem evalWasmStmts_eq_evalParStmts (p : ParProg) (loopBudget : Nat) (hBud : 4097 ≤ loopBudget)
    (pf : Nat) (hpf : 8 < pf) (tick : Nat) :
    ∀ (ss : List ParStmt),
      (∀ s ∈ ss, wasmV2StmtExactFuel p.layout 8 s = true) →
      ∀ (w0 : WasmStateV2) (mp0 : Mem),
        WFLayout p.layout.memLayout w0.mem →
        w0.ctrl = .normal → w0.stack = [] → 3 ≤ w0.locals.length →
        let w' := evalWasmFuel p.layout.memLayout loopBudget 4
          (ss.flatMap (lowerParStmtToWasmFuel p.layout 8)) w0
        w'.ctrl = .normal ∧ w'.stack = [] ∧ w'.locals.length = w0.locals.length ∧
        WFLayout p.layout.memLayout w'.mem ∧
        w'.mem = (ss.foldl (fun (a, b) s => evalParStmt pf p tick a b s) (mp0, w0.mem)).2 := by
  intro ss
  induction ss with
  | nil => intro _ w0 mp0 hW hC0 hS0 _; simp [evalWasmFuel, evalWasmSeqWith, hC0, hS0, hW]
  | cons s tl ih =>
      intro hall w0 mp0 hW hC0 hS0 hL0
      simp only [List.flatMap_cons, List.foldl_cons]
      have hStep := evalWasmStmt_eq_evalParStmt p loopBudget hBud 8 s (hall s (by simp)) pf hpf w0 mp0 tick hW hC0 hS0 hL0
      have hSplit : evalWasmFuel p.layout.memLayout loopBudget 4
          (lowerParStmtToWasmFuel p.layout 8 s ++ tl.flatMap (lowerParStmtToWasmFuel p.layout 8)) w0 =
          evalWasmFuel p.layout.memLayout loopBudget 4 (tl.flatMap (lowerParStmtToWasmFuel p.layout 8))
            (evalWasmFuel p.layout.memLayout loopBudget 4 (lowerParStmtToWasmFuel p.layout 8 s) w0) := by
        unfold evalWasmFuel; exact evalWasmSeq_append _ _ _ _ _ w0
      rw [hSplit]
      let w1 := evalWasmFuel p.layout.memLayout loopBudget 4 (lowerParStmtToWasmFuel p.layout 8 s) w0
      have hRec := ih (fun x hx => hall x (List.mem_cons_of_mem s hx)) w1
        (evalParStmt pf p tick mp0 w0.mem s).1 hStep.2.2.2.1 hStep.1 hStep.2.1 (by exact hStep.2.2.1.symm ▸ hL0)
      refine ⟨hRec.1, hRec.2.1, hRec.2.2.1.trans hStep.2.2.1, hRec.2.2.2.1, ?_⟩
      rw [hRec.2.2.2.2, hStep.2.2.2.2]

/-- **Theorem (`lowerParToWasmV2_matches_evalParIR_budget`)**:
    Single-tick BIT-EXACT memory & `stateHash` parity between executing the decoded `.wasm`
    module `lowerParToWasmV2 p` on our genuine Wasm stack machine (`evalWasmV2Step`, which NEVER
    sees `p`!) and `evalParIR p m pf`, for any `loopBudget ≥ 4097` and `pf > 8`. -/
theorem lowerParToWasmV2_matches_evalParIR_budget (p : ParProg) (hEx : wasmV2ExactFrag p = true)
    (loopBudget : Nat) (hBud : 4097 ≤ loopBudget)
    (pf : Nat) (hpf : 8 < pf)
    (m : Mem) (hWf : WFLayout p.layout.memLayout m) :
    let tick := (tickLens.read m).map BitVec.toNat |>.getD 0
    let mWasm := evalWasmV2Step (lowerParToWasmV2 p) p.layout.memLayout m tick loopBudget
    WFLayout p.layout.memLayout mWasm ∧
    evalParIR p m pf = some (mWasm, stateHash mWasm) := by
  unfold wasmV2ExactFrag at hEx
  simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, List.all_eq_true] at hEx
  rcases hEx with ⟨⟨⟨hNoHold, h4⟩, _⟩, hAll⟩
  let tick := (tickLens.read m).map BitVec.toNat |>.getD 0
  let st0 : WasmStateV2 :=
    { stack := [], locals := [.i32 (BitVec.ofNat 32 tick), .i32 0#32, .v128 0#64 0#64],
      mem := m, ctrl := .normal }
  have hA := evalWasmStmts_eq_evalParStmts p loopBudget hBud pf hpf tick p.stmts hAll st0 m hWf rfl rfl (show 3 ≤ 3 by decide)
  have hLoc0 : (evalWasmFuel p.layout.memLayout loopBudget 4
      (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8)) st0).locals.getD 0 (.i32 0#32) =
      .i32 (BitVec.ofNat 32 tick) :=
    evalWasmFuel_preserves_local0 p.layout.memLayout loopBudget 4 _ st0 (lowerParStmts_noLocal0 p.layout p.stmts)
  dsimp only [evalWasmV2Step, lowerParToWasmV2]
  have hSplit1 : evalWasmFuel p.layout.memLayout loopBudget 4
      (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8) ++
        (if p.advanceTick then emitWasmAdvanceTick else []) ++ [.i32Const 0]) st0 =
      evalWasmFuel p.layout.memLayout loopBudget 4 [.i32Const 0]
        (evalWasmFuel p.layout.memLayout loopBudget 4 (if p.advanceTick then emitWasmAdvanceTick else [])
          (evalWasmFuel p.layout.memLayout loopBudget 4 (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8)) st0)) := by
    unfold evalWasmFuel
    simp only [evalWasmSeq_append]; rfl
  have hMemFinal :
      (evalWasmFuel p.layout.memLayout loopBudget 4
        (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8) ++
          (if p.advanceTick then emitWasmAdvanceTick else []) ++ [.i32Const 0]) st0).mem =
      (evalWasmFuel p.layout.memLayout loopBudget 4 (if p.advanceTick then emitWasmAdvanceTick else [])
        (evalWasmFuel p.layout.memLayout loopBudget 4 (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8)) st0)).mem := by
    rw [hSplit1]
    let w2 := evalWasmFuel p.layout.memLayout loopBudget 4 (if p.advanceTick then emitWasmAdvanceTick else [])
      (evalWasmFuel p.layout.memLayout loopBudget 4 (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8)) st0)
    change (evalWasmFuel p.layout.memLayout loopBudget 4 [.i32Const 0] w2).mem = w2.mem
    unfold evalWasmFuel evalWasmSeqWith
    split <;> rfl
  change WFLayout p.layout.memLayout (evalWasmFuel p.layout.memLayout loopBudget 4
    (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8) ++
      (if p.advanceTick then emitWasmAdvanceTick else []) ++ [.i32Const 0]) st0).mem ∧
    evalParIR p m pf = some (
      (evalWasmFuel p.layout.memLayout loopBudget 4
        (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8) ++
          (if p.advanceTick then emitWasmAdvanceTick else []) ++ [.i32Const 0]) st0).mem,
      stateHash (evalWasmFuel p.layout.memLayout loopBudget 4
        (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8) ++
          (if p.advanceTick then emitWasmAdvanceTick else []) ++ [.i32Const 0]) st0).mem)
  rw [hMemFinal]
  let w1 := evalWasmFuel p.layout.memLayout loopBudget 4 (p.stmts.flatMap (lowerParStmtToWasmFuel p.layout 8)) st0
  cases hAdv : p.advanceTick with
  | false =>
      simp only [Bool.false_eq_true, ↓reduceIte, evalWasmFuel, evalWasmSeqWith]
      refine ⟨hA.2.2.2.1, ?_⟩
      unfold evalParIR
      simp only [hNoHold, hAdv, Bool.false_eq_true, ↓reduceIte]
      have hm1 : (p.stmts.foldl (fun (mp, cm) s => evalParStmt pf p tick mp cm s) (m, m)).2 = w1.mem :=
        hA.2.2.2.2.symm
      rw [hm1]; rfl
  | true =>
      simp only [↓reduceIte]
      have hTick := evalWasmAdvanceTick_eq p.layout.memLayout h4 tick w1 hA.2.2.2.1 hA.1 hA.2.1 hLoc0 loopBudget 4 (by decide)
      refine ⟨hTick.2.2.2.1, ?_⟩
      unfold evalParIR
      simp only [hNoHold, hAdv, Bool.false_eq_true, ↓reduceIte]
      have hm1 : (p.stmts.foldl (fun (mp, cm) s => evalParStmt pf p tick mp cm s) (m, m)).2 = w1.mem :=
        hA.2.2.2.2.symm
      rw [hm1, hTick.2.2.2.2]

/-- **Theorem (`lowerParToWasmV2_matches_evalParIR`)**:
    Single-tick BIT-EXACT memory & `stateHash` parity at default loop budget (`wasmV2DefaultBudget`). -/
theorem lowerParToWasmV2_matches_evalParIR (p : ParProg) (hEx : wasmV2ExactFrag p = true)
    (m : Mem) (hWf : WFLayout p.layout.memLayout m) :
    let tick := (tickLens.read m).map BitVec.toNat |>.getD 0
    let mWasm := evalWasmV2Step (lowerParToWasmV2 p) p.layout.memLayout m tick
    WFLayout p.layout.memLayout mWasm ∧
    evalParIR p m 1024 = some (mWasm, stateHash mWasm) :=
  lowerParToWasmV2_matches_evalParIR_budget p hEx wasmV2DefaultBudget (by decide) 1024 (by decide) m hWf

/-- **Theorem (`lowerParToWasmV2_matches_evalParIRSteps`)**:
    Multi-tick (`∀ T : Nat`) BIT-EXACT `Mem` (and therefore `state`, `output`, `stateHash`) parity
    between executing the decoded W3C `.wasm` binary `lowerParToWasmV2 p` under `evalWasmV2Ticks`
    and `evalParIRSteps p m0 T`! -/
theorem lowerParToWasmV2_matches_evalParIRSteps (p : ParProg) (hEx : wasmV2ExactFrag p = true) :
    ∀ (T : Nat) (m0 : Mem), WFLayout p.layout.memLayout m0 →
      evalWasmV2Ticks (lowerParToWasmV2 p) p.layout.memLayout m0 T = evalParIRSteps p m0 T := by
  intro T
  induction T with
  | zero => intro _ _; rfl
  | succ t' ih =>
      intro m0 hWf
      unfold evalWasmV2Ticks evalParIRSteps
      have h1 := lowerParToWasmV2_matches_evalParIR p hEx m0 hWf
      rw [h1.2]
      exact ih _ h1.1

/-! ## 7. Anti-Vacuity Positive & Adversarial Negative Witnesses -/

private def witnessWasmLayout : MemoryLayout :=
  { stateBytes := 128, inputBytes := 16, tableBytes := 16,
    outputBytes := 16, evalBytes := 16, scratchBytes := 16 }

private def witnessWasmMem : Mem :=
  { state := zeroBytes 128, input := zeroBytes 16, table := zeroBytes 16,
    output := zeroBytes 16, evalSeg := zeroBytes 16, scratch := zeroBytes 16 }

private theorem wfLayout_witnessWasmMem : WFLayout witnessWasmLayout witnessWasmMem := by
  intro seg; cases seg <;> rfl

private def witnessWasmCol : ColRef :=
  { colPrefix := "field.x", ty := .i32, dom := "N5", card := 5 }

private def witnessWasmProg : ParProg :=
  { worldName := "WasmV2Witness",
    prog := { name := "WasmV2Witness", env := {}, raw := { name := "WasmV2Witness", items := [], span := Span.empty },
              steps := [], dynamics := [], laws := [], probes := [], tests := [], span := Span.empty },
    types := [],
    layout := { worldName := "WasmV2Witness",
                columns := [{ colName := "field.x", seg := .state, elemTy := .i32, elemBytes := 4, card := 5, off := 64, bytes := 20 }],
                pools := [], channels := [], htables := [], coldBanks := [], holdSlots := [],
                usedStateBytes := 84, usedInputBytes := 0, usedTableBytes := 0, usedOutputBytes := 0,
                memLayout := witnessWasmLayout },
    stmts := [
      .clockGate .always [
        .snapshot [] [],
        .parShear (.fin 5) none witnessWasmCol .addEq (.addConst 7 .i32),
        .parShear (.fin 5) none witnessWasmCol .xorEq (.xorConst 3 .i32)
      ]
    ],
    refreshHolds := false,
    advanceTick := true }

private def witnessWasmChecks : Bool :=
  let wmod := lowerParToWasmV2 witnessWasmProg
  let bs := encodeWasmV2 wmod
  let bl := byteList bs
  let badFloatBytes : ByteArray := ofBytesList (wasmMagicHeader ++ [0x01, 0x05, 0x01, 0x60, 0x01, 0x7D, 0x00])
  let mWasm := evalWasmV2Ticks wmod witnessWasmLayout witnessWasmMem 4 16
  wasmV2ExactFrag witnessWasmProg &&
  wfWasmV2 wmod &&
  (bl.take 8 == wasmMagicHeader) &&
  (bl.any (· == 0xFD)) &&
  (decodeAuditWasmV2 bs == some wmod) &&
  passesBinaryAuditV2 bs &&
  !passesBinaryAuditV2 badFloatBytes &&
  (readColU32 witnessWasmProg.layout mWasm "field.x" 0 != 0) &&
  (readColU32 witnessWasmProg.layout mWasm "field.x" 4 == readColU32 witnessWasmProg.layout mWasm "field.x" 0)

#guard witnessWasmChecks

theorem witness_wasmV2_v128_and_roundtrip (T : Nat) :
    evalWasmV2Ticks (lowerParToWasmV2 witnessWasmProg) witnessWasmLayout witnessWasmMem T =
      evalParIRSteps witnessWasmProg witnessWasmMem T :=
  lowerParToWasmV2_matches_evalParIRSteps witnessWasmProg (by decide) T witnessWasmMem wfLayout_witnessWasmMem

end WrelaBackends
