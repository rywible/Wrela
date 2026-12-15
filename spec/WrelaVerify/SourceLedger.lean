/- Read the law and all account names from the same elaborated world.
   The certifier never takes a claimed total or a selected body on trust. -/
import WrelaVerify.SourceConduction

namespace WrelaVerify.Ledger
open WrelaCore WrelaLang ReadEffects

def inventory (p : TypedDeclProg) (lay : SoaLayout) (names : List String) (n expected : Nat) : Bool :=
  match names with
  | [] => false
  | [name] => Conduction.check p lay name n expected
  | _ :: _ :: _ => checkLedger p lay (entries names (List.range n)) expected

theorem inventory_sound (p : TypedDeclProg) (lay : SoaLayout) (names : List String)
    (n expected : Nat) (pos : 0 < n) (ok : inventory p lay names n expected = true) (t : Nat) :
    let ks := entries names (List.range n)
    let m := evalDeclSteps p lay (initDeclMem p lay) t
    Valid lay ks ∧ stepsReadOnly p = true ∧ Safe lay ks m ∧ total lay m ks = (expected : Int) := by
  unfold inventory at ok
  split at ok
  · contradiction
  · exact Conduction.check_sound _ _ _ _ _ pos ok t
  · have result := ledger_sound p expected ok t
    simp only [checkLedger,Bool.and_eq_true] at ok
    exact ⟨checked_sound ok.1.1.1,ok.1.2,result⟩

def checkQuery (p : TypedDeclProg) (lay : SoaLayout) (k : Nat) : TypedExpr → Bool
  | .binop _ .bool _ _ .eq
      (.soacReduce _ .i32 _ _ .add (.lit _ .i32 _ _ 0)
        (.forExpr _ .i32 _ _ lane dom e)) (.lit _ .i32 _ _ expected) =>
    match domainCardOf p.env dom, fields lane dom k e with
    | some n,some names =>
      (lay.pools.find? (·.poolName == dom)).isNone && n > 0 && inventory p lay names n expected
    | _,_ => false
  | _ => false

theorem query_sound (ctx : EvalCtx) (e : TypedExpr) (k : Nat) (depth : k+1 ≤ 1021)
    (live : ctx.inPrev = false) (ok : checkQuery ctx.prog ctx.lay k e = true) (t : Nat) :
    let m := evalDeclSteps ctx.prog ctx.lay (initDeclMem ctx.prog ctx.lay) t
    (evalTypedExpr 1024 ctx m e).1.asBool = true := by
  unfold checkQuery at ok
  split at ok <;> try contradiction
  rename_i _ _ _ _ _ _ _ _ _ sp ck sc lane dom body nsp nck nsc expected
  split at ok <;> try contradiction
  rename_i n names hn read
  simp only [Bool.and_eq_true,Option.isNone_iff_eq_none] at ok
  obtain ⟨⟨pool,pos⟩,ledger⟩ := ok
  obtain ⟨v,quiet,s,sum⟩ := inventory_sound ctx.prog ctx.lay names n expected
    (of_decide_eq_true pos) ledger t
  let m := evalDeclSteps ctx.prog ctx.lay (initDeclMem ctx.prog ctx.lay) t
  have rows := read_rows k 1021 depth ((ctx.childHold "l").childHold "s") m lane dom body
    names sp ck sc n live quiet hn pool read v s
  have fold := fold_exact names (List.range n) v s 0 (Int.le_refl _) (by simpa using s.cap)
  have cap : (expected : Int) ≤ ceiling := sum ▸ s.cap
  simp only [Int.zero_add,sum] at fold
  dsimp only
  rw [evalTypedExpr]
  dsimp only
  rw [evalTypedExpr]
  dsimp only
  rw [evalTypedExpr]
  dsimp only
  have init (c : EvalCtx) (a : Span) (b : ClockId) (d : BlanketScope) :
      evalTypedExpr 1022 c m (.lit a .i32 b d 0) = (.intV 0,m) := rfl
  rw [init]
  dsimp only
  erw [rows]
  dsimp only
  erw [fold]
  change ((expected : Int) == maskDeclInt .i32 expected) = true
  rw [mask_id (by omega) cap]
  exact beq_self_eq_true _

def certify (p : TypedDeclProg) (lay : SoaLayout) (name : String) : Bool :=
  match p.laws.filter (·.name == name) with
  | [lw] => checkQuery p lay 64 lw.expr
  | _ => false

theorem observed (p : TypedDeclProg) (lay : SoaLayout) (name : String)
    (ok : certify p lay name = true) (t : Nat) :
    (name,true) ∈ evalLaws p lay (evalDeclSteps p lay (initDeclMem p lay) t) := by
  unfold certify at ok
  split at ok <;> try contradiction
  rename_i law found
  have h : law ∈ p.laws.filter (·.name == name) := by simp [found]
  obtain ⟨mem,eq⟩ := List.mem_filter.mp h
  rw [← List.zipIdx_map_fst 0 p.laws] at mem
  obtain ⟨⟨l,i⟩,hin,he⟩ := List.mem_map.mp mem
  change l = law at he
  subst l
  refine List.mem_map.mpr ⟨(law,i),hin,Prod.ext (beq_iff_eq.mp eq) ?_⟩
  let m := evalDeclSteps p lay (initDeclMem p lay) t
  let ctx := Projection.root p lay m ("law:" ++ law.name ++ "#" ++ toString i)
  exact query_sound ctx law.expr 64 (by decide) rfl ok t

end WrelaVerify.Ledger
