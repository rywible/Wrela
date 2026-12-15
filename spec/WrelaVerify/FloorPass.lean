import WrelaVerify.FloorGuard
import WrelaVerify.LedgerSchedule

/- Tie the guarded decision to the three delivered words and the only
   physical action write. Every address below is a manifest address. -/
namespace WrelaVerify.Floor
open WrelaCore WrelaLang Ledger Projection

def keys (n : Nat) : List Key := (List.range n).flatMap fun i =>
  [("Mind__command",i),("Mind__force",i),("Body__charge",i),("Body__action",i)]

def actions (n : Nat) : List Key := (List.range n).map ("Body__action",·)

theorem member {i n : Nat} (hi : i < n) :
    ("Mind__command",i) ∈ keys n ∧ ("Mind__force",i) ∈ keys n ∧
    ("Body__charge",i) ∈ keys n ∧ ("Body__action",i) ∈ keys n := by
  simp [keys,List.mem_flatMap,hi]

def result (lay : SoaLayout) (m : Mem) (i : Nat) :=
  settle (amount lay m ("Mind__command",i))
    (amount lay m ("Mind__force",i)) (amount lay m ("Body__charge",i))

def commit (lay : SoaLayout) (m : Mem) (i : Nat) :=
  deposit lay m ("Body__action",i) (result lay m i)

def arguments (lane : String) : TypedExpr → Bool
  | .call _ .i32 _ _ "Body__floor_guard" [a,b,c] =>
    access lane "Mind__command" a && access lane "Mind__force" b && access lane "Body__charge" c
  | _ => false

theorem reads {ctx : EvalCtx} {n i : Nat} {lane : String} (m : Mem)
    (ok : Guard.checked ctx.prog) (v : Valid ctx.lay (keys n)) (hi : i < n)
    (localRow : Here ctx lane i) {rhs : TypedExpr} (args : arguments lane rhs)
    (fuel : Nat) (depth : 20 ≤ fuel) :
    evalTypedExpr (fuel+1) ctx m rhs = (.intV (result ctx.lay m i),m) := by
  unfold arguments at args
  split at args <;> try contradiction
  simp only [Bool.and_eq_true] at args
  obtain ⟨⟨x,y⟩,z⟩ := args
  obtain ⟨cmd,force,balance,_⟩ := member hi
  obtain ⟨q,rfl⟩ : ∃ q, fuel = q+2 := ⟨fuel-2,by omega⟩
  rw [evalTypedExpr]
  exact Guard.call ctx m ok (q+2) depth
    (access_read (ctx:=ctx.childHold "arg0") v cmd (localRow.child _) x q m)
    (access_read (ctx:=ctx.childHold "arg1") v force (localRow.child _) y q m)
    (access_read (ctx:=ctx.childHold "arg2") v balance (localRow.child _) z q m)

def checkRow (lane : String) : List TypedDynStmt → Bool
  | [.store _ _ _ "Body__action" x .i32 e] => x == lane && arguments lane e
  | _ => false

theorem row {ctx : EvalCtx} {n i : Nat} {lane : String} {body : List TypedDynStmt}
    (m : Mem) (ok : Guard.checked ctx.prog)
    (v : Valid ctx.lay (keys n)) (hi : i < n) (localRow : Here ctx lane i)
    (cert : checkRow lane body) :
    runBody 1023 ctx m 0 body = commit ctx.lay m i := by
  unfold checkRow at cert
  split at cert <;> try contradiction
  rename_i sp ck sc x e
  obtain ⟨who,args⟩ := Bool.and_eq_true_iff.mp cert
  have same := eq_of_beq who
  subst x
  let sub := atPC ctx 0
  have src := reads (ctx:=sub.childHold "rhs") m ok v hi
    ((localRow.child _).child _) args 1021 (by decide)
  have dst : sub.findLocal lane = some (.intV i) := localRow.owner
  have step : evalTypedStmt 1023 sub m (.store sp ck sc "Body__action" lane .i32 e) =
      (sub,commit ctx.lay m i) := by
    rw [evalTypedStmt]
    simp only [src,dst,Option.getD_some,DeclVal.asInt,Int.natAbs_natCast]
    exact Prod.ext rfl (write_field v (member hi).2.2.2 m ctx.types _)
  rw [run_cons]
  dsimp only [sub] at step
  simp only [step]
  rfl

theorem other_inputs {lay : SoaLayout} {i j n : Nat}
    (v : Valid lay (keys n)) (hi : i < n) (hj : j < n) (m : Mem) :
    result lay (commit lay m i) j = result lay m j := by
  obtain ⟨cmd,force,balance,_⟩ := member hj
  have action := (member hi).2.2.2
  unfold commit result
  rw [amount_else v action cmd (by simp),amount_else v action force (by simp),
    amount_else v action balance (by simp)]

theorem write_result {lay : SoaLayout} {i n : Nat} {m : Mem}
    (v : Valid lay (keys n)) (fits : Fits lay (keys n) m) (hi : i < n) :
    amount lay (commit lay m i) ("Body__action",i) = result lay m i := by
  have cost : 0 ≤ result lay m i ∧ result lay m i ≤ 20 := bounded _ _ _
  exact amount_here v (member hi).2.2.2 m fits _ cost.1
    (Int.le_trans cost.2 (by decide : (20 : Int) ≤ ceiling))

theorem all_rows {lay : SoaLayout} {n : Nat} (v : Valid lay (keys n))
    (xs : List Nat) (bound : ∀ i ∈ xs, i < n) (m : Mem) (fits : Fits lay (keys n) m) :
    let out := xs.foldl (commit lay) m
    FieldEffects.SameSize out m ∧ ∀ j < n,
      amount lay out ("Body__action",j) =
      if j ∈ xs then result lay m j else amount lay m ("Body__action",j) := by
  induction xs generalizing m with
  | nil => exact ⟨.refl _,by simp⟩
  | cons i xs ih =>
    have hi := bound i (by simp)
    let one := commit lay m i
    have size : FieldEffects.SameSize one m := FieldEffects.SameSize.write _ _ _
    obtain ⟨next,done⟩ := ih (fun j hj => bound j (List.mem_cons_of_mem i hj))
      one (fits.move size.symm)
    refine ⟨next.trans size,fun j hj => ?_⟩
    rw [List.foldl_cons,done j hj,other_inputs v hi hj]
    simp only [List.mem_cons]
    by_cases same : j = i
    · subst j
      simp [one,write_result v fits hi]
    · have no := amount_else v (member hi).2.2.2 (member hj).2.2.2
        (by simp [Ne.symm same]) m (result lay m i)
      simp only [same,false_or,one,commit,no]

end WrelaVerify.Floor
