/- Lift the actual addition tree to unbounded integers. Each subexpression
   and every prefix of the reduction fits because all terms are nonnegative. -/
import WrelaVerify.LedgerSchedule

namespace WrelaVerify.Ledger
open WrelaCore WrelaLang FieldEffects ReadEffects

def fields (lane dom : String) : Nat → TypedExpr → Option (List String)
  | 0, _ => none
  | _+1, .indexGet _ .i32 _ _ name d (.var _ _ _ _ x) =>
    if lane == x && dom == d then some [name] else none
  | k+1, .binop _ .i32 _ _ .add a b => do
    let left ← fields lane dom k a
    let right ← fields lane dom k b
    some (left ++ right)
  | _, _ => none

def row (names : List String) (i : Nat) : List Key := names.map (·,i)
def entries (names : List String) (xs : List Nat) := xs.flatMap (row names)

variable {lay : SoaLayout} {m : Mem} {ks left right : List Key}

theorem total_add (lay : SoaLayout) (m : Mem) (left right : List Key) :
    total lay m (left ++ right) = total lay m left + total lay m right := by
  simp only [total,List.map_append,List.sum_append]

theorem valid_sub (v : Valid lay ks) (sub : left ⊆ ks) (nd : left.Nodup) : Valid lay left :=
  ⟨nd,fun k h => v.address k (sub h),fun k h j hj => v.distinct k (sub h) j (sub hj)⟩

theorem sections (v : Valid lay (left ++ right)) (s : Safe lay (left ++ right) m) :
    (Valid lay left ∧ Safe lay left m) ∧ (Valid lay right ∧ Safe lay right m) := by
  have l : left ⊆ left ++ right := fun _ h => List.mem_append_left _ h
  have r : right ⊆ left ++ right := fun _ h => List.mem_append_right _ h
  have a := nonneg_total (ks:=left) m fun k h => s.nonneg k (l h)
  have b := nonneg_total (ks:=right) m fun k h => s.nonneg k (r h)
  have cap := s.cap
  rw [total_add] at cap
  have nodup := List.nodup_append.mp v.once
  exact ⟨⟨valid_sub v l nodup.1, fun k h => s.fits _ (l h),fun k h => s.nonneg _ (l h), by omega⟩,
    ⟨valid_sub v r nodup.2.1, fun k h => s.fits _ (r h),fun k h => s.nonneg _ (r h), by omega⟩⟩

theorem add_exact (x y : Int) (lo : 0 ≤ x+y) (hi : x+y ≤ ceiling) :
    evalBinOp .add .i32 (.intV x) (.intV y) = .intV (x+y) :=
  congrArg DeclVal.intV (mask_id lo hi)

theorem row_read (lane dom : String) (k fuel i : Nat) (ctx : EvalCtx) (h : Here ctx lane i)
    (m : Mem) (e : TypedExpr) (names : List String)
    (read : fields lane dom k e = some names)
    (depth : k+1 ≤ fuel)
    (v : Valid ctx.lay (row names i)) (s : Safe ctx.lay (row names i) m) :
    evalTypedExpr fuel ctx m e = (.intV (total ctx.lay m (row names i)),m) := by
  induction k generalizing fuel ctx e names with
  | zero => cases read
  | succ k ih =>
    rw [fields.eq_def] at read
    split at read <;> try contradiction
    · rename_i sp ck sc name d isp it ick isc x _
      split at read <;> try contradiction
      rename_i same
      obtain ⟨ex,ed⟩ := (Bool.and_eq_true_iff.mp same).imp beq_iff_eq.mp beq_iff_eq.mp
      subst x d
      injection read with eq
      subst names
      obtain ⟨f,rfl⟩ := Nat.exists_eq_add_of_le' (show 2 ≤ fuel by omega)
      have ok : access lane name (.indexGet sp .i32 ck sc name dom (.var isp it ick isc lane)) = true :=
        by simp [access]
      have x := access_read v (i:=i) (name:=name) List.mem_cons_self h ok f m
      simpa [total,row] using x
    · rename_i t sp ck sc a b eqk
      cases Nat.succ.inj eqk
      cases l : fields lane dom k a with
      | none => simp [l] at read
      | some xs =>
        cases r : fields lane dom k b with
        | none => simp [l,r] at read
        | some ys =>
          simp [l,r] at read
          subst names
          have eq : row (xs ++ ys) i = row xs i ++ row ys i := List.map_append
          rw [eq] at v s ⊢
          obtain ⟨⟨vl,sl⟩,⟨vr,sr⟩⟩ := sections v s
          cases fuel with
          | zero => omega
          | succ f =>
            have ha := ih f _ (h.child "l") a xs l (by omega) vl sl
            have hb := ih f _ (h.child "r") b ys r (by omega) vr sr
            have fit := s.cap
            have lo := nonneg_total m s.nonneg
            rw [total_add] at fit lo ⊢
            rw [evalTypedExpr]
            simp only [ha,hb]
            exact Prod.ext (add_exact _ _ lo fit) rfl

def values (lay : SoaLayout) (m : Mem) (names : List String) (xs : List Nat) :=
  xs.map fun i => DeclVal.intV (total lay m (row names i))

theorem read_rows (k fuel : Nat) (depth : k + 1 ≤ fuel) (ctx : EvalCtx) (m : Mem) (lane dom : String) (e : TypedExpr)
    (names : List String) (sp : Span) (ck : ClockId) (sc : BlanketScope) (n : Nat)
    (hp : ctx.inPrev = false) (quiet : stepsReadOnly ctx.prog = true)
    (hn : domainCardOf ctx.prog.env dom = some n)
    (pool : ctx.lay.pools.find? (fun pd => pd.poolName == dom) = none)
    (read : fields lane dom k e = some names)
    (v : Valid ctx.lay (entries names (List.range n)))
    (s : Safe ctx.lay (entries names (List.range n)) m) :
    evalTypedExpr (fuel+1) ctx m (.forExpr sp .i32 ck sc lane dom e) =
      (.arrayV (values ctx.lay m names (List.range n)), m) := by
  let here := fun i : Nat => { (ctx.childHold "b").pushLocal lane (.intV i) with
    loopFlatIdx := ctx.loopFlatIdx * max 1 n + i }
  let step := fun (state : List DeclVal × Mem) (i : Nat) =>
    let r := evalTypedExpr fuel (here i) state.2 e
    (r.1 :: state.1,r.2)
  have visit (xs : List Nat) (acc : List DeclVal)
      (valid : Valid ctx.lay (entries names xs)) (safe : Safe ctx.lay (entries names xs) m) :
      xs.foldl step (acc,m) = ((values ctx.lay m names xs).reverse ++ acc,m) := by
    induction xs generalizing acc with
    | nil => rfl
    | cons i xs ih =>
      simp only [entries,List.flatMap_cons] at valid safe
      obtain ⟨⟨vi,si⟩,⟨vr,sr⟩⟩ := sections valid safe
      have live : Here (here i) lane i := by
        refine ⟨hp,?_,quiet⟩
        simp [here,EvalCtx.findLocal,EvalCtx.pushLocal]
      have rowValue : step (acc,m) i = (.intV (total ctx.lay m (row names i)) :: acc,m) := by
        unfold step
        rw [row_read lane dom k fuel i (here i) live m e names read depth vi si]
        rfl
      rw [List.foldl_cons,rowValue,ih _ vr sr]
      simp only [values,List.map_cons,List.reverse_cons,List.append_assoc,List.singleton_append]
  rw [evalTypedExpr]
  simp only [pool,hn,Option.getD_some]
  have eq := congrArg (fun r : List DeclVal × Mem => (DeclVal.arrayV r.1.reverse,r.2))
    (visit (List.range n) [] v s)
  simp only [List.append_nil,List.reverse_reverse] at eq
  exact eq

theorem fold_exact (names : List String) (xs : List Nat) (v : Valid lay (entries names xs))
    (s : Safe lay (entries names xs) m) (acc : Int) (lo : 0 ≤ acc)
    (hi : acc + total lay m (entries names xs) ≤ ceiling) :
    (values lay m names xs).foldl (evalSoacOp .add .i32) (.intV acc) =
      .intV (acc + total lay m (entries names xs)) := by
  induction xs generalizing acc with
  | nil => simp [values,entries,total]
  | cons i xs ih =>
    simp only [entries,List.flatMap_cons,total_add] at v s hi ⊢
    obtain ⟨⟨_,sl⟩,⟨vr,sr⟩⟩ := sections v s
    have a := nonneg_total m sl.nonneg
    have b := nonneg_total m sr.nonneg
    simp only [values,List.map_cons,List.foldl_cons,evalSoacOp]
    rw [add_exact _ _ (by omega) (by omega), ← Int.add_assoc]
    exact ih vr sr _ (by omega) (by unfold entries; omega)

end WrelaVerify.Ledger
