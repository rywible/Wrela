import WrelaVerify.FloorAccounts
import WrelaVerify.FloorSchedule

/- Run the three tickets in source order. Even within one owner,
   subsequent limits use the balance after the preceding transfer. -/
namespace WrelaVerify.Floor.Billing
open WrelaCore WrelaLang Ledger Projection

variable {lay : SoaLayout} {i n : Nat} {a b c d : Mem}

def allowance (lay : SoaLayout) (m : Mem) (i : Nat) :=
  limit (reading lay m i "Body__reserve") (draw lay m i)

def payment (lay : SoaLayout) (m : Mem) (i : Nat) :=
  limit (reading lay m i "Body__charge") (cost lay m i)

def emission (lay : SoaLayout) (m : Mem) (i : Nat) :=
  limit (reading lay m i "Body__heat") (Radiation.sent (reading lay m i "Body__action"))

structure Balanced (lay : SoaLayout) (n i : Nat) (a d : Mem) : Prop where
  safe : Safe lay (accounts n) d
  current : books lay d i = expected lay a i
  others : Other lay n i a d

theorem reconcile (hi : i < n)
    (first : Posted lay n i "Body__reserve" "Body__charge" (allowance lay a i) a b)
    (second : Posted lay n i "Body__charge" "Body__heat" (payment lay b i) b c)
    (third : Posted lay n i "Body__heat" "Body__acoustic" (emission lay c i) c d) :
    Balanced lay n i a d := by
  refine ⟨third.invariant,?_,first.others.trans (second.others.trans third.others)⟩
  obtain ⟨charge,reserve,heat,sound⟩ := money_keys hi
  obtain ⟨act,force⟩ := extras hi
  unfold books expected
  rw [third.rest _ (included charge) (by decide) (by decide),
    third.rest _ (included reserve) (by decide) (by decide),third.debit,third.credit]
  unfold emission
  rw [second.debit,second.credit,second.rest _ (included reserve) (by decide) (by decide),
    second.rest _ (included sound) (by decide) (by decide),second.rest _ act (by decide) (by decide)]
  unfold payment cost
  rw [first.debit,first.credit,first.rest _ (included heat) (by decide) (by decide),
    first.rest _ (included sound) (by decide) (by decide),
    first.rest _ act (by decide) (by decide),first.rest _ force (by decide) (by decide)]
  rfl

def prices (p : TypedDeclProg) := Tariff.checked p && Rest.checked p && Radiation.checked p

def tickets (lane : String) (body : List TypedDynStmt) : Bool :=
  ticket "Body__reserve" "Body__charge" lane (clipped lane "Body__reserve" (rest lane))
    (body.take 3) &&
  ticket "Body__charge" "Body__heat" lane (clipped lane "Body__charge" (due lane))
    ((body.drop 3).take 3) &&
  ticket "Body__heat" "Body__acoustic" lane
    (clipped lane "Body__heat" (Radiation.radiation lane)) ((body.drop 3).drop 3)

theorem row {ctx : EvalCtx} {lane : String} {body : List TypedDynStmt}
    (v : Manifest ctx.lay n) (s : Safe ctx.lay (accounts n) a)
    (hi : i < n) (localRow : Here ctx lane i) (p : prices ctx.prog) (ok : tickets lane body) :
    Balanced ctx.lay n i a (runBody 1023 ctx a 0 body) := by
  simp only [prices,tickets,Bool.and_eq_true] at ok p
  obtain ⟨⟨first,second⟩,third⟩ := ok
  obtain ⟨⟨tariff,restOk⟩,radio⟩ := p
  obtain ⟨charge,reserve,heat,sound⟩ := money_keys hi
  obtain ⟨act,force⟩ := extras hi
  obtain ⟨b,x,one,hx,next⟩ := process localRow v s reserve charge (by decide)
    first 0 (body.drop 3) (draw ctx.lay a i)
    (read_draw (((localRow.child _).child _).child _) v.all act (included charge)
      (included reserve) restOk _)
  have live := (localRow.save hx (allowance ctx.lay a i)).1
  obtain ⟨c,y,two,hy,then'⟩ := process live v one.invariant charge heat (by decide)
    second 3 ((body.drop 3).drop 3) (cost ctx.lay b i)
    (read_cost (((live.child _).child _).child _) v.all act force tariff _)
  have more := (live.save hy (payment ctx.lay b i)).1
  obtain ⟨d,_,three,_,last⟩ := process more v two.invariant heat sound (by decide)
    third 6 [] (Radiation.sent (reading ctx.lay c i "Body__action"))
    (Radiation.read_sent (((more.child _).child _).child _) v.all act radio _)
  rw [List.take_append_drop] at next then'
  rw [List.append_nil] at last
  have out : runBody 1023 ctx a 0 body = d := next.trans (then'.trans last)
  rw [out]
  exact reconcile hi one two three

theorem fold_rows (step : Mem → Nat → Mem)
    (single : ∀ m i, i < n → Safe lay (accounts n) m → Balanced lay n i m (step m i))
    (xs : List Nat) (bound : ∀ j ∈ xs, j < n) (once : xs.Nodup)
    (s : Safe lay (accounts n) a) :
    let out := xs.foldl step a
    Safe lay (accounts n) out ∧ ∀ j < n,
      books lay out j = if j ∈ xs then expected lay a j else books lay a j := by
  induction xs generalizing a with
  | nil => exact ⟨s,by simp⟩
  | cons i xs ih =>
    obtain ⟨notAgain,uniq⟩ := List.nodup_cons.mp once
    have res := single a i (bound i List.mem_cons_self) s
    obtain ⟨endSafe,loop⟩ := ih (fun _ h => bound _ (List.mem_cons_of_mem _ h)) uniq res.safe
    refine ⟨endSafe,fun j hj => ?_⟩
    rw [List.foldl_cons,loop j hj]
    by_cases same : j = i
    · subst j
      simp [res.current,notAgain]
    · obtain ⟨before,after⟩ := res.others.frames hj same
      simp only [before,after,List.mem_cons,same,false_or]

def checkKernel : List TypedDynStmt → Bool
  | [.forEach _ _ .world lane "Agent" body] => tickets lane body
  | _ => false

theorem kernel (ctx : EvalCtx) (m : Mem) {body : List TypedDynStmt}
    (live : ctx.inPrev = false) (quiet : ReadEffects.stepsReadOnly ctx.prog)
    (dense : ctx.lay.pools.find? (·.poolName == "Agent") = none)
    (p : prices ctx.prog) (v : Manifest ctx.lay (owners ctx.prog))
    (ok : checkKernel body) (s : Safe ctx.lay (accounts (owners ctx.prog)) m) :
    let out := runBody 1024 ctx m 0 body
    Safe ctx.lay (accounts (owners ctx.prog)) out ∧
      ∀ j < owners ctx.prog, books ctx.lay out j = expected ctx.lay m j := by
  unfold checkKernel at ok
  split at ok <;> try contradiction
  rename_i _ _ lane ops
  let inner := atPC ctx 0
  let atRow := fun i : Nat => {inner.pushLocal lane (.intV i) with loopFlatIdx :=
    inner.loopFlatIdx * (Nat.max 1 ((domainCardOf inner.prog.env "Agent").getD 1)) + i}
  let step := fun (mm : Mem) (i : Nat) => runBody 1023 (atRow i) mm 0 ops
  let n := owners ctx.prog
  change let out := (FieldEffects.iterationList ctx.prog ctx.lay m "Agent").foldl step m
         Safe ctx.lay (accounts n) out ∧ ∀ j < n, books ctx.lay out j = expected ctx.lay m j
  have full : FieldEffects.iterationList ctx.prog ctx.lay m "Agent" = List.range n := by
    simp only [FieldEffects.iterationList,dense,n,owners]
  rw [full]
  have one : ∀ a i, i < n → Safe ctx.lay (accounts n) a →
      Balanced ctx.lay n i a (step a i) := by
    intro a i hi safe
    have here : Here (atRow i) lane i := by
      refine ⟨live,?_,quiet⟩
      simp [atRow,EvalCtx.pushLocal,EvalCtx.findLocal]
    exact row (ctx:=atRow i) v safe hi here p ok
  obtain ⟨safe,done⟩ := fold_rows step one (List.range n) (fun _ h => List.mem_range.mp h)
    List.nodup_range s
  exact ⟨safe,fun j hj => (done j hj).trans (ite_eq_left (List.mem_range.mpr hj))⟩

end WrelaVerify.Floor.Billing
