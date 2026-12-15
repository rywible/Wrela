import WrelaVerify.FloorRadiation
import WrelaVerify.LedgerRead

namespace WrelaVerify.Floor.Billing
open WrelaCore WrelaLang Ledger Projection

def accounts (n : Nat) :=
  entries ["Body__charge","Body__reserve","Body__heat","Body__acoustic"] (List.range n)

def watched (n : Nat) := accounts n ++ (List.range n).flatMap fun i =>
  [("Body__action",i),("Mind__force",i)]

structure Manifest (lay : SoaLayout) (n : Nat) : Prop where
  money : Valid lay (accounts n)
  all : Valid lay (watched n)

variable {lay : SoaLayout} {i j n : Nat} {a b : Mem}

theorem money_keys (hi : i < n) :
    ("Body__charge",i) ∈ accounts n ∧ ("Body__reserve",i) ∈ accounts n ∧
    ("Body__heat",i) ∈ accounts n ∧ ("Body__acoustic",i) ∈ accounts n := by
  simp [accounts,entries,List.mem_flatMap,Ledger.row,hi]

theorem included : accounts n ⊆ watched n := List.subset_append_left _ _

theorem extras (hi : i < n) :
    ("Body__action",i) ∈ watched n ∧ ("Mind__force",i) ∈ watched n := by
  simp [watched,List.mem_flatMap,hi]

/-- A row frames every other owner, including the signed actuator input. -/
def Other (lay : SoaLayout) (n i : Nat) (a b : Mem) : Prop :=
  ∀ k ∈ watched n, k.2 ≠ i → amount lay b k = amount lay a k

theorem Other.trans {c : Mem} (x : Other lay n i a b) (y : Other lay n i b c) :
    Other lay n i a c := fun k hk ne => (y k hk ne).trans (x k hk ne)

theorem other {src dst : String} (v : Manifest lay n)
    (s : (src,i) ∈ accounts n) (d : (dst,i) ∈ accounts n) (m : Mem) (q : Int) :
    Other lay n i m (move lay m (src,i) (dst,i) q) := by
  intro k hk ne
  exact move_keeps v.all (included s) (included d) hk
    (fun e => ne (congrArg Prod.snd e.symm)) (fun e => ne (congrArg Prod.snd e.symm)) _ _

/-- The integer books associated with one agent. Liquid charge,
    reserve and the two sinks remain separate through the tick. -/
structure Books where
  charge : Int
  reserve : Int
  heat : Int
  acoustic : Int

def books (lay : SoaLayout) (m : Mem) (i : Nat) : Books :=
  ⟨reading lay m i "Body__charge",reading lay m i "Body__reserve",
   reading lay m i "Body__heat",reading lay m i "Body__acoustic"⟩

def limit (available wanted : Int) := max 0 (min available wanted)

def Books.recovery (u : Books) (cmd : Int) :=
  limit u.reserve (Rest.draw cmd u.charge u.reserve)

def Books.debit (u : Books) (cmd force : Int) :=
  limit (u.charge + u.recovery cmd) (price cmd force)

def Books.sound (u : Books) (cmd force : Int) :=
  limit (u.heat + u.debit cmd force) (Radiation.sent cmd)

def Books.post (u : Books) (cmd force : Int) : Books :=
  let take := u.recovery cmd
  let spent := u.debit cmd force
  let sent := u.sound cmd force
  ⟨u.charge + take - spent,u.reserve - take,u.heat + spent - sent,u.acoustic + sent⟩

def expected (lay : SoaLayout) (m : Mem) (i : Nat) : Books :=
  (books lay m i).post (reading lay m i "Body__action") (reading lay m i "Mind__force")

theorem Other.frames (x : Other lay n i a b) (hj : j < n) (ne : j ≠ i) :
    books lay b j = books lay a j ∧ expected lay b j = expected lay a j := by
  obtain ⟨c,r,h,t⟩ := money_keys hj
  obtain ⟨w,f⟩ := extras hj
  have u : books lay b j = books lay a j := by
    unfold books reading
    rw [x _ (included c) ne,x _ (included r) ne,x _ (included h) ne,x _ (included t) ne]
  exact ⟨u,by unfold expected reading; rw [u,x _ w ne,x _ f ne]⟩

theorem Books.paid (u : Books) (cmd force : Int)
    (live : cmd ≠ 0) (enough : price cmd force ≤ u.charge) :
    let done := u.post cmd force
    done.charge = u.charge - price cmd force ∧ done.reserve = u.reserve ∧
    done.heat + done.acoustic = u.heat + u.acoustic + price cmd force := by
  have z : u.recovery cmd = 0 := by
    unfold recovery limit
    rw [Rest.no_refund live]
    omega
  have pay : u.debit cmd force = price cmd force := by
    unfold debit limit
    rw [z]
    have h := price_bounds cmd force
    omega
  simp only [post,z,pay,Int.add_zero,Int.sub_zero,true_and]
  omega

/-- Execute one verified ticket and expose its changed words and
    frame. The two dispatch contexts coincide on the agent binding. -/
structure Posted (lay : SoaLayout) (n i : Nat) (src dst : String) (q : Int)
    (m out : Mem) : Prop where
  invariant : Safe lay (accounts n) out
  debit : reading lay out i src = reading lay m i src - q
  credit : reading lay out i dst = reading lay m i dst + q
  rest : ∀ name, (name,i) ∈ watched n → src ≠ name → dst ≠ name →
    reading lay out i name = reading lay m i name
  others : Other lay n i m out

theorem process {ctx : EvalCtx} {lane src dst : String} {test : ScalarPattern.Test}
    {m : Mem} {chunk : List TypedDynStmt}
    (localRow : Here ctx lane i) (v : Manifest ctx.lay n) (s : Safe ctx.lay (accounts n) m)
    (a : (src,i) ∈ accounts n) (b : (dst,i) ∈ accounts n) (different : src ≠ dst)
    (ok : ticket src dst lane (clipped lane src test) chunk)
    (pc : Nat) (tail : List TypedDynStmt) (x : Int)
    (read : ∀ e, test e → ∀ f, 16 ≤ f →
      evalTypedExpr (f+1) (((atPC ctx pc).childHold "rhs").childHold "arg0") m e = (.intV x,m)) :
    let q := limit (reading ctx.lay m i src) x
    ∃ out name, Posted ctx.lay n i src dst q m out ∧ name ≠ lane ∧
      runBody 1023 ctx m pc (chunk ++ tail) =
        runBody 1023 (ctx.pushLocal name (.intV q)) out (pc+3) tail := by
  let sub := (atPC ctx pc).childHold "rhs"
  have here : Here sub lane i := (localRow.child _).child _
  let price' := limit (reading ctx.lay m i src) x
  have rhs := read_clipped here v.all (included a) m (s.nonneg _ a) read
  obtain ⟨q,name,lo,hi,eq,fresh,step⟩ := ticket_exec localRow v.money s a b different ok
    pc tail (· = price') (fun e he => rhs e he 1020 (by decide))
  have same : q = price' := eq
  subst q
  obtain ⟨safe,_,debit,credit⟩ := move_exact v.money s a b
    (fun e => different (congrArg Prod.fst e)) lo hi
  refine ⟨_,name,⟨safe,debit,credit,?_,other v a b m price'⟩,fresh,step⟩
  intro k hk left right
  exact move_keeps v.all (included a) (included b) hk
    (fun e => left (congrArg Prod.fst e)) (fun e => right (congrArg Prod.fst e)) _ _

end WrelaVerify.Floor.Billing
