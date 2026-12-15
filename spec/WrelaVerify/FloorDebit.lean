import WrelaVerify.FloorRest
import WrelaVerify.LedgerTicket

/- Check the debit at the actual use of the tariff, distinct from the
   comparison in the guard. All upper bounds are current source words. -/
namespace WrelaVerify.Floor.Billing
open WrelaCore WrelaLang Ledger ScalarPattern

def clipped (lane src : String) (inner : Test) : Test
  | .call _ .i32 _ _ "clamp" [x,.lit _ .i32 _ _ 0,b] => inner x && access lane src b
  | _ => false

def reading (lay : SoaLayout) (m : Mem) (i : Nat) (name : String) := amount lay m (name,i)

def cost (lay : SoaLayout) (m : Mem) (i : Nat) :=
  price (reading lay m i "Body__action") (reading lay m i "Mind__force")

def draw (lay : SoaLayout) (m : Mem) (i : Nat) :=
  Rest.draw (reading lay m i "Body__action") (reading lay m i "Body__charge")
    (reading lay m i "Body__reserve")

def due (lane : String) : Test
  | .call _ .i32 _ _ "Body__tariff" [a,b] =>
    access lane "Body__action" a && access lane "Mind__force" b
  | _ => false

def rest (lane : String) : Test
  | .call _ .i32 _ _ "Body__rest" [a,b,c] =>
    access lane "Body__action" a && access lane "Body__charge" b && access lane "Body__reserve" c
  | _ => false

variable {ctx : EvalCtx} {lane : String} {ks : List Key} {i : Nat}
  {src : String} {test : Test} {priceOf : Int}

theorem read_cost (h : Here ctx lane i) (v : Valid ctx.lay ks)
    (action : ("Body__action",i) ∈ ks) (force : ("Mind__force",i) ∈ ks)
    (priceOk : Tariff.checked ctx.prog) (m : Mem)
    (e : TypedExpr) (ok : due lane e) (f : Nat) (depth : 16 ≤ f) :
    evalTypedExpr (f+1) ctx m e = (.intV (cost ctx.lay m i),m) := by
  unfold due at ok
  split at ok <;> try contradiction
  obtain ⟨a,b⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨n,rfl⟩ : ∃ n, f = n+2 := ⟨f-2,by omega⟩
  rw [evalTypedExpr]
  exact Tariff.call ctx m priceOk (n+2) depth
    (access_read (ctx:=ctx.childHold "arg0") v action (h.child _) a n m)
    (access_read (ctx:=ctx.childHold "arg1") v force (h.child _) b n m)

theorem read_draw (h : Here ctx lane i) (v : Valid ctx.lay ks)
    (action : ("Body__action",i) ∈ ks) (charge : ("Body__charge",i) ∈ ks)
    (stock : ("Body__reserve",i) ∈ ks)
    (restOk : Rest.checked ctx.prog) (m : Mem)
    (e : TypedExpr) (ok : rest lane e) (f : Nat) (depth : 16 ≤ f) :
    evalTypedExpr (f+1) ctx m e = (.intV (draw ctx.lay m i),m) := by
  unfold rest at ok
  split at ok <;> try contradiction
  simp only [Bool.and_eq_true] at ok
  obtain ⟨⟨a,b⟩,c⟩ := ok
  obtain ⟨n,rfl⟩ : ∃ n, f = n+2 := ⟨f-2,by omega⟩
  rw [evalTypedExpr]
  exact Rest.call ctx m restOk (n+2) (by omega)
    (access_read (ctx:=ctx.childHold "arg0") v action (h.child _) a n m)
    (access_read (ctx:=ctx.childHold "arg1") v charge (h.child _) b n m)
    (access_read (ctx:=ctx.childHold "arg2") v stock (h.child _) c n m)

theorem read_clipped (h : Here ctx lane i) (v : Valid ctx.lay ks) (source : (src,i) ∈ ks)
    (m : Mem) (nonneg : 0 ≤ amount ctx.lay m (src,i))
    (inner : ∀ x, test x → ∀ f, 16 ≤ f →
      evalTypedExpr (f+1) (ctx.childHold "arg0") m x = (.intV priceOf,m))
    (e : TypedExpr) (ok : clipped lane src test e) (f : Nat) (depth : 16 ≤ f) :
    ∃ q, 0 ≤ q ∧ q ≤ amount ctx.lay m (src,i) ∧
      q = max 0 (min (amount ctx.lay m (src,i)) priceOf) ∧
      evalTypedExpr (f+2) ctx m e = (.intV q,m) := by
  unfold clipped at ok
  split at ok <;> try contradiction
  rename_i sp ck sc x zsp zck zsc b
  obtain ⟨testOk,bound⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨n,rfl⟩ : ∃ n, f = n+1 := ⟨f-1,by omega⟩
  have value := inner x testOk _ depth
  have limit := access_read (ctx:=ctx.childHold "arg2") v source (h.child _) bound n m
  refine ⟨_,Int.le_max_left _ _,Int.max_le.mpr ⟨nonneg,Int.min_le_left _ _⟩,rfl,?_⟩
  rw [evalTypedExpr]
  exact clamp_call ctx m (evalTypedExpr (n+2)) x (.lit zsp .i32 zck zsc 0) b
    (.intV priceOf) (.intV 0) _ value rfl limit

end WrelaVerify.Floor.Billing
