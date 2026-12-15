/- Unit-capacity integer diffusion. The high-parts difference with a
   borrow is exact over the full signed range even when x-y would wrap. -/
import WrelaVerify.ScalarPattern
import WrelaVerify.LedgerMemory

namespace WrelaVerify.Conduction
open WrelaCore WrelaLang Ledger ScalarPattern

def Signed (x : Int) : Prop := -2147483648 ≤ x ∧ x ≤ ceiling

theorem signed_id {x : Int} (h : Signed x) : maskDeclInt .i32 x = x := by
  unfold Signed ceiling at h
  simp only [maskDeclInt]
  have r : x.emod (2^32) = x % 4294967296 := rfl
  rw [r]
  split <;> omega

theorem lowBits (x : Int) :
    evalBinOp .bitAnd .i32 (.intV x) (.intV 31) = .intV (x % 32) := by
  change DeclVal.intV (fromTwosComp .i32 ((x % 4294967296).toNat &&& (2^5 - 1))) = _
  rw [Nat.and_two_pow_sub_one_eq_mod]
  have eq : ((x % 4294967296).toNat % 2^5 : Nat) = (x % 32).toNat := by omega
  rw [eq]
  simp only [fromTwosComp]
  split <;> congr 1 <;> omega

theorem shift5 {x : Int} (hx : Signed x) :
    evalBinOp .shr .i32 (.intV x) (.intV 5) = .intV (x/32) := by
  change DeclVal.intV (maskDeclInt .i32 (x / 32)) = _
  unfold Signed ceiling at hx
  rw [signed_id (by unfold Signed ceiling; omega)]

def hotFlow (x y : Int) : Int := if x > y then (x-y)/32 else 0

theorem hotFlow_bound {x y : Int} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    0 ≤ hotFlow x y ∧ hotFlow x y ≤ x/32 ∧
    (hotFlow x y ≠ 0 → 32 * hotFlow x y ≤ x-y ∧ y < x) := by
  unfold hotFlow
  split <;> omega

def borrow (x y : Int) : DeclVal :=
  if (evalBinOp .lt .bool (evalBinOp .bitAnd .i32 (.intV x) (.intV 31))
      (evalBinOp .bitAnd .i32 (.intV y) (.intV 31))).asBool then .intV 1 else .intV 0

def offer (x y : Int) : DeclVal :=
  if (evalBinOp .gt .bool (.intV x) (.intV y)).asBool then
    evalBinOp .sub .i32 (evalBinOp .sub .i32
      (evalBinOp .shr .i32 (.intV x) (.intV 5))
      (evalBinOp .shr .i32 (.intV y) (.intV 5))) (borrow x y)
  else .intV 0

theorem offer_exact {x y : Int} (hx : Signed x) (hy : Signed y) :
    offer x y = .intV (hotFlow x y) := by
  unfold offer hotFlow borrow
  rw [lowBits,lowBits,shift5 hx,shift5 hy]
  have same (a b : Int) :
      evalBinOp .sub .i32 (.intV a) (.intV b) = .intV (maskDeclInt .i32 (a-b)) := rfl
  unfold Signed ceiling at hx hy
  rw [same,signed_id (by unfold Signed ceiling; omega)]
  simp only [show ∀ i j : Int, (evalBinOp .lt .bool (.intV i) (.intV j)).asBool =
    decide (i < j) from fun _ _ => rfl,
    show (evalBinOp .gt .bool (.intV x) (.intV y)).asBool = decide (x > y) from rfl,
    decide_eq_true_eq]
  split
  · split <;> rw [same,signed_id (by unfold Signed ceiling; omega)] <;> congr 1 <;> omega
  · rfl

/-- Recognize bindings, operand order and types, independent of renaming
    and source location. No appeal to the library or function name. -/
def rate (u v b : String) : Test :=
  bind b
    (branch (binary .lt .bool (binary .bitAnd .i32 (named u) (number 31))
      (binary .bitAnd .i32 (named v) (number 31))) (number 1) (number 0))
    (branch (binary .gt .bool (named u) (named v))
      (binary .sub .i32
        (binary .sub .i32 (binary .shr .i32 (named u) (number 5))
          (binary .shr .i32 (named v) (number 5))) (named b))
      (number 0))

theorem rate_exact {u v b : String} (hu : u ≠ v) (bx : b ≠ u) (by' : b ≠ v)
    {x y : Int} (hx : Signed x) (hy : Signed y) :
    Computes [(u,.intV x),(v,.intV y)] 6 (rate u v b) (.intV (hotFlow x y)) := by
  let env : Locals := [(u,.intV x),(v,.intV y)]
  have a : Computes env 1 (named u) (.intV x) := variable_value (by simp [env])
  have c : Computes env 1 (named v) (.intV y) := variable_value (by simp [env,hu])
  have bit : Computes env 4 _ (borrow x y) :=
    select (combine .lt .bool
      (combine .bitAnd .i32 a (literal env 31))
      (combine .bitAnd .i32 c (literal env 31))) (literal env 1) (literal env 0)
  let env' := (b,borrow x y) :: env
  have ah : Computes env' 1 (named u) (.intV x) := variable_value (by simp [env',env,bx])
  have ch : Computes env' 1 (named v) (.intV y) := variable_value (by simp [env',env,by',hu])
  have low : Computes env' 1 (named b) (borrow x y) := variable_value (by simp [env'])
  rw [← offer_exact hx hy]
  exact assign bit (select (combine .gt .bool ah ch)
    (combine .sub .i32 (combine .sub .i32
      (combine .shr .i32 ah (literal env' 5)) (combine .shr .i32 ch (literal env' 5)))
      low) (literal env' 0))

end WrelaVerify.Conduction
