/- The accepted source syntax bounds each signed Q8.8 component.
   This argument covers arbitrary memory and the actual intrinsic, including
   reversed limits. Control of the SDF expression is a separate check. -/
import WrelaIR.WordScalar

namespace WrelaIR.WordRegion
open WrelaLang WrelaCore

private theorem small16 (n : Nat) (h : n ≤ 256) :
    maskDeclInt .fix16 (n : Int) = n ∧ maskDeclInt .fix16 (-(n : Int)) = -(n : Int) := by
  have mod (x : Int) : x.emod 65536 = x % 65536 := rfl
  simp only [maskDeclInt,mod]
  split <;> split <;> omega

private theorem literalAxis (fuel : Nat) (ctx : EvalCtx) (m : Mem) (e : TypedExpr)
    (ok : (axisMagnitude e).any (· ≤ 256) = true) :
    let z := (evalTypedExpr (fuel+1) ctx m e).1.asInt;
    -256 ≤ z ∧ z ≤ 256 := by
  unfold axisMagnitude at ok
  split at ok
  · rename_i n
    have le : n ≤ 256 := of_decide_eq_true ok
    change -256 ≤ maskDeclInt .fix16 (n : Int) ∧ maskDeclInt .fix16 (n : Int) ≤ 256
    rw [(small16 n le).1]
    omega
  · rename_i n
    have le : n ≤ 256 := of_decide_eq_true ok
    change -256 ≤ maskDeclInt .fix16 (-(n : Int)) ∧ maskDeclInt .fix16 (-(n : Int)) ≤ 256
    rw [(small16 n le).2]
    omega
  · cases ok

private theorem clamp_call (ev : ExprEvaluator) (ctx : EvalCtx) (m : Mem)
    (x lo hi : TypedExpr) :
    let a := ev (ctx.childHold "arg0") m x
    let b := ev (ctx.childHold "arg1") a.2 lo
    let c := ev (ctx.childHold "arg2") b.2 hi
    (evalCall ev ctx m .fix16 "clamp" [x,lo,hi]).1.asInt =
      max b.1.asInt (min c.1.asInt a.1.asInt) := by
  rfl

theorem boundedAxis_sound (fuel : Nat) (ctx : EvalCtx) (m : Mem) (e : TypedExpr)
    (ok : boundedAxis e = true) :
    let z := (evalTypedExpr (fuel+2) ctx m e).1.asInt;
    -256 ≤ z ∧ z ≤ 256 := by
  unfold boundedAxis at ok
  split at ok
  · rename_i x lo hi
    obtain ⟨hl,hh⟩ := Bool.and_eq_true_iff.mp ok
    let a := evalTypedExpr (fuel+1) (ctx.childHold "arg0") m x
    let b := evalTypedExpr (fuel+1) (ctx.childHold "arg1") a.2 lo
    let c := evalTypedExpr (fuel+1) (ctx.childHold "arg2") b.2 hi
    have h₁ : -256 ≤ b.1.asInt ∧ b.1.asInt ≤ 256 :=
      literalAxis fuel (ctx.childHold "arg1") a.2 lo hl
    have h₂ : -256 ≤ c.1.asInt ∧ c.1.asInt ≤ 256 :=
      literalAxis fuel (ctx.childHold "arg2") b.2 hi hh
    rw [evalTypedExpr]
    dsimp only
    rw [clamp_call]
    have clamp (x l u : Int) (hl : -256 ≤ l ∧ l ≤ 256) (hu : -256 ≤ u ∧ u ≤ 256) :
        -256 ≤ max l (min u x) ∧ max l (min u x) ≤ 256 := by omega
    exact clamp a.1.asInt _ _ h₁ h₂
  · exact literalAxis (fuel+1) ctx m e ok

theorem ray_point_bounded {origin d t : Int} (ho : -32768 ≤ origin ∧ origin ≤ 32767)
    (hd : -256 ≤ d ∧ d ≤ 256) (ht : 0 ≤ t ∧ t ≤ (rayLimit : Int)) :
    -49152 ≤ origin + (d*t)/256 ∧ origin + (d*t)/256 ≤ 49151 ∧
    -4194304 ≤ d*t ∧ d*t ≤ 4194304 := by
  have h₁ := Int.mul_le_mul_of_nonneg_right hd.1 ht.1
  have h₂ := Int.mul_le_mul_of_nonneg_right hd.2 ht.1
  unfold rayLimit at ht
  omega

end WrelaIR.WordRegion
