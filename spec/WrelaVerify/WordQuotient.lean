/- The scalar lowering instantiates divisionCircuit with the graph builder.
   Interpret that same circuit on words, including every intermediate wrap. -/
import WrelaIR.WordScalar
import WrelaIR.WordEval

namespace WrelaVerify.WordQuotient
open WrelaIR WrelaIR.WordRegion WrelaLang

abbrev W := BitVec 32

def run (x y : W) (signed remainder : Bool) : W :=
  Id.run <| divisionCircuit (m := Id) (BitVec.ofNat 32) evalBinary
    (fun c yes no => if c != 0 then yes else no) x y signed remainder

private def numerator (x : W) := if x.toInt < 0 then ~~~x else x
private def denominator (y : W) := if y.toInt < 0 then -y else y

private def quotient (x y : W) :=
  let u := numerator x / denominator y
  let s := if x.toInt < 0 then ~~~u else u
  if y.toInt < 0 then -s else s

private theorem mag (y : W) : (denominator y).toNat = y.toInt.natAbs := by
  unfold denominator
  split
  · rw [BitVec.toNat_neg]
    rw [BitVec.toInt_eq_toNat_cond] at *
    split <;> omega
  · rw [BitVec.toInt_eq_toNat_cond] at *
    split <;> omega

private theorem uint (x y : W) :
    x / y = BitVec.ofInt 32 ((x.toNat : Int) / (y.toNat : Int)) := by
  rw [← Int.natCast_ediv,BitVec.ofInt_natCast]
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_udiv,BitVec.toNat_ofNat,Nat.mod_eq_of_lt (Nat.lt_of_le_of_lt
    (Nat.div_le_self _ _) x.isLt)]

private theorem invert (n : Int) : ~~~(BitVec.ofInt 32 n) = BitVec.ofInt 32 (-(n+1)) := by
  rw [BitVec.not_eq_neg_add,BitVec.ofInt_neg,BitVec.ofInt_add]
  simp [BitVec.sub_eq_add_neg,BitVec.neg_add]

private theorem negative (x : W) (h : x.toInt < 0) :
    x.toInt = Int.negSucc (~~~x).toNat := by
  rw [BitVec.toInt_eq_toNat_cond] at h ⊢
  rw [BitVec.toNat_not]
  split <;> omega

private theorem byMagnitude (x y : W) (h : y.toInt ≠ 0) :
    (let u := numerator x / denominator y
     if x.toInt < 0 then ~~~u else u) =
        BitVec.ofInt 32 (x.toInt / (y.toInt.natAbs : Int)) := by
  rw [uint,mag]
  by_cases hl : x.toInt < 0
  · simp only [numerator,hl,ite_true,invert]
    rw [negative x hl, Int.negSucc_ediv _ (by omega)]
    rfl
  · have hh : (x.toNat : Int) = x.toInt := by
      rw [BitVec.toInt_eq_toNat_cond] at hl ⊢
      split <;> omega
    simp only [numerator,hl,ite_false,hh]

private theorem signedQuotient (x y : W) (h : y.toInt ≠ 0) :
    quotient x y = BitVec.ofInt 32 (x.toInt / y.toInt) := by
  unfold quotient
  have hx := byMagnitude x y h
  dsimp only at hx ⊢
  rw [hx]
  split
  · have hn : y.toInt = -(y.toInt.natAbs : Int) := by omega
    rw [BitVec.ofInt_neg.symm,← Int.ediv_neg,← hn]
  · rw [Int.natAbs_of_nonneg (by omega)]

private theorem sub (x y : Int) :
    BitVec.ofInt 32 (x-y) = BitVec.ofInt 32 x - BitVec.ofInt 32 y := by
  rw [Int.sub_eq_add_neg,BitVec.ofInt_add,BitVec.ofInt_neg,BitVec.sub_eq_add_neg]

private theorem zero (x : W) : x.toInt = 0 ↔ x = 0#32 := by
  rw [← BitVec.toInt_zero (w:=32)]
  exact ⟨BitVec.eq_of_toInt_eq, congrArg BitVec.toInt⟩

private theorem signedView (z : Int) :
    (BitVec.ofInt 32 z).toInt = maskDeclInt .i32 z := by
  let n := (BitVec.ofInt 32 z).toNat
  change (BitVec.ofInt 32 z).toInt = (if n ≥ 2^31 then (n : Int) - 2^32 else (n : Int))
  rw [BitVec.toInt_eq_toNat_cond]
  dsimp only [n]
  split <;> split <;> omega

private theorem unsignedView (z : Int) :
    ((BitVec.ofInt 32 z).toNat : Int) = maskDeclInt .u32 z := by
  rw [BitVec.toNat_ofInt]
  rfl

private def mux (c y n : W) := if c != 0 then y else n
private def left (x : W) := evalBinary .lt true x 0
private def magW (y : W) := mux (left y) (0-y) y
private def flip (x w : W) := mux (left x) (w ^^^ 4294967295#32) w
private def qW (x y : W) :=
  let u := evalBinary .udiv false (flip x x) (magW y)
  let s := flip x u
  mux (left y) (0-s) s

private def finish (x y q : W) (r : Bool) :=
  mux (evalBinary .eq false y 0) 0 (if r then x-y*q else q)

private theorem expansion {α : Type} (lit : Nat → α) (op : WordBin → Bool → α → α → α)
    (choose : α → α → α → α) (x y : α) (r : Bool) :
    Id.run (divisionCircuit (m := Id) lit op choose x y true r) =
    (let a := op .lt true x (lit 0)
     let b := op .lt true y (lit 0)
     let n := choose a (op .bxor false x (lit 4294967295)) x
     let d := choose b (op .sub false (lit 0) y) y
     let u := op .udiv false n d
     let s := choose a (op .bxor false u (lit 4294967295)) u
     let q := choose b (op .sub false (lit 0) s) s
     choose (op .eq false y (lit 0)) (lit 0)
       (if r then op .sub false x (op .mul false y q) else q)) := by
  cases r <;> rfl

private theorem signedRun (x y : W) (r : Bool) :
    run x y true r = finish x y (qW x y) r := by
  unfold run
  rw [expansion]
  rfl

private theorem unsignedRun (x y : W) (r : Bool) :
    run x y false r = finish x y (evalBinary .udiv false x y) r := by
  cases r <;> rfl

private theorem flip_eq (x w : W) :
    flip x w = if x.toInt < 0 then ~~~w else w := by
  have m : w ^^^ 4294967295#32 = ~~~w := BitVec.xor_allOnes
  by_cases a : x.toInt < 0 <;> simp [flip,mux,left,evalBinary,m,a]

private theorem signed (x y : W) (h : y ≠ 0#32) :
    qW x y = BitVec.ofInt 32 (x.toInt / y.toInt) := by
  have ne := mt (zero y).mp h
  have d : denominator y ≠ 0#32 := by
    intro eq
    have exactMag := mag y
    rw [eq] at exactMag
    simp at exactMag
    omega
  have m : magW y = denominator y := by
    by_cases a : y.toInt < 0 <;> simp [magW,mux,left,evalBinary,denominator,a]
  rw [← signedQuotient x y ne]
  by_cases b : y.toInt < 0 <;>
    simp [qW,flip_eq,m,quotient,numerator,mux,left,evalBinary,d,b]

private theorem finish_nonzero (x y q : W) (r : Bool) (h : y ≠ 0#32) :
    finish x y q r = if r then x-y*q else q := by
  simp [finish,mux,evalBinary,h]

private theorem finish_zero (x q : W) (r : Bool) : finish x 0#32 q r = 0#32 := by
  simp [finish,mux,evalBinary]

/-- Agreement with the typed evaluator includes INT_MIN / -1 and zero.
    Remainders use the wrapped quotient and retain their exact magnitude. -/
theorem signed_exact (x y : W) (r : Bool) :
    (run x y true r).toInt =
      evalIntBinOp (if r then .mod else .div) .i32 x.toInt y.toInt := by
  rw [signedRun]
  by_cases h : y = 0#32
  · subst y
    rw [finish_zero]
    cases r <;> simp [evalIntBinOp]
  have hy := mt (zero y).mp h
  rw [finish_nonzero _ _ _ _ h,signed _ _ h]
  cases r
  · simp only [Bool.false_eq_true,ite_false,evalIntBinOp,beq_iff_eq,hy,signedView]
  · simp only [ite_true,evalIntBinOp,beq_iff_eq,hy,ite_false]
    rw [← signedView,Int.emod_def,sub,BitVec.ofInt_mul,BitVec.ofInt_toInt,BitVec.ofInt_toInt]

theorem unsigned_exact (x y : W) (r : Bool) :
    ((run x y false r).toNat : Int) =
      evalIntBinOp (if r then .mod else .div) .u32 x.toNat y.toNat := by
  rw [unsignedRun]
  by_cases h : y = 0#32
  · subst y
    rw [finish_zero]
    cases r <;> simp [evalIntBinOp]
  have hy : (y.toNat : Int) ≠ 0 := by
    intro bad
    apply h
    apply BitVec.eq_of_toNat_eq
    change y.toNat = 0
    omega
  have q : evalBinary .udiv false x y = x / y := by simp [evalBinary,h]
  rw [finish_nonzero _ _ _ _ h,q,uint]
  cases r
  · simp only [Bool.false_eq_true,ite_false,evalIntBinOp,beq_iff_eq,hy,unsignedView]
  · simp only [ite_true,evalIntBinOp,beq_iff_eq,hy,ite_false]
    rw [← unsignedView,Int.emod_def,sub,BitVec.ofInt_mul]
    simp

end WrelaVerify.WordQuotient
