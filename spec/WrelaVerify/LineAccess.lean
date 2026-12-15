/- A checked line program reads only its local cone. The same certificate
   is checked before the paired GPU entry can be produced. -/
import WrelaVerify.LineHalo

namespace WrelaVerify.LineRegs
open WrelaIR WrelaIR.WordRegion WrelaIR.LineAccess
open LineHalo
open IndexedWord (choose)

abbrev Registers := Nat → BitVec 32
abbrev Columns := Nat → BitVec 32

def eval (lane digit : Nat) : Expr → BitVec 32
  | .center => BitVec.ofNat 32 lane
  | .digit => BitVec.ofNat 32 digit
  | .lit n => BitVec.ofNat 32 n
  | .bin op a b => evalBinary op false (eval lane digit a) (eval lane digit b)
  | .select f a b => choose (eval lane digit f) (eval lane digit a) (eval lane digit b)

/-- `none` excludes unsupported effects and control flow. -/
def result (lane digit : Nat) (x : Row Columns) (s : Registers) : WordOp → Option (BitVec 32)
  | .lane => some (BitVec.ofNat 32 lane)
  | .axis 0 => some (BitVec.ofNat 32 digit)
  | .literal n => some (BitVec.ofNat 32 n)
  | .load off => some (x lane off)
  | .gather off j => some (x (s j).toNat off)
  | .binary op sign a b => some (evalBinary op sign (s a) (s b))
  | .choose c a b => some (choose (s c) (s a) (s b))
  | _ => none

def Defines (ops : Array WordOp) (lane digit : Nat) (x : Row Columns) (s : Registers) : Prop :=
  ∀ {i op}, ops[i]? = some op → result lane digit x s op = some (s i)

variable {ops : Array WordOp} {lane digit : Nat} {x y : Row Columns} {s t : Registers}

theorem recognize (defined : Defines ops lane digit x s) (e : Expr) {i : Nat}
    (found : matchesAt ops e i = true) : s i = eval lane digit e := by
  induction e generalizing i with
  | lit n | center | digit =>
    rw [matchesAt,decide_eq_true_eq] at found
    exact Option.some.inj (defined found).symm
  | bin op a b left right =>
    rw [matchesAt] at found
    split at found <;> try contradiction
    rename_i k j m h
    simp only [Bool.and_eq_true,decide_eq_true_eq] at found
    obtain ⟨⟨rfl,p⟩,q⟩ := found
    simpa [result,eval,left p,right q] using (defined h).symm
  | select f a b test left right =>
    rw [matchesAt] at found
    split at found <;> try contradiction
    rename_i j k m h
    simp only [Bool.and_eq_true] at found
    obtain ⟨⟨c,p⟩,q⟩ := found
    simpa [result,eval,test c,left p,right q] using (defined h).symm

theorem eval_tap (n r : Nat) :
    eval lane digit (clippedTap n r) = clipped n lane digit r := by
  simp [clippedTap,eval,clipped,IndexedWord.valid,raw,LineHalo.word,evalBinary]

variable {g : WordRegion}

theorem dimensions (check : valid g) :
    256 < g.card ∧ g.card < 2^28 ∧ g.axes = 1 ∧ 0 < g.width/2 ∧
    g.width/2 ≤ 3 ∧ g.width = 2*(g.width/2)+1 := by
  simp only [valid,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at check
  obtain ⟨⟨⟨⟨⟨⟨⟨size,fit⟩,axes⟩,pos⟩,radius⟩,width⟩,_⟩,_⟩ := check
  exact ⟨size,fit,axes,pos,radius,width⟩

theorem certified (check : valid g) {i : Nat} {op : WordOp} (atOp : g.ops.toArray[i]? = some op) :
    allowed g.ops.toArray g.card (g.width/2) op ∧ ∀ j ∈ operands op, j < i := by
  simp only [valid,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq] at check
  rw [List.getElem?_toArray] at atOp
  exact check.2 (op,i) (List.mem_zipIdx_iff_getElem?.mpr atOp)

theorem address (check : valid g) (bound : lane < g.card) (axis : digit < g.width)
    (defined : Defines g.ops.toArray lane digit x s) {pc off j : Nat}
    (found : g.ops.toArray[pc]? = some (.gather off j)) :
    (s j).toNat < g.card ∧ (s j).toNat ≤ lane + g.width/2 ∧ lane ≤ (s j).toNat + g.width/2 := by
  have guard := (certified check found).1
  obtain ⟨_,size,_,_,radius,width⟩ := dimensions check
  rw [allowed,Bool.or_eq_true] at guard
  rcases guard with own|tap
  · rw [recognize defined _ own]
    simp [eval,BitVec.toNat_ofNat,Nat.mod_eq_of_lt (show lane < 2^32 by omega),bound]
  · rw [recognize defined _ tap,eval_tap]
    exact cone size bound (by omega) radius

theorem congr_ops (op : WordOp) (agree : ∀ j ∈ operands op, s j = t j) :
    result lane digit x s op = result lane digit x t op := by
  cases op <;> try rfl
  case axis d => cases d <;> rfl
  all_goals simp [operands] at agree; simp [result,agree]

/-- All registers, including the values sent to each accumulator, agree
    whenever the input columns agree on this lane's clipped interval. -/
theorem stable (check : valid g) (bound : lane < g.card) (axis : digit < g.width)
    (xs : Defines g.ops.toArray lane digit x s)
    (yt : Defines g.ops.toArray lane digit y t)
    (same : ∀ j, j < g.card → j ≤ lane + g.width/2 → lane ≤ j + g.width/2 → x j = y j)
    (i : Nat) (lt : i < g.ops.length) : s i = t i := by
  induction i using Nat.strongRecOn with
  | ind i ih =>
    have ok : g.ops.toArray[i]? = some g.ops[i] := by simp [lt]
    generalize h : g.ops[i] = op at ok
    apply Option.some.inj
    rw [← xs ok,← yt ok]
    have scope := (certified check ok).2
    rw [← congr_ops op (s := s) (t := t)
      (fun j hj => ih _ (scope _ hj) (Nat.lt_trans (scope _ hj) lt))]
    cases op with
    | load off => rw [result,result,same lane bound (by omega) (by omega)]
    | gather off j =>
      obtain ⟨safe,hi,lo⟩ := address check bound axis xs ok
      rw [result,result,same _ safe hi lo]
    | axis d => cases d <;> rfl
    | _ => rfl

theorem output (check : valid g) (off j : Nat) (w : (off,j) ∈ g.writes) : j < g.ops.length := by
  simp only [valid,Bool.and_eq_true,List.all_eq_true,decide_eq_true_eq,List.size_toArray] at check
  exact check.1.2 (off,j) w

theorem total {op : WordOp} {n r : Nat} (ok : allowed ops n r op) :
    ∃ v, result lane digit x s op = some v := by
  cases op <;> try (exact ⟨_,rfl⟩)
  case axis d => cases d <;> simp_all [allowed,result]
  all_goals contradiction

def run (ops : Array WordOp) (lane digit : Nat) (x : Row Columns) : Nat → Option Registers
  | 0 => some (fun _ => 0)
  | n+1 => do
    let prev ← run ops lane digit x n
    let op ← ops[n]?
    let v ← result lane digit x prev op
    return write prev n v

theorem run_prefix (check : valid g) (k : Nat) (bound : k ≤ g.ops.length) :
    ∃ s, run g.ops.toArray lane digit x k = some s ∧
      ∀ i < k, ∀ op, g.ops.toArray[i]? = some op → result lane digit x s op = some (s i) := by
  induction k with
  | zero => exact ⟨_,rfl, fun _ h => False.elim (Nat.not_lt_zero _ h)⟩
  | succ k ih =>
    obtain ⟨prev,run_ok,defn⟩ := ih (by omega)
    have lt : k < g.ops.length := bound
    have at_k : g.ops.toArray[k]? = some g.ops[k] := by simp [lt]
    obtain ⟨v,known⟩ := total (lane := lane) (digit := digit) (x := x) (s := prev)
      (certified check at_k).1
    refine ⟨write prev k v,?_,?_⟩
    · simp only [run,run_ok,at_k,known,Bind.bind,Option.bind]
      rfl
    · intro i hi op entry
      rw [congr_ops op (s := write prev k v) (t := prev) (by
        intro j read
        have := (certified check entry).2 j read
        simp [write,show j ≠ k by omega])]
      by_cases eq : i = k
      · subst i
        rw [at_k] at entry
        cases entry
        simpa [write] using known
      · simpa [write,eq] using defn i (by omega) op entry

theorem complete (check : valid g) :
    ∃ s, run g.ops.toArray lane digit x g.ops.length = some s ∧
      Defines g.ops.toArray lane digit x s := by
  obtain ⟨s,ok,defn⟩ := run_prefix (lane := lane) (digit := digit) (x := x) check _ (Nat.le_refl _)
  refine ⟨s,ok,?_⟩
  intro i op found
  have lt : i < g.ops.length := by
    rw [List.getElem?_toArray] at found
    exact (List.getElem?_eq_some_iff.mp found).choose
  exact defn i lt op found

def registers (g : WordRegion) (check : valid g) (x : Row Columns) (i d : Nat) : Registers :=
  (run g.ops.toArray i d x g.ops.length).get (by
    obtain ⟨_,ok,_⟩ := complete (lane := i) (digit := d) (x := x) check
    simp [ok])

theorem executed (check : valid g) (x : Row Columns) (i d : Nat) :
    Defines g.ops.toArray i d x (registers g check x i d) := by
  obtain ⟨s,ok,defn⟩ := complete (lane := i) (digit := d) (x := x) check
  simp only [registers,ok,Option.get_some]
  exact defn

def accumulate (writes : List (Nat × Nat)) (s : Registers) (initial : Columns) : Columns :=
  writes.foldl (fun a w => write a w.1 (a w.1 + s w.2)) initial

theorem accumulate_eq (writes : List (Nat × Nat)) (initial : Columns)
    (agree : ∀ off j, (off,j) ∈ writes → s j = t j) :
    accumulate writes s initial = accumulate writes t initial := by
  induction writes generalizing initial with
  | nil => rfl
  | cons w ws ih =>
    obtain ⟨off,j⟩ := w
    simp only [accumulate,List.foldl_cons,agree off j (by simp)]
    exact ih _ (fun a b h => agree a b (by simp [h]))

def tick (g : WordRegion) (ok : valid g) (x : Row Columns) : Row Columns :=
  fun i => (List.range g.width).foldl
    (fun sums d => accumulate g.writes (registers g ok x i d) sums) (x i)

theorem line_local (g : WordRegion) (ok : valid g) :
    Local g.card (g.width/2) (tick g ok) := by
  intro x y i bound same
  unfold tick
  rw [same i bound (by omega) (by omega)]
  generalize (y i) = initial
  generalize seq : List.range g.width = ds
  have digits : ∀ d ∈ ds, d < g.width := by simp [← seq]
  clear seq
  induction ds generalizing initial with
  | nil => rfl
  | cons d ds ih =>
    have at_d := stable ok bound (digits d (by simp)) (executed ok x i d)
      (executed ok y i d) same
    have eq := accumulate_eq g.writes initial (s := registers g ok x i d)
      (t := registers g ok y i d) (fun off j m => at_d j (output ok off j m))
    rw [List.foldl_cons,List.foldl_cons,eq]
    exact ih _ (fun k m => digits k (by simp [m]))

theorem line_publish {B : Type} (g : WordRegion) (ok : valid g)
    (observe : Nat → Columns → B) (initial : Row Columns)
    (stale other : Nat → Row Columns) :
    let step := tick g ok
    published g.card (g.width/2) step observe initial stale other =
      (version g.card step observe initial, version g.card step observe (step initial)) := by
  obtain ⟨_,fit,_,_,radius,_⟩ := dimensions ok
  exact publish fit radius (line_local g ok) observe initial stale other

end WrelaVerify.LineRegs
