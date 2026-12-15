/- Two substeps of a clipped line. The shared-memory addresses use u32
   arithmetic at both faces. Every active address has a unique owner and
   both snapshots survive the change in workgroup schedule. -/
import WrelaBackends.LineTile
import WrelaVerify.IndexedWord

namespace WrelaVerify.LineHalo
open WrelaIR WrelaIR.WordRegion WrelaBackends WrelaBackends.WordCode

abbrev word := BitVec.ofNat 32

def raw (i d r : Nat) : BitVec 32 :=
  evalBinary .sub false (evalBinary .add false (word i) (word d)) (word r)

/-- A visit falling off the left face cannot reappear on the right. -/
theorem inside {n i d r : Nat} (size : n < 2^28) (base : i < n)
    (digit : d < 512) (radius : r ≤ 6) :
    (raw i d r).toNat < n ↔ r ≤ i+d ∧ i+d < n+r := by
  simp only [raw,evalBinary,BitVec.toNat_sub,BitVec.toNat_add,word,BitVec.toNat_ofNat]
  omega

theorem coord {n i d r : Nat} (size : n < 2^28) (base : i < n)
    (digit : d < 512) (radius : r ≤ 6) (ok : (raw i d r).toNat < n) :
    (raw i d r).toNat + r = i+d := by
  have := (inside size base digit radius).mp ok
  simp only [raw,evalBinary,BitVec.toNat_sub,BitVec.toNat_add,word,BitVec.toNat_ofNat]
  omega

def clipped (n i d r : Nat) :=
  let x := raw i d r
  IndexedWord.choose (IndexedWord.valid x n) x (word i)

theorem cone {n i d r : Nat} (size : n < 2^28) (base : i < n)
    (digit : d ≤ 2*r) (radius : r ≤ 3) :
    let j := (clipped n i d r).toNat
    j < n ∧ j ≤ i+r ∧ i ≤ j+r := by
  simp only [clipped,IndexedWord.choose]
  rw [IndexedWord.valid_eq _ (by omega)]
  by_cases ok : (raw i d r).toNat < n
  · have := coord size base (by omega) (by omega) ok
    simp [ok]
    omega
  · simp [ok,word,BitVec.toNat_ofNat,Nat.mod_eq_of_lt (show i < 2^32 by omega),base]

def Covers (n w margin i : Nat) : Prop :=
  i < n ∧ 256*w ≤ i+margin ∧ i < 256*w+256+margin

theorem groups {n w : Nat} (pos : n > 0) :
    w < wgCount256 n ↔ 256*w < n := by
  simp [wgCount256,Nat.ne_of_gt pos]
  omega

theorem owner {n w i : Nat} :
    Covers n w 0 i ↔ i < n ∧ i/256 = w := by
  unfold Covers
  omega

/-- Physical lane and loop iteration uniquely identify each visited cell. -/
def Visit (n w m i b l : Nat) : Prop :=
  b < (256+2*m+255)/256 ∧ l < 256 ∧ l+256*b < 256+2*m ∧
  (raw (256*w) (l+256*b) m).toNat = i ∧ i < n

theorem visits {n w m i b l : Nat} (size : n < 2^28) (base : 256*w < n)
    (margin : m ≤ 6) :
    Visit n w m i b l ↔ Covers n w m i ∧
      b = (i+m-256*w)/256 ∧ l = (i+m-256*w)%256 := by
  unfold Visit Covers
  constructor
  · rintro ⟨_,_,compact,rfl,bound⟩
    have := coord size base (by omega) margin bound
    omega
  · rintro ⟨⟨bound,lo,hi⟩,bq,lr⟩
    have good : l+256*b < 512 := by omega
    have := coord size base good margin ((inside size base good margin).mpr (by omega))
    omega

def slot (i : Nat) := (word i &&& 511#32).toNat

theorem slot_eq {i : Nat} (fit : i < 2^28) : slot i = i % 512 := by
  rw [slot,BitVec.toNat_and,word,BitVec.toNat_ofNat,Nat.mod_eq_of_lt (by omega)]
  exact Nat.and_two_pow_sub_one_eq_mod i 9

theorem disjoint {n w m i j : Nat} (size : n < 2^28) (margin : m ≤ 6)
    (a : Covers n w m i) (b : Covers n w m j) (same : slot i = slot j) :
    i = j := by
  unfold Covers at a b
  rw [slot_eq (by omega),slot_eq (by omega)] at same
  omega

variable (h : Shader.Heap) (e : Shader.Locals)

theorem shader_slot (id : Shader.Word) (i : Nat) (reg : e "idx" = some (word i)) :
    (Shader.eval id h e (lineSlot (.var "idx"))).map BitVec.toNat = some (slot i) := by
  simp [Shader.eval,lineSlot,reg,slot]

private theorem components {n w l : Nat} (size : n < 2^28)
    (base : 256*w < n) (lane : l < 256) :
    (word (256*w+l)).toNat/256 = w ∧ (word (256*w+l)).toNat%256 = l := by
  simp only [word,BitVec.toNat_ofNat]
  omega

theorem shader_core {n w l i : Nat} (size : n < 2^28) (base : 256*w < n)
    (lane : l < 256) (bound : i < n) (reg : e "idx" = some (word i)) :
    Shader.test (word (256*w+l)) h e lineCore = some (decide (i/256 = w)) := by
  have eq := (components size base lane).1
  simp only [Shader.test,Shader.eval,lineCore,reg,eq,Shader.compareWords]
  apply congrArg some
  apply Bool.eq_iff_iff.mpr
  simp [← BitVec.toNat_inj,Nat.shiftRight_eq_div_pow,
    word,BitVec.toNat_ofNat,Nat.mod_eq_of_lt (show i < 2^32 by omega),
    Nat.mod_eq_of_lt (show w < 2^32 by omega)]

theorem shader_origin {n w l : Nat} (size : n < 2^28) (base : 256*w < n)
    (lane : l < 256) :
    Shader.eval (word (256*w+l)) h e lineOrigin = some (word (256*w)) := by
  simp only [Shader.eval,lineOrigin,(components size base lane).1]
  simp [← BitVec.toNat_inj,word,Nat.shiftLeft_eq,Nat.mul_comm,
    Nat.mod_eq_of_lt (show w < 2^32 by omega)]

theorem shader_offset {n w l b : Nat} (size : n < 2^28) (base : 256*w < n)
    (lane : l < 256) (reg : e "batch" = some (word b)) :
    Shader.eval (word (256*w+l)) h e lineOffset = some (word (l+256*b)) := by
  simp only [Shader.eval,lineOffset,(components size base lane).2,reg]
  simp [← BitVec.toNat_inj,word,Nat.shiftLeft_eq]
  omega

theorem shader_index (id : Shader.Word) {m w d : Nat} (margin : m ≤ 6)
    (lo : e "origin" = some (word (256*w))) (off : e "offset" = some (word d)) :
    Shader.eval id h e (lineIndex m) = some (raw (256*w) d m) := by
  have : m < 2^32 := by omega
  simp [Shader.eval,lineIndex,lo,off,this,raw,evalBinary,word]

/-- The set after both guards. `visits` identifies the unique scheduling
    coordinates. `materialize` below allows any ordering of these writes. -/
def addresses (n w m : Nat) : List Nat :=
  ((List.range (256+2*m)).map (fun d => (raw (256*w) d m).toNat)).filter (· < n)

theorem addressed {n w m i : Nat} (size : n < 2^28) (base : 256*w < n)
    (margin : m ≤ 6) : i ∈ addresses n w m ↔ Covers n w m i := by
  simp [addresses]
  constructor
  · rintro ⟨⟨d,lt,rfl⟩,bound⟩
    have := coord size base (by omega) margin bound
    unfold Covers
    omega
  · rintro ⟨bound,lo,hi⟩
    let d := i+m-256*w
    have small : d < 512 := by unfold d; omega
    have := coord size base small margin ((inside size base small margin).mpr (by unfold d; omega))
    refine ⟨⟨d,?_,?_⟩,bound⟩ <;> unfold d at * <;> omega

variable {A B C : Type}
abbrev Row (A : Type) := Nat → A

def write (state : Row A) (i : Nat) (x : A) : Row A :=
  fun j => if j = i then x else state j

def materialize (source old : Row A) (xs : List Nat) :=
  xs.foldl (fun s i => write s (slot i) (source i)) old

theorem untouched (source old : Row A) (xs : List Nat) (i : Nat)
    (apart : ∀ j ∈ xs, slot i ≠ slot j) :
    materialize source old xs (slot i) = old (slot i) := by
  induction xs generalizing old with
  | nil => rfl
  | cons x xs ih =>
    rw [materialize,List.foldl_cons,← materialize,ih _ (fun j hj => apart j (by simp [hj]))]
    exact ite_eq_right (apart x (by simp))

theorem readback {n w m i : Nat} (size : n < 2^28) (margin : m ≤ 6)
    (source old : Row A) (xs : List Nat)
    (domain : ∀ j ∈ xs, Covers n w m j) (found : i ∈ xs) :
    materialize source old xs (slot i) = source i := by
  induction xs generalizing old with
  | nil => simp at found
  | cons x xs ih =>
    rw [materialize,List.foldl_cons,← materialize]
    by_cases later : i ∈ xs
    · exact ih _ (fun j hj => domain j (by simp [hj])) later
    simp [later] at found
    subst x
    have apart : ∀ j ∈ xs, slot i ≠ slot j := by
      intro j hj eq
      have := disjoint size margin (domain i (by simp)) (domain j (by simp [hj])) eq
      exact later (this.symm ▸ hj)
    rw [untouched _ _ _ _ apart]
    simp [write]

def reload (n w m : Nat) (source old : Row A) : Row A :=
  fun i => materialize source old (addresses n w m) (slot i)

theorem stored {n w m i : Nat} (size : n < 2^28) (base : 256*w < n)
    (margin : m ≤ 6) (source old : Row A) (owned : Covers n w m i) :
    reload n w m source old i = source i :=
  readback size margin source old _ (fun _ => (addressed size base margin).mp)
    ((addressed size base margin).mpr owned)

def Local (n r : Nat) (step : Row A → Row A) : Prop :=
  ∀ (x y : Row A) i, i < n →
  (∀ j, j < n → j ≤ i+r → i ≤ j+r → x j = y j) → step x i = step y i

theorem expanded {n w r m i j : Nat} (own : Covers n w m i)
    (bound : j < n) (hi : j ≤ i+r) (lo : i ≤ j+r) :
    Covers n w (m+r) j := by
  unfold Covers at *
  omega

def firstBank (n w r : Nat) (x stale : Row A) := reload n w (2*r) x stale

def secondBank (n w r : Nat) (step : Row A → Row A) (x stale other : Row A) :=
  reload n w r (step (firstBank n w r x stale)) other

variable {n w r : Nat} {step : Row A → Row A}

theorem midpoint (size : n < 2^28) (base : 256*w < n) (radius : r ≤ 3)
    (closed : Local n r step) (x stale : Row A) {i : Nat} (own : Covers n w r i) :
    step (firstBank n w r x stale) i = step x i := by
  apply closed _ _ i own.1
  intro j bound hi lo
  have ext := expanded own bound hi lo
  rw [← Nat.two_mul] at ext
  exact stored size base (by omega) x stale ext

theorem second_read (size : n < 2^28) (base : 256*w < n) (radius : r ≤ 3)
    (closed : Local n r step) (x stale other : Row A) {i : Nat} (own : Covers n w r i) :
    secondBank n w r step x stale other i = step x i := by
  rw [secondBank,stored size base (by omega) _ _ own]
  exact midpoint size base radius closed x stale own

theorem endpoint (size : n < 2^28) (base : 256*w < n) (radius : r ≤ 3)
    (closed : Local n r step) (x stale other : Row A) {i : Nat} (own : Covers n w 0 i) :
    step (secondBank n w r step x stale other) i = step (step x) i := by
  apply closed _ _ i own.1
  intro j bound hi lo
  have ext := expanded own bound hi lo
  rw [Nat.zero_add] at ext
  exact second_read size base radius closed x stale other ext

/-- The flux body may use arbitrary local arithmetic. It receives only the
    center and the clipped tap, even if the tap's transfer is masked off.
    Maintaining enumeration order avoids an associativity assumption. -/
abbrev AddTap (A : Type) := Nat → Nat → A → A → A → A

def gather (n r : Nat) (add : AddTap A) (x : Row A) (i : Nat) :=
  (List.range (2*r+1)).foldl
    (fun acc d => add i d acc (x i) (x (clipped n i d r).toNat)) (x i)

theorem local_gather (size : n < 2^28) (radius : r ≤ 3) (add : AddTap A) :
    Local n r (gather n r add) := by
  intro x y i bound agree
  have own := agree i bound (by omega) (by omega)
  unfold gather
  simp only [own]
  suffices ∀ a, (List.range (2*r+1)).foldl
        (fun acc d => add i d acc (y i) (x (clipped n i d r).toNat)) a =
      (List.range (2*r+1)).foldl
        (fun acc d => add i d acc (y i) (y (clipped n i d r).toNat)) a from this _
  intro a
  generalize ds : List.range (2*r+1) = digits
  have small : ∀ d ∈ digits, d ≤ 2*r := by simp [← ds,Nat.lt_succ_iff]
  clear ds
  induction digits generalizing a with
  | nil => rfl
  | cons d ds ih =>
    obtain ⟨valid,hi,lo⟩ := cone size bound (small d (by simp)) radius
    rw [List.foldl_cons,List.foldl_cons,agree _ valid hi lo]
    exact ih _ (fun k hk => small k (by simp [hk]))

abbrev Version (n : Nat) (A B : Type) := Fin n → B × A

def published (n r : Nat) (step : Row A → Row A) (observe : Nat → A → B)
    (x : Row A) (stale other : Nat → Row A) : Version n A B × Version n A B :=
  let pre := fun i => firstBank n (i/256) r x (stale (i/256))
  let mid := fun i => secondBank n (i/256) r step x (stale (i/256)) (other (i/256))
  (fun i => (observe i (pre i i),step (pre i) i),
   fun i => (observe i (mid i i),step (mid i) i))

def version (n : Nat) (step : Row A → Row A) (observe : Nat → A → B)
    (x : Row A) : Version n A B := fun i => (observe i (x i), step x i)

theorem publish (size : n < 2^28) (radius : r ≤ 3) (closed : Local n r step)
    (observe : Nat → A → B) (x : Row A) (stale other : Nat → Row A) :
    published n r step observe x stale other =
      (version n step observe x, version n step observe (step x)) := by
  have core := fun (i : Fin n) => (owner (w := i.val/256)).mpr ⟨i.isLt,rfl⟩
  have wider : ∀ i : Fin n, Covers n (i.val/256) r i := by
    intro i
    have := core i
    unfold Covers at *
    omega
  have base : ∀ i : Fin n, 256*(i.val/256) < n := by intro i; omega
  apply Prod.ext <;> funext i <;> simp only [published,version]
  · rw [midpoint size (base i) radius closed _ _ (wider i)]
    have big : Covers n (i.val/256) (2*r) i := by
      have := core i
      unfold Covers at *
      omega
    rw [firstBank,stored size (base i) (by omega) _ _ big]
  · rw [endpoint size (base i) radius closed _ _ _ (core i),
        second_read size (base i) radius closed _ _ _ (wider i)]

/-- A downstream transition may consume the entire version, a fresh input
    and its private state. It cannot write into the line stencil. -/
theorem paired (size : n < 2^28) (radius : r ≤ 3) (add : AddTap A)
    (observe : Nat → A → B) (x : Row A) (stale other : Nat → Row A)
    (first next : Version n A B → C → C) (s : C) :
    let step := gather n r add
    let (a,b) := published n r step observe x stale other
    let t := first a s
    let u := first (version n step observe x) s
    (a,t,b,next b t) =
      (version n step observe x,u,version n step observe (step x),
        next (version n step observe (step x)) u) := by
  simp only [publish size radius (local_gather size radius add)]

end WrelaVerify.LineHalo
