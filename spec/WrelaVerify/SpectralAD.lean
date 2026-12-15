/- Forward and reverse semantics for one driven mode. The drive is
   one H8 output. The position, momentum, drive, and gain remain words
   even when an intermediate product or addition wraps. -/
import WrelaVerify.LandauerWord

namespace WrelaVerify.Spectral
open WrelaIR

abbrev W := BitVec 32

structure Mode (α : Type) where
  q : α
  p : α
  drive : α
  gain : α
  deriving Repr, DecidableEq

def clipped (a lo hi : W) : W :=
  let m := if a.toInt < hi.toInt then a else hi
  if m.toInt > lo.toInt then m else lo

def step (lo hi : W) (s : Mode W) : Mode W :=
  let force := s.drive - clipped (s.gain * s.q) lo hi
  let v := s.p + force
  {s with q := s.q + v, p := v}

def unstep (lo hi : W) (s : Mode W) : Mode W :=
  let q := s.q - s.p
  let force := s.drive - clipped (s.gain * q) lo hi
  {s with q, p := s.p - force}

theorem recover (lo hi : W) (s : Mode W) :
    unstep lo hi (step lo hi s) = s := by
  simp [step,unstep]

theorem replay (lo hi : W) (s : Mode W) :
    step lo hi (unstep lo hi s) = s := by
  simp [step,unstep]

def active (lo hi : W) (s : Mode W) :=
  (reluClampFwd lo.toInt hi.toInt (s.gain * s.q).toInt).2

def jvp (lo hi : W) (s : Mode W) (d : Mode Int) : Mode Int :=
  let a := d.gain * s.q.toInt + s.gain.toInt * d.q
  let p := d.p + d.drive - reluClampJvp (active lo hi s) a
  {d with q := d.q+p, p}

def pull (b : Bool) (s : Mode W) (z : Mode Int) : Mode Int :=
  let p := z.p + z.q
  let a := reluClampVjp b p
  ⟨z.q - s.gain.toInt * a,p,z.drive+p,z.gain - s.q.toInt * a⟩

def dot (x y : Mode Int) : Int :=
  x.q*y.q + x.p*y.p + x.drive*y.drive + x.gain*y.gain

theorem transpose (lo hi : W) (s : Mode W) (d z : Mode Int) :
    dot (jvp lo hi s d) z = dot d (pull (active lo hi s) s z) := by
  simp only [jvp,dot,pull,reluClampJvp,reluClampVjp]
  split <;> simp only [Int.add_mul,Int.mul_add,Int.mul_sub,Int.mul_zero,
    Int.zero_mul,Int.mul_comm,Int.mul_left_comm] <;> omega

def unpackActive (lo hi : W) (s : Mode W) : Bool :=
  let t : LandauerTape := ⟨[active lo hi s]⟩
  LandauerTape.load t.packed 0 != 0

theorem unpack_exact (lo hi : W) (s : Mode W) : unpackActive lo hi s = active lo hi s := by
  unfold unpackActive
  dsimp only
  rw [LandauerTape.packed_read _ (by change 1 ≤ 32; decide) (b := active lo hi s) rfl]
  cases active lo hi s <;> simp [LandauerTape.flag]

def forward (lo hi : W) (s : Mode W) (d : Mode Int) : Nat → Mode W × Mode Int
  | 0 => (s,d)
  | n + 1 =>
    let (x,y) := forward lo hi s d n
    (step lo hi x, jvp lo hi x y)

def backward (lo hi : W) : Nat → Mode W → Mode Int → Mode W × Mode Int
  | 0, x, z => (x,z)
  | n + 1, x, z =>
    let prior := unstep lo hi x
    backward lo hi n prior (pull (unpackActive lo hi prior) prior z)

/-- No saved trajectory appears in the reverse recursion. The same input
    pair is recovered and its full integer differential transposes against
    every seed, including the drive and gain components. -/
theorem reverse_exact (lo hi : W) (s : Mode W) (d z : Mode Int) (n : Nat) :
    let f := forward lo hi s d n
    let r := backward lo hi n f.1 z
    r.1 = s ∧ dot f.2 z = dot d r.2 := by
  induction n generalizing z with
  | zero => exact ⟨rfl,rfl⟩
  | succ n ih =>
    simp only [forward,backward,recover,unpack_exact,transpose]
    exact ih _

abbrev Octet (α : Type) := Fin 8 → α

def sum8 (x : Octet Int) := x 0 + x 1 + x 2 + x 3 + x 4 + x 5 + x 6 + x 7

def inner (x y : Octet Int) := sum8 (fun i => x i * y i)

def h8 (x : Octet Int) : Octet Int :=
  let h := fwht8 [x 0,x 1,x 2,x 3,x 4,x 5,x 6,x 7]
  fun i => h[i.val]?.getD 0

theorem h8_transpose (x y : Octet Int) : inner (h8 x) y = inner x (h8 y) := by
  have h := fwht8_self_adjoint (x 0) (x 1) (x 2) (x 3) (x 4) (x 5) (x 6) (x 7)
    (y 0) (y 1) (y 2) (y 3) (y 4) (y 5) (y 6) (y 7)
  simp only [fwht8,List.cons_append,List.nil_append,List.take_succ_cons,List.take_zero,
    List.zipWith_cons_cons,List.zipWith_nil_left,List.foldl_cons,List.foldl_nil,Int.zero_add] at h
  exact h

structure Sample (α : Type) where
  x : Octet α
  p : Octet α
  u : Octet α
  gain : α

def modes (s : Sample W) : Octet (Mode W) :=
  let drive := h8 (fun i => (s.u i).toInt)
  fun i => ⟨s.x i,s.p i,BitVec.ofInt 32 (drive i),s.gain⟩

def direction (d : Sample Int) : Octet (Mode Int) :=
  fun i => ⟨d.x i,d.p i,h8 d.u i,d.gain⟩

def pair (d z : Sample Int) : Int :=
  inner d.x z.x + inner d.p z.p + inner d.u z.u + d.gain*z.gain

def collect (z : Octet (Mode Int)) : Sample Int :=
  ⟨fun i => (z i).q,fun i => (z i).p,h8 (fun i => (z i).drive), sum8 (fun i => (z i).gain)⟩

theorem collect_eq (d : Sample Int) (z : Octet (Mode Int)) :
    sum8 (fun i => dot (direction d i) (z i)) = pair d (collect z) := by
  unfold pair collect
  dsimp only
  rw [← h8_transpose]
  simp only [dot,direction,inner,sum8,Int.mul_add]
  omega

def terminal (z : Octet Int) : Octet (Mode Int) :=
  fun i => ⟨h8 z i,0,0,0⟩

theorem terminal_eq (x : Octet (Mode Int)) (z : Octet Int) :
    inner (h8 (fun i => (x i).q)) z = sum8 (fun i => dot (x i) (terminal z i)) := by
  rw [h8_transpose]
  simp only [terminal,inner,dot,Int.mul_zero,Int.add_zero]

def advance (lo hi : W) (s : Sample W) (d : Sample Int) (n : Nat) :
    Octet (Mode W × Mode Int) :=
  fun i => forward lo hi (modes s i) (direction d i) n

def rewind (lo hi : W) (n : Nat) (x : Octet (Mode W)) (z : Octet Int) :
    Octet (Mode W × Mode Int) :=
  fun i => backward lo hi n (x i) (terminal z i)

/-- Both self-adjoint transforms and all eight mode recurrences, with
    a shared parameter. The postcondition quantifies over all inputs,
    directions, sweep lengths, and spectral covectors. -/
theorem spectral_dual (lo hi : W) (s : Sample W) (d : Sample Int) (n : Nat) (z : Octet Int) :
    let f := advance lo hi s d n
    let r := rewind lo hi n (fun i => (f i).1) z
    (∀ i, (r i).1 = modes s i) ∧
    inner (h8 fun i => (f i).2.q) z = pair d (collect fun i => (r i).2) := by
  have h (i : Fin 8) := reverse_exact lo hi (modes s i) (direction d i) (terminal z i) n
  dsimp only
  refine ⟨fun i => (h i).1,?_⟩
  rw [terminal_eq (fun i => (advance lo hi s d n i).2),← collect_eq]
  exact congrArg sum8 (funext fun i => (h i).2)

/-- The terminal residual is an i32 subtraction. Its lift contributes
    twice the signed residual, including at a wrapped square. -/
def lossSeed (x : Octet (Mode W)) (target : Octet W) : Octet Int :=
  let y := h8 (fun i => (x i).q.toInt)
  fun i => 2 * (BitVec.ofInt 32 (y i) - target i).toInt

theorem squared_loss_dual (lo hi : W) (s : Sample W) (d : Sample Int) (n : Nat) (target : Octet W) :
    let f := advance lo hi s d n
    let x := fun i => (f i).1
    let z := lossSeed x target
    let r := rewind lo hi n x z
    (∀ i, (r i).1 = modes s i) ∧
    inner (h8 fun i => (f i).2.q) z = pair d (collect fun i => (r i).2) :=
  spectral_dual lo hi s d n (lossSeed (fun i => (advance lo hi s d n i).1) target)

theorem primal_independent (lo hi : W) (s : Mode W) (u v : Mode Int) (n : Nat) :
    (forward lo hi s u n).1 = (forward lo hi s v n).1 := by
  induction n with
  | zero => rfl
  | succ n ih => exact congrArg (step lo hi) ih

def zeroDirection : Sample Int := ⟨fun _ => 0, fun _ => 0, fun _ => 0, 0⟩

def output (lo hi : W) (s : Sample W) (n : Nat) : Octet (Mode W) :=
  fun i => (advance lo hi s zeroDirection n i).1

def gradient (lo hi : W) (s : Sample W) (n : Nat) (target : Octet W) : Sample Int :=
  let y := output lo hi s n
  let r := rewind lo hi n y (lossSeed y target)
  collect fun i => (r i).2

theorem gradient_exact (lo hi : W) (s : Sample W) (n : Nat) (target : Octet W) :
    ∀ d : Sample Int, inner (h8 fun i => (advance lo hi s d n i).2.q)
      (lossSeed (output lo hi s n) target) = pair d (gradient lo hi s n target) := by
  intro d
  have same : output lo hi s n = fun i => (advance lo hi s d n i).1 :=
    funext fun _ => primal_independent _ _ _ _ _ _
  unfold gradient
  rw [same]
  exact (squared_loss_dual lo hi s d n target).2

end WrelaVerify.Spectral
