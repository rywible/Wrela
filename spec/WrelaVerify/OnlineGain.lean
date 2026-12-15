/- Independent serial model of a lane of the one-step optical learner.
   The optimizer uses a quantized gain and a detached prior feature.
   No test relies on the cartridge's stored weight as its reference. -/
import WrelaVerify.ParAD
import WrelaIR.PacketLens

namespace WrelaVerify.OnlineGain

structure Lane where
  q : Int := 0
  feature : Int := 0
  gain : Int := 0
  prediction : Int := 0
  valid : Bool := false
  deriving Inhabited, DecidableEq

def Valid (s : Lane) : Prop :=
  s.q.natAbs ≤ 32640 ∧ s.feature.natAbs ≤ 4080 ∧ 0 ≤ s.gain ∧ s.gain ≤ 512 ∧
  s.prediction.natAbs ≤ 2040

def base (q : Int) : Int := (q + 8) / 16

def mask (s : Lane) : Bool :=
  s.valid && (reluClampFwd (-2040) 2040 s.prediction).2

/-- Adjoint of the half squared loss, multiplied by 256 to keep the
    Q8 projection exact up to the optimizer's single rounding step. -/
def gradient (s : Lane) (x : Int) : Int :=
  reluClampVjp (mask s) (s.prediction - x) * s.feature

def loss (s : Lane) (x : Int) : Int := (s.prediction - x) ^ 2

def updated (s : Lane) (x : Int) : Lane :=
  let q := s.q + x - base s.q
  let h := x - base q
  let delta := max (-32) (min 32 ((-gradient s x + 2048) / 4096))
  let w := max 0 (min 512 (s.gain + delta))
  let y := base q + (w*h + 128) / 256
  ⟨q,h,w,(reluClampFwd (-2040) 2040 y).1,true⟩

def next (s : Lane) : Option Int → Lane
  | some x => updated s x
  | none => {s with prediction := 0,valid := false}

/-- Replaying the clamp on its saved output recovers the original
    active bit, also at both endpoints and after saturation. -/
theorem saved_mask (raw : Int) :
    (reluClampFwd (-2040) 2040 (reluClampFwd (-2040) 2040 raw).1).2 =
      (reluClampFwd (-2040) 2040 raw).2 := by
  apply Bool.eq_iff_iff.mpr
  simp only [reluClampFwd,Bool.and_eq_true,decide_eq_true_eq]
  constructor
  · rintro ⟨lo,hi⟩
    have := of_decide_eq_true lo
    have := of_decide_eq_true hi
    omega
  · rintro ⟨lo,hi⟩
    constructor <;> apply decide_eq_true <;> omega

theorem duality (s : Lane) (x tangent : Int) :
    gradient s x * tangent =
      (s.prediction - x) * reluClampJvp (mask s) (s.feature * tangent) := by
  unfold gradient reluClampVjp reluClampJvp
  split <;> simp [Int.mul_assoc]

theorem q_range {q x : Int} (b : q.natAbs ≤ 32640) (h : x.natAbs ≤ 2040) :
    (q + x - base q).natAbs ≤ 32640 := by
  unfold base
  omega

theorem feature_range {q x : Int} (b : q.natAbs ≤ 32640) (h : x.natAbs ≤ 2040) :
    (x - base q).natAbs ≤ 4080 := by
  unfold base
  omega

theorem next_valid {s : Lane} (ok : Valid s) {obs : Option Int}
    (bound : ∀ x, obs = some x → x.natAbs ≤ 2040) : Valid (next s obs) := by
  obtain ⟨q,h,wlo,whi,y⟩ := ok
  cases obs with
  | none => exact ⟨q,h,wlo,whi,by change (0:Int).natAbs ≤ 2040; decide⟩
  | some x =>
    have hx := bound x rfl
    have inq := q_range q hx
    refine ⟨inq,feature_range inq hx,?_,?_,?_⟩
    all_goals simp only [next,updated,reluClampFwd]; omega

theorem history_valid (samples : List (Option Int))
    (bound : ∀ x, some x ∈ samples → x.natAbs ≤ 2040) :
    Valid (samples.foldl next {}) := by
  suffices ∀ s, Valid s → Valid (samples.foldl next s) from
    this {} ⟨by decide,by decide,by decide,by decide,by decide⟩
  induction samples with
  | nil => exact fun _ h => h
  | cons a tail ih =>
    intro s ok
    apply ih (fun x h => bound x (List.mem_cons_of_mem _ h))
    exact next_valid ok fun x eq => bound x (by simp [eq])

theorem products {s : Lane} (ok : Valid s) {x : Int} (hx : x.natAbs ≤ 2040) :
    (gradient s x).natAbs ≤ 16646400 ∧
    (s.gain * s.feature).natAbs ≤ 2088960 ∧ (loss s x).natAbs ≤ 16646400 := by
  obtain ⟨_,h,wlo,whi,y⟩ := ok
  have e : (s.prediction - x).natAbs ≤ 4080 := by omega
  have a : (reluClampVjp (mask s) (s.prediction-x)).natAbs ≤ 4080 := by
    unfold reluClampVjp
    split <;> omega
  have w : s.gain.natAbs ≤ 512 := by omega
  simp only [gradient,loss,Int.pow_succ,Int.pow_zero,Int.one_mul,Int.natAbs_mul]
  exact ⟨Nat.mul_le_mul a h,Nat.mul_le_mul w h,Nat.mul_le_mul e e⟩

structure Receipt where
  ticks : Nat
  deliveries : Nat := 0
  score : Nat := 0
  maxGradient : Nat := 0

/-- One record per commit. Three full packets followed by the i32 loss.
    The first record checks the private initialization. Only sensor words
    feed the serial recurrence. Candidate state is compared after each
    step and never used as the start for the following step. -/
def replay (data : ByteArray) : Except String Receipt := do
  unless data.size % 148 == 0 && 296 ≤ data.size && data.size ≤ 8193 * 148 do
    throw "Invalid online replay length"
  let ticks := data.size / 148 - 1
  let mut states : Array Lane := Array.replicate 8 {}
  let mut result : Receipt := {ticks}
  for t in [:ticks+1] do
    let read := fun j => WrelaIR.PacketLens.read data (74*t+j)
    let valid := t != 0 && read 14 % 2 == 1
    let mut score : Int := 0
    if valid then result := {result with deliveries := result.deliveries + 1}
    for j in [:8] do
      let s := states[j]!
      let x := read j
      if x.natAbs > 2040 || (!valid && t != 0 && x != 0) then
        throw s!"Invalid optical input at tick {t} lane {j}"
      let y := if t == 0 then s else next s (if valid then some x else none)
      if valid then
        score := score + loss s x
        result := {result with maxGradient := max result.maxGradient (gradient s x).natAbs}
      for (field,k,expected) in [("average",24,y.q),("feature",32,y.feature),
          ("gain",40,y.gain),("prediction",48,y.prediction)] do
        let actual := read (k+j)
        if expected != actual then
          throw s!"tick {t} {field} lane {j} expected {expected} got {actual}"
      states := states.set! j y
    let recorded := read 72 % 65536 + read 73 * 65536
    if recorded != score then throw s!"tick {t} optical loss expected {score} got {recorded}"
    if (read 62 % 2 == 1) != valid then throw s!"tick {t} optical validity mismatch"
    result := {result with score := result.score + score.toNat}
  return result

end WrelaVerify.OnlineGain
