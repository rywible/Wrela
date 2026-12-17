import Std

/-!
Local seam used by `FoldValleyLiving.Wrela` across reaches 2 and 3.
Both phases execute in one checked frame. These are algebraic facts about its
integer ledger, not a theorem of arbitrary delay, paging or host recovery.
-/
namespace WrelaVerify.ReachSeam

/-- Match the checked Wrela debit shape `clamp(offer, 0, donor)` on a
    nonnegative inventory; the source-law checker enforces that domain. -/
def admitted (offer donor : Int) : Int :=
  min (max offer 0) donor

/-- Source, destination and counted escrow, in that order. -/
def launch (source destination flight offer : Int) : Int × Int × Int :=
  let q := admitted offer source
  (source - q, destination, flight + q)

def release (source destination flight : Int) : Int × Int × Int :=
  let q := admitted flight flight
  (source, destination + q, flight - q)

/-- Conservation at the intermediate boundary, where standing stocks alone
    are not the full inventory. No duplicate output may be weighed as mass. -/
theorem launch_conserves (source destination flight offer : Int)
    (hs : 0 ≤ source) (hd : 0 ≤ destination) (hf : 0 ≤ flight)
    (bounded : source + destination + flight ≤ 320) :
    let (s, d, f) := launch source destination flight offer
    0 ≤ s ∧ 0 ≤ d ∧ 0 ≤ f ∧ s + d + f = source + destination + flight ∧ f ≤ 320 := by
  simp only [launch, admitted]
  omega

/-- A cleared slot cannot cause a second credit, even when release retries. -/
theorem release_once (source destination flight : Int) (hf : 0 ≤ flight) :
    release source destination flight = (source, destination + flight, 0) ∧
    release source (destination + flight) 0 = (source, destination + flight, 0) := by
  simp [release, admitted, Int.max_eq_left hf]

/-- With initially empty escrow, launch then release leaves the old direct
    boundary history unchanged, and observation returns the accepted amount. -/
theorem empty_slot_refines_direct (source retained offer : Int) (hs : 0 ≤ source) :
    let (s, d, f) := launch source retained 0 offer
    let (s', d', f') := release s d f
    (s', d', f', d' - retained) =
      (source - admitted offer source, retained + admitted offer source, 0, admitted offer source) := by
  let q := admitted offer source
  have h : 0 ≤ q := by dsimp [q, admitted]; omega
  change (let (s, d, f) := release (source - q) retained (0 + q)
          (s, d, f, d - retained)) = (source - q, retained + q, 0, q)
  rw [Int.zero_add, (release_once (source - q) retained q h).1]
  simp
  omega

end WrelaVerify.ReachSeam
