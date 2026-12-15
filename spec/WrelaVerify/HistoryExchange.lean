/- Compose scheduled transfers over time and cancel paired energy
   exchanges across space. Arithmetic here is over Nat and Int. -/
import WrelaVerify.HistoryRun
import WrelaVerify.RegionExchange
import WrelaVerify.ConservationLedger

namespace WrelaVerify.History
open RegionExchange

theorem no_total_only_key {K : Type} (key : Quad → K) (limited : Sufficient restrict key) :
    ¬ Sufficient key Quad.a := by
  obtain ⟨x,y,same,different⟩ := lost_outlet
  exact impossible key limited same different

/-- Cache only the routing decision for this arrival. Even on a hit, the
    amount comes from the current flight, never the earlier one. -/
def delivery (ticket now : Nat) :
    Patch (fun s : Lane => (s.key,s.deadline)) (fun s => deliver s ticket now)
      (fun s => (s.free,s.capacity,s.key,s.deadline)) Bool where
  extract s := decide (ticket = s.key ∧ now = s.deadline)
  apply s paid := if paid then
    {s with inflight := 0, received := s.received+s.inflight} else s
  enough := by
    intro a b eq
    simp only [Prod.mk.injEq] at eq
    dsimp only
    rw [eq.1,eq.2]
  correct := by intro s; simp [deliver]
  frame := by intro s; unfold deliver; split <;> rfl

inductive Transfer where
  | offer (requested : Nat)
  | receive (ticket now : Nat)
  deriving DecidableEq

def amount (s : Lane) (n : Nat) := min (min n s.free) (s.capacity-s.received-s.inflight)

def move (s : Lane) : Transfer → Lane
  | .offer n => send s (amount s n)
  | .receive k t => deliver s k t

theorem move_safe (s : Lane) (before : fits s) (i : Transfer) :
    fits (move s i) ∧ counted (move s i) = counted s := by
  cases i with
  | offer n =>
    have reserved := reserve s (amount s n) before
      (Nat.le_trans (Nat.min_le_left _ _) (Nat.min_le_right _ _)) (Nat.min_le_right _ _)
    exact ⟨reserved.1,reserved.2.1⟩
  | receive k t =>
    have received := receipt s k t
    exact ⟨received.1 before,received.2.1⟩

variable {D F R : Type}

structure Cache where
  ticket : Nat
  now : Nat
  entry : (delivery ticket now).Entry

def cached (c : Cache) (s : Lane) : Transfer → Lane
  | .offer n => move s (.offer n)
  | .receive k t =>
    if k = c.ticket ∧ t = c.now then (delivery c.ticket c.now).replay c.entry s
    else deliver s k t

theorem cached_history (c : Cache) (p : Policy Lane D F R) (s : Cursor Lane D F R)
    (xs : List Transfer) : advance p (cached c) s xs = advance p move s xs := by
  have eq : cached c = move := by
    funext w i
    cases i with
    | offer => rfl
    | receive k t =>
      simp only [cached,move]
      split
      · rename_i hit
        rw [hit.1,hit.2]
        exact ((delivery c.ticket c.now).exact c.entry w).1
      · rfl
  rw [eq]

/-- Valid for any stop policy and any prefix, including rejected ticks. -/
theorem inventory (p : Policy Lane D F R) (s : Cursor Lane D F R)
    (before : fits s.state.world) (xs : List Transfer) :
    let final := (advance p move s xs).state.world
    fits final ∧ counted final = counted s.state.world := by
  apply preserve p move (fun w => fits w ∧ counted w = counted s.state.world) _ s ⟨before,rfl⟩
  intro w i prior _
  have h := move_safe w prior.1 i
  exact ⟨h.1,h.2.trans prior.2⟩

/-- Exact joining rule for two reaction histories. Net heat q passes
    between them. Remaining inputs are signed external contributions. -/
theorem adjacent {a b x y : S3.Inventory} {l r q : Int}
    (left : S3.Sequence a b (l-q)) (right : S3.Sequence x y (r+q)) :
    S3.count b = S3.count a ∧ S3.count y = S3.count x ∧
      S3.energy b + S3.energy y = S3.energy a + S3.energy x + (l+r) := by
  obtain ⟨atoms,delta⟩ := S3.history left
  obtain ⟨atoms',delta'⟩ := S3.history right
  exact ⟨atoms,atoms',by omega⟩

end WrelaVerify.History
