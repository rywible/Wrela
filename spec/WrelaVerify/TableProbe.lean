import WrelaLang.HTable

/- The shared linear probe, independent of the key and storage format. -/
namespace WrelaVerify.TableProbe
open WrelaLang WrelaLang.HTable

variable {cap n start i : Nat} {stop : Nat → Bool}

theorem first (found : probe cap stop n start = some i) :
    ∃ k < n, i = (start + k) % cap ∧ stop i = true ∧
      ∀ j < k, stop ((start + j) % cap) = false := by
  induction n generalizing start with
  | zero => cases found
  | succ n ih =>
    simp only [probe] at found
    split at found
    · cases found
      exact ⟨0,Nat.zero_lt_succ n,by simp,by assumption,by simp⟩
    · rename_i h
      obtain ⟨k,hk,e,s,prior⟩ := ih found
      refine ⟨k+1, Nat.succ_lt_succ hk, ?_, s, ?_⟩
      · rw [e, show start+1+k = start+(k+1) by omega]
      intro j hj
      cases j with
      | zero => exact Bool.eq_false_iff.mpr h
      | succ j =>
        rw [show start+(j+1) = start+1+j by omega]
        exact prior j (by omega)

theorem reachable (positive : 0 < cap) (found : probe cap stop n start = some i) :
    i < cap ∧ stop i = true := by
  obtain ⟨k,_,eq,hit,_⟩ := first found
  exact ⟨eq.symm ▸ Nat.mod_lt _ positive,hit⟩

theorem none_iff :
    probe cap stop n start = none ↔ ∀ k < n, stop ((start+k)%cap) = false := by
  induction n generalizing start with
  | zero => simp [probe]
  | succ n ih =>
    rw [probe]
    split
    · rename_i h
      exact iff_of_false (by simp) (fun bad => by simpa [h] using bad 0 (Nat.zero_lt_succ n))
    · rename_i h
      rw [ih]
      constructor
      · intro no k hk
        cases k with
        | zero => exact Bool.eq_false_iff.mpr h
        | succ k =>
          rw [show start+(k+1) = start+1+k by omega]
          exact no k (by omega)
      · intro no k hk
        rw [show start+1+k = start+(k+1) by omega]
        exact no (k+1) (by omega)

theorem congruent (positive : 0 < cap) {alt : Nat → Bool}
    (agree : ∀ j < cap, alt j = stop j) :
    probe cap alt n start = probe cap stop n start := by
  induction n generalizing start with
  | zero => rfl
  | succ n ih =>
    rw [probe,probe,agree _ (Nat.mod_lt _ positive),ih]

end WrelaVerify.TableProbe
