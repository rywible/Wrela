/- Connect the S6 committed prefix with S4 owner histories. -/
import WrelaVerify.HistoryPrivate
import WrelaVerify.HistoryArtifact

namespace WrelaVerify.History
open WrelaCore WrelaLang Projection

variable {D F R : Type}

theorem committed (p : Policy Mem D F R) (step : Mem → Mem)
    {s t : Cursor Mem D F R} {xs : List ByteArray}
    (ok : Segment p (load step) s xs t) :
    t.state.committedRev =
      (commitTrace step s.state.world xs).reverse ++ s.state.committedRev := by
  induction xs generalizing s with
  | nil =>
    have eq : s = t := ok.1
    rw [eq]
    rfl
  | cons x xs ih =>
    obtain ⟨u,tick,rest⟩ := (cut p (load step) s t [x] xs).mp ok
    have live : s.reasons = [] := no_earlier_stop p (load step) [] x xs ok
    obtain ⟨eq,len⟩ := tick
    rw [advance,ite_eq_left (by simp [live]),advance] at eq
    subst u
    rw [ih rest,commitTrace,List.reverse_cons,List.append_assoc,List.singleton_append]
    simp only [FirstStop.push,accept] at len ⊢
    split at len
    · simp at len
    · rfl

/-- The approved parts of two different tapes give identical private
    histories whenever their initial private bytes and deliveries agree.
    This conclusion includes the last sample if it triggered a stop. -/
theorem private_commits (p : TypedDeclProg) (lay : SoaLayout) (owner : Nat)
    (ok : privateKernel p lay (policySlot p) owner = true)
    (state : ∀ sp ∈ owned p lay owner, sp.seg = .state)
    (guard : Policy Mem D F R) {a b c d : Cursor Mem D F R} {xs ys : List ByteArray}
    (left : Segment guard (load (fun x => (evalDeclStep p lay x).1)) a xs c)
    (right : Segment guard (load (fun x => (evalDeclStep p lay x).1)) b ys d)
    (same : permitted p lay owner (a.state.world,xs) = permitted p lay owner (b.state.world,ys)) :
    let read := snapshot (owned p lay owner)
    (c.state.committedRev.take xs.length).map read =
      (d.state.committedRev.take ys.length).map read := by
  have len (f : Mem → Mem) (m : Mem) (fs : List ByteArray) :
      (commitTrace f m fs).length = fs.length := by
    induction fs generalizing m <;> simp [commitTrace, *]
  have trim (ws tail : List Mem) (n : Nat) (size : ws.length = n) :
      (ws.reverse ++ tail).take n = ws.reverse := by
    rw [← show ws.reverse.length = n by simp [size],List.take_left]
  have eq := policy p lay owner ok state _ _ same
  dsimp only [ownedTrace] at eq
  dsimp only
  rw [committed _ _ left,committed _ _ right,trim _ _ _ (len ..),trim _ _ _ (len ..),
    List.map_reverse,List.map_reverse,eq]

end WrelaVerify.History
