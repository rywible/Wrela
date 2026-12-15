/- Isolate a selected fast kernel inside a real, clocked source schedule.
   The surrounding kernels may run or skip independently in each world. -/
import WrelaVerify.ProjectedTick

namespace WrelaVerify.Projection
open WrelaLang WrelaCore FieldEffects

def executeAt (p : TypedDeclProg) (lay : SoaLayout) (d : TypedDynamicsDecl)
    (m : Mem) (i : Nat) : Mem :=
  runBody 1024 (root p lay m ("dyn:" ++ d.name ++ "#" ++ toString i)) m 0 d.body

theorem dynamics_cons (p : TypedDeclProg) (lay : SoaLayout) (tick : Nat)
    (d : TypedDynamicsDecl) (ds : List TypedDynamicsDecl) (m : Mem) (i : Nat) :
    runDynamics p lay tick (d::ds) m i = runDynamics p lay tick ds
      (if clockFiresAt p.env (typesOf p) lay m tick (.clk d.clk)
       then executeAt p lay d m i else m) (i+1) := by
  simp only [runDynamics,List.foldl_cons]
  split <;> rfl

theorem dynamics_append (p : TypedDeclProg) (lay : SoaLayout) (tick : Nat)
    (front back : List TypedDynamicsDecl) (m : Mem) (i : Nat) :
    runDynamics p lay tick (front ++ back) m i =
    runDynamics p lay tick back (runDynamics p lay tick front m i) (i + front.length) := by
  induction front generalizing m i with
  | nil => rfl
  | cons d ds ih =>
    rw [List.cons_append,dynamics_cons,ih,dynamics_cons,List.length_cons]
    rw [show i+1+ds.length = i+(ds.length+1) by omega]

def atEntry (p : TypedDeclProg) (lay : SoaLayout) (k : Nat) (m : Mem) : Mem :=
  runDynamics p lay (tickOf m) (p.dynamics.take k) m 0

def surrounded (v : View) (p : TypedDeclProg) (lay : SoaLayout) (k : Nat)
    (d : TypedDynamicsDecl) (tail : List TypedDynamicsDecl) : Bool :=
  decide (v ≠ []) && alwaysFires p (.clk d.clk) &&
  checkTail v p lay (p.dynamics.take k) && checkTail v p lay tail

theorem surround_sound (v : View) (p : TypedDeclProg) (lay : SoaLayout) (k : Nat)
    (d : TypedDynamicsDecl) (tail : List TypedDynamicsDecl) (m : Mem)
    (sched : p.dynamics.drop k = d :: tail)
    (ok : surrounded v p lay k d tail = true) :
    Agrees v (atEntry p lay k m) m ∧
    Agrees v (evalDeclStep p lay m).1
      (executeAt p lay d (atEntry p lay k m) (p.dynamics.take k).length) := by
  simp only [surrounded,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨nonempty,clk⟩,pre⟩,post⟩ := ok
  refine ⟨others_agree _ _ _ _ _ _ _ nonempty pre,?_⟩
  have schedule : p.dynamics = p.dynamics.take k ++ d :: tail := by
    rw [← sched,List.take_append_drop]
  have inside : runDynamics p lay (tickOf m) p.dynamics m 0 =
      runDynamics p lay (tickOf m) tail
        (executeAt p lay d (atEntry p lay k m) (p.dynamics.take k).length)
        ((p.dynamics.take k).length+1) := by
    conv => lhs; rw [schedule]
    rw [dynamics_append,dynamics_cons,fires clk,Nat.zero_add]
    rfl
  rw [split_tick,inside]
  apply Agrees.trans _ (others_agree v p lay tail (tickOf m) ((p.dynamics.take k).length+1)
    (executeAt p lay d (atEntry p lay k m) (p.dynamics.take k).length) nonempty post)
  simp only [checkTail,Bool.and_eq_true,List.all_eq_true,Bool.or_eq_true,
    bne_iff_ne,decide_eq_true_eq] at post
  apply frames_to_agrees nonempty
  intro sp mem
  have chk := (post.2 sp mem).1
  exact (refresh_keeps ⟨p,lay,.bytes sp⟩ True.intro _ _ _ _ _ chk.2).trans
    (tick_keeps _ _ _ True.intro chk.1)

theorem last_step (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (n : Nat) :
    evalDeclSteps p lay m (n+1) = (evalDeclStep p lay (evalDeclSteps p lay m n)).1 := by
  induction n generalizing m with
  | zero => rfl
  | succ n ih =>
    rw [evalDeclSteps,evalDeclSteps.eq_2 p lay m n]
    exact ih (evalDeclStep p lay m).1

end WrelaVerify.Projection
