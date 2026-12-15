/- Only one fast kernel needs replay when its view is closed. The rest of
   the ordered transition, including the entire hold traversal and tick
   write, must preserve that view on every input. -/
import WrelaVerify.LocalLoop

namespace WrelaVerify.Projection
open WrelaCore WrelaLang FieldEffects ReadEffects

def alwaysFires (p : TypedDeclProg) : ClockId → Bool
  | .always => true
  | .clk name => match p.env.findClock name with
    | some .rate1x => true
    | _ => false

theorem fires {p : TypedDeclProg} {id : ClockId} (ok : alwaysFires p id = true)
    (types : List TypeDecl) (lay : SoaLayout) (m : Mem) (tick : Nat) :
    clockFiresAt p.env types lay m tick id = true := by
  cases id with
  | always => rfl
  | clk name =>
    simp only [alwaysFires] at ok
    split at ok <;> try contradiction
    rename_i found
    unfold clockFiresAt
    rw [clockFiresAtFuel,found]

def typesOf (p : TypedDeclProg) : List TypeDecl :=
  p.raw.items.filterMap fun | .typeDecl d => some d | _ => none

def root (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) (path : String) : EvalCtx :=
  {prog := p, types := typesOf p, lay, mPrev := m, holdPath := path}

def project (p : TypedDeclProg) (lay : SoaLayout) (d : TypedDynamicsDecl) (m : Mem) : Mem :=
  runBody 1024 (root p lay m ("dyn:" ++ d.name ++ "#" ++ toString 0)) m 0 d.body

theorem loops_agree (v : View) (fuel : Nat) (depth : 66 ≤ fuel) (ctx : EvalCtx) (prior a b : Mem)
    (body : List TypedDynStmt) (i : Nat) (h : Agrees v a b) (live : ctx.inPrev = false)
    (ok : body.all (checkLoop v ctx.prog ctx.lay) = true) :
    Agrees v (runBody fuel ctx a i body)
        (runBody fuel {ctx with mPrev := prior} b i body) := by
  induction body generalizing a b i with
  | nil => exact h
  | cons s ss ih =>
    obtain ⟨hs,rest⟩ := Bool.and_eq_true_iff.mp ok
    let sub := ctx.childHold ("s" ++ toString i)
    obtain ⟨eq,next⟩ := checkLoop_sound v fuel sub prior a b s depth h live hs
    have other := (checkLoop_sound v fuel {sub with mPrev := prior} prior b b s
      depth (.refl _ _) live hs).1
    have recStep := ih _ _ (i+1) next rest
    simp only [sub,EvalCtx.childHold] at eq other
    simp only [runBody,List.foldl_cons,EvalCtx.childHold,eq,other]
    exact recStep

def runDynamics (p : TypedDeclProg) (lay : SoaLayout) (tick : Nat)
    (ds : List TypedDynamicsDecl) (m : Mem) (i : Nat) : Mem :=
  (ds.foldl (fun (cm,di) d =>
    if clockFiresAt p.env (typesOf p) lay cm tick (.clk d.clk) then
      let ctx := root p lay cm ("dyn:" ++ d.name ++ "#" ++ toString di)
      (runBody 1024 ctx cm 0 d.body,di+1)
    else (cm,di+1)) (m,i)).1

def checkTail (v : View) (p : TypedDeclProg) (lay : SoaLayout)
    (ds : List TypedDynamicsDecl) : Bool :=
  stepsReadOnly p && v.all fun sp =>
    let g : Guard := ⟨p,lay,.bytes sp⟩
    (sp.seg != .state || decide (4 ≤ sp.off)) &&
    checkRefresh g && ds.all (fun d => d.body.all (checkStmt g))

theorem frames_to_agrees {v : View} {a b : Mem} (nonempty : v ≠ [])
    (each : ∀ sp ∈ v, Keeps (.bytes sp) b a) : Agrees v a b := by
  obtain ⟨sp,mem⟩ := List.exists_mem_of_ne_nil v nonempty
  exact ⟨(each sp mem).1,fun s hs => (each s hs).2⟩

theorem others_agree (v : View) (p : TypedDeclProg) (lay : SoaLayout)
    (ds : List TypedDynamicsDecl) (tick i : Nat) (m : Mem)
    (nonempty : v ≠ []) (ok : checkTail v p lay ds = true) :
    Agrees v (runDynamics p lay tick ds m i) m := by
  obtain ⟨steps,frames⟩ := Bool.and_eq_true_iff.mp ok
  apply frames_to_agrees nonempty
  intro sp mem
  let g : Guard := ⟨p,lay,.bytes sp⟩
  have hg : g.Valid := ⟨steps,True.intro,True.intro⟩
  have check := (Bool.and_eq_true_iff.mp (List.all_eq_true.mp frames sp mem)).2
  apply fold_keeps (.bytes sp) (β := Mem × Nat) (start := (m,i)) Prod.fst ds
  rintro d hd ⟨mm,di⟩
  dsimp only
  split
  · have hbody := List.all_eq_true.mp check d hd
    exact body_keeps g .outer 1024 d.body _ mm 0 ⟨rfl,rfl,rfl,True.intro⟩
      fun s h => checkStmt_sound g hg _ 1024 (List.all_eq_true.mp hbody s h)
  · exact .refl _ _

def checkSchedule (v : View) (p : TypedDeclProg) (lay : SoaLayout)
    (d : TypedDynamicsDecl) (ds : List TypedDynamicsDecl) : Bool :=
  decide (v ≠ []) && alwaysFires p (.clk d.clk) &&
    d.body.all (checkLoop v p lay) && checkTail v p lay ds

theorem dynamics_agree (v : View) (p : TypedDeclProg) (lay : SoaLayout)
    (d : TypedDynamicsDecl) (ds : List TypedDynamicsDecl) (tick : Nat) (a b : Mem)
    (ok : checkSchedule v p lay d ds = true) (h : Agrees v a b) :
    Agrees v (runDynamics p lay tick (d::ds) a 0) (project p lay d b) := by
  simp only [checkSchedule,Bool.and_eq_true,decide_eq_true_eq] at ok
  obtain ⟨⟨⟨ne,fast⟩,loops⟩,tail⟩ := ok
  have eq : runDynamics p lay tick (d::ds) a 0 =
      runDynamics p lay tick ds (project p lay d a) 1 := by
    simp only [runDynamics,List.foldl_cons,fires fast,ite_true,project]
  rw [eq]
  apply (others_agree v p lay ds tick 1 _ ne tail).trans
  exact loops_agree v 1024 (by decide) (root p lay a ("dyn:" ++ d.name ++ "#" ++ toString 0)) b a b d.body 0 h rfl loops

def tickOf (m : Mem) : Nat := ((tickLens.read m).map BitVec.toNat).getD 0

def commit (m : Mem) (t : Nat) : Mem :=
  (tickLens.write m (BitVec.ofNat 32 (t+1))).getD m

theorem split_tick (p : TypedDeclProg) (lay : SoaLayout) (m : Mem) :
    (evalDeclStep p lay m).1 =
    commit (refreshHoldSlots 1024 p (typesOf p) lay
      (runDynamics p lay (tickOf m) p.dynamics m 0) (tickOf m) false) (tickOf m) := rfl

theorem tick_agrees (v : View) (p : TypedDeclProg) (lay : SoaLayout)
    (d : TypedDynamicsDecl) (ds : List TypedDynamicsDecl) (a b : Mem)
    (sched : p.dynamics = d :: ds)
    (ok : checkSchedule v p lay d ds = true) (h : Agrees v a b) :
    Agrees v (evalDeclStep p lay a).1 (project p lay d b) := by
  have dyn := dynamics_agree v p lay d ds (tickOf a) a b ok h
  simp only [checkSchedule,checkTail,Bool.and_eq_true,
    List.all_eq_true,Bool.or_eq_true,bne_iff_ne,decide_eq_true_eq] at ok
  rw [split_tick,sched]
  apply Agrees.trans _ dyn
  apply frames_to_agrees ok.1.1.1
  intro sp mem
  have chk := (ok.2.2 sp mem).1
  exact (refresh_keeps ⟨p,lay,.bytes sp⟩ True.intro _ _ _ _ _ chk.2).trans
    (tick_keeps _ _ _ True.intro chk.1)

end WrelaVerify.Projection
