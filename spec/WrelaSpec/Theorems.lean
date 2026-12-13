/-
  WrelaSpec.Theorems — determinism, segment non-interference, and
  memory-safety preservation for the core evaluator.

  `eval_preservation` is proved by a single fuel induction over
  `evalStmt`/`evalWhile` with an independent predicate-state bound
  `B ≥ fuel+1`: every successful evaluation preserves `Mem.WF` and
  leaves `table`/`input` byte-identical, and if every store reachable
  within `B` layers of calls targets `scratch`/`evalSeg`
  (`storesOnlyC`), it also leaves `state`/`output` byte-identical.

  `eval_bounds_preservation` additionally ties the syntactic checker
  to execution: a checked statement never writes any segment that
  has no declared slice in the executing function's slice list.
-/
import WrelaSpec.Eval

namespace WrelaSpec

theorem table_never_writable (k : FnKind) : canWrite k .table = false := by
  cases k <;> rfl

theorem input_never_writable (k : FnKind) : canWrite k .input = false := by
  cases k <;> rfl

def armBodies : ArmList → List CoreStmt
  | .nil => []
  | .cons _ b rest => b :: armBodies rest

/-- Every store reachable from `stmt` within `fuel` layers of calls
    (each statement/call layer consumes one unit of `fuel`, exactly
    as in the evaluator) targets `scratch` or `evalSeg`. -/
def storesOnlyC (prog : CoreProg) : Nat → CoreStmt → Bool
  | _, .store slice _ _ _ =>
      decide (slice.seg = .scratch ∨ slice.seg = .evalSeg)
  | 0, _ => true
  | n + 1, .seq a b =>
      storesOnlyC prog n a && storesOnlyC prog n b
  | n + 1, .ifStmt _ t e =>
      storesOnlyC prog n t && storesOnlyC prog n e
  | n + 1, .whileStmt _ b => storesOnlyC prog n b
  | n + 1, .matchStmt _ arms d =>
      (armBodies arms).all (storesOnlyC prog n) &&
        storesOnlyC prog n d
  | n + 1, .comptimeFor var _ _ body =>
      storesOnlyC prog n (.seq body
        (.assign var (.binop .i64 .add (.var var) (.lit .i64 1))))
  | n + 1, .callStmt fn _ _ =>
      match lookupFn prog fn with
      | some f => storesOnlyC prog n f.body
      | none => false
  | n + 1, .assignComptime _ fn _ =>
      match lookupFn prog fn with
      | some f => storesOnlyC prog n f.body
      | none => false
  | n + 1, .catchBreak b ob =>
      storesOnlyC prog n b && storesOnlyC prog n ob
  | _, _ => true

theorem mem_armBodies_of_findArm : ∀ (arms : ArmList) (tag : Nat)
    (b : CoreStmt), findArm arms tag = some b → b ∈ armBodies arms
  | .nil, _, _, h => by simp [findArm] at h
  | .cons t body rest, tag, b, h => by
      by_cases ht : t = tag
      · simp [findArm, ht] at h
        subst h
        simp [armBodies]
      · simp [findArm, ht] at h
        have := mem_armBodies_of_findArm rest tag b h
        simp [armBodies, this]

theorem storesOnlyC_findArm (prog : CoreProg) (n : Nat) (arms : ArmList)
    (tag : Nat) (b : CoreStmt) (hfind : findArm arms tag = some b)
    (hall : (armBodies arms).all (storesOnlyC prog n) = true) :
    storesOnlyC prog n b = true :=
  List.all_eq_true.mp hall b (mem_armBodies_of_findArm arms tag b hfind)

/-- Facts about a single successful checked store under arbitrary segment sizes `sz`. -/
theorem store_result_facts_sz {sz : Segment → Nat} {k : FnKind} {m m' : Mem}
    (hm : m.WFSz sz) {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : storeBytes k m s bs others = some m') :
    m'.WFSz sz ∧ getSeg m' .table = getSeg m .table ∧
    getSeg m' .input = getSeg m .input ∧
    ((s.seg = .scratch ∨ s.seg = .evalSeg) →
      getSeg m' .state = getSeg m .state ∧
      getSeg m' .output = getSeg m .output) := by
  have hperm : canWrite k s.seg = true := storeBytes_some_perm h
  have hne_table : s.seg ≠ .table := by
    intro he
    rw [he, table_never_writable k] at hperm
    cases hperm
  have hne_input : s.seg ≠ .input := by
    intro he
    rw [he, input_never_writable k] at hperm
    cases hperm
  refine ⟨storeBytes_WFSz hm h,
    storeBytes_preserves_other_seg hne_table h,
    storeBytes_preserves_other_seg hne_input h, ?_⟩
  intro hseg
  have hne_state : s.seg ≠ .state := by
    rcases hseg with h1 | h1 <;> rw [h1] <;> decide
  have hne_output : s.seg ≠ .output := by
    rcases hseg with h1 | h1 <;> rw [h1] <;> decide
  exact ⟨storeBytes_preserves_other_seg hne_state h,
    storeBytes_preserves_other_seg hne_output h⟩

theorem store_result_facts {k : FnKind} {m m' : Mem} (hm : m.WF)
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : storeBytes k m s bs others = some m') :
    m'.WF ∧ getSeg m' .table = getSeg m .table ∧
    getSeg m' .input = getSeg m .input ∧
    ((s.seg = .scratch ∨ s.seg = .evalSeg) →
      getSeg m' .state = getSeg m .state ∧
      getSeg m' .output = getSeg m .output) :=
  store_result_facts_sz hm h

theorem eval_preservation_sz (sz : Segment → Nat) : ∀ fuel : Nat,
    (∀ (B : Nat) (prog : CoreProg) (kind : FnKind)
      (slices : List SliceRef) (env : Env) (mem : Mem) (stmt : CoreStmt)
      (r : Env × Mem × CovMask × Flow),
      fuel + 1 ≤ B → mem.WFSz sz →
      evalStmt prog fuel kind slices env mem stmt = some r →
      (r.2.1.WFSz sz ∧ getSeg r.2.1 .table = getSeg mem .table ∧
        getSeg r.2.1 .input = getSeg mem .input) ∧
      (storesOnlyC prog B stmt = true →
        getSeg r.2.1 .state = getSeg mem .state ∧
        getSeg r.2.1 .output = getSeg mem .output)) ∧
    (∀ (B : Nat) (prog : CoreProg) (kind : FnKind)
      (slices : List SliceRef) (count : Nat) (env : Env) (mem : Mem)
      (cond : CoreExpr) (body : CoreStmt)
      (r : Env × Mem × CovMask × Flow),
      fuel + 1 ≤ B → mem.WFSz sz →
      evalWhile prog fuel kind slices count env mem cond body
        = some r →
      (r.2.1.WFSz sz ∧ getSeg r.2.1 .table = getSeg mem .table ∧
        getSeg r.2.1 .input = getSeg mem .input) ∧
      (storesOnlyC prog B body = true →
        getSeg r.2.1 .state = getSeg mem .state ∧
        getSeg r.2.1 .output = getSeg mem .output)) := by
  intro fuel
  induction fuel with
  | zero =>
      constructor
      · intro B prog kind slices env mem stmt r _ _ he
        simp [evalStmt] at he
      · intro B prog kind slices count env mem cond body r _ _ he
        simp [evalWhile] at he
  | succ fuel IH =>
      obtain ⟨IH1, IH2⟩ := IH
      constructor
      · intro B prog kind slices env mem stmt r hB hWF heval
        obtain ⟨B', rfl⟩ : ∃ B', B = B' + 1 := ⟨B - 1, by omega⟩
        obtain ⟨e', m', c', f'⟩ := r
        cases stmt with
        | skip =>
            simp [evalStmt] at heval
            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
            exact ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | catchBreak body onBreak =>
            cases hb : evalStmt prog fuel kind slices env mem body with
            | none => simp [evalStmt, hb] at heval
            | some rb =>
                obtain ⟨e1, m1, c1, f1⟩ := rb
                have hbRes := IH1 B' prog kind slices env mem body
                  (e1, m1, c1, f1) (by omega) hWF hb
                cases f1 with
                | breakF =>
                    cases ho : evalStmt prog fuel kind slices e1 m1
                        onBreak with
                    | none => simp [evalStmt, hb, ho] at heval
                    | some ro =>
                        obtain ⟨e2, m2, c2, f2⟩ := ro
                        have hoRes := IH1 B' prog kind slices e1 m1
                          onBreak (e2, m2, c2, f2) (by omega)
                          hbRes.1.1 ho
                        simp [evalStmt, hb, ho] at heval
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                        refine ⟨⟨hoRes.1.1,
                          hoRes.1.2.1.trans hbRes.1.2.1,
                          hoRes.1.2.2.trans hbRes.1.2.2⟩,
                          fun hOnly => ?_⟩
                        have hOnly' : storesOnlyC prog B' body = true ∧
                            storesOnlyC prog B' onBreak = true := by
                          simpa [storesOnlyC] using hOnly
                        exact ⟨(hoRes.2 hOnly'.2).1.trans
                          (hbRes.2 hOnly'.1).1,
                          (hoRes.2 hOnly'.2).2.trans
                          (hbRes.2 hOnly'.1).2⟩
                | normal =>
                    simp [evalStmt, hb] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    refine ⟨hbRes.1, fun hOnly => ?_⟩
                    have hOnly' : storesOnlyC prog B' body = true ∧
                        storesOnlyC prog B' onBreak = true := by
                      simpa [storesOnlyC] using hOnly
                    exact hbRes.2 hOnly'.1
                | returnF v =>
                    simp [evalStmt, hb] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    refine ⟨hbRes.1, fun hOnly => ?_⟩
                    have hOnly' : storesOnlyC prog B' body = true ∧
                        storesOnlyC prog B' onBreak = true := by
                      simpa [storesOnlyC] using hOnly
                    exact hbRes.2 hOnly'.1
        | breakStmt =>
            simp [evalStmt] at heval
            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
            exact ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | returnStmt e =>
            cases he : evalExpr kind slices env mem e with
            | none => simp [evalStmt, he] at heval
            | some vc =>
                obtain ⟨v, c⟩ := vc
                simp [evalStmt, he] at heval
                obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                exact ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | assign name e =>
            cases he : evalExpr kind slices env mem e with
            | none => simp [evalStmt, he] at heval
            | some vc =>
                obtain ⟨v, c⟩ := vc
                simp [evalStmt, he] at heval
                obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                exact ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | bakeLut off vals =>
            simp [evalStmt] at heval
            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
            exact ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | seq a b =>
            cases ha : evalStmt prog fuel kind slices env mem a with
            | none => simp [evalStmt, ha] at heval
            | some ra =>
                obtain ⟨e1, m1, c1, f1⟩ := ra
                have haRes := IH1 B' prog kind slices env mem a
                  (e1, m1, c1, f1) (by omega) hWF ha
                cases f1 with
                | returnF v =>
                    simp [evalStmt, ha] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    refine ⟨haRes.1, fun hOnly => ?_⟩
                    have hOnly' : storesOnlyC prog B' a = true ∧
                        storesOnlyC prog B' b = true := by
                      simpa [storesOnlyC] using hOnly
                    exact haRes.2 hOnly'.1
                | breakF =>
                    simp [evalStmt, ha] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    refine ⟨haRes.1, fun hOnly => ?_⟩
                    have hOnly' : storesOnlyC prog B' a = true ∧
                        storesOnlyC prog B' b = true := by
                      simpa [storesOnlyC] using hOnly
                    exact haRes.2 hOnly'.1
                | normal =>
                    cases hb : evalStmt prog fuel kind slices e1 m1 b with
                    | none => simp [evalStmt, ha, hb] at heval
                    | some rb =>
                        obtain ⟨e2, m2, c2, f2⟩ := rb
                        have hbRes := IH1 B' prog kind slices e1 m1 b
                          (e2, m2, c2, f2) (by omega) haRes.1.1 hb
                        simp [evalStmt, ha, hb] at heval
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                        refine ⟨⟨hbRes.1.1, hbRes.1.2.1.trans haRes.1.2.1,
                          hbRes.1.2.2.trans haRes.1.2.2⟩,
                          fun hOnly => ?_⟩
                        have hOnly' : storesOnlyC prog B' a = true ∧
                            storesOnlyC prog B' b = true := by
                          simpa [storesOnlyC] using hOnly
                        exact ⟨(hbRes.2 hOnly'.2).1.trans
                          (haRes.2 hOnly'.1).1,
                          (hbRes.2 hOnly'.2).2.trans
                          (haRes.2 hOnly'.1).2⟩
        | store slice idx ty e =>
            cases hi : evalExpr kind slices env mem idx with
            | none => simp [evalStmt, hi] at heval
            | some vi =>
                cases he : evalExpr kind slices env mem e with
                | none => simp [evalStmt, hi, he] at heval
                | some ve =>
                    obtain ⟨vii, ci⟩ := vi
                    obtain ⟨vee, ce⟩ := ve
                    cases hsi : scalarOf vii with
                    | none => simp [evalStmt, hi, he, hsi] at heval
                    | some bi =>
                        cases hse : scalarOf vee with
                        | none => simp [evalStmt, hi, he, hsi, hse] at heval
                        | some be =>
                            by_cases hle : bi.toNat + ty.sizeOf ≤ slice.len
                            · simp only [evalStmt, hi, he, hsi, hse, ite_eq_left hle] at heval
                              cases hstore : storeBytes kind mem
                                  { slice with off := slice.off + bi.toNat, len := ty.sizeOf }
                                  (encodeScalar ty be)
                                  (slices.filter (fun o => !(o == slice))) with
                              | none => simp [hstore] at heval
                              | some m2 =>
                                  simp [hstore] at heval
                                  obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                                  have hfacts := store_result_facts_sz hWF
                                    (s := { slice with off := slice.off + bi.toNat, len := ty.sizeOf }) hstore
                                  refine ⟨⟨hfacts.1, hfacts.2.1,
                                    hfacts.2.2.1⟩, fun hOnly => ?_⟩
                                  simp [storesOnlyC] at hOnly
                                  exact hfacts.2.2.2 hOnly
                            · simp [evalStmt, hi, he, hsi, hse, ite_eq_right hle] at heval
        | ifStmt cond t e =>
            cases hc : evalExpr kind slices env mem cond with
            | none => simp [evalStmt, hc] at heval
            | some vc =>
                obtain ⟨vcc, cc⟩ := vc
                cases hsc : scalarOf vcc with
                | none => simp [evalStmt, hc, hsc] at heval
                | some bc =>
                    by_cases hbc : bc = 0
                    · cases hb : evalStmt prog fuel kind slices env mem e with
                      | none =>
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_left hbc] at heval
                          simp at heval
                      | some rb =>
                          obtain ⟨e2, m2, c2, f2⟩ := rb
                          have hbRes := IH1 B' prog kind slices env mem e
                            (e2, m2, c2, f2) (by omega) hWF hb
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_left hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          refine ⟨hbRes.1, fun hOnly => ?_⟩
                          have hOnly' : storesOnlyC prog B' t = true ∧
                              storesOnlyC prog B' e = true := by
                            simpa [storesOnlyC] using hOnly
                          exact hbRes.2 hOnly'.2
                    · cases hb : evalStmt prog fuel kind slices env mem t with
                      | none =>
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                      | some rb =>
                          obtain ⟨e2, m2, c2, f2⟩ := rb
                          have hbRes := IH1 B' prog kind slices env mem t
                            (e2, m2, c2, f2) (by omega) hWF hb
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          refine ⟨hbRes.1, fun hOnly => ?_⟩
                          have hOnly' : storesOnlyC prog B' t = true ∧
                              storesOnlyC prog B' e = true := by
                            simpa [storesOnlyC] using hOnly
                          exact hbRes.2 hOnly'.1
        | whileStmt cond body =>
            simp only [evalStmt] at heval
            have hres := IH2 B' prog kind slices 0 env mem cond body
              (e', m', c', f') (by omega) hWF heval
            refine ⟨hres.1, fun hOnly => ?_⟩
            apply hres.2
            simpa [storesOnlyC] using hOnly
        | comptimeFor var lo hi body =>
            simp only [evalStmt] at heval
            have hres := IH2 B' prog kind slices 0
              (envSet env var (.scalar (BitVec.ofNat 128 lo))) mem
              (.binop .i64 .lt (.var var)
                (.lit .i64 (BitVec.ofNat 128 hi)))
              (.seq body (.assign var
                (.binop .i64 .add (.var var) (.lit .i64 1))))
              (e', m', c', f') (by omega) hWF heval
            refine ⟨hres.1, fun hOnly => ?_⟩
            apply hres.2
            simpa [storesOnlyC] using hOnly
        | matchStmt scrut arms d =>
            cases hs : evalExpr kind slices env mem scrut with
            | none => simp [evalStmt, hs] at heval
            | some vs =>
                obtain ⟨vsv, cs⟩ := vs
                cases hvs : vsv with
                | enumVal tag _ =>
                    cases hfind : findArm arms tag with
                    | none =>
                        cases hb : evalStmt prog fuel kind slices env mem d with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbRes := IH1 B' prog kind slices env mem d
                              (e2, m2, c2, f2) (by omega) hWF hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            have hOnly' : (armBodies arms).all
                                  (storesOnlyC prog B') = true ∧
                                storesOnlyC prog B' d = true := by
                              simpa [storesOnlyC] using hOnly
                            exact hbRes.2 hOnly'.2
                    | some body =>
                        cases hb : evalStmt prog fuel kind slices env mem body with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbRes := IH1 B' prog kind slices env mem body
                              (e2, m2, c2, f2) (by omega) hWF hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            have hOnly' : (armBodies arms).all
                                  (storesOnlyC prog B') = true ∧
                                storesOnlyC prog B' d = true := by
                              simpa [storesOnlyC] using hOnly
                            exact hbRes.2 (storesOnlyC_findArm prog B' arms
                              tag body hfind hOnly'.1)
                | scalar b =>
                    cases hfind : findArm arms b.toNat with
                    | none =>
                        cases hb : evalStmt prog fuel kind slices env mem d with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbRes := IH1 B' prog kind slices env mem d
                              (e2, m2, c2, f2) (by omega) hWF hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            have hOnly' : (armBodies arms).all
                                  (storesOnlyC prog B') = true ∧
                                storesOnlyC prog B' d = true := by
                              simpa [storesOnlyC] using hOnly
                            exact hbRes.2 hOnly'.2
                    | some body =>
                        cases hb : evalStmt prog fuel kind slices env mem body with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbRes := IH1 B' prog kind slices env mem body
                              (e2, m2, c2, f2) (by omega) hWF hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            have hOnly' : (armBodies arms).all
                                  (storesOnlyC prog B') = true ∧
                                storesOnlyC prog B' d = true := by
                              simpa [storesOnlyC] using hOnly
                            exact hbRes.2 (storesOnlyC_findArm prog B' arms
                              b.toNat body hfind hOnly'.1)
                | structVal _ =>
                    simp [evalStmt, hs, hvs] at heval
                | voidVal =>
                    simp [evalStmt, hs, hvs] at heval
        | callStmt fn args result =>
            cases hfn : lookupFn prog fn with
            | none => simp [evalStmt, hfn] at heval
            | some callee =>
                cases hargs : evalExprList kind slices env mem args with
                | none => simp [evalStmt, hfn, hargs] at heval
                | some va =>
                    obtain ⟨vals, c0⟩ := va
                    cases hb : evalStmt prog fuel callee.kind
                        (callee.slices ++ slices)
                        (envInit callee vals) mem callee.body with
                    | none => simp [evalStmt, hfn, hargs, hb] at heval
                    | some rb =>
                        obtain ⟨e2, m2, c2, f2⟩ := rb
                        have hbRes := IH1 B' prog callee.kind
                          (callee.slices ++ slices)
                          (envInit callee vals) mem callee.body
                          (e2, m2, c2, f2) (by omega) hWF hb
                        cases f2 with
                        | returnF v =>
                            simp [evalStmt, hfn, hargs, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            exact hbRes.2 (by
                              simpa [storesOnlyC, hfn] using hOnly)
                        | normal =>
                            simp [evalStmt, hfn, hargs, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            exact hbRes.2 (by
                              simpa [storesOnlyC, hfn] using hOnly)
                        | breakF =>
                            simp [evalStmt, hfn, hargs, hb] at heval
        | assignComptime name fn args =>
            cases hfn : lookupFn prog fn with
            | none => simp [evalStmt, hfn] at heval
            | some callee =>
                by_cases hcomp : callee.isComptime = true
                · cases hargs : evalExprList kind slices env mem args with
                  | none => simp [evalStmt, hfn, hcomp, hargs] at heval
                  | some va =>
                      obtain ⟨vals, c0⟩ := va
                      cases hb : evalStmt prog fuel callee.kind
                          (callee.slices ++ slices)
                          (envInit callee vals) mem callee.body with
                      | none =>
                          simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                      | some rb =>
                          obtain ⟨e2, m2, c2, f2⟩ := rb
                          have hbRes := IH1 B' prog callee.kind
                            (callee.slices ++ slices)
                            (envInit callee vals) mem callee.body
                            (e2, m2, c2, f2) (by omega) hWF hb
                          cases f2 with
                          | returnF v =>
                              simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                              refine ⟨hbRes.1, fun hOnly => ?_⟩
                              exact hbRes.2 (by
                                simpa [storesOnlyC, hfn] using hOnly)
                          | normal =>
                              simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                              refine ⟨hbRes.1, fun hOnly => ?_⟩
                              exact hbRes.2 (by
                                simpa [storesOnlyC, hfn] using hOnly)
                          | breakF =>
                              simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                · simp [evalStmt, hfn, hcomp] at heval
      · intro B prog kind slices count env mem cond body r hB hWF
          heval
        obtain ⟨e', m', c', f'⟩ := r
        cases hc : evalExpr kind slices env mem cond with
        | none => simp [evalWhile, hc] at heval
        | some vc =>
            obtain ⟨vcc, cc⟩ := vc
            cases hsc : scalarOf vcc with
            | none => simp [evalWhile, hc, hsc] at heval
            | some bc =>
                by_cases hbc : bc = 0
                · simp only [evalWhile, hc, hsc] at heval
                  rw [ite_eq_left hbc] at heval
                  simp at heval
                  obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                  exact ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
                · cases hb : evalStmt prog fuel kind slices env mem body with
                  | none =>
                      simp only [evalWhile, hc, hsc, hb] at heval
                      rw [ite_eq_right hbc] at heval
                      simp at heval
                  | some rb =>
                      obtain ⟨e1, m1, c1, f1⟩ := rb
                      have hbRes := IH1 B prog kind slices env mem body
                        (e1, m1, c1, f1) (by omega) hWF hb
                      cases f1 with
                      | breakF =>
                          simp only [evalWhile, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          exact hbRes
                      | returnF v =>
                          simp only [evalWhile, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          exact hbRes
                      | normal =>
                          cases hw : evalWhile prog fuel kind slices
                              (count + 1) e1 m1 cond body with
                          | none =>
                              simp only [evalWhile, hc, hsc, hb, hw] at heval
                              rw [ite_eq_right hbc] at heval
                              simp at heval
                          | some rw =>
                              obtain ⟨e2, m2, c2, f2⟩ := rw
                              have hwRes := IH2 B prog kind slices
                                (count + 1) e1 m1 cond body
                                (e2, m2, c2, f2) (by omega) hbRes.1.1 hw
                              simp only [evalWhile, hc, hsc, hb, hw] at heval
                              rw [ite_eq_right hbc] at heval
                              simp at heval
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                              refine ⟨⟨hwRes.1.1,
                                hwRes.1.2.1.trans hbRes.1.2.1,
                                hwRes.1.2.2.trans hbRes.1.2.2⟩,
                                fun hOnly => ?_⟩
                              exact ⟨(hwRes.2 hOnly).1.trans
                                (hbRes.2 hOnly).1,
                                (hwRes.2 hOnly).2.trans
                                (hbRes.2 hOnly).2⟩

theorem eval_preservation : ∀ fuel : Nat,
    (∀ (B : Nat) (prog : CoreProg) (kind : FnKind)
      (slices : List SliceRef) (env : Env) (mem : Mem) (stmt : CoreStmt)
      (r : Env × Mem × CovMask × Flow),
      fuel + 1 ≤ B → mem.WF →
      evalStmt prog fuel kind slices env mem stmt = some r →
      (r.2.1.WF ∧ getSeg r.2.1 .table = getSeg mem .table ∧
        getSeg r.2.1 .input = getSeg mem .input) ∧
      (storesOnlyC prog B stmt = true →
        getSeg r.2.1 .state = getSeg mem .state ∧
        getSeg r.2.1 .output = getSeg mem .output)) ∧
    (∀ (B : Nat) (prog : CoreProg) (kind : FnKind)
      (slices : List SliceRef) (count : Nat) (env : Env) (mem : Mem)
      (cond : CoreExpr) (body : CoreStmt)
      (r : Env × Mem × CovMask × Flow),
      fuel + 1 ≤ B → mem.WF →
      evalWhile prog fuel kind slices count env mem cond body
        = some r →
      (r.2.1.WF ∧ getSeg r.2.1 .table = getSeg mem .table ∧
        getSeg r.2.1 .input = getSeg mem .input) ∧
      (storesOnlyC prog B body = true →
        getSeg r.2.1 .state = getSeg mem .state ∧
        getSeg r.2.1 .output = getSeg mem .output)) :=
  eval_preservation_sz segSize

/-- Determinism: `evalStep` is a function, so two successful runs
    from identical inputs agree on memory, coverage, value, and
    hence on `stateHash` and output bytes. -/
theorem eval_deterministic {prog : CoreProg} {fn : String}
    {mem : Mem} {fuel : Nat}
    {r1 r2 : Mem × CovMask × Val}
    (h1 : evalStep prog fn mem fuel = some r1)
    (h2 : evalStep prog fn mem fuel = some r2) :
    r1 = r2 := by
  rw [h1] at h2
  exact Option.some.inj h2

theorem evalStep_stateHash_deterministic {prog : CoreProg} {fn : String}
    {mem : Mem} {fuel : Nat}
    {r1 r2 : Mem × CovMask × Val}
    (h1 : evalStep prog fn mem fuel = some r1)
    (h2 : evalStep prog fn mem fuel = some r2) :
    stateHash r1.1 = stateHash r2.1 ∧
    getSeg r1.1 .output = getSeg r2.1 .output := by
  have := eval_deterministic h1 h2
  subst this
  exact ⟨rfl, rfl⟩

/-- Segment non-interference: if every store reachable within
    `fuel+1` call layers writes only `scratch`/`evalSeg`, the run
    never alters `stateHash` or the output segment. -/
theorem scratch_noninterference {prog : CoreProg} {kind : FnKind}
    {slices : List SliceRef} {env : Env} {mem : Mem} {stmt : CoreStmt}
    {fuel : Nat} {r : Env × Mem × CovMask × Flow}
    (hWF : mem.WF)
    (hOnly : storesOnlyC prog (fuel + 1) stmt = true)
    (heval : evalStmt prog fuel kind slices env mem stmt = some r) :
    stateHash r.2.1 = stateHash mem ∧
    getSeg r.2.1 .output = getSeg mem .output := by
  have hpres := (eval_preservation fuel).1 (fuel + 1) prog kind slices
    env mem stmt r (Nat.le_refl _) hWF heval
  exact ⟨stateHash_depends_only_on_state (hpres.2 hOnly).1,
    (hpres.2 hOnly).2⟩

/-- Well-typed successful runs preserve canonical segment sizes and
    never touch the immutable `input`/`table` segments. -/
theorem evalStep_preserves {prog : CoreProg} {fn : String}
    {mem : Mem} {fuel : Nat} {r : Mem × CovMask × Val}
    (hWF : mem.WF)
    (heval : evalStep prog fn mem fuel = some r) :
    r.1.WF ∧ getSeg r.1 .table = getSeg mem .table ∧
    getSeg r.1 .input = getSeg mem .input := by
  obtain ⟨m', c', v'⟩ := r
  unfold evalStep at heval
  cases hfn : lookupFn prog fn with
  | none => simp [hfn] at heval
  | some f =>
      cases hb : evalStmt prog fuel f.kind f.slices (envInit f []) mem
          f.body with
      | none => simp [hfn, hb] at heval
      | some rb =>
          obtain ⟨e2, m2, c2, f2⟩ := rb
          have hpres := (eval_preservation fuel).1 (fuel + 1) prog f.kind
            f.slices (envInit f []) mem f.body (e2, m2, c2, f2)
            (Nat.le_refl _) hWF hb
          cases f2 with
          | returnF v =>
              simp [hfn, hb] at heval
              obtain ⟨rfl, rfl, rfl⟩ := heval
              exact hpres.1
          | normal =>
              simp [hfn, hb] at heval
              obtain ⟨rfl, rfl, rfl⟩ := heval
              exact hpres.1
          | breakF =>
              simp [hfn, hb] at heval

theorem checkProg_body {prog : CoreProg} (h : checkProg prog = true)
    {f : CoreFn} (hf : f ∈ prog.fns) :
    slicesPairwiseDisjoint f.slices = true ∧
      checkStmt prog f.kind f.slices (f.params ++ f.locals) f.retTy
        (f.isComptime || decide (f.kind = .init)) f.body = true := by
  unfold checkProg at h
  have h1 := List.all_eq_true.mp h f hf
  simpa using h1

theorem checkArmList_findArm : ∀ (prog : CoreProg) (kind : FnKind)
    (s : List SliceRef) (scope : Scope) (retTy : Ty) (bakeOk : Bool)
    (arms : ArmList) (tag : Nat) (b : CoreStmt),
    findArm arms tag = some b →
    checkArmList prog kind s scope retTy bakeOk arms = true →
    checkStmt prog kind s scope retTy bakeOk b = true
  | _, _, _, _, _, _, .nil, _, _, h, _ => by simp [findArm] at h
  | prog, kind, s, scope, retTy, bakeOk, .cons t body rest, tag, b, h,
    hall => by
      by_cases ht : t = tag
      · simp [findArm, ht] at h
        subst h
        simp only [checkArmList, Bool.and_eq_true_iff] at hall
        exact hall.1
      · simp [findArm, ht] at h
        simp only [checkArmList, Bool.and_eq_true_iff] at hall
        exact checkArmList_findArm prog kind s scope retTy bakeOk rest tag b
          h hall.2

/-- Bounds preservation: a checked statement, executed with slice
    list `s₂` (a superset of the checker list `s₁`), never writes
    any segment that has no declared slice in `s₂`. -/
theorem eval_bounds_preservation : ∀ fuel : Nat,
    (∀ (prog : CoreProg) (kind : FnKind) (s₁ s₂ : List SliceRef)
      (scope : Scope) (retTy : Ty) (bakeOk : Bool) (env : Env) (mem : Mem)
      (stmt : CoreStmt) (r : Env × Mem × CovMask × Flow),
      checkProg prog = true →
      (∀ s ∈ s₁, s ∈ s₂) →
      checkStmt prog kind s₁ scope retTy bakeOk stmt = true →
      evalStmt prog fuel kind s₂ env mem stmt = some r →
      ∀ seg : Segment, (∀ s ∈ s₂, s.seg ≠ seg) →
        getSeg r.2.1 seg = getSeg mem seg) ∧
    (∀ (prog : CoreProg) (kind : FnKind) (s₁ s₂ : List SliceRef)
      (scope : Scope) (retTy : Ty) (bakeOk : Bool) (count : Nat)
      (env : Env) (mem : Mem)
      (cond : CoreExpr) (body : CoreStmt)
      (r : Env × Mem × CovMask × Flow),
      checkProg prog = true →
      (∀ s ∈ s₁, s ∈ s₂) →
      checkStmt prog kind s₁ scope retTy bakeOk body = true →
      evalWhile prog fuel kind s₂ count env mem cond body = some r →
      ∀ seg : Segment, (∀ s ∈ s₂, s.seg ≠ seg) →
        getSeg r.2.1 seg = getSeg mem seg) := by
  intro fuel
  induction fuel with
  | zero =>
      constructor
      · intro prog kind s₁ s₂ scope retTy bakeOk env mem stmt r _ _ _ he
        simp [evalStmt] at he
      · intro prog kind s₁ s₂ scope retTy bakeOk count env mem cond body r
          _ _ _ he
        simp [evalWhile] at he
  | succ fuel IH =>
      obtain ⟨IH1, IH2⟩ := IH
      constructor
      · intro prog kind s₁ s₂ scope retTy bakeOk env mem stmt r hProg
          hSub hCheck heval
        obtain ⟨e', m', c', f'⟩ := r
        cases stmt with
        | skip =>
            simp [evalStmt] at heval
            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
            intro seg _
            rfl
        | catchBreak body onBreak =>
            simp only [checkStmt, Bool.and_eq_true_iff] at hCheck
            cases hb : evalStmt prog fuel kind s₂ env mem body with
            | none => simp [evalStmt, hb] at heval
            | some rb =>
                obtain ⟨e1, m1, c1, f1⟩ := rb
                have hbEq := IH1 prog kind s₁ s₂ scope retTy false env mem
                  body (e1, m1, c1, f1) hProg hSub hCheck.1 hb
                cases f1 with
                | breakF =>
                    cases ho : evalStmt prog fuel kind s₂ e1 m1
                        onBreak with
                    | none => simp [evalStmt, hb, ho] at heval
                    | some ro =>
                        obtain ⟨e2, m2, c2, f2⟩ := ro
                        have hoEq := IH1 prog kind s₁ s₂ scope retTy false
                          e1 m1 onBreak (e2, m2, c2, f2) hProg hSub
                          hCheck.2 ho
                        simp [evalStmt, hb, ho] at heval
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                        intro seg hseg
                        exact (hoEq seg hseg).trans (hbEq seg hseg)
                | normal =>
                    simp [evalStmt, hb] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    intro seg hseg
                    exact hbEq seg hseg
                | returnF v =>
                    simp [evalStmt, hb] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    intro seg hseg
                    exact hbEq seg hseg
        | breakStmt =>
            simp [evalStmt] at heval
            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
            intro seg _
            rfl
        | returnStmt e =>
            cases he : evalExpr kind s₂ env mem e with
            | none => simp [evalStmt, he] at heval
            | some vc =>
                obtain ⟨v, c⟩ := vc
                simp [evalStmt, he] at heval
                obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                intro seg _
                rfl
        | assign name e =>
            cases he : evalExpr kind s₂ env mem e with
            | none => simp [evalStmt, he] at heval
            | some vc =>
                obtain ⟨v, c⟩ := vc
                simp [evalStmt, he] at heval
                obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                intro seg _
                rfl
        | bakeLut off vals =>
            simp [evalStmt] at heval
            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
            intro seg _
            rfl
        | seq a b =>
            simp only [checkStmt, Bool.and_eq_true_iff] at hCheck
            cases ha : evalStmt prog fuel kind s₂ env mem a with
            | none => simp [evalStmt, ha] at heval
            | some ra =>
                obtain ⟨e1, m1, c1, f1⟩ := ra
                have haEq := IH1 prog kind s₁ s₂ scope retTy bakeOk env mem a
                  (e1, m1, c1, f1) hProg hSub hCheck.1 ha
                cases f1 with
                | returnF v =>
                    simp [evalStmt, ha] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    intro seg hseg
                    exact haEq seg hseg
                | breakF =>
                    simp [evalStmt, ha] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    intro seg hseg
                    exact haEq seg hseg
                | normal =>
                    cases hb : evalStmt prog fuel kind s₂ e1 m1 b with
                    | none => simp [evalStmt, ha, hb] at heval
                    | some rb =>
                        obtain ⟨e2, m2, c2, f2⟩ := rb
                        have hbEq := IH1 prog kind s₁ s₂ scope retTy bakeOk e1 m1
                          b (e2, m2, c2, f2) hProg hSub hCheck.2 hb
                        simp [evalStmt, ha, hb] at heval
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                        intro seg hseg
                        exact (hbEq seg hseg).trans (haEq seg hseg)
        | store slice idx ty e =>
            simp only [checkStmt, Bool.and_eq_true_iff] at hCheck
            have hmem1 : slice ∈ s₁ := by
              have hc := hCheck.1.1.1.2
              simpa [List.contains_eq_mem] using hc
            have hmem2 : slice ∈ s₂ := hSub slice hmem1
            cases hi : evalExpr kind s₂ env mem idx with
            | none => simp [evalStmt, hi] at heval
            | some vi =>
                cases he : evalExpr kind s₂ env mem e with
                | none => simp [evalStmt, hi, he] at heval
                | some ve =>
                    obtain ⟨vii, ci⟩ := vi
                    obtain ⟨vee, ce⟩ := ve
                    cases hsi : scalarOf vii with
                    | none => simp [evalStmt, hi, he, hsi] at heval
                    | some bi =>
                        cases hse : scalarOf vee with
                        | none => simp [evalStmt, hi, he, hsi, hse] at heval
                        | some be =>
                            by_cases hle : bi.toNat + ty.sizeOf ≤ slice.len
                            · simp only [evalStmt, hi, he, hsi, hse, ite_eq_left hle] at heval
                              cases hstore : storeBytes kind mem
                                  { slice with off := slice.off + bi.toNat, len := ty.sizeOf }
                                  (encodeScalar ty be)
                                  (s₂.filter (fun o => !(o == slice))) with
                              | none => simp [hstore] at heval
                              | some m2 =>
                                  simp [hstore] at heval
                                  obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                                  intro seg hseg
                                  have hne : ({ slice with off := slice.off + bi.toNat, len := ty.sizeOf }).seg ≠ seg := hseg slice hmem2
                                  exact storeBytes_preserves_other_seg hne hstore
                            · simp [evalStmt, hi, he, hsi, hse, ite_eq_right hle] at heval
        | ifStmt cond t e =>
            simp only [checkStmt, Bool.and_eq_true_iff] at hCheck
            cases hc : evalExpr kind s₂ env mem cond with
            | none => simp [evalStmt, hc] at heval
            | some vc =>
                obtain ⟨vcc, cc⟩ := vc
                cases hsc : scalarOf vcc with
                | none => simp [evalStmt, hc, hsc] at heval
                | some bc =>
                    by_cases hbc : bc = 0
                    · cases hb : evalStmt prog fuel kind s₂ env mem e with
                      | none =>
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_left hbc] at heval
                          simp at heval
                      | some rb =>
                          obtain ⟨e2, m2, c2, f2⟩ := rb
                          have hbEq := IH1 prog kind s₁ s₂ scope retTy false
                            env mem e (e2, m2, c2, f2) hProg hSub
                            hCheck.2 hb
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_left hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          intro seg hseg
                          exact hbEq seg hseg
                    · cases hb : evalStmt prog fuel kind s₂ env mem t with
                      | none =>
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                      | some rb =>
                          obtain ⟨e2, m2, c2, f2⟩ := rb
                          have hbEq := IH1 prog kind s₁ s₂ scope retTy false
                            env mem t (e2, m2, c2, f2) hProg hSub
                            hCheck.1.2 hb
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          intro seg hseg
                          exact hbEq seg hseg
        | whileStmt cond body =>
            simp only [checkStmt, Bool.and_eq_true_iff] at hCheck
            simp only [evalStmt] at heval
            intro seg hseg
            exact IH2 prog kind s₁ s₂ scope retTy false 0 env mem cond body
              (e', m', c', f') hProg hSub hCheck.2 heval seg hseg
        | comptimeFor var lo hi body =>
            simp only [evalStmt] at heval
            intro seg hseg
            have hSeq : checkStmt prog kind s₁ ((var, .i64) :: scope)
                retTy (bakeOk && !containsOuterBreak body)
                (.seq body (.assign var
                  (.binop .i64 .add (.var var) (.lit .i64 1)))) = true := by
              simp only [checkStmt, Bool.and_eq_true_iff]
              have hBody : checkStmt prog kind s₁ ((var, .i64) :: scope)
                  retTy (bakeOk && !containsOuterBreak body) body = true := by
                have h2 := hCheck
                simp only [checkStmt, Bool.and_eq_true_iff] at h2
                exact h2.2
              refine ⟨hBody, ?_⟩
              simp [checkExpr, scopeHas, scopeTy, typeOfExpr, Ty.isScalar]
            exact IH2 prog kind s₁ s₂ ((var, .i64) :: scope) retTy (bakeOk && !containsOuterBreak body) 0
              (envSet env var (.scalar (BitVec.ofNat 128 lo))) mem
              (.binop .i64 .lt (.var var)
                (.lit .i64 (BitVec.ofNat 128 hi)))
              (.seq body (.assign var
                (.binop .i64 .add (.var var) (.lit .i64 1))))
              (e', m', c', f') hProg hSub hSeq heval seg hseg
        | matchStmt scrut arms d =>
            simp only [checkStmt, Bool.and_eq_true_iff] at hCheck
            cases hs : evalExpr kind s₂ env mem scrut with
            | none => simp [evalStmt, hs] at heval
            | some vs =>
                obtain ⟨vsv, cs⟩ := vs
                cases hvs : vsv with
                | enumVal tag _ =>
                    cases hfind : findArm arms tag with
                    | none =>
                        cases hb : evalStmt prog fuel kind s₂ env mem d with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbEq := IH1 prog kind s₁ s₂ scope retTy false
                              env mem d (e2, m2, c2, f2) hProg hSub
                              hCheck.2 hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            intro seg hseg
                            exact hbEq seg hseg
                    | some body =>
                        cases hb : evalStmt prog fuel kind s₂ env mem body with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbEq := IH1 prog kind s₁ s₂ scope retTy false
                              env mem body (e2, m2, c2, f2) hProg hSub
                              (checkArmList_findArm prog kind s₁ scope
                                retTy false arms tag body hfind hCheck.1.2) hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            intro seg hseg
                            exact hbEq seg hseg
                | scalar b =>
                    cases hfind : findArm arms b.toNat with
                    | none =>
                        cases hb : evalStmt prog fuel kind s₂ env mem d with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbEq := IH1 prog kind s₁ s₂ scope retTy false
                              env mem d (e2, m2, c2, f2) hProg hSub
                              hCheck.2 hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            intro seg hseg
                            exact hbEq seg hseg
                    | some body =>
                        cases hb : evalStmt prog fuel kind s₂ env mem body with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbEq := IH1 prog kind s₁ s₂ scope retTy false
                              env mem body (e2, m2, c2, f2) hProg hSub
                              (checkArmList_findArm prog kind s₁ scope
                                retTy false arms b.toNat body hfind hCheck.1.2) hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            intro seg hseg
                            exact hbEq seg hseg
                | structVal _ =>
                    simp [evalStmt, hs, hvs] at heval
                | voidVal =>
                    simp [evalStmt, hs, hvs] at heval
        | callStmt fn args result =>
            cases hfn : lookupFn prog fn with
            | none => simp [evalStmt, hfn] at heval
            | some callee =>
                have hsub : slicesSubset callee.slices s₁ = true := by
                  have h2 := hCheck
                  simp only [checkStmt, hfn, Bool.and_eq_true_iff] at h2
                  exact h2.1.2
                have hmem : callee ∈ prog.fns :=
                  List.mem_of_find?_eq_some hfn
                have hcalleeCheck := (checkProg_body hProg hmem).2
                cases hargs : evalExprList kind s₂ env mem args with
                | none => simp [evalStmt, hfn, hargs] at heval
                | some va =>
                    obtain ⟨vals, c0⟩ := va
                    cases hb : evalStmt prog fuel callee.kind
                        (callee.slices ++ s₂)
                        (envInit callee vals) mem callee.body with
                    | none => simp [evalStmt, hfn, hargs, hb] at heval
                    | some rb =>
                        obtain ⟨e2, m2, c2, f2⟩ := rb
                        have hbEq := IH1 prog callee.kind callee.slices
                          (callee.slices ++ s₂)
                          (callee.params ++ callee.locals) callee.retTy
                          (callee.isComptime || decide (callee.kind = .init))
                          (envInit callee vals) mem callee.body
                          (e2, m2, c2, f2) hProg
                          (fun s hs => List.mem_append_left s₂ hs)
                          hcalleeCheck hb
                        cases f2 with
                        | returnF v =>
                            simp [evalStmt, hfn, hargs, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            intro seg hseg
                            apply hbEq seg
                            intro s hs
                            rcases List.mem_append.mp hs with hs1 | hs2
                            · have hs1' : s ∈ s₁ := by
                                have hc := List.all_eq_true.mp hsub s hs1
                                simpa [List.contains_eq_mem] using hc
                              exact hseg s (hSub s hs1')
                            · exact hseg s hs2
                        | normal =>
                            simp [evalStmt, hfn, hargs, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            intro seg hseg
                            apply hbEq seg
                            intro s hs
                            rcases List.mem_append.mp hs with hs1 | hs2
                            · have hs1' : s ∈ s₁ := by
                                have hc := List.all_eq_true.mp hsub s hs1
                                simpa [List.contains_eq_mem] using hc
                              exact hseg s (hSub s hs1')
                            · exact hseg s hs2
                        | breakF =>
                            simp [evalStmt, hfn, hargs, hb] at heval
        | assignComptime name fn args =>
            cases hfn : lookupFn prog fn with
            | none => simp [evalStmt, hfn] at heval
            | some callee =>
                have hsub : slicesSubset callee.slices s₁ = true := by
                  have h2 := hCheck
                  simp only [checkStmt, hfn, Bool.and_eq_true_iff] at h2
                  exact h2.2.1.2
                have hmem : callee ∈ prog.fns :=
                  List.mem_of_find?_eq_some hfn
                have hcalleeCheck := (checkProg_body hProg hmem).2
                by_cases hcomp : callee.isComptime = true
                · cases hargs : evalExprList kind s₂ env mem args with
                  | none => simp [evalStmt, hfn, hcomp, hargs] at heval
                  | some va =>
                      obtain ⟨vals, c0⟩ := va
                      cases hb : evalStmt prog fuel callee.kind
                          (callee.slices ++ s₂)
                          (envInit callee vals) mem callee.body with
                      | none =>
                          simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                      | some rb =>
                          obtain ⟨e2, m2, c2, f2⟩ := rb
                          have hbEq := IH1 prog callee.kind callee.slices
                            (callee.slices ++ s₂)
                            (callee.params ++ callee.locals) callee.retTy
                            (callee.isComptime || decide (callee.kind = .init))
                            (envInit callee vals) mem callee.body
                            (e2, m2, c2, f2) hProg
                            (fun s hs => List.mem_append_left s₂ hs)
                            hcalleeCheck hb
                          cases f2 with
                          | returnF v =>
                              simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                              intro seg hseg
                              apply hbEq seg
                              intro s hs
                              rcases List.mem_append.mp hs with hs1 | hs2
                              · have hs1' : s ∈ s₁ := by
                                  have hc := List.all_eq_true.mp hsub s hs1
                                  simpa [List.contains_eq_mem] using hc
                                exact hseg s (hSub s hs1')
                              · exact hseg s hs2
                          | normal =>
                              simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                              intro seg hseg
                              apply hbEq seg
                              intro s hs
                              rcases List.mem_append.mp hs with hs1 | hs2
                              · have hs1' : s ∈ s₁ := by
                                  have hc := List.all_eq_true.mp hsub s hs1
                                  simpa [List.contains_eq_mem] using hc
                                exact hseg s (hSub s hs1')
                              · exact hseg s hs2
                          | breakF =>
                              simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                · simp [evalStmt, hfn, hcomp] at heval
      · intro prog kind s₁ s₂ scope retTy bakeOk count env mem cond body
          r hProg hSub hCheck heval
        obtain ⟨e', m', c', f'⟩ := r
        cases hc : evalExpr kind s₂ env mem cond with
        | none => simp [evalWhile, hc] at heval
        | some vc =>
            obtain ⟨vcc, cc⟩ := vc
            cases hsc : scalarOf vcc with
            | none => simp [evalWhile, hc, hsc] at heval
            | some bc =>
                by_cases hbc : bc = 0
                · simp only [evalWhile, hc, hsc] at heval
                  rw [ite_eq_left hbc] at heval
                  simp at heval
                  obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                  intro seg _
                  rfl
                · cases hb : evalStmt prog fuel kind s₂ env mem body with
                  | none =>
                      simp only [evalWhile, hc, hsc, hb] at heval
                      rw [ite_eq_right hbc] at heval
                      simp at heval
                  | some rb =>
                      obtain ⟨e1, m1, c1, f1⟩ := rb
                      have hbEq := IH1 prog kind s₁ s₂ scope retTy bakeOk env
                        mem body (e1, m1, c1, f1) hProg hSub hCheck hb
                      cases f1 with
                      | breakF =>
                          simp only [evalWhile, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          intro seg hseg
                          exact hbEq seg hseg
                      | returnF v =>
                          simp only [evalWhile, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          intro seg hseg
                          exact hbEq seg hseg
                      | normal =>
                          cases hw : evalWhile prog fuel kind s₂
                              (count + 1) e1 m1 cond body with
                          | none =>
                              simp only [evalWhile, hc, hsc, hb, hw] at heval
                              rw [ite_eq_right hbc] at heval
                              simp at heval
                          | some rw =>
                              obtain ⟨e2, m2, c2, f2⟩ := rw
                              have hwEq := IH2 prog kind s₁ s₂ scope
                                retTy bakeOk (count + 1) e1 m1 cond body
                                (e2, m2, c2, f2) hProg hSub hCheck hw
                              simp only [evalWhile, hc, hsc, hb, hw] at heval
                              rw [ite_eq_right hbc] at heval
                              simp at heval
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                              intro seg hseg
                              exact (hwEq seg hseg).trans (hbEq seg hseg)

/-- Corollary for whole steps: a well-checked program's step never
    writes a segment with no declared slice in the stepping fn. -/
theorem evalStep_bounds_preservation {prog : CoreProg} {fn : String}
    {mem : Mem} {fuel : Nat} {r : Mem × CovMask × Val}
    (hProg : checkProg prog = true)
    (heval : evalStep prog fn mem fuel = some r) :
    ∀ seg : Segment, (∀ f : CoreFn, lookupFn prog fn = some f →
      ∀ s ∈ f.slices, s.seg ≠ seg) →
      getSeg r.1 seg = getSeg mem seg := by
  obtain ⟨m', c', v'⟩ := r
  unfold evalStep at heval
  cases hfn : lookupFn prog fn with
  | none => simp [hfn] at heval
  | some f =>
      cases hb : evalStmt prog fuel f.kind f.slices (envInit f []) mem
          f.body with
      | none => simp [hfn, hb] at heval
      | some rb =>
          obtain ⟨e2, m2, c2, f2⟩ := rb
          have hmem : f ∈ prog.fns := List.mem_of_find?_eq_some hfn
          have hcheck := (checkProg_body hProg hmem).2
          have hbEq := (eval_bounds_preservation fuel).1 prog f.kind
            f.slices f.slices (f.params ++ f.locals) f.retTy
            (f.isComptime || decide (f.kind = .init))
            (envInit f []) mem f.body (e2, m2, c2, f2) hProg
            (fun s hs => hs) hcheck hb
          cases f2 with
          | returnF v =>
              simp [hfn, hb] at heval
              obtain ⟨rfl, rfl, rfl⟩ := heval
              intro seg hseg
              exact hbEq seg (hseg f rfl)
          | normal =>
              simp [hfn, hb] at heval
              obtain ⟨rfl, rfl, rfl⟩ := heval
              intro seg hseg
              exact hbEq seg (hseg f rfl)
          | breakF =>
              simp [hfn, hb] at heval

#print axioms eval_preservation
#print axioms eval_bounds_preservation
#print axioms scratch_noninterference
#print axioms eval_deterministic

end WrelaSpec
