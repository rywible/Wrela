/-
  WrelaSpec.Theorems — determinism, segment non-interference, and
  memory-safety preservation for the core evaluator, proved by a
  single fuel induction over `evalStmt`/`evalWhile`.

  The induction proves, for every successful evaluation:
  * the result memory is well-formed (`Mem.WF`, canonical sizes);
  * the `table` and `input` segments are byte-identical to their
    initial contents (no function kind may write them);
  * if every store in the statement targets `scratch`/`evalSeg`
    (the call-free fragment; see `storesOnlyScratchEval`), the
    `state` and `output` segments are also byte-identical.
-/
import WrelaSpec.Eval

namespace WrelaSpec

theorem table_never_writable (k : FnKind) : canWrite k .table = false := by
  cases k <;> rfl

theorem input_never_writable (k : FnKind) : canWrite k .input = false := by
  cases k <;> rfl

mutual
/-- Conservative predicate: every store in the statement writes to
    `scratch` or `evalSeg`. Function calls are excluded (treated as
    potentially state-touching); the primitive store lemmas in
    Memory.lean cover single stores through calls separately. -/
def storesOnlyScratchEval : CoreStmt → Bool
  | .store slice _ _ _ =>
      decide (slice.seg = .scratch ∨ slice.seg = .evalSeg)
  | .seq a b => storesOnlyScratchEval a && storesOnlyScratchEval b
  | .ifStmt _ t e =>
      storesOnlyScratchEval t && storesOnlyScratchEval e
  | .whileStmt _ b => storesOnlyScratchEval b
  | .matchStmt _ arms d =>
      storesOnlyArms arms && storesOnlyScratchEval d
  | .comptimeFor _ _ _ b => storesOnlyScratchEval b
  | .callStmt _ _ _ => false
  | .assignComptime _ _ _ => false
  | _ => true

def storesOnlyArms : ArmList → Bool
  | .nil => true
  | .cons _ b rest => storesOnlyScratchEval b && storesOnlyArms rest
end

theorem storesOnlyArms_findArm : ∀ (arms : ArmList) (tag : Nat)
    (b : CoreStmt), findArm arms tag = some b →
    storesOnlyArms arms = true → storesOnlyScratchEval b = true
  | .nil, _, _, h, _ => by simp [findArm] at h
  | .cons t body rest, tag, b, h, hall => by
      by_cases ht : t = tag
      · simp [findArm, ht] at h
        subst h
        simp [storesOnlyArms] at hall
        exact hall.1
      · simp [findArm, ht] at h
        simp [storesOnlyArms] at hall
        exact storesOnlyArms_findArm rest tag b h hall.2

/-- Facts about a single successful checked store. -/
theorem store_result_facts {k : FnKind} {m m' : Mem} (hm : m.WF)
    {s : SliceRef} {bs : ByteArray} {others : List SliceRef}
    (h : storeBytes k m s bs others = some m') :
    m'.WF ∧ getSeg m' .table = getSeg m .table ∧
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
  refine ⟨storeBytes_WF hm h,
    storeBytes_preserves_other_seg hne_table h,
    storeBytes_preserves_other_seg hne_input h, ?_⟩
  intro hseg
  have hne_state : s.seg ≠ .state := by
    rcases hseg with h1 | h1 <;> rw [h1] <;> decide
  have hne_output : s.seg ≠ .output := by
    rcases hseg with h1 | h1 <;> rw [h1] <;> decide
  exact ⟨storeBytes_preserves_other_seg hne_state h,
    storeBytes_preserves_other_seg hne_output h⟩

theorem eval_preservation : ∀ fuel : Nat,
    (∀ (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
      (env : Env) (mem : Mem) (stmt : CoreStmt)
      (r : Env × Mem × CovMask × Flow),
      mem.WF → evalStmt prog fuel kind slices env mem stmt = some r →
      (r.2.1.WF ∧ getSeg r.2.1 .table = getSeg mem .table ∧
        getSeg r.2.1 .input = getSeg mem .input) ∧
      (storesOnlyScratchEval stmt = true →
        getSeg r.2.1 .state = getSeg mem .state ∧
        getSeg r.2.1 .output = getSeg mem .output)) ∧
    (∀ (prog : CoreProg) (kind : FnKind) (slices : List SliceRef)
      (count : Nat) (env : Env) (mem : Mem) (cond : CoreExpr)
      (body : CoreStmt) (r : Env × Mem × CovMask × Flow),
      mem.WF → evalWhile prog fuel kind slices count env mem cond body
        = some r →
      (r.2.1.WF ∧ getSeg r.2.1 .table = getSeg mem .table ∧
        getSeg r.2.1 .input = getSeg mem .input) ∧
      (storesOnlyScratchEval body = true →
        getSeg r.2.1 .state = getSeg mem .state ∧
        getSeg r.2.1 .output = getSeg mem .output)) := by
  intro fuel
  induction fuel with
  | zero =>
      constructor
      · intro prog kind slices env mem stmt r _ he
        simp [evalStmt] at he
      · intro prog kind slices count env mem cond body r _ he
        simp [evalWhile] at he
  | succ fuel IH =>
      obtain ⟨IH1, IH2⟩ := IH
      constructor
      · -- statements at fuel+1
        intro prog kind slices env mem stmt r hWF heval
        obtain ⟨e', m', c', f'⟩ := r
        cases stmt with
        | skip =>
            simp [evalStmt] at heval
            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
            refine ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | breakStmt =>
            simp [evalStmt] at heval
            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
            refine ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | returnStmt e =>
            cases he : evalExpr kind slices env mem e with
            | none => simp [evalStmt, he] at heval
            | some vc =>
                obtain ⟨v, c⟩ := vc
                simp [evalStmt, he] at heval
                obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                refine ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | assign name e =>
            cases he : evalExpr kind slices env mem e with
            | none => simp [evalStmt, he] at heval
            | some vc =>
                obtain ⟨v, c⟩ := vc
                simp [evalStmt, he] at heval
                obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                refine ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | bakeLut off vals =>
            simp [evalStmt] at heval
            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
            refine ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
        | seq a b =>
            cases ha : evalStmt prog fuel kind slices env mem a with
            | none => simp [evalStmt, ha] at heval
            | some ra =>
                obtain ⟨e1, m1, c1, f1⟩ := ra
                have haRes := IH1 prog kind slices env mem a
                  (e1, m1, c1, f1) hWF ha
                cases f1 with
                | returnF v =>
                    simp [evalStmt, ha] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    refine ⟨haRes.1, fun hOnly => ?_⟩
                    simp [storesOnlyScratchEval] at hOnly
                    exact haRes.2 hOnly.1
                | breakF =>
                    simp [evalStmt, ha] at heval
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                    refine ⟨haRes.1, fun hOnly => ?_⟩
                    simp [storesOnlyScratchEval] at hOnly
                    exact haRes.2 hOnly.1
                | normal =>
                    cases hb : evalStmt prog fuel kind slices e1 m1 b with
                    | none => simp [evalStmt, ha, hb] at heval
                    | some rb =>
                        obtain ⟨e2, m2, c2, f2⟩ := rb
                        have hbRes := IH1 prog kind slices e1 m1 b
                          (e2, m2, c2, f2) haRes.1.1 hb
                        simp [evalStmt, ha, hb] at heval
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                        refine ⟨⟨hbRes.1.1, hbRes.1.2.1.trans haRes.1.2.1,
                          hbRes.1.2.2.trans haRes.1.2.2⟩, fun hOnly => ?_⟩
                        simp [storesOnlyScratchEval] at hOnly
                        exact ⟨(hbRes.2 hOnly.2).1.trans
                          (haRes.2 hOnly.1).1,
                          (hbRes.2 hOnly.2).2.trans
                          (haRes.2 hOnly.1).2⟩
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
                            simp only [evalStmt, hi, he, hsi, hse] at heval
                            -- heval : match storeBytes ... with ...
                            cases hstore : storeBytes kind mem
                                { slice with off := slice.off + bi.toNat, len := ty.sizeOf }
                                (encodeScalar ty be)
                                (slices.filter (fun o => !(o == slice))) with
                            | none =>
                                simp [hstore] at heval
                            | some m2 =>
                                simp [hstore] at heval
                                obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                                have hfacts := store_result_facts hWF
                                  (s := { slice with off := slice.off + bi.toNat, len := ty.sizeOf }) hstore
                                refine ⟨⟨hfacts.1, hfacts.2.1,
                                  hfacts.2.2.1⟩, fun hOnly => ?_⟩
                                simp [storesOnlyScratchEval] at hOnly
                                have hseg : ({ slice with off := slice.off + bi.toNat, len := ty.sizeOf }).seg = slice.seg := rfl
                                exact hfacts.2.2.2 hOnly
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
                          have hbRes := IH1 prog kind slices env mem e
                            (e2, m2, c2, f2) hWF hb
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_left hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          refine ⟨hbRes.1, fun hOnly => ?_⟩
                          simp [storesOnlyScratchEval] at hOnly
                          exact hbRes.2 hOnly.2
                    · cases hb : evalStmt prog fuel kind slices env mem t with
                      | none =>
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                      | some rb =>
                          obtain ⟨e2, m2, c2, f2⟩ := rb
                          have hbRes := IH1 prog kind slices env mem t
                            (e2, m2, c2, f2) hWF hb
                          simp only [evalStmt, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          refine ⟨hbRes.1, fun hOnly => ?_⟩
                          simp [storesOnlyScratchEval] at hOnly
                          exact hbRes.2 hOnly.1
        | whileStmt cond body =>
            simp only [evalStmt] at heval
            exact IH2 prog kind slices 0 env mem cond body
              (e', m', c', f') hWF heval
        | comptimeFor var lo hi body =>
            simp only [evalStmt] at heval
            have hres := IH2 prog kind slices 0
              (envSet env var (.scalar (BitVec.ofNat 128 lo))) mem
              (.binop .i64 .lt (.var var)
                (.lit .i64 (BitVec.ofNat 128 hi)))
              (.seq body (.assign var
                (.binop .i64 .add (.var var) (.lit .i64 1))))
              (e', m', c', f') hWF heval
            refine ⟨hres.1, fun hOnly => ?_⟩
            apply hres.2
            simp [storesOnlyScratchEval] at hOnly ⊢
            exact hOnly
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
                            have hbRes := IH1 prog kind slices env mem d
                              (e2, m2, c2, f2) hWF hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            simp [storesOnlyScratchEval] at hOnly
                            exact hbRes.2 hOnly.2
                    | some body =>
                        cases hb : evalStmt prog fuel kind slices env mem body with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbRes := IH1 prog kind slices env mem body
                              (e2, m2, c2, f2) hWF hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            simp [storesOnlyScratchEval] at hOnly
                            exact hbRes.2 (storesOnlyArms_findArm arms tag
                              body hfind hOnly.1)
                | scalar b =>
                    cases hfind : findArm arms b.toNat with
                    | none =>
                        cases hb : evalStmt prog fuel kind slices env mem d with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbRes := IH1 prog kind slices env mem d
                              (e2, m2, c2, f2) hWF hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            simp [storesOnlyScratchEval] at hOnly
                            exact hbRes.2 hOnly.2
                    | some body =>
                        cases hb : evalStmt prog fuel kind slices env mem body with
                        | none => simp [evalStmt, hs, hvs, hfind, hb] at heval
                        | some rb =>
                            obtain ⟨e2, m2, c2, f2⟩ := rb
                            have hbRes := IH1 prog kind slices env mem body
                              (e2, m2, c2, f2) hWF hb
                            simp [evalStmt, hs, hvs, hfind, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            refine ⟨hbRes.1, fun hOnly => ?_⟩
                            simp [storesOnlyScratchEval] at hOnly
                            exact hbRes.2 (storesOnlyArms_findArm arms b.toNat
                              body hfind hOnly.1)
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
                    cases hb : evalStmt prog fuel callee.kind callee.slices
                        (envInit callee vals) mem callee.body with
                    | none => simp [evalStmt, hfn, hargs, hb] at heval
                    | some rb =>
                        obtain ⟨e2, m2, c2, f2⟩ := rb
                        have hbRes := IH1 prog callee.kind callee.slices
                          (envInit callee vals) mem callee.body
                          (e2, m2, c2, f2) hWF hb
                        cases f2 with
                        | returnF v =>
                            simp [evalStmt, hfn, hargs, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            exact ⟨hbRes.1, fun hOnly => by
                              simp [storesOnlyScratchEval] at hOnly⟩
                        | normal =>
                            simp [evalStmt, hfn, hargs, hb] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            exact ⟨hbRes.1, fun hOnly => by
                              simp [storesOnlyScratchEval] at hOnly⟩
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
                          callee.slices (envInit callee vals) mem
                          callee.body with
                      | none =>
                          simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                      | some rb =>
                          obtain ⟨e2, m2, c2, f2⟩ := rb
                          have hbRes := IH1 prog callee.kind callee.slices
                            (envInit callee vals) mem callee.body
                            (e2, m2, c2, f2) hWF hb
                          cases f2 with
                          | returnF v =>
                              simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                              exact ⟨hbRes.1, fun hOnly => by
                                simp [storesOnlyScratchEval] at hOnly⟩
                          | normal =>
                              simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                              exact ⟨hbRes.1, fun hOnly => by
                                simp [storesOnlyScratchEval] at hOnly⟩
                          | breakF =>
                              simp [evalStmt, hfn, hcomp, hargs, hb] at heval
                · simp [evalStmt, hfn, hcomp] at heval
      · -- while loops at fuel+1
        intro prog kind slices count env mem cond body r hWF heval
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
                  refine ⟨⟨hWF, rfl, rfl⟩, fun _ => ⟨rfl, rfl⟩⟩
                · cases hb : evalStmt prog fuel kind slices env mem body with
                  | none =>
                      simp only [evalWhile, hc, hsc, hb] at heval
                      rw [ite_eq_right hbc] at heval
                      simp at heval
                  | some rb =>
                      obtain ⟨e1, m1, c1, f1⟩ := rb
                      have hbRes := IH1 prog kind slices env mem body
                        (e1, m1, c1, f1) hWF hb
                      cases f1 with
                      | breakF =>
                          simp only [evalWhile, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          exact ⟨hbRes.1, hbRes.2⟩
                      | returnF v =>
                          simp only [evalWhile, hc, hsc, hb] at heval
                          rw [ite_eq_right hbc] at heval
                          simp at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          exact ⟨hbRes.1, hbRes.2⟩
                      | normal =>
                          cases hw : evalWhile prog fuel kind slices
                              (count + 1) e1 m1 cond body with
                          | none =>
                              simp only [evalWhile, hc, hsc, hb, hw] at heval
                              rw [ite_eq_right hbc] at heval
                              simp at heval
                          | some rw =>
                              obtain ⟨e2, m2, c2, f2⟩ := rw
                              have hwRes := IH2 prog kind slices
                                (count + 1) e1 m1 cond body
                                (e2, m2, c2, f2) hbRes.1.1 hw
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

/-- Segment non-interference (call-free fragment): a statement whose
    stores all target `scratch`/`evalSeg` never changes `stateHash`
    (which depends only on the state segment) or the output segment. -/
theorem scratch_noninterference {prog : CoreProg} {kind : FnKind}
    {slices : List SliceRef} {env : Env} {mem : Mem} {stmt : CoreStmt}
    {fuel : Nat} {r : Env × Mem × CovMask × Flow}
    (hWF : mem.WF)
    (hOnly : storesOnlyScratchEval stmt = true)
    (heval : evalStmt prog fuel kind slices env mem stmt = some r) :
    stateHash r.2.1 = stateHash mem ∧
    getSeg r.2.1 .output = getSeg mem .output := by
  have hpres := (eval_preservation fuel).1 prog kind slices env mem
    stmt r hWF heval
  have hstate := (hpres.2 hOnly).1
  exact ⟨stateHash_depends_only_on_state hstate, (hpres.2 hOnly).2⟩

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
          have hpres := (eval_preservation fuel).1 prog f.kind f.slices
            (envInit f []) mem f.body (e2, m2, c2, f2) hWF hb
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

#print axioms eval_preservation
#print axioms scratch_noninterference
#print axioms eval_deterministic
#print axioms evalStep_preserves

end WrelaSpec
