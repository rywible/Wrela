/- Relation between checked ParIR steps and byte-addressed GPU stores. -/
import WrelaVerify.DirectMemory

namespace WrelaVerify.Shader
open WrelaBackends WrelaBackends.Direct WrelaCore WrelaLang WrelaIR

theorem bound_ok {x : CheckM α} {f : α → CheckM β} {y : β}
    (ok : (x >>= f) = .ok y) : ∃ a, x = .ok a ∧ f a = .ok y :=
  (CheckM.bind_ok_iff x f y).mp ok

structure Aligned (lay : SoaLayout) (name : String) (ty : DeclTy) (n : Nat)
    (c : SoaColumn) : Prop where
  find : lay.findCol name = some c
  word : ty = .i32 ∨ ty = .u32
  seg : c.seg = .state
  after : 4 ≤ c.off
  align : c.off % 4 = 0
  width : c.elemBytes = 4
  count : c.card = n
  mult : c.elemMult = 1
  bytes : c.bytes = n * 4
  pos : 0 < n
  cap : n ≤ 4096
  bound : c.off + n * 4 ≤ lay.memLayout.stateBytes
  fits : c.off + n * 4 < 2^30

theorem storage_ok {lay : SoaLayout} {sp : Span} {name : String} {ty : DeclTy}
    {n : Nat} {c : SoaColumn} (ok : storage lay sp name ty n = .ok c) :
    Aligned lay name ty n c := by
  unfold storage at ok
  split at ok
  · split at ok
    · cases ok
      rename_i h
      simp only [Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, beq_iff_eq] at h
      obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨types,_⟩,seg⟩,after⟩,align⟩,word⟩,count⟩,mult⟩,bytes⟩,pos⟩,cap⟩,bound⟩,fits⟩ := h
      exact ⟨by assumption,declTy_i32_or_u32_of_beq _ types.symm,seg,after,align,word,count,mult,bytes,pos,cap,bound,fits⟩
    · contradiction
  · contradiction

theorem operand_literal {k : PureKernel} {v : Int} (eq : constRhsKernel? k = some v)
    (lay : SoaLayout) (sp : Span) (dst : SoaColumn) :
    operand lay sp dst k = .ok (.bits (BitVec.ofInt 32 v)) := by
  cases k <;> try contradiction
  all_goals unfold operand; rw [eq]; rfl

theorem write_literal {k : PureKernel} {v : Int} (eq : constRhsKernel? k = some v)
    {lay : SoaLayout} {sp : Span} {sk : SpaceKind} {c : ColRef} {op : Option ShearOp}
    {w : Write} (ok : Direct.write lay sp sk c op k = .ok w) :
    ∃ dst, storage lay (kernelSpan k sp) c.colPrefix c.ty (spaceCard sk) = .ok dst ∧
      w = literalWrite dst.off (spaceCard sk) op v := by
  unfold Direct.write at ok
  obtain ⟨dst,hs,h⟩ := bound_ok ok
  exact ⟨dst,hs,by
    dsimp only at h
    split at h
    · rw [operand_literal eq] at h
      cases h
      rfl
    · contradiction⟩

theorem shear_sim {p : ParProg} {sp : Span} {sk : SpaceKind} {t : ColRef}
    {op : ShearOp} {k : PureKernel} {w : Write} {v : Int}
    (rhs : constRhsKernel? k = some v)
    (ok : Direct.write p.layout sp sk t (some op) k = .ok w)
    (fuel tick : Nat) (prev m : Mem) (wf : WFLayout p.layout.memLayout m) :
    Sim p.layout.memLayout m
      (evalParStmt (fuel+1) p tick prev m (.parShear sk none t op k)).2 [w] := by
  obtain ⟨dst,hs,rfl⟩ := write_literal rhs ok
  obtain ⟨find,types,seg,after,align,bytes,_,_,_,_,_,bound,fits⟩ := storage_ok hs
  change Sim _ _ ((List.range (spaceCard sk)).foldl (fun h i =>
    writeSoaVal 16 p.types p.layout h t.colPrefix t.ty i
      (evalShearOp op t.ty (readSoaVal 16 p.types p.layout h t.colPrefix t.ty i)
        (evalPureKernel 1022 p prev h i 0 i k))) m) _
  apply literal_loop wf after align fits bound
  intro h wh i hi
  rw [evalPureKernel_of_constRhs _ (by decide) _ _ _ _ _ _ rhs]
  obtain ⟨z,hz⟩ := readSoaVal_i32_u32_is_intV p.types p.layout h t.colPrefix t.ty types i
  have a := wasmShearSingle_eq_soa p.types p.layout dst t.colPrefix t.ty op v
    find seg types bytes h wh i (by omega)
  dsimp only at a
  rw [hz] at a
  rw [hz, ← evalShearOp_mask_rhs op t.ty types z v]
  cases op <;> exact a

theorem map_sim {p : ParProg} {sp : Span} {sk : SpaceKind} {t : ColRef}
    {k : PureKernel} {w : Write} {v : Int}
    (rhs : constRhsKernel? k = some v)
    (ok : Direct.write p.layout sp sk t none k = .ok w)
    (inputs : List ColRef) (fuel tick : Nat) (prev m : Mem) (wf : WFLayout p.layout.memLayout m) :
    Sim p.layout.memLayout m
      (evalParStmt (fuel+1) p tick prev m (.parMap sk none inputs [t] k)).2 [w] := by
  obtain ⟨dst,hs,rfl⟩ := write_literal rhs ok
  obtain ⟨find,types,seg,after,align,bytes,_,_,_,_,_,bound,fits⟩ := storage_ok hs
  change Sim _ _ ((List.range (spaceCard sk)).foldl (fun h i =>
    writeSoaVal 16 p.types p.layout h t.colPrefix t.ty i (evalPureKernel 256 p prev h i 0 i k)) m) _
  apply literal_loop wf after align fits bound
  intro h _ i hi
  rw [evalPureKernel_of_constRhs _ (by decide) _ _ _ _ _ _ rhs]
  exact wasmMapSingle_eq_soa p.types p.layout dst t.colPrefix t.ty v find seg types bytes h i (by omega)

def runStmts (p : ParProg) (fuel tick : Nat) (prev m : Mem) (ss : List ParStmt) :=
  ss.foldl (fun (a,b) s => evalParStmt fuel p tick a b s) (prev,m)

theorem sequence_sim {p : ParProg} {fuel tick : Nat} (src : α → ParStmt)
    (lower : α → CheckM β) (writes : β → List Write) (good : ParStmt → Bool)
    (one : ∀ a b, good (src a) = true → lower a = .ok b →
      ∀ prev m, WFLayout p.layout.memLayout m →
        Sim p.layout.memLayout m (evalParStmt fuel p tick prev m (src a)).2 (writes b))
    {xs : List α} {ys : List β} (eligible : (xs.map src).all good = true)
    (ok : xs.mapM lower = .ok ys)
    (prev m : Mem) (wf : WFLayout p.layout.memLayout m) :
    Sim p.layout.memLayout m (runStmts p fuel tick prev m (xs.map src)).2 (ys.flatMap writes) := by
  induction xs generalizing prev m ys with
  | nil =>
    rw [List.mapM_nil] at ok
    cases ok
    exact Sim.skip wf
  | cons a xs ih =>
    rw [List.mapM_cons] at ok
    obtain ⟨b,first,h⟩ := bound_ok ok
    obtain ⟨bs,rest,last⟩ := bound_ok h
    cases last
    rw [List.map_cons, List.all_cons, Bool.and_eq_true] at eligible
    have step := one a b eligible.1 first prev m wf
    have run := ih eligible.2 rest (evalParStmt fuel p tick prev m (src a)).1 _ step.wf
    exact step.join run

theorem steps_gate {p : ParProg} {sp : Span} {depth : Nat} {ss : List ParStmt}
    {ops : List (Option Write)} (ok : steps p.layout sp (depth+1) (.clockGate .always ss) = .ok ops) :
    ∃ items, ss.mapM (steps p.layout sp depth) = .ok items ∧ ops = items.flatten := by
  rw [steps] at ok
  split at ok
  · obtain ⟨items,eq,h⟩ := bound_ok ok
    cases h
    exact ⟨items,eq,rfl⟩
  · contradiction

theorem steps_sim (p : ParProg) (sp : Span) (tick : Nat)
    {depth : Nat} {s : ParStmt} (eligible : wasmV2StmtExactFuel p.layout depth s = true)
    {ops : List (Option Write)} (ok : steps p.layout sp depth s = .ok ops)
    {fuel : Nat} (enough : depth ≤ fuel)
    (prev m : Mem) (wf : WFLayout p.layout.memLayout m) :
    Sim p.layout.memLayout m (evalParStmt fuel p tick prev m s).2 (ops.filterMap id) := by
  induction depth generalizing fuel s ops prev m with
  | zero => contradiction
  | succ depth ih =>
    cases fuel with
    | zero => contradiction
    | succ fuel =>
      cases s with
      | snapshot src dst =>
        cases src <;> cases dst <;> try contradiction
        cases ok
        exact Sim.skip wf
      | parShear dom mask t op k =>
        cases mask <;> try contradiction
        rw [wasmV2StmtExactFuel] at eligible <;> try omega
        split at eligible <;> try contradiction
        · rename_i _ _ _ _ _ kr
          rw [steps] at ok
          obtain ⟨w,writeOk,h⟩ := bound_ok ok
          cases h
          exact shear_sim kr writeOk fuel tick prev m wf
      | parMap dom mask inputs outputs k =>
        cases mask <;> try contradiction
        match outputs with
        | [t] =>
          rw [wasmV2StmtExactFuel] at eligible <;> try omega
          split at eligible <;> try contradiction
          · rename_i _ _ _ _ _ kr
            rw [steps] at ok
            obtain ⟨w,writeOk,h⟩ := bound_ok ok
            cases h
            exact map_sim kr writeOk inputs fuel tick prev m wf
        | [] | _ :: _ :: _ => contradiction
      | clockGate clk ss =>
        cases clk <;> try contradiction
        obtain ⟨items,eq,rfl⟩ := steps_gate (p := p) ok
        rw [wasmV2StmtExactFuel] at eligible
        have inner := sequence_sim (p := p) (fuel := fuel) (tick := tick) id
          (steps p.layout sp depth) (List.filterMap id) (wasmV2StmtExactFuel p.layout depth)
          (fun _ _ ex hl => ih ex hl (Nat.le_of_succ_le_succ enough))
          (xs := ss) (by simpa using eligible) eq prev m wf
        rw [List.map_id] at inner
        rw [List.filterMap_flatten, ← List.flatMap_def]
        exact inner
      | _ => contradiction

theorem collect_values {ops : List (Option Write)} {ws : List Write} {sp : Span} {fresh : Bool}
    (ok : collect sp fresh ops = .ok ws) : ws = ops.filterMap id := by
  induction ops generalizing fresh ws with
  | nil => cases ok; rfl
  | cons op ops ih =>
    cases op with
    | none => exact ih (fresh := true) ok
    | some w =>
      rw [collect] at ok
      suffices ∃ rest, collect sp false ops = .ok rest ∧ ws = w :: rest by
        obtain ⟨rest,eq,rfl⟩ := this
        rw [ih eq]
        rfl
      split at ok
      · split at ok
        · obtain ⟨rest,eq,h⟩ := bound_ok ok
          cases h
          exact ⟨_,eq,rfl⟩
        · contradiction
      · obtain ⟨rest,eq,h⟩ := bound_ok ok
        cases h
        exact ⟨_,eq,rfl⟩

theorem pass_sim (p : ParProg) (tick : Nat) (a : ParWgslPass) (d : Dispatch)
    (eligible : wasmV2StmtExactFuel p.layout 8 a.sourceStmt = true)
    (ok : dispatch p.layout p.prog.span a = .ok d)
    (prev m : Mem) (wf : WFLayout p.layout.memLayout m) :
    Sim p.layout.memLayout m (evalParStmt 1024 p tick prev m a.sourceStmt).2 d.writes := by
  unfold dispatch at ok
  obtain ⟨ops,compiled,h⟩ := bound_ok ok
  obtain ⟨ws,collected,last⟩ := bound_ok h
  have sim := steps_sim p _ tick eligible compiled (fuel := 1024) (by decide) prev m wf
  rw [← collect_values collected] at sim
  cases ws with
  | nil => contradiction
  | cons w ws =>
    dsimp only at last
    split at last
    · cases last
      exact sim
    · contradiction

theorem compiled_passes {p : ParProg} {code : Program} (ok : check p = .ok code) :
    (lowerParToWgsl p).passes.mapM (dispatch p.layout p.prog.span) = .ok code.passes ∧
    code.advanceTick = p.advanceTick ∧ p.refreshHolds = false := by
  have h : translate p = .ok code := by
    unfold check at ok
    split at ok <;> try contradiction
    split at ok
    · cases ok; assumption
    · contradiction
  unfold translate at h
  dsimp only at h
  split at h
  · rename_i accepted
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at accepted
    obtain ⟨ds,eq,last⟩ := bound_ok h
    cases ds with
    | nil => contradiction
    | cons d ds =>
      cases last
      exact ⟨eq,rfl,accepted.1⟩
  · contradiction

theorem program_sim {p : ParProg} {code : Program} (ok : check p = .ok code)
    (eligible : wasmV2ExactFrag p = true) (tick : Nat) (m : Mem)
    (wf : WFLayout p.layout.memLayout m) :
    Sim p.layout.memLayout m (runStmts p 1024 tick m m p.stmts).2
      (code.passes.flatMap Dispatch.writes) := by
  simp only [wasmV2ExactFrag,Bool.and_eq_true] at eligible
  have h := sequence_sim (p := p) (fuel := 1024) (tick := tick) ParWgslPass.sourceStmt
    (dispatch p.layout p.prog.span) Dispatch.writes (wasmV2StmtExactFuel p.layout 8)
    (pass_sim p tick) (xs := (lowerParToWgsl p).passes)
    (by rw [pass_sources]; exact eligible.2) (compiled_passes ok).1 m m wf
  rwa [pass_sources] at h

def executeText (text : String) (orders : List (List Word)) (m : Heap) : Option Heap :=
  (decodeWgslText text).bind fun sh => execute sh.entries orders m

def gridOrders (code : Program) (orders : List (List Word)) :=
  orders ++ if code.advanceTick then [[(0 : Word)]] else []

theorem emitted_tick {p : ParProg} {code : Program} (ok : check p = .ok code)
    (eligible : wasmV2ExactFrag p = true) {orders} (ord : Orders code.passes orders)
    (m : Mem) (wf : WFLayout p.layout.memLayout m) :
    executeText (emitWgslText code.shader) (gridOrders code orders) (view m) =
      (evalParIR p m).map (fun result => view result.1) := by
  have cap := eligible
  simp only [wasmV2ExactFrag,Bool.and_eq_true,decide_eq_true_eq] at cap
  have size : 4 ≤ p.layout.memLayout.stateBytes := cap.1.1.2
  let t := wasmMemReadU32 p.layout.memLayout m 0
  have start : tickLens.read m = some t := view_read wf (i := 0) (off := 0) rfl size
  let next := (runStmts p 1024 t.toNat m m p.stmts).2
  have sim := program_sim ok eligible t.toNat m wf
  have result : (code.passes.flatMap Dispatch.writes).foldl sweep (some (view m)) = some (view next) :=
    sim.shader
  obtain ⟨_,advanceTick,holds⟩ := compiled_passes ok
  unfold executeText gridOrders
  rw [decoded_columns code (check_valid ok) _ ord, result, advanceTick]
  unfold evalParIR
  rw [start]
  simp only [holds, Bool.false_eq_true, ↓reduceIte, Option.map_some, Option.getD_some,
    Option.bind_some, tickIf]
  cases p.advanceTick with
  | false => rfl
  | true => exact advance_view sim.wf size (sim.clock.trans start)

end WrelaVerify.Shader
