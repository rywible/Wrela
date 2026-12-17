import WrelaIR.WordRegion
import WrelaIR.LaneCheck
import WrelaIR.GatherPlan
import WrelaBackends.SharedWords
import WrelaBackends.WasmCodec
import WrelaBackends.WgslCodec

namespace WrelaBackends.WordCode
open WrelaIR WrelaCore

/-- Both backends consume identical loop boundaries. A fold starts with
    an accumulator and counter and closes by yielding a single value. -/
def structured {α : Type} (ops : List WordOp)
    (leaf : WordOp → Nat → List α)
    (fold : Nat → Nat → Bool → Nat → Nat → Nat → List α → List α) : Option (List α) := do
  let mut stack : List (List α × Nat × Nat × Nat × Bool) := []
  -- Reversed instruction fragments avoid copying every preceding
  -- instruction for each register in a large optical expression.
  let mut code := []
  for (op,i) in ops.zipIdx do
    match op with
    | .carry start count stop =>
      guard (ops[i+1]? == some .ordinal && count > 0 && count ≤ 4096)
      stack := (code,i,start,count,stop) :: stack
      code := []
    | .ordinal =>
      let some (_,j,_,_,_) := stack.head? | none
      guard (j+1 == i)
    | .finish acc next =>
      let (outer,j,start,count,stop) :: rest := stack | none
      guard (acc == j)
      code := (fold start count stop j next i code.reverse).reverseAux outer
      stack := rest
    | _ => code := (leaf op i).reverseAux code
  guard stack.isEmpty
  return code.reverse

private def controlOK (r : WordRegion) :=
  LaneCheck.region r && r.validClock && (structured (α := Unit) r.ops (fun _ _ => []) (fun _ _ _ _ _ _ _ => [])).isSome

def wasmBin (s : Bool) : WordBin → WasmInstrV2
  | .add => .i32Add
  | .sub => .i32Sub
  | .mul => .i32Mul
  | .udiv => .i32DivU
  | .band => .i32And
  | .bor => .i32Or
  | .bxor => .i32Xor
  | .shl => .i32Shl
  | .shr => if s then .i32ShrS else .i32ShrU
  | .eq => .i32Eq
  | .ne => .i32Ne
  | .lt => if s then .i32LtS else .i32LtU
  | .le => if s then .i32LeS else .i32LeU
  | .gt => if s then .i32GtS else .i32GtU
  | .ge => if s then .i32GeS else .i32GeU

def getReg (i : Nat) : WasmInstrV2 := .localGet (2+i)
def wasmOp (base axis : Nat) : WordOp → List WasmInstrV2
  | .literal n => [.i32Const (BitVec.ofNat 32 n).toInt]
  | .carry .. | .ordinal | .finish .. => []
  | .lane => [.localGet 1]
  | .axis i => [.localGet (axis+i)]
  | .port addr reg => [getReg reg, .i32Const 2, .i32Shl, .i32Load 2 addr.absolute]
  | .gather off reg => [getReg reg, .i32Const 2, .i32Shl, .i32Load 2 (base+off)]
  | .load off => [.localGet 1, .i32Const 2, .i32Shl, .i32Load 2 (base+off)]
  | .binary op signed a b =>
    if op = .udiv then [getReg a, getReg b, .i32Const 1, getReg b, .select, .i32DivU]
    else [getReg a, getReg b, wasmBin signed op]
  | .choose c yes no => [getReg yes, getReg no, getReg c, .select]

def bindWasm (base state axis : Nat) (deferred : Bool) (op : WordOp) (i : Nat) :=
  wasmOp base axis op ++
    (if deferred then wasmOp state axis op ++ [.i32Add] else []) ++ [.localSet (2+i)]

/-- Lower a complete group of four independent lanes. A partial vector
    instruction set must never silently drop the rest of the graph. -/
def vectorOp (base start : Nat) : WordOp → Option (List WasmInstrV2)
  | .literal n => some [.i32Const (BitVec.ofNat 32 n).toInt, .i32x4Splat]
  | .load off => some [.localGet 1, .i32Const 2, .i32Shl, .v128Load 2 (base+off)]
  | .binary op _ a b => do
    let inst ← match op with
      | .add => some WasmInstrV2.i32x4Add
      | .sub => some .i32x4Sub
      | .mul => some .i32x4Mul
      | .band => some .v128And
      | .bor => some .v128Or
      | .bxor => some .v128Xor
      | _ => none
    return [.localGet (start+a), .localGet (start+b), inst]
  | .port .. | .lane | .choose .. | .axis .. | .gather .. | .carry .. | .ordinal | .finish .. => none

private def laneLoop (start stride stop : Nat) (ops : List WasmInstrV2) : List WasmInstrV2 :=
  if start ≥ stop then [] else
    [.i32Const start, .localSet 1, .loop (ops ++
      [.localGet 1, .i32Const stride, .i32Add, .localTee 1, .i32Const stop, .i32LtU, .brIf 0])]

/-- When only part of a lane-independent expression vectorizes, compute
    the scalar frontier into four-word strips. Walk backwards from stores
    so a register shared across the cut is materialized exactly once. -/
def stripFits (frontier bytes : Nat) : Bool := 16 * frontier ≤ bytes

theorem strip_access {frontier bytes j lane : Nat} (fits : stripFits frontier bytes = true)
    (hj : j < frontier) :
    16*j + 4*(lane % 4) + 4 ≤ bytes ∧ 16*j + 16 ≤ bytes := by
  simp only [stripFits,decide_eq_true_eq] at fits
  omega

/-- Spill and backup address the same complete 16-byte strips. Backup
    indices follow every previously allocated scalar and vector register. -/
def stripBackupFits (frontier bytes backup : Nat) : Bool :=
  stripFits frontier bytes && decide (backup + frontier < 50000)

theorem strip_backup_fence {frontier bytes backup j k : Nat}
    (fits : stripBackupFits frontier bytes backup = true)
    (hj : j < frontier) (hk : k < frontier) (hne : j ≠ k) :
    16*j + 16 ≤ bytes ∧ 16*k + 16 ≤ bytes ∧
    (ByteSpan.mk .scratch (16*j) 16).disjoint (.mk .scratch (16*k) 16) = true ∧
    backup ≤ backup + j ∧ backup + j < 50000 ∧ backup + k < 50000 ∧ backup + j ≠ backup + k := by
  simp only [stripBackupFits, Bool.and_eq_true, decide_eq_true_eq] at fits
  exact ⟨(strip_access (lane := 0) fits.1 hj).2, (strip_access (lane := 0) fits.1 hk).2,
    ByteSpan.disjoint_of_range (by dsimp; omega), by omega, by omega, by omega, by omega⟩

/-- The actual AuditWasm v128 load/store codec restores an arbitrary saved
    block verbatim, even if the temporary spill replaced all 16 bytes. -/
theorem strip_backup_block_bytes (l : MemoryLayout) (saved spilled : Mem) (addr : Nat)
    {old : List UInt8} (read : saved.readSpan (wasmAddrToSpan l addr 16) = some old)
    (width : old.length = 16) :
    let (lo,hi) := wasmMemReadV128 l saved addr
    wasmMemWriteV128 l spilled addr lo hi =
      (spilled.writeSpan (wasmAddrToSpan l addr 16) old).getD spilled := by
  have exactHalf (xs : List UInt8) (n : xs.length = 8) :
    encodeLEBytes 8 (BitVec.ofNat 64 (decodeLEBytes xs)).toNat = xs := by
    have bytes := encodeLEBytes_decodeLEBytes xs
    rw [n] at bytes
    have round := decodeLEBytes_encodeLEBytes 8 (decodeLEBytes xs)
    rw [bytes] at round
    rw [BitVec.toNat_ofNat, show (2^64 : Nat) = 256^8 from rfl, ← round, bytes]
  unfold wasmMemReadV128 wasmMemWriteV128
  rw [read]
  dsimp only
  rw [exactHalf _ (by simp [width]), exactHalf _ (by simp [width]), List.take_append_drop]
  cases spilled.writeSpan (wasmAddrToSpan l addr 16) old <;> rfl

#guard stripBackupFits 3 48 49996 && !stripBackupFits 3 48 49997 &&
  !stripBackupFits 3 47 100

private def strip (base scratch bytes start backup : Nat) (r : WordRegion)
    (tail : List WasmInstrV2) : Option (List WasmInstrV2 × Nat) := do
  guard (r.card ≥ 4 && r.edges == 0 && r.effect.guardReg.isNone && r.effect.stores.isEmpty &&
    r.effect.ports.isEmpty && r.effect.stream.isNone && r.ops.all (fun
      | .literal .. | .load .. | .binary .. | .choose .. => true | _ => false))
  let mut needed := r.writes.map Prod.snd
  let mut frontier := []
  let mut vector := []
  let mut n := 0
  for (op,i) in r.ops.zipIdx.reverse do
    unless needed.contains i do continue
    match vectorOp base start op with
    | some code =>
      needed := WordRegion.operands op ++ needed
      if let .binary .. := op then n := n+1
      let code := match op with
        | .load off => [.localGet 1,.i32Const 3,.i32Sub,.i32Const 2,.i32Shl,.v128Load 2 (base+off)]
        | _ => code
      vector := code ++ [.localSet (start+i)] ++ vector
    | none => frontier := i :: frontier
  -- Simultaneously live cross-cut registers determine the spill area.
  -- Private spill blocks are disjoint, but prior contents are part of the
  -- exact backend frame. Preserve them once per region, not per lane group.
  guard (!r.copyBack && n ≥ 2 && !frontier.isEmpty && stripBackupFits frontier.length bytes backup)
  let mut scalar := []
  let mut live := frontier
  for (op,i) in r.ops.zipIdx.reverse do
    if live.contains i then
      live := WordRegion.operands op ++ live
      scalar := wasmOp base 0 op ++ [.localSet (2+i)] ++ scalar
  let slots := frontier.zipIdx
  let save := slots.flatMap fun (_,j) =>
    [WasmInstrV2.i32Const 0,.v128Load 2 (scratch+16*j),.localSet (backup+j)]
  let restore := slots.flatMap fun (_,j) =>
    [WasmInstrV2.i32Const 0,.localGet (backup+j),.v128Store 2 (scratch+16*j)]
  let spill := slots.flatMap fun (i,j) =>
    [WasmInstrV2.localGet 1,.i32Const 3,.i32And,.i32Const 2,.i32Shl,getReg i,.i32Store 2 (scratch+16*j)]
  let load := frontier.zipIdx.flatMap fun (i,j) =>
    [WasmInstrV2.i32Const 0,.v128Load 2 (scratch+16*j),.localSet (start+i)]
  let stores := r.writes.flatMap fun (off,i) =>
    [WasmInstrV2.localGet 1,.i32Const 3,.i32Sub,.i32Const 2,.i32Shl,.localGet (start+i),.v128Store 2 (base+off)]
  let stop := (r.card/4)*4
  let flush := [WasmInstrV2.localGet 1,.i32Const 3,.i32And,.i32Const 3,.i32Eq,
                .ifElse (load ++ vector ++ stores) []]
  return (save ++ laneLoop 0 1 stop (scalar ++ spill ++ flush) ++ restore ++
    laneLoop stop 1 r.card tail, frontier.length)

/-- Eight packed lanes yield four adjacent words. Each parity reads the
    same entering word. Blend their low and high halves in one vector,
    carrying the original value through any inactive lane. -/
private def packedStrip (state scratch bytes : Nat) (r : WordRegion)
    (instructions commits : List WasmInstrV2) : Option (List WasmInstrV2) := do
  let slots := r.effect.stores.zipIdx
  guard (r.card ≥ 8 && r.effect.pairs && !r.effect.serial && r.effect.stream.isNone &&
    r.effect.ports.isEmpty && r.writes.isEmpty && !slots.isEmpty && slots.length*32 ≤ bytes)
  let spill := slots.flatMap fun ((off,j,v),i) =>
    let keep := match r.effect.guardReg with
      | none => []
      | some active => [getReg j,.i32Const 2,.i32Shl,.i32Load 2 (state+off),getReg active,.select]
    [WasmInstrV2.localGet 1,.i32Const 6,.i32And,.i32Const 1,.i32Shl,
     .localGet 1,.i32Const 1,.i32And,.i32Const 4,.i32Shl,.i32Or,getReg v] ++
      keep ++ [.i32Store 2 (scratch+32*i)]
  let blend := slots.flatMap fun ((off,_,_),i) =>
    [WasmInstrV2.localGet 1,.i32Const 7,.i32Sub,.i32Const 1,.i32Shl,
     .i32Const 0,.v128Load 2 (scratch+32*i),.i32Const 65535,.i32x4Splat,.v128And,
     .i32Const 0,.v128Load 2 (scratch+32*i+16),.i32Const (-65536),.i32x4Splat,.v128And,
     .v128Or,.v128Store 2 (state+off)]
  let stop := r.card/8*8
  let body := instructions ++ spill ++ [.localGet 1,.i32Const 7,.i32And,.i32Const 7,.i32Eq,.ifElse blend []]
  return laneLoop 0 1 stop body ++ laneLoop stop 1 r.card (instructions ++ commits)

/-- A stream XOR with no carried dependence can delay its update until
    the complete projection is available. Later folds (e.g. Hamming)
    see the committed column before the next lane starts. -/
private def streamXor (r : WordRegion) (bytes : Nat) : Option (Nat × Nat × Nat) := do
  let (owner,off,k,v) ← r.effect.stream
  let .carry _ 128 false ← r.ops[owner]? | none
  let .binary .bxor _ old rhs ← r.ops[v]? | none
  guard (r.ops[old]? == some (.gather off k) && bytes ≥ 512)
  let .binary .add _ base ord ← r.ops[k]? | none
  let .binary .shl _ lane shift ← r.ops[base]? | none
  guard (ord == owner+1 && r.ops[lane]? == some .lane && r.ops[shift]? == some (.literal 7))
  let last := r.ops.findIdx fun | .finish j _ => j == owner | _ => false
  guard (last == v+1 && r.ops.zipIdx.all (fun (op,i) =>
    (!(WordRegion.operands op).contains owner || i == last) &&
    !(WordRegion.operands op).contains last &&
    (i ≤ owner || i ≥ last || i == old || match op with
     | .gather a _ => a != off
     | _ => true)))
  return (owner,off,rhs)

private def vectorXor (dst scratch counter : Nat) : List WasmInstrV2 :=
  let addr := [WasmInstrV2.localGet 1,.i32Const 9,.i32Shl,.localGet counter,.i32Add]
  [.i32Const 0,.localSet counter,.loop (addr ++ addr ++ [.v128Load 2 dst,.localGet counter,
    .v128Load 2 scratch,.v128Xor,.v128Store 2 dst,.localGet counter,.i32Const 16,.i32Add,
    .localTee counter,.i32Const 512,.i32LtU,.brIf 0])]

def wasmGate (r : WordRegion) (body : List WasmInstrV2) : List WasmInstrV2 :=
  if r.startTick > 0 then
    [.localGet 0, .i32Const (BitVec.ofNat 32 r.startTick).toInt, .i32GeU, .ifElse body []]
  else if r.period == 1 then body else
    [.localGet 0, .i32Const (r.period-1 : Nat), .i32And, .i32Eqz, .ifElse body []]

/-- Local 0 holds the entering tick, local 1 the lane. The two disjoint
    register banks are reused across all the dynamics in the world. -/
private def wasmRegion (state scratch bytes axis start backup : Nat) (vectorize : Bool)
    (r : WordRegion) : List WasmInstrV2 × Nat :=
  let base := if r.copyBack then scratch else state
  -- The paired commit reads deltas from scratch. Both the scalar
  -- tail and the vector body add them to the same entering state.
  let deferred := vectorize && r.copyBack
  let scalar := bindWasm base state axis deferred
  let vector := fun op => do
    let code ← vectorOp base start op
    if deferred then return code ++ (← vectorOp state start op) ++ [.i32x4Add]
    return code
  let xorStream := if vectorize then streamXor r bytes else none
  let instructions := (structured r.ops
    scalar
    (fun init n stop j next result body =>
      let publish := match r.effect.stream with
        | some (owner,off,k,v) => if owner == j then
            [getReg k,.i32Const 2,.i32Shl,getReg v,.i32Store 2 (state+off)] else []
        | none => []
      let (publish,flush) := match xorStream with
        | some (owner,off,rhs) => if owner == j then
            ([getReg (j+1),.i32Const 2,.i32Shl,getReg rhs,.i32Store 2 scratch],
              vectorXor (state+off) scratch (3+j)) else (publish,[])
        | none => (publish,[])
      let again := if stop then [getReg j, .i32Const 0, .i32GeS, .i32And] else []
      let inner := WasmInstrV2.loop (body ++ publish ++ [getReg next,.localSet (2+j),
        getReg (j+1),.i32Const 1,.i32Add,.localTee (3+j),.i32Const n,.i32LtU] ++ again ++ [.brIf 0])
      let gated := if stop then [getReg init,.i32Const 0,.i32GeS,.ifElse [inner] []] else [inner]
      [getReg init,.localSet (2+j),.i32Const 0,.localSet (3+j)] ++ gated ++ flush ++
        [getReg j, .localSet (2+result)])).getD []
  let stores := r.writes.flatMap fun (off,i) =>
    [WasmInstrV2.localGet 1, .i32Const 2, .i32Shl, getReg i, .i32Store 2 (state+off)]
  let stores := stores ++ r.effect.ports.flatMap fun (a,j,v) =>
    [getReg j,.i32Const 2,.i32Shl,getReg v,.i32Store 2 a.absolute]
  let commits := stores ++ r.effect.stores.flatMap fun (off,j,v) =>
    [getReg j,.i32Const 2,.i32Shl,getReg v,.i32Store 2 (state+off)]
  let commits := match r.effect.guardReg with
    | none => commits
    | some i => [getReg i,.ifElse commits []]
  let vectors := if !r.effect.stores.isEmpty || r.effect.guardReg.isSome || r.card < 4 || r.edges != 0 then none else r.ops.mapM vector
  let (body, saved) := if r.axes > 0 then
      let addr := [WasmInstrV2.localGet 1, .i32Const 2, .i32Shl]
      let init := r.writes.zipIdx.flatMap fun ((off,_),i) =>
        if vectorize then [WasmInstrV2.i32Const 0, .localSet (axis+3+i)]
        else addr ++ [.i32Load 2 (state+off), .localSet (axis+3+i)]
      let adds := r.writes.zipIdx.flatMap fun ((_,reg),i) =>
        [WasmInstrV2.localGet (axis+3+i), getReg reg, .i32Add, .localSet (axis+3+i)]
      -- Indices and validity tests depend only on a prefix of the axis
      -- tuple. Keep the original order within each scope, including loads.
      -- A structured expression keeps its complete inner-loop evaluation.
      let scopes := r.gatherScopes
      let atDepth := fun (depth : Nat) =>
        match scopes with
        | none => if depth == r.axes then instructions else []
        | some levels => r.ops.zipIdx.flatMap fun (op,i) =>
          if levels[i]? == some depth then scalar op i else []
      let body := (List.range r.axes).foldr (fun i inner =>
        let v := axis+i
        atDepth i ++ [.i32Const 0, .localSet v, .loop (inner ++ [.localGet v, .i32Const 1, .i32Add,
          .localTee v, .i32Const r.width, .i32LtU, .brIf 0])]) (atDepth r.axes ++ adds)
      let save := r.writes.zipIdx.flatMap fun ((off,_),i) =>
        addr ++ [.localGet (axis+3+i), .i32Store 2 (scratch+off)]
      (laneLoop 0 1 r.card (init ++ body ++ save),0)
    else if !vectorize then (laneLoop 0 1 r.card (instructions ++ commits),0)
    else match vectors with
    | none =>
      let code := instructions ++ commits
      match (packedStrip state scratch bytes r instructions commits).map (·, 0) <|>
          strip base scratch bytes start backup r code with
      | some optimized => optimized
      | none => (laneLoop 0 1 r.card code,0)
    | some vs =>
      let ops := vs.zipIdx.flatMap fun (code,i) => code ++ [.localSet (start+i)]
      let writes := r.writes.flatMap fun (off,i) =>
        [WasmInstrV2.localGet 1, .i32Const 2, .i32Shl, .localGet (start+i), .v128Store 2 (state+off)]
      let stop := r.card / 4 * 4
      (laneLoop 0 4 stop (ops ++ writes) ++ laneLoop stop 1 r.card (instructions ++ stores),0)
  (wasmGate r body,saved)

/-- Pointwise row code. The row parameter occupies local zero and the
    loop column occupies local one. There is no topology traversal or
    clock update. All other registers are private to this invocation. -/
def wasmRowCode (r : WordRegion) : Option (List WasmInstrV2) := do
  guard (controlOK r && r.wellScoped && r.card > 0 && r.card ≤ 8192 &&
         2 + r.ops.length < 65536 && r.always && !r.copyBack &&
         r.axes ≤ 1 && r.topology.isNone && r.holds.isEmpty &&
         r.effect.ports.isEmpty && r.effect.stream.isNone)
  return (wasmRegion 0 0 0 0 0 0 false {r with axes := 0}).1

/-- Exact linear-scan local-slot allocator for pointwise `WordRegion` rows with
    a linear-time active-slot soundness validator. Recycles dead SSA register
    slots while keeping loop-carried accumulators, ordinals, and outer values
    read inside `.carry`/`.finish` loops pinned until the outermost enclosing
    loop exits. -/
private def allocRowLocals (r : WordRegion) : Option (Array Nat × Nat) := Id.run do
  let ops := r.ops.toArray
  let n := ops.size
  let mut loopEnd : Array Nat := Array.replicate n 0
  let mut stack : List Nat := []
  for i in [:n] do
    let some op := ops[i]? | return none
    match op with
    | .carry _ _ _ => stack := i :: stack
    | .finish acc _ =>
      match stack with
      | j :: rest =>
        if j != acc then return none
        loopEnd := loopEnd.set! j i
        stack := rest
      | [] => return none
    | _ => pure ()
  if !stack.isEmpty then return none

  let mut lastUse : Array Nat := Array.ofFn (fun (i : Fin n) => i.val)
  let mut enc : List (Nat × Nat) := []
  let extendUse (lu : Array Nat) (k idx : Nat) (loops : List (Nat × Nat)) : Array Nat :=
    if k < n then
      let pt := loops.foldl (fun acc (j, fin) => if k ≤ j && idx ≤ fin then max acc fin else acc) idx
      lu.set! k (max lu[k]! pt)
    else lu
  for i in [:n] do
    let some op := ops[i]? | return none
    match op with
    | .carry init _ _ =>
      -- Keep `init` live across `i + 1` (`.ordinal`) so `slotOf[i+1]` never aliases `slotOf[init]`.
      lastUse := extendUse lastUse init (min (i + 1) (n - 1)) enc
      let fin := loopEnd[i]!
      lastUse := lastUse.set! i (max lastUse[i]! fin)
      if i + 1 < n then
        lastUse := lastUse.set! (i + 1) (max lastUse[i + 1]! fin)
      enc := (i, fin) :: enc
    | .ordinal => pure ()
    | .finish acc next =>
      lastUse := extendUse lastUse acc i enc
      lastUse := extendUse lastUse next i enc
      enc := enc.drop 1
    | _ =>
      for k in WordRegion.operands op do
        lastUse := extendUse lastUse k i enc
  for (_, k) in r.writes do
    if k < n then lastUse := lastUse.set! k n
  for (_, j, v) in r.effect.stores do
    if j < n then lastUse := lastUse.set! j n
    if v < n then lastUse := lastUse.set! v n
  if let some g := r.effect.guardReg then
    if g < n then lastUse := lastUse.set! g n

  let mut expires : Array (List Nat) := Array.replicate (n + 1) []
  for k in [:n] do
    let pt := min n lastUse[k]!
    expires := expires.set! pt (k :: expires[pt]!)

  let mut slotOf : Array Nat := Array.replicate n 0
  let mut free : List Nat := []
  let mut nextSlot : Nat := 0
  for i in [:n] do
    let mut s := 0
    match free with
    | h :: rest =>
      free := rest
      s := h
    | [] =>
      s := nextSlot
      nextSlot := nextSlot + 1
    slotOf := slotOf.set! i s
    for dead in expires[i]! do
      free := slotOf[dead]! :: free

  -- Linear-time soundness validator: verify every read sees its exact defining register
  -- and every outer/loop-header register read inside a `.carry` loop stays intact at `.finish`.
  let mut active : Array (Option Nat) := Array.replicate nextSlot none
  let mut loopHeaderStack : List Nat := []
  for i in [:n] do
    let some op := ops[i]? | return none
    match op with
    | .carry init _ _ =>
      if init ≥ n || active[slotOf[init]!]! != some init then return none
      if i + 1 < n && (slotOf[i + 1]! == slotOf[i]! || slotOf[i + 1]! == slotOf[init]!) then
        return none
      loopHeaderStack := i :: loopHeaderStack
    | .ordinal => pure ()
    | .finish acc next =>
      if acc ≥ n || next ≥ n ||
          active[slotOf[acc]!]! != some acc ||
          active[slotOf[next]!]! != some next then return none
      match loopHeaderStack with
      | j :: rest =>
        if j != acc then return none
        if j + 1 < n && active[slotOf[j + 1]!]! != some (j + 1) then return none
        for m in [j + 2:i + 1] do
          let some mop := ops[m]? | return none
          for k in WordRegion.operands mop do
            if k ≤ j then
              if k ≥ n || active[slotOf[k]!]! != some k then return none
        loopHeaderStack := rest
      | [] => return none
    | _ =>
      for k in WordRegion.operands op do
        if k ≥ n || active[slotOf[k]!]! != some k then return none
    active := active.set! slotOf[i]! (some i)
  for (_, k) in r.writes do
    if k ≥ n || active[slotOf[k]!]! != some k then return none
  for (_, j, v) in r.effect.stores do
    if j ≥ n || v ≥ n || active[slotOf[j]!]! != some j || active[slotOf[v]!]! != some v then
      return none
  if let some g := r.effect.guardReg then
    if g ≥ n || active[slotOf[g]!]! != some g then return none
  return some (slotOf, nextSlot)

/-- Pointwise row code with linear-scan local-slot reuse, returning `(code, maxLocalSlots)`.
    Decouples Wasmtime's 50,000-local ceiling from total SSA operation count while
    preserving exact word-for-word semantics. -/
def wasmRowCodeCompact (r : WordRegion) : Option (List WasmInstrV2 × Nat) := do
  guard (controlOK r && r.wellScoped && r.card > 0 && r.card ≤ 8192 &&
         r.always && !r.copyBack && r.axes ≤ 1 && r.topology.isNone &&
         r.holds.isEmpty && r.effect.ports.isEmpty && r.effect.stream.isNone)
  let (slotOf, maxSlots) ← allocRowLocals r
  guard (2 + maxSlots < 50000)
  let loc (k : Nat) : Nat := 2 + slotOf.getD k k
  let getS (k : Nat) : WasmInstrV2 := .localGet (loc k)
  let opCode : WordOp → List WasmInstrV2
    | .literal n => [.i32Const (BitVec.ofNat 32 n).toInt]
    | .carry .. | .ordinal | .finish .. => []
    | .lane => [.localGet 1]
    | .axis i => [.localGet i]
    | .port addr reg => [getS reg, .i32Const 2, .i32Shl, .i32Load 2 addr.absolute]
    | .gather off reg => [getS reg, .i32Const 2, .i32Shl, .i32Load 2 off]
    | .load off => [.localGet 1, .i32Const 2, .i32Shl, .i32Load 2 off]
    | .binary op signed a b =>
      if op = .udiv then [getS a, getS b, .i32Const 1, getS b, .select, .i32DivU]
      else [getS a, getS b, wasmBin signed op]
    | .choose c yes no => [getS yes, getS no, getS c, .select]
  let instructions ← structured r.ops
    (fun op i => opCode op ++ [.localSet (loc i)])
    (fun init n stop j next result body =>
      let again := if stop then [getS j, .i32Const 0, .i32GeS, .i32And] else []
      let inner := WasmInstrV2.loop (body ++ [getS next, .localSet (loc j),
        getS (j + 1), .i32Const 1, .i32Add, .localTee (loc (j + 1)), .i32Const n, .i32LtU] ++
        again ++ [.brIf 0])
      let gated := if stop then [getS j, .i32Const 0, .i32GeS, .ifElse [inner] []] else [inner]
      [getS init, .localSet (loc j), .i32Const 0, .localSet (loc (j + 1))] ++ gated ++
        [getS j, .localSet (loc result)])
  let stores := r.writes.flatMap fun (off, i) =>
    [WasmInstrV2.localGet 1, .i32Const 2, .i32Shl, getS i, .i32Store 2 off]
  let commits := stores ++ r.effect.stores.flatMap fun (off, j, v) =>
    [getS j, .i32Const 2, .i32Shl, getS v, .i32Store 2 off]
  let commits := match r.effect.guardReg with
    | none => commits
    | some i => [getS i, .ifElse commits []]
  return (wasmGate r (laneLoop 0 1 r.card (instructions ++ commits)), maxSlots)

/-- Reject orphaned or reordered commits before changing scratch from
    final values to deltas. Every output must have exactly one writer. -/
def pairedGathers : List WordRegion → Bool
  | [] => true
  | g :: rest =>
    if g.axes == 0 then !g.copyBack && pairedGathers rest else
    match rest with
    | [] => false
    | c :: tail =>
      !g.copyBack && c.copyBack && c.axes == 0 && c.period == g.period && c.startTick == g.startTick && c.card == g.card &&
      c.effect.stores.isEmpty && c.effect.stream.isNone && c.effect.ports.isEmpty &&
      c.effect.guardReg.isNone && (g.writes.map Prod.fst).Nodup &&
      c.ops == g.writes.map (fun w => WordOp.load w.1) &&
      c.writes == g.writes.zipIdx.map (fun (w,i) => (w.1,i)) && pairedGathers tail

def wasm (p : ParProg) (rs : List WordRegion) (vectorize : Bool := true) : CheckM WasmModV2 := do
  unless pairedGathers rs do CheckM.fail "E9111" p.prog.span "Unpaired snapshot gather and commit"
  let l := p.layout.memLayout
  let base := segBaseOf l .state
  let mut count := 0
  for r in rs do
    unless controlOK r && r.wellScoped && r.card > 0 && 5 + 3*r.ops.length < 65536 && r.axes ≤ 3 && r.writes.length ≤ r.ops.length && r.card * 4 ≤ l.stateBytes &&
        base + l.stateBytes < 2^31 do
      CheckM.fail "E9111" r.span s!"Wasm addressing or register limits for {r.name}"
    count := max count r.ops.length
  let scratch := segBaseOf l .scratch
  let n := if rs.any (·.axes > 0) then count*2+4 else count+1
  let vector := if vectorize then count else 0
  let backup := n+1+vector -- one tick parameter before scalar and vector locals
  let code := rs.map (wasmRegion base scratch l.scratchBytes (count+2) (n+1) backup vectorize)
  let saved := code.foldl (fun hi region => max hi region.2) 0
  let m := { lowerParToWasmV2 {p with stmts := []} with
    locals := List.replicate n .i32 ++ List.replicate (vector+saved) .v128
    body := code.flatMap Prod.fst ++ emitWasmAdvanceTick ++ [.i32Const 0] }
  unless !rs.isEmpty && wfWasmV2 m do CheckM.fail "E9111" p.prog.span "Invalid word-region Wasm"
  return m

def reg (i : Nat) : WgslExpr := .var s!"r{i}"
def addr (off : Nat) : WgslExpr := .binop .add (.litU32 (off/4)) (.var "idx")
def wgslBin (op : WordBin) (s : Bool) (a b : WgslExpr) : WgslExpr :=
  let cast := fun x => if s then WgslExpr.unop .bitcastI32 x else x
  let cmp := fun k => WgslExpr.select (.litU32 0) (.litU32 1) (.binop k (cast a) (cast b))
  match op with
  | .add => .binop .add a b
  | .sub => .binop .sub a b
  | .mul => .binop .mul a b
  | .udiv => .binop .udiv a (.select (.litU32 1) b (.binop .ne b (.litU32 0)))
  | .band => .binop .bitAnd a b
  | .bor => .binop .bitOr a b
  | .bxor => .binop .bitXor a b
  | .shl => .binop .shl a b
  | .shr => if s then .unop .bitcastU32 (.binop .shr (cast a) b) else .binop .shr a b
  | .eq => cmp .eq
  | .ne => cmp .ne
  | .lt => cmp .lt
  | .le => cmp .le
  | .gt => cmp .gt
  | .ge => cmp .ge

private def tileName (off : Nat) := s!"tile_{off}"

def position (off : Nat) (i : WgslExpr) := WgslExpr.binop .add (.litU32 (off/4)) i

def stateWord (off : Nat) (i : WgslExpr) := WgslExpr.index "seg_state" (position off i)

def wgslOp (load : Nat → WgslExpr → WgslExpr) : WordOp → WgslExpr
  | .literal n => .litU32 n
  | .carry .. | .ordinal | .finish .. => .var "invalid_control"
  | .lane => .var "idx"
  | .axis d => .var s!"axis{d}"
  | .port a i => .index (if a.input then "seg_input" else "seg_output") (.binop .add (.litU32 (a.off/4)) (reg i))
  | .gather off i => load off (reg i)
  | .load off => load off (.var "idx")
  | .binary op signed a b => wgslBin op signed (reg a) (reg b)
  | .choose c yes no => .select (reg no) (reg yes) (.binop .ne (reg c) (.litU32 0))

def bindShader (load : Nat → WgslExpr → WgslExpr) (op : WordOp) (i : Nat) : WgslStmt :=
  .letBind s!"r{i}" .u32 (wgslOp load op)

private def sharedIdx (s : SharedWords.Slice) (i : WgslExpr) : WgslExpr :=
  .binop .add (.litU32 s.base) i

def clockGuard (r : WordRegion) (tick : WgslExpr) : WgslExpr :=
  if r.startTick > 0 then .binop .ge tick (.litU32 r.startTick)
  else .binop .eq (.binop .bitAnd tick (.litU32 (r.period-1))) (.litU32 0)

private def entryCore (r : WordRegion) (id : Nat) (cache scratch : List SharedWords.Slice)
    (phase : Option Bool) (midReads : List Nat)
    (handoff : Option (List SharedWords.Slice))
    (residentStep : Option WgslExpr) : WgslEntryPoint :=
  -- Resident loop phase is uniform. Preserve the interior frame only
  -- on its first iteration; the ordinary storage write stays unconditional.
  let atMidpoint := fun save => match residentStep with
    | some step => [WgslStmt.ifStmt (.binop .eq step (.litU32 0)) [save] []]
    | none => if phase == some false then [save] else []
  let localSlot := fun (s : SharedWords.Slice) (i : WgslExpr) =>
    sharedIdx s (.binop .bitAnd i (.litU32 255))
  let finalRow := handoff.isSome && phase == some false
  let firstRow := handoff.isSome && phase == some true
  let load := fun (off : Nat) (i : WgslExpr) =>
    if finalRow then WgslExpr.index "midpoint" (position off i)
    else if firstRow then
      match handoff.bind (fun slots => SharedWords.find slots off) with
      | some s => .index "shared_words" (localSlot s i)
      | none => stateWord off i
    else if r.copyBack then
      match SharedWords.find scratch off with
      | some s => WgslExpr.index "shared_words" (sharedIdx s i)
      | none => .index "seg_temp" (position off i)
    else
      match SharedWords.find cache off with
      | some s => .index "shared_words" (sharedIdx s i)
      | none => if phase == some false && midReads.contains off then
          .index "midpoint" (position off i) else stateWord off i
  let store := fun (off : Nat) (i v : WgslExpr) =>
    if finalRow then
      let save := WgslStmt.assignIndex "midpoint" (position off i) v
      match handoff.bind (fun slots => SharedWords.find slots off) with
      | some s => [save, .assignIndex "shared_words" (localSlot s i) v]
      | none => [save]
    else match SharedWords.find cache off with
    | some s => [WgslStmt.assignIndex "shared_words" (sharedIdx s i) v]
    | none => [WgslStmt.assignIndex "seg_state" (position off i) v] ++
      atMidpoint (.assignIndex "midpoint" (position off i) v)
  let ops := (structured r.ops
    (fun op i => [bindShader load op i])
    (fun init n stop j next result body =>
      let publish := match r.effect.stream with
        | some (owner,off,k,v) => if owner == j then
            store off (reg k) (reg v) else []
        | none => []
      let inner := body ++ publish ++ [WgslStmt.assignVar s!"r{j}" (reg next)]
      let inner := if stop then [WgslStmt.ifStmt (.binop .lt (reg j) (.litU32 2147483648)) inner []] else inner
      [WgslStmt.varBind s!"r{j}" .u32 (reg init), .forRange s!"r{j+1}" (.litU32 0) (.litU32 n) inner,
        .letBind s!"r{result}" .u32 (reg j)])).getD []
  let stores := r.writes.flatMap fun (off,i) => store off (.var "idx") (reg i)
  let tick := WgslExpr.binop .add (.index "seg_state" (.litU32 0))
    (residentStep.getD (.litU32 (if phase == some true then 1 else 0)))
  let gate := clockGuard r tick
  let stores := stores ++ r.effect.ports.flatMap fun (a,j,v) =>
    let name := if a.input then "input" else "output"
    let i := position a.off (reg j)
    [WgslStmt.assignIndex ("seg_" ++ name) i (reg v)] ++
      atMidpoint (.assignIndex ("mid_" ++ name) i (reg v))
  let commits := stores ++ r.effect.stores.flatMap fun (off,j,v) => store off (reg j) (reg v)
  let commits := match r.effect.guardReg with
    | none => commits
    | some i => [.ifStmt (.binop .ne (reg i) (.litU32 0)) commits []]
  let body := if r.axes == 0 then ops ++ commits else
    let init := r.writes.map fun (off,_) => WgslStmt.varBind s!"acc{off}" .u32 (load off (.var "idx"))
    let adds := r.writes.map fun (off,i) =>
      WgslStmt.assignVar s!"acc{off}" (.binop .add (.var s!"acc{off}") (reg i))
    let loop := (List.range r.axes).foldr (fun i inner =>
      [WgslStmt.forRange s!"axis{i}" (.litU32 0) (.litU32 r.width) inner]) (ops ++ adds)
    let save := r.writes.map fun (off,_) =>
      match SharedWords.find scratch off with
      | some s => WgslStmt.assignIndex "shared_words" (sharedIdx s (.var "idx")) (.var s!"acc{off}")
      | none => WgslStmt.assignIndex "seg_temp" (addr off) (.var s!"acc{off}")
    init ++ loop ++ save
  -- On a held tick the entering version still has to cross the cut.
  -- The second invocation owns all final storage writes for this lane.
  let forwarded := (handoff.getD []).map fun s =>
    let i := WgslExpr.var "idx"
    let slot := localSlot s i
    if finalRow then WgslStmt.assignIndex "shared_words" slot (.index "midpoint" (position s.off i))
    else .assignIndex "seg_state" (position s.off i) (.index "shared_words" slot)
  let code := (if firstRow then forwarded else []) ++
    (if r.always then body else [.ifStmt gate body (if finalRow then forwarded else [])])
  let lane := fun (idx : WgslExpr) =>
    [WgslStmt.letBind "idx" .u32 idx, .ifStmt (.binop .lt (.var "idx") (.litU32 r.card)) code []]
  let body := if r.effect.serial then
      [WgslStmt.ifStmt (.binop .eq (.builtin .gidX) (.litU32 0))
        [.forRange "idx" (.litU32 0) (.litU32 r.card) code] []]
    else if r.effect.pairs then
      let even := WgslExpr.binop .shl (.builtin .gidX) (.litU32 1)
      -- One invocation still owns both halfwords, including odd tails.
      -- An explicit loop prevents duplicating a full sensor per half.
      [.forRange "half_index" (.litU32 0) (.litU32 2)
        (lane (.binop .add even (.var "half_index")))]
    else if firstRow then lane (.binop .bitXor (.builtin .gidX) (.litU32 1))
    else lane (.builtin .gidX)
  {name := s!"pass_{id}", wx := 256, wy := 1, wz := 1, body}

def entry (r : WordRegion) (id : Nat) (cache scratch : List SharedWords.Slice := [])
    (phase : Option Bool := none) (midReads : List Nat := [])
    (handoff : Option (List SharedWords.Slice) := none) : WgslEntryPoint :=
  entryCore r id cache scratch phase midReads handoff none

def wgsl (p : ParProg) (rs : List WordRegion) : CheckM WgslModule := do
  for r in rs do
    unless controlOK r && r.wellScoped && r.card > 0 && wgCount256 r.card ≤ 65535 && (!r.writes.isEmpty || !r.effect.stores.isEmpty || r.effect.stream.isSome || !r.effect.ports.isEmpty) do
      CheckM.fail "E9112" r.span s!"Invalid WGSL dispatch for {r.name}"
  let temp := if rs.any (·.axes > 0) then
      [({group := 0, binding := 4, access := .readWrite, name := "seg_temp", elemTy := .u32} : WgslStorageBinding)]
    else []
  let storage := if rs.any (fun r => !r.effect.ports.isEmpty) then
      wordBindings.map (fun b => if b.binding == 0 then {b with access := .readWrite} else b)
    else wordBindings
  let shader : WgslModule := {storageBindings := storage ++ temp, workgroupVars := [], entries := rs.zipIdx.map (fun (r,i) => entry r i) ++ [tickEntry]}
  unless !rs.isEmpty && wellFormedWgsl shader do CheckM.fail "E9112" p.prog.span "Invalid word-region WGSL"
  return shader



private def tileStep (r : WordRegion) (second : Bool) : WgslStmt :=
  let permute := fun b => if second then WgslExpr.builtin b
    else .binop .bitXor (.builtin b) (.litU32 1)
  let load := fun off => WgslExpr.index (tileName off) (.var "slot")
  let ops := r.ops.zipIdx.map fun (op,i) => bindShader (fun off _ => load off) op i
  let stores := r.writes.flatMap fun (off,i) =>
    if second then [WgslStmt.assignIndex "seg_state" (addr off) (reg i)]
    else [WgslStmt.assignIndex (tileName off) (.var "slot") (reg i),
          .assignIndex "midpoint" (addr off) (reg i)]
  let tick := WgslExpr.binop .add (.index "seg_state" (.litU32 0)) (.litU32 (if second then 1 else 0))
  let gate := clockGuard r tick
  let unchanged := if second then r.writes.map (fun (off,_) =>
    WgslStmt.assignIndex "seg_state" (addr off) (load off)) else []
  let code := if r.always then ops ++ stores else [.ifStmt gate (ops ++ stores) unchanged]
  .block [.letBind "idx" .u32 (permute .gidX), .letBind "slot" .u32 (permute .lidX),
    .ifStmt (.binop .lt (.var "idx") (.litU32 r.card)) code []]

def pairTick : WgslEntryPoint := {tickEntry with body := [
    .assignIndex "midpoint" (.litU32 0) (.binop .add (.index "seg_state" (.litU32 0)) (.litU32 1)),
    .assignIndex "seg_state" (.litU32 0)
    (.binop .add (.index "seg_state" (.litU32 0)) (.litU32 2))]}

/-- Two consecutive steps of one lane-local block. Transfer ownership to
    the adjacent invocation for step one, then back for step two. Every
    invocation participates in both barriers, including a partial tile.
    No CPU rebinding or intervening frame is allowed inside a pair. -/
private def denseTile (p : ParProg) (rs : List WordRegion) : CheckM (WgslModule × Nat × Nat) := do
  let [d] := p.prog.dynamics |
    CheckM.fail "E9113" p.prog.span "SRAM pairs require one dense dynamics block"
  let r ← match rs with
    | [r] => pure r
    | [] => WordRegion.lower p d
    | _ => CheckM.fail "E9113" d.span "Multiple passes require resident columns"
  let inputs := (r.ops.filterMap fun | .load off => some off | _ => none).eraseDups
  let bytes := inputs.length * 256 * 4
  unless controlOK r && !r.writes.isEmpty && r.effect.ports.isEmpty && r.effect.stream.isNone &&
      !(r.ops.any fun | .carry .. | .gather .. => true | _ => false) && r.wellScoped &&
      r.effect.stores.isEmpty && r.effect.guardReg.isNone && !p.refreshHolds &&
      r.edges == 0 && bytes ≤ 16384 && wgCount256 r.card ≤ 65535 &&
      r.writes.all (fun (off,_) => inputs.contains off) do
    CheckM.fail "E9113" d.span "Expected independent lanes and at most 16 KiB of tile storage"
  let loads := inputs.map (fun off => WgslStmt.assignIndex (tileName off) (.builtin .lidX)
    (.index "seg_state" (addr off)))
  let first := WgslStmt.block [.letBind "idx" .u32 (.builtin .gidX),
    .ifStmt (.binop .lt (.var "idx") (.litU32 r.card)) loads []]
  let run : WgslEntryPoint := {
    name := "pass_0", wx := 256, wy := 1, wz := 1,
    body := [first, .workgroupBarrier, tileStep r false, .workgroupBarrier, tileStep r true]}
  let shader : WgslModule := {
    entries := [run,pairTick],
    storageBindings := wordBindings ++
      [{group := 0, binding := 4, access := .readWrite, name := "midpoint", elemTy := .u32}],
    workgroupVars := inputs.map (fun off => .arrayVar (tileName off) .u32 256)}
  unless wellFormedWgsl shader do CheckM.fail "E9113" d.span "Invalid SRAM shader"
  return (shader,wgCount256 r.card,bytes)


private def transfer (s : SharedWords.Slice) (output : Option String) : WgslStmt :=
  let i := WgslExpr.binop .add (.builtin .lidX) (.binop .mul (.var "chunk") (.litU32 256))
  let stmt := match output with
    | none => WgslStmt.assignIndex "shared_words" (sharedIdx s i) (.index "seg_state" (position s.off i))
    | some dst => .assignIndex dst (position s.off i) (.index "shared_words" (sharedIdx s i))
  .forRange "chunk" (.litU32 0) (.litU32 ((s.size+255)/256))
    [.ifStmt (.binop .lt i (.litU32 s.size)) [stmt] []]

/-- Keep the mutable columns of a closed domain in one workgroup.
    Input-only columns stay in storage. A single serial owner can retain
    its private indexed stores in storage when its stream fills the tile.
    Scratch has a separate version until the gather pass has finished. -/
def resident (p : ParProg) (rs : List WordRegion) (midReads : List Nat := []) :
    CheckM (WgslModule × Nat × Nat) := do
  let sp := p.prog.span
  let base ← wgsl p rs
  unless rs.all (fun r => r.card ≤ 256 && (r.effect.ports.isEmpty || r.card == 1)) do
    CheckM.fail "E9113" sp "Domain crosses a workgroup and needs a halo or a dense tile"
  let written := (rs.flatMap fun r =>
    r.writes.map Prod.fst ++ (r.effect.stream.map (·.2.1)).toList ++ r.effect.stores.map Prod.fst).eraseDups
  let temp := (rs.filter (·.axes > 0) |>.flatMap fun r =>
    r.writes.map (fun (off,_) => (off,r.card))).eraseDups
  let mut words := SharedWords.count temp
  let mut cache := []
  for off in written do
    let some col := p.layout.columns.find? (fun c => c.seg == .state && c.off == off) |
      CheckM.fail "E9113" sp s!"Expected column-aligned tile at {off}"
    let n := (col.bytes+3)/4
    if n == 0 || words+n > 4096 then
      if let [r] := rs then
        if r.effect.serial && r.effect.stores.any (·.1 == off) then continue
      CheckM.fail "E9113" sp s!"Mutable tile requires more than 16 KiB at {col.colName}"
    cache := (off,n) :: cache
    words := words+n
  unless !cache.isEmpty do CheckM.fail "E9113" sp "No shared state"
  -- Use a single binding even for dozens of tiny columns. Each state
  -- word and its scratch version must occupy disjoint physical slots.
  let scratch := SharedWords.pack 0 temp
  let residentWords := SharedWords.count temp + SharedWords.count cache
  unless words == residentWords && residentWords ≤ 4096 do
    CheckM.fail "E9113" sp "Invalid resident tile allocation"
  let live := SharedWords.pack (SharedWords.count temp) cache
  for r in rs do
    if r.copyBack || r.axes > 0 then
      for (off,_) in r.writes do
        unless (SharedWords.find scratch off).any (·.size == r.card) do
          CheckM.fail "E9113" r.span "Missing or mismatched gather scratch"
    if r.copyBack then
      for op in r.ops do
        match op with
        | .load off =>
          unless (SharedWords.find scratch off).any (·.size == r.card) do
            CheckM.fail "E9113" r.span "Missing or mismatched copy source"
        | .gather .. => CheckM.fail "E9113" r.span "Indexed copy from gather scratch"
        | _ => pure ()
  let copy := fun out => live.map (fun s => transfer s out)
  let phase := fun second => rs.flatMap fun r =>
    [WgslStmt.block (entry r 0 live scratch (some second) midReads).body, .workgroupBarrier]
  -- A single uniform two-iteration loop removes duplicate lowering of
  -- a fully resident graph. Tick-dependent gates still see t and t+1.
  -- Ports keep normal writes and take their independent midpoint snapshot
  -- only in iteration zero. Published midReads need the split-phase route.
  -- The snapshot barrier is outside the conditional, so even an idle
  -- invocation cannot enter phase two before phase one's snapshot.
  let residentLoop := midReads.isEmpty && written.all (fun off => (SharedWords.find live off).isSome)
  let step := WgslExpr.var "pair_step"
  let middle := if residentLoop then
      let body := rs.flatMap fun r =>
        [WgslStmt.block (entryCore r 0 live scratch none [] none (some step)).body, .workgroupBarrier]
      [WgslStmt.forRange "pair_step" (.litU32 0) (.litU32 2) (body ++
        [.ifStmt (.binop .eq step (.litU32 0)) (copy (some "midpoint")) [],
         .workgroupBarrier])]
    else phase false ++ copy (some "midpoint") ++ [.workgroupBarrier] ++ phase true
  let run : WgslEntryPoint := {
    name := "pass_0", wx := 256, wy := 1, wz := 1
    body := copy none ++ [.workgroupBarrier] ++ middle ++ copy (some "seg_state") }
  let names := if rs.any (fun r => !r.effect.ports.isEmpty) then ["midpoint","mid_input","mid_output"]
    else ["midpoint"]
  let shader : WgslModule := {
    entries := [run,pairTick]
    storageBindings := base.storageBindings.filter (·.binding < 4) ++ names.zipIdx.map (fun (name,i) =>
      {group := 0, binding := 4+i, access := .readWrite, name, elemTy := .u32})
    workgroupVars := [.arrayVar "shared_words" .u32 residentWords]}
  unless wellFormedWgsl shader do CheckM.fail "E9113" sp "Invalid resident SRAM shader"
  return (shader,1,words*4)

/-- One 4³ Morton block owns the commit. Its two-cell halo occupies 8³
    distinct slots modulo 512. For one axis, residues 6 and 7 mean -2
    and -1. Extension past the global boundary is harmless for a clipped
    stencil because the contribution itself masks those taps. -/
private def haloIndex (bits : Nat) : WgslExpr := Id.run do
  let mut result := WgslExpr.litU32 0
  for d in [:3] do
    let mask := (List.range bits).foldl (fun v b => v + 2^(3*b+d)) 0
    let low := WgslExpr.binop .bitAnd (.var "slot") (.litU32 (73*2^d))
    let ext := WgslExpr.select (.litU32 0) (.litU32 (mask-73*2^d)) (.binop .ge low (.litU32 (72*2^d)))
    let origin := WgslExpr.binop .bitOr (.var "origin") (.litU32 (4294967295-mask))
    let x := WgslExpr.binop .add origin (.binop .bitOr low ext)
    result := .binop .bitOr result (.binop .bitAnd x (.litU32 mask))
  return result

private def halo (p : ParProg) (rs : List WordRegion) : CheckM (WgslModule × Nat × Nat) := do
  let sp := p.prog.span
  let gather :: drives := rs.reverse.drop 1 | CheckM.fail "E9113" sp "Missing halo kernel"
  let some commit := rs.getLast? | CheckM.fail "E9113" sp "Missing halo commit"
  let cols := gather.writes.map Prod.fst
  let bits := Nat.log2 gather.card / 3
  let some topo := gather.topology | CheckM.fail "E9113" sp "Missing halo topology"
  unless topo.space == .morton3d (2^bits) && topo.radius == 1 &&
      gather.axes == 3 && bits ≥ 3 && 2^(3*bits) == gather.card &&
      gather.card/64 ≤ 65535 && commit.copyBack && cols.length ≤ 4 && !cols.isEmpty &&
      drives.all (fun r => r.edges == 0 && !r.copyBack && r.writes.all (fun w => cols.contains w.1)) &&
      rs.all (fun r => r.card == gather.card && r.always && r.effect.guardReg.isNone &&
        r.effect.stores.isEmpty && r.effect.ports.isEmpty && r.effect.stream.isNone &&
        r.ops.all (fun
          | .load off => cols.contains off
          | .gather off _ => r.axes == 3 && cols.contains off
          | .axis .. => r.axes == 3
          | .carry .. | .ordinal | .finish .. | .port .. => false
          | _ => true)) do
    CheckM.fail "E9113" sp "Expected closed 3D gather with dense forcing and at most four columns"
  let name := fun (second : Bool) off => if second then s!"next_{off}" else tileName off
  let here := WgslExpr.binop .bitAnd (.var "idx") (.litU32 511)
  let each := fun body => WgslStmt.forRange "batch" (.litU32 0) (.litU32 2)
    ([.letBind "slot" .u32 (.binop .add (.builtin .lidX) (.binop .shl (.var "batch") (.litU32 8))),
      .letBind "idx" .u32 (haloIndex bits)] ++ body)
  let init := each (cols.map fun off =>
    WgslStmt.assignIndex (tileName off) here (.index "entering" (addr off)))
  let phase := fun (second : Bool) =>
    let read := fun off i => WgslExpr.index (name second off) (.binop .bitAnd i (.litU32 511))
    let eval := fun (r : WordRegion) => r.ops.zipIdx.map fun (op,i) =>
      bindShader read op i
    let force := drives.reverse.map fun r => WgslStmt.block (eval r ++
      r.writes.map (fun (off,i) => .assignIndex (name second off) here (reg i)))
    let start := cols.map fun off => WgslStmt.varBind s!"sum{off}" .u32 (read off (.var "idx"))
    let adds := gather.writes.map fun (off,i) =>
      WgslStmt.assignVar s!"sum{off}" (.binop .add (.var s!"sum{off}") (reg i))
    let walk := (List.range 3).foldr (fun d inner =>
      [WgslStmt.forRange s!"axis{d}" (.litU32 0) (.litU32 3) inner]) (eval gather ++ adds)
    let publish := fun dst => cols.map fun off => WgslStmt.assignIndex dst (addr off) (.var s!"sum{off}")
    let core := WgslExpr.binop .eq (.binop .shr (.var "idx") (.litU32 6)) (.builtin .widX)
    let save := cols.map fun off => WgslStmt.assignIndex (name true off) here (.var s!"sum{off}")
    let pass := if second then
        WgslStmt.ifStmt (.binop .lt (.builtin .lidX) (.litU32 64))
          ([.letBind "idx" .u32 (.binop .add (.var "origin") (.builtin .lidX))] ++
            start ++ walk ++ publish "seg_state") []
      else each (start ++ walk ++ save ++ [.ifStmt core (publish "midpoint") []])
    (if force.isEmpty then [] else [each force, .workgroupBarrier]) ++ [pass,.workgroupBarrier]
  let run : WgslEntryPoint := {
    name := "pass_0", wx := 256, wy := 1, wz := 1
    body := [.letBind "origin" .u32 (.binop .shl (.builtin .widX) (.litU32 6)),
             init, .workgroupBarrier] ++ phase false ++ phase true }
  let shader : WgslModule := {
    entries := [run,pairTick]
    storageBindings := wordBindings ++
      [{group := 0,binding := 4,access := .readWrite,name := "midpoint",elemTy := .u32},
       {group := 0,binding := 5,access := .readWrite,name := "entering",elemTy := .u32}]
    workgroupVars := [false,true].flatMap fun b => cols.map (fun off => .arrayVar (name b off) .u32 512)}
  unless wellFormedWgsl shader do CheckM.fail "E9113" sp "Invalid halo shader"
  return (shader,gather.card/64,4096*cols.length)

def uniformTile (p : ParProg) (rs : List WordRegion) : CheckM (WgslModule × Nat × Nat) := do
  unless rs.all LaneCheck.region do CheckM.fail "E9113" p.prog.span "Invalid local register block"
  if let .ok tile := denseTile p rs then return tile
  if rs.any (fun r => r.axes > 0 && r.card > 256) then return ← halo p rs
  resident p rs

end WrelaBackends.WordCode
