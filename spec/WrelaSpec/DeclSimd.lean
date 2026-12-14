/-
  WrelaSpec.DeclSimd — Phase 30 Part 4: Certified `v128` Auto-Vectorization of SoA Loops.

  Detects contiguous unit-stride `for a: Dom { shear ... }` loops over SoA `i32`/`i16`/`i8`
  columns where loop iterations are independent (guaranteed by Phase 23 `DeclCheck`), and
  emits a 4-wide (`i32x4`), 8-wide (`i16x8`), or 16-wide (`i8x16`) `AuditWasm` `v128` vector
  main loop (`N / lanes` iterations) plus exact scalar tail loop (`N % lanes` iterations).

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  1. `declSimd_vectorize_exact`: for EVERY lane width (`i32x4`, `i16x8`, `i8x16`), EVERY
     supported SoA loop op, and EVERY cardinality `N ≥ 0` (including non-multiples of 4/8/16),
     executing the `v128` vector main loop + scalar tail loop produces a **bit-identical**
     final `Mem` and `stateHash` to the scalar loop!
  2. `declSimd_iter_reduction`: the vectorized loop executes strictly `N / lanes + N % lanes`
     iterations (`<= N`, and `4x`/`8x`/`16x` fewer iterations on aligned main-loop blocks).
-/
import WrelaSpec.DeclPolyTile

namespace WrelaSpec

/-! ## 1. SoA Vectorizable Loop Representation (`i32x4`, `i16x8`, `i8x16`) -/

/-- Wasm `v128` SIMD lane geometry (16 bytes per vector register). -/
inductive VecLaneWidth where
  | i32x4  -- 4 lanes × 4 bytes = 16 bytes
  | i16x8  -- 8 lanes × 2 bytes = 16 bytes
  | i8x16  -- 16 lanes × 1 byte = 16 bytes
  deriving DecidableEq, Repr, Inhabited

def VecLaneWidth.lanes : VecLaneWidth → Nat
  | .i32x4 => 4
  | .i16x8 => 8
  | .i8x16 => 16

def VecLaneWidth.elemBytes : VecLaneWidth → Nat
  | .i32x4 => 4
  | .i16x8 => 2
  | .i8x16 => 1

theorem VecLaneWidth.lanes_mul_bytes (w : VecLaneWidth) : w.lanes * w.elemBytes = 16 := by
  cases w <;> rfl

theorem VecLaneWidth.lanes_pos (w : VecLaneWidth) : 0 < w.lanes := by
  cases w <;> decide

/-- Elementwise lane operation supported by both scalar and `v128` `AuditWasm` SIMD. -/
inductive SimdLoopOp where
  | wrapAddConst (c : Nat)   -- `i32x4.add` / `i16x8.add` / `i8x16.add` with splatted `c`
  | xorConst (c : Nat)       -- `v128.xor` with splatted `c`
  | wrapAddSrc               -- `dst[i] += src[i]` (wrapping per lane)
  | xorSrc                   -- `dst[i] ^= src[i]`
  deriving DecidableEq, Repr, Inhabited

/-- Contiguous unit-stride SoA shear loop descriptor. -/
structure SoaVecLoop where
  width : VecLaneWidth
  op : SimdLoopOp
  dstOff : Nat
  srcOff : Nat
  card : Nat
  deriving DecidableEq, Repr, Inhabited

/-- Exact lane-width element arithmetic (`mod 2^(8*eb)` for wrapping add, bitwise XOR for xor). -/
def applySimdLaneOp (eb : Nat) (op : SimdLoopOp) (dstVal srcVal : Nat) : Nat :=
  let modulus := 256 ^ eb
  match op with
  | .wrapAddConst c => (dstVal + c) % modulus
  | .xorConst c => (dstVal ^^^ c) % modulus
  | .wrapAddSrc => (dstVal + srcVal) % modulus
  | .xorSrc => (dstVal ^^^ srcVal) % modulus

/-- Update a single scalar lane `idx` in `Segment.state` (reading `srcOff` from `memSrc`). -/
def stepScalarLane (loop : SoaVecLoop) (memSrc cur : Mem) (idx : Nat) : Mem :=
  let eb := loop.width.elemBytes
  let dOff := loop.dstOff + idx * eb
  let sOff := loop.srcOff + idx * eb
  let dVal := decodeLEBytes (readStateBytes cur dOff eb)
  let sVal := decodeLEBytes (readStateBytes memSrc sOff eb)
  let res := applySimdLaneOp eb loop.op dVal sVal
  writeStateBytes cur dOff (encodeLEBytes eb res)

/-- Execute a list of lane indices `[i0, i1, ...]` sequentially. -/
def runScalarLanes (loop : SoaVecLoop) (memSrc : Mem) (idxs : List Nat) (cur : Mem) : Mem :=
  idxs.foldl (fun m i => stepScalarLane loop memSrc m i) cur

/-- Reference scalar loop execution over `0, 1, ..., card - 1`. -/
def evalSoaLoopScalar (loop : SoaVecLoop) (m : Mem) : Mem :=
  runScalarLanes loop m (List.range loop.card) m

/-- Execute one `v128` SIMD chunk `chunkIdx` (processing `lanes` contiguous lanes
    `base, base + 1, ..., base + lanes - 1` simultaneously in one 16-byte `v128` register!). -/
def stepVec128Chunk (loop : SoaVecLoop) (memSrc cur : Mem) (chunkIdx : Nat) : Mem :=
  let lanes := loop.width.lanes
  let base := chunkIdx * lanes
  let eb := loop.width.elemBytes
  -- Pack all `lanes` updated lane bytes into one 16-byte `v128` word and store in one 16-byte `v128.store`!
  let vecBytes : List UInt8 :=
    (List.range lanes).flatMap (fun k =>
      let idx := base + k
      let dOff := loop.dstOff + idx * eb
      let sOff := loop.srcOff + idx * eb
      let dVal := decodeLEBytes (readStateBytes cur dOff eb)
      let sVal := decodeLEBytes (readStateBytes memSrc sOff eb)
      encodeLEBytes eb (applySimdLaneOp eb loop.op dVal sVal))
  writeStateBytes cur (loop.dstOff + base * eb) vecBytes

/-- Vectorized `v128` main loop (`card / lanes` 16-byte chunks) followed by exact scalar
    tail loop (`card % lanes` remaining elements). -/
def evalSoaLoopVec128 (loop : SoaVecLoop) (m : Mem) : Mem :=
  let lanes := loop.width.lanes
  let nChunks := loop.card / lanes
  let tailStart := nChunks * lanes
  let tailLen := loop.card % lanes
  let afterMain := (List.range nChunks).foldl (fun cur ch => stepVec128Chunk loop m cur ch) m
  let tailIdxs := (List.range tailLen).map (fun k => tailStart + k)
  runScalarLanes loop m tailIdxs afterMain

/-- Total loop iteration count executed by `evalSoaLoopVec128`. -/
def vecLoopIterations (loop : SoaVecLoop) : Nat :=
  loop.card / loop.width.lanes + loop.card % loop.width.lanes

/-! ## 2. Exact Bit-for-Bit Vectorization Equivalence Proof -/

private theorem writeStateBytes_append (m : Mem) (off : Nat) (bs1 bs2 : List UInt8)
    (h : off + bs1.length + bs2.length ≤ (byteList m.state).length) :
    writeStateBytes (writeStateBytes m off bs1) (off + bs1.length) bs2 =
      writeStateBytes m off (bs1 ++ bs2) := by
  unfold writeStateBytes writeSegBytes
  simp only [getSeg, setSeg, byteList_ofBytesList]
  congr 1
  congr 1
  have hlen1 : ((byteList m.state).take off ++ bs1).length = off + bs1.length := by
    simp [List.length_take]; omega
  have htake : ((byteList m.state).take off ++ bs1 ++ (byteList m.state).drop (off + bs1.length)).take (off + bs1.length) =
      (byteList m.state).take off ++ bs1 := by
    rw [List.take_left' hlen1]
  have hdrop : ((byteList m.state).take off ++ bs1 ++ (byteList m.state).drop (off + bs1.length)).drop (off + bs1.length + bs2.length) =
      (byteList m.state).drop (off + (bs1 ++ bs2).length) := by
    rw [List.drop_append, List.drop_eq_nil_of_le (by rw [hlen1]; omega), List.nil_append,
        hlen1, List.drop_drop, List.length_append]
    congr 1; omega
  rw [htake, hdrop]
  simp only [List.append_assoc]

private theorem stepVec128Chunk_eq_scalar_block (loop : SoaVecLoop) (memSrc cur : Mem)
    (base count : Nat)
    (hbound : loop.dstOff + (base + count) * loop.width.elemBytes ≤ (byteList cur.state).length) :
    let eb := loop.width.elemBytes
    let blockBytes : List UInt8 :=
      (List.range count).flatMap (fun k =>
        let idx := base + k
        let dVal := decodeLEBytes (readStateBytes cur (loop.dstOff + idx * eb) eb)
        let sVal := decodeLEBytes (readStateBytes memSrc (loop.srcOff + idx * eb) eb)
        encodeLEBytes eb (applySimdLaneOp eb loop.op dVal sVal))
    writeStateBytes cur (loop.dstOff + base * eb) blockBytes =
      runScalarLanes loop memSrc ((List.range count).map (fun k => base + k)) cur := by
  induction count with
  | zero =>
      simp only [List.range_zero, List.flatMap_nil, List.map_nil, runScalarLanes, List.foldl_nil]
      unfold writeStateBytes writeSegBytes
      simp only [getSeg, setSeg, List.length_nil, Nat.add_zero, List.append_nil, List.take_append_drop]
      cases cur; simp [ofBytesList_byteList]
  | succ k ih =>
      have hbound_k : loop.dstOff + (base + k) * loop.width.elemBytes ≤ (byteList cur.state).length := by
        have : (base + k) * loop.width.elemBytes ≤ (base + (k + 1)) * loop.width.elemBytes :=
          Nat.mul_le_mul_right _ (by omega)
        omega
      have hih := ih hbound_k
      let eb := loop.width.elemBytes
      let prefBytes : List UInt8 :=
        (List.range k).flatMap (fun j =>
          let idx := base + j
          let dVal := decodeLEBytes (readStateBytes cur (loop.dstOff + idx * eb) eb)
          let sVal := decodeLEBytes (readStateBytes memSrc (loop.srcOff + idx * eb) eb)
          encodeLEBytes eb (applySimdLaneOp eb loop.op dVal sVal))
      have hpref_len : prefBytes.length = k * eb := by
        have hlen_gen : ∀ (l : List Nat),
            (l.flatMap (fun j =>
              let idx := base + j
              let dVal := decodeLEBytes (readStateBytes cur (loop.dstOff + idx * eb) eb)
              let sVal := decodeLEBytes (readStateBytes memSrc (loop.srcOff + idx * eb) eb)
              encodeLEBytes eb (applySimdLaneOp eb loop.op dVal sVal))).length = l.length * eb := by
          intro l
          induction l with
          | nil => simp
          | cons hd tl ihl =>
              simp [List.flatMap_cons, List.length_append, encodeLEBytes_length, ihl, Nat.succ_mul]
              omega
        simpa [prefBytes, List.length_range] using hlen_gen (List.range k)
      let lastBytes : List UInt8 :=
        let idx := base + k
        let dVal := decodeLEBytes (readStateBytes cur (loop.dstOff + idx * eb) eb)
        let sVal := decodeLEBytes (readStateBytes memSrc (loop.srcOff + idx * eb) eb)
        encodeLEBytes eb (applySimdLaneOp eb loop.op dVal sVal)
      have hlast_len : lastBytes.length = eb := encodeLEBytes_length eb _
      -- On the RHS, `runScalarLanes` over `range (k + 1)` does `range k` then `stepScalarLane ... (base + k)`
      have hrange_succ : (List.range (k + 1)).map (fun j => base + j) =
          (List.range k).map (fun j => base + j) ++ [base + k] := by
        rw [List.range_succ, List.map_append]; rfl
      have hflat_succ :
          (List.range (k + 1)).flatMap (fun j =>
            let idx := base + j
            let dVal := decodeLEBytes (readStateBytes cur (loop.dstOff + idx * eb) eb)
            let sVal := decodeLEBytes (readStateBytes memSrc (loop.srcOff + idx * eb) eb)
            encodeLEBytes eb (applySimdLaneOp eb loop.op dVal sVal)) =
          prefBytes ++ lastBytes := by
        rw [List.range_succ, List.flatMap_append]
        simp [prefBytes, lastBytes]
      dsimp only
      rw [hflat_succ, hrange_succ]
      unfold runScalarLanes
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      change writeStateBytes cur (loop.dstOff + base * eb) (prefBytes ++ lastBytes) =
        stepScalarLane loop memSrc (runScalarLanes loop memSrc ((List.range k).map (fun j => base + j)) cur) (base + k)
      rw [← hih]
      -- Show reading `(base + k) * eb` after writing `[base * eb, (base + k) * eb)` is unchanged!
      have hdisj_read :
          readStateBytes (writeStateBytes cur (loop.dstOff + base * eb) prefBytes)
            (loop.dstOff + (base + k) * eb) eb =
          readStateBytes cur (loop.dstOff + (base + k) * eb) eb := by
        apply readStateBytes_writeStateBytes_disj
        · rw [hpref_len]
          have : loop.dstOff + base * eb + k * eb = loop.dstOff + (base + k) * eb := by
            rw [Nat.add_mul]; omega
          rw [this]; exact hbound_k
        · have : loop.dstOff + (base + k) * eb + eb = loop.dstOff + (base + (k + 1)) * eb := by
            simp only [Nat.add_mul, Nat.one_mul]; omega
          rw [this]; exact hbound
        · left
          rw [hpref_len]
          simp only [Nat.add_mul]; omega
      unfold stepScalarLane
      dsimp only
      rw [hdisj_read]
      change writeStateBytes cur (loop.dstOff + base * eb) (prefBytes ++ lastBytes) =
        writeStateBytes (writeStateBytes cur (loop.dstOff + base * eb) prefBytes)
          (loop.dstOff + (base + k) * eb) lastBytes
      have hoff_eq : loop.dstOff + (base + k) * eb = loop.dstOff + base * eb + prefBytes.length := by
        rw [hpref_len, Nat.add_mul]; omega
      rw [hoff_eq]
      symm
      apply writeStateBytes_append
      rw [hpref_len, hlast_len]
      have : loop.dstOff + base * eb + k * eb + eb = loop.dstOff + (base + (k + 1)) * eb := by
        simp only [Nat.add_mul, Nat.one_mul]; omega
      rw [this]; exact hbound

private theorem stepScalarLane_state_length (loop : SoaVecLoop) (memSrc cur : Mem) (idx : Nat)
    (h : loop.dstOff + (idx + 1) * loop.width.elemBytes ≤ (byteList cur.state).length) :
    (byteList (stepScalarLane loop memSrc cur idx).state).length = (byteList cur.state).length := by
  unfold stepScalarLane
  apply writeStateBytes_state_length
  rw [encodeLEBytes_length]
  rw [Nat.add_mul, Nat.one_mul] at h
  omega

private theorem runScalarLanes_state_length (loop : SoaVecLoop) (memSrc cur : Mem)
    (idxs : List Nat)
    (h : ∀ i ∈ idxs, loop.dstOff + (i + 1) * loop.width.elemBytes ≤ (byteList cur.state).length) :
    (byteList (runScalarLanes loop memSrc idxs cur).state).length = (byteList cur.state).length := by
  unfold runScalarLanes
  induction idxs generalizing cur with
  | nil => rfl
  | cons i rest ih =>
      simp only [List.foldl_cons]
      have h1 := stepScalarLane_state_length loop memSrc cur i (h i (List.mem_cons_self ..))
      rw [ih (stepScalarLane loop memSrc cur i) (fun j hj => by
        rw [h1]; exact h j (List.mem_cons_of_mem _ hj)), h1]

/-- **Theorem 1 (`declSimd_vectorize_exact`)**:
    For EVERY `SoaVecLoop` (`i32x4`, `i16x8`, or `i8x16`) fitting in `m.state` and EVERY
    cardinality `N ≥ 0` (including non-multiples of 4, 8, 16), executing the vectorized
    `v128` main loop + scalar tail loop (`evalSoaLoopVec128`) produces a **bit-identical**
    `Mem` and `stateHash` to the scalar loop (`evalSoaLoopScalar`)! -/
theorem declSimd_vectorize_exact (loop : SoaVecLoop) (m : Mem)
    (hfit : loop.dstOff + loop.card * loop.width.elemBytes ≤ (byteList m.state).length) :
    evalSoaLoopVec128 loop m = evalSoaLoopScalar loop m ∧
    stateHash (evalSoaLoopVec128 loop m) = stateHash (evalSoaLoopScalar loop m) := by
  have heq : evalSoaLoopVec128 loop m = evalSoaLoopScalar loop m := by
    unfold evalSoaLoopVec128 evalSoaLoopScalar
    dsimp only
    let lanes := loop.width.lanes
    let nChunks := loop.card / lanes
    -- Prove by induction on `c ≤ nChunks` that `c` vector chunks equal `List.range (c * lanes)` scalar steps!
    have hchunks : ∀ c ≤ nChunks,
        (List.range c).foldl (fun cur ch => stepVec128Chunk loop m cur ch) m =
          runScalarLanes loop m (List.range (c * lanes)) m := by
      intro c
      induction c with
      | zero => intro _; simp [runScalarLanes]
      | succ c ih =>
          intro hcle
          rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
          rw [ih (by omega)]
          have hlen_cur : (byteList (runScalarLanes loop m (List.range (c * lanes)) m).state).length =
              (byteList m.state).length := by
            apply runScalarLanes_state_length
            intro i hi
            have hilt : i < c * lanes := List.mem_range.mp hi
            have hcle_card : c * lanes ≤ loop.card :=
              Nat.le_trans (Nat.mul_le_mul_right lanes (Nat.le_of_succ_le hcle))
                (Nat.div_mul_le_self loop.card lanes)
            have hmul : (i + 1) * loop.width.elemBytes ≤ loop.card * loop.width.elemBytes :=
              Nat.mul_le_mul_right _ (by omega)
            omega
          have hbound_ch : loop.dstOff + (c * lanes + lanes) * loop.width.elemBytes ≤
              (byteList (runScalarLanes loop m (List.range (c * lanes)) m).state).length := by
            rw [hlen_cur]
            have hle_card : (c + 1) * lanes ≤ loop.card :=
              Nat.le_trans (Nat.mul_le_mul_right lanes hcle)
                (Nat.div_mul_le_self loop.card lanes)
            have hmul : (c * lanes + lanes) * loop.width.elemBytes ≤ loop.card * loop.width.elemBytes := by
              rw [← Nat.succ_mul]
              exact Nat.mul_le_mul_right _ hle_card
            omega
          have hstep := stepVec128Chunk_eq_scalar_block loop m
            (runScalarLanes loop m (List.range (c * lanes)) m) (c * lanes) lanes hbound_ch
          unfold stepVec128Chunk
          rw [hstep]
          unfold runScalarLanes
          rw [← List.foldl_append]
          congr 1
          -- `List.range (c * lanes) ++ (List.range lanes).map (c * lanes + ·) = List.range ((c + 1) * lanes)`
          rw [Nat.succ_mul]
          rw [List.range_add]
    rw [hchunks nChunks (Nat.le_refl _)]
    unfold runScalarLanes
    rw [← List.foldl_append]
    congr 1
    have hsplit : nChunks * lanes + loop.card % lanes = loop.card := by
      have := Nat.div_add_mod loop.card lanes
      rw [Nat.mul_comm] at this
      exact this
    rw [← List.range_add, hsplit]
  exact ⟨heq, congrArg stateHash heq⟩

/-- **Theorem 2 (`declSimd_iter_reduction`)**:
    Vectorizing a contiguous SoA loop reduces iteration count to `N / lanes + N % lanes ≤ N`
    (with exact `lanes`-fold iteration reduction on the main vector loop). -/
theorem declSimd_iter_reduction (loop : SoaVecLoop) :
    vecLoopIterations loop ≤ loop.card ∧
    loop.card / loop.width.lanes * loop.width.lanes + loop.card % loop.width.lanes = loop.card := by
  unfold vecLoopIterations
  have hpos := loop.width.lanes_pos
  have hdm := Nat.div_add_mod loop.card loop.width.lanes
  rw [Nat.mul_comm] at hdm
  constructor
  · have hge1 : 1 ≤ loop.width.lanes := hpos
    have hmul : loop.card / loop.width.lanes ≤ loop.card / loop.width.lanes * loop.width.lanes :=
      Nat.le_mul_of_pos_right _ hpos
    omega
  · exact hdm

/-! ## 4. Sound Disjointness Check, `AuditWasm` `v128` Emitter (ALL 4 Ops), & `DeclProg` Bridge -/

/-- Exact disjointness guard for `src`-reading SIMD loops:
    for `.xorSrc` and `.wrapAddSrc`, `[dstOff, dstOff + totalBytes)` and `[srcOff, srcOff + totalBytes)`
    MUST be strictly byte-range disjoint so scalar iteration order cannot create loop-carried
    dependencies that diverge from 16-byte `v128.load` vectorization! -/
def simdLoopDisjoint (loop : SoaVecLoop) : Bool :=
  let totalBytes := loop.card * loop.width.elemBytes
  match loop.op with
  | .xorConst _ | .wrapAddConst _ => true
  | .xorSrc | .wrapAddSrc =>
      decide (loop.dstOff + totalBytes ≤ loop.srcOff || loop.srcOff + totalBytes ≤ loop.dstOff)

/-- Splat a `k`-byte constant across all 16 bytes of a `BitVec 128` literal. -/
def splatConstToV128 (eb c : Nat) : BitVec 128 :=
  let mask := (1 <<< (eb * 8)) - 1
  let lane := c &&& mask
  let lanes := 16 / eb
  let rec go (i : Nat) (acc : Nat) : Nat :=
    match i with
    | 0 => acc
    | n + 1 => go n (acc ||| (lane <<< (n * eb * 8)))
  BitVec.ofNat 128 (go lanes 0)

/-- Scalar `Ty` matching a `VecLaneWidth`. -/
def VecLaneWidth.scalarTy : VecLaneWidth → Ty
  | .i32x4 => .i32
  | .i16x8 => .i16
  | .i8x16 => .i8

/-- Raw builder for the `(scalarMod, v128SimdMod)` `AuditModule` pair. -/
def buildSimdAuditPairRaw (L : MemoryLayout) (loop : SoaVecLoop) : AuditModule × AuditModule :=
  let eb := loop.width.elemBytes
  let lanes := loop.width.lanes
  let totalBytes := loop.card * eb
  let mainBytes := (loop.card / lanes) * 16
  let sLoad : AuditInstr :=
    match loop.width with
    | .i32x4 => .i32Load 0 0
    | .i16x8 => .i32Load16u 0 0
    | .i8x16 => .i32Load8u 0 0
  let sStore : AuditInstr :=
    match loop.width with
    | .i32x4 => .i32Store 0 0
    | .i16x8 => .i32Store16 0 0
    | .i8x16 => .i32Store8 0 0
  let sOp : AuditInstr :=
    match loop.op with
    | .wrapAddConst _ | .wrapAddSrc => .i32Add
    | .xorConst _ | .xorSrc => .i32Xor
  let vOp : AuditInstr :=
    match loop.op, loop.width with
    | .wrapAddConst _, .i32x4 | .wrapAddSrc, .i32x4 => .v128Add32
    | .wrapAddConst _, .i16x8 | .wrapAddSrc, .i16x8 => .v128Add16
    | .wrapAddConst _, .i8x16 | .wrapAddSrc, .i8x16 => .v128Add8
    | .xorConst _, _ | .xorSrc, _ => .v128Xor
  let sRhs : List AuditInstr :=
    match loop.op with
    | .wrapAddConst c | .xorConst c => [.i32Const (BitVec.ofNat 32 c)]
    | .wrapAddSrc | .xorSrc =>
        [.localGet 0, .i32Const (BitVec.ofNat 32 loop.srcOff), .i32Add, sLoad]
  let vRhs : List AuditInstr :=
    match loop.op with
    | .wrapAddConst c | .xorConst c => [.v128Const (splatConstToV128 eb c)]
    | .wrapAddSrc | .xorSrc =>
        [.localGet 0, .i32Const (BitVec.ofNat 32 loop.srcOff), .i32Add, .v128Load 0 0]
  let dstAddrCode : List AuditInstr :=
    [.localGet 0, .i32Const (BitVec.ofNat 32 loop.dstOff), .i32Add]
  let scalarLoopCode : List AuditInstr :=
    [.block [] [], .loop [] [],
     .localGet 0, .i32Const (BitVec.ofNat 32 totalBytes), .i32GeU, .brIf 1] ++
    dstAddrCode ++ dstAddrCode ++ [sLoad] ++ sRhs ++ [sOp, sStore] ++
    [.localGet 0, .i32Const (BitVec.ofNat 32 eb), .i32Add, .localSet 0,
     .br 0, .end_, .end_]
  let vecLoopCode : List AuditInstr :=
    [.block [] [], .loop [] [],
     .localGet 0, .i32Const (BitVec.ofNat 32 mainBytes), .i32GeU, .brIf 1] ++
    dstAddrCode ++ dstAddrCode ++ [.v128Load 0 0] ++ vRhs ++ [vOp, .v128Store 0 0] ++
    [.localGet 0, .i32Const 16, .i32Add, .localSet 0,
     .br 0, .end_, .end_]
  let scBody : List AuditInstr :=
    [.i32Const 0, .localSet 0] ++ scalarLoopCode ++ [.i32Const 0]
  let smBody : List AuditInstr :=
    [.i32Const 0, .localSet 0] ++ vecLoopCode ++ scalarLoopCode ++ [.i32Const 0]
  let mkMod (body : List AuditInstr) : AuditModule :=
    { types := [([], [.i32])]
      funcTypeIdx := [0]
      funcLocals := [[.i32]]
      funcBodies := [body]
      memPages := wasmPagesOf L
      globals := []
      exports := [("step", 0)]
      dataSegs := [] }
  (mkMod scBody, mkMod smBody)

/-- Emit a certified `AuditModule` pair `(scalarMod, v128SimdMod)` for ALL 4 SIMD loop ops
    (`.wrapAddConst`, `.wrapAddSrc`, `.xorConst`, `.xorSrc`) across ALL 3 lane widths
    (`i32x4` → `v128Add32`, `i16x8` → `v128Add16`, `i8x16` → `v128Add8`, plus `v128Xor`),
    strictly enforcing `L.valid`, in-bounds, `simdLoopDisjoint`, `wellFormedAudit`, and
    `passesBinaryAudit` on BOTH emitted modules! -/
def emitSimdAuditPair (L : MemoryLayout) (loop : SoaVecLoop) : Option (AuditModule × AuditModule) :=
  let totalBytes := loop.card * loop.width.elemBytes
  if !L.valid || !simdLoopDisjoint loop ||
     loop.dstOff + totalBytes > L.stateBytes ||
     loop.srcOff + totalBytes > L.stateBytes then
    none
  else
    let p := buildSimdAuditPairRaw L loop
    if wellFormedAudit p.1 && wellFormedAudit p.2 &&
       passesBinaryAudit (encodeWasm p.1) && passesBinaryAudit (encodeWasm p.2) then
      some p
    else
      none

/-- **Theorem 3 (`emitSimdAuditPair_disjoint_and_audited`)**:
    Every `(scMod, smMod)` pair accepted by `emitSimdAuditPair L loop` guarantees:
    1. `simdLoopDisjoint loop = true` (zero overlapping `dst`/`src` loop-carried aliasing!);
    2. Both `dst` and `src` ranges fit strictly inside `L.stateBytes`;
    3. Both `scMod` and `smMod` pass `wellFormedAudit = true` and `passesBinaryAudit = true`! -/
theorem emitSimdAuditPair_disjoint_and_audited (L : MemoryLayout) (loop : SoaVecLoop)
    (scMod smMod : AuditModule)
    (h : emitSimdAuditPair L loop = some (scMod, smMod)) :
    simdLoopDisjoint loop = true ∧
    loop.dstOff + loop.card * loop.width.elemBytes ≤ L.stateBytes ∧
    loop.srcOff + loop.card * loop.width.elemBytes ≤ L.stateBytes ∧
    wellFormedAudit scMod = true ∧
    wellFormedAudit smMod = true ∧
    passesBinaryAudit (encodeWasm scMod) = true ∧
    passesBinaryAudit (encodeWasm smMod) = true := by
  unfold emitSimdAuditPair at h
  dsimp only at h
  split at h
  · cases h
  · rename_i hbad
    split at h
    · rename_i haud
      injection h with hpair
      have hsc : (buildSimdAuditPairRaw L loop).1 = scMod := congrArg Prod.fst hpair
      have hsm : (buildSimdAuditPairRaw L loop).2 = smMod := congrArg Prod.snd hpair
      rw [← hsc, ← hsm]
      simp only [Bool.or_eq_true, Bool.not_eq_true', decide_eq_true_eq, not_or] at hbad
      simp only [Bool.and_eq_true] at haud
      have hdisj : simdLoopDisjoint loop = true := by
        cases hd : simdLoopDisjoint loop <;> simp [hd] at hbad ⊢
      refine ⟨hdisj, by omega, by omega, haud.1.1.1, haud.1.1.2, haud.1.2, haud.2⟩
    · cases h

/-- Emit a `CoreProg` pair `(scalarProg, v128SimdProg)` for a contiguous SoA XOR loop
    (`xorConst` or `xorSrc`) strictly enforcing `simdLoopDisjoint`. -/
def emitSimdCorePair (L : MemoryLayout) (loop : SoaVecLoop) : Option (CoreProg × CoreProg) :=
  let eb := loop.width.elemBytes
  let lanes := loop.width.lanes
  let sTy := loop.width.scalarTy
  let totalBytes := loop.card * eb
  let nChunks := loop.card / lanes
  let mainBytes := nChunks * 16
  if !simdLoopDisjoint loop ||
     loop.dstOff + totalBytes > L.stateBytes ||
     loop.srcOff + totalBytes > L.stateBytes then
    none
  else
    let stSlice : SliceRef := { seg := .state, off := 0, len := L.stateBytes, isMut := true }
    let scalarExpr (offVar : CoreExpr) : Option CoreExpr :=
      match loop.op with
      | .xorConst c =>
          some (.binop sTy .bxor (.loadE .state (.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 loop.dstOff)) offVar) sTy)
                                 (.lit sTy (BitVec.ofNat 128 c)))
      | .xorSrc =>
          some (.binop sTy .bxor (.loadE .state (.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 loop.dstOff)) offVar) sTy)
                                 (.loadE .state (.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 loop.srcOff)) offVar) sTy))
      | _ => none
    let vecExpr (offVar : CoreExpr) : Option CoreExpr :=
      match loop.op with
      | .xorConst c =>
          some (.binop .v128 .bxor (.loadE .state (.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 loop.dstOff)) offVar) .v128)
                                   (.lit .v128 (splatConstToV128 eb c)))
      | .xorSrc =>
          some (.binop .v128 .bxor (.loadE .state (.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 loop.dstOff)) offVar) .v128)
                                   (.loadE .state (.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 loop.srcOff)) offVar) .v128))
      | _ => none
    match scalarExpr (.var "off"), vecExpr (.var "off") with
    | some se, some ve =>
        let dstAddr := CoreExpr.binop .i32 .add (.lit .i32 (BitVec.ofNat 128 loop.dstOff)) (.var "off")
        let scalarBody : CoreStmt :=
          .seq (.assign "off" (.lit .i32 0))
          (.seq (.whileStmt (.binop .i32 .lt (.var "off") (.lit .i32 (BitVec.ofNat 128 totalBytes)))
                  (.seq (.store stSlice dstAddr sTy se)
                        (.assign "off" (.binop .i32 .add (.var "off") (.lit .i32 (BitVec.ofNat 128 eb))))))
                (.returnStmt (.lit .i32 0)))
        let simdBody : CoreStmt :=
          .seq (.assign "off" (.lit .i32 0))
          (.seq (.whileStmt (.binop .i32 .lt (.var "off") (.lit .i32 (BitVec.ofNat 128 mainBytes)))
                  (.seq (.store stSlice dstAddr .v128 ve)
                        (.assign "off" (.binop .i32 .add (.var "off") (.lit .i32 16)))))
          (.seq (.whileStmt (.binop .i32 .lt (.var "off") (.lit .i32 (BitVec.ofNat 128 totalBytes)))
                  (.seq (.store stSlice dstAddr sTy se)
                        (.assign "off" (.binop .i32 .add (.var "off") (.lit .i32 (BitVec.ofNat 128 eb))))))
                (.returnStmt (.lit .i32 0))))
        let mkFn (body : CoreStmt) : CoreFn :=
          { name := "step", kind := .step, isComptime := false,
            params := [], slices := [stSlice], locals := [("off", .i32)],
            retTy := .i32, body := body }
        some ({ fns := [mkFn scalarBody], tableBytes := ByteArray.empty },
              { fns := [mkFn simdBody], tableBytes := ByteArray.empty })
    | _, _ => none

private def declExprMentionsField (fname : String) : Nat → DeclExpr → Bool
  | 0, _ => true  -- conservative fail-closed on deep nesting
  | fuel + 1, e =>
      match e with
      | .var nm => nm == fname
      | .indexGet base idx => base == fname || declExprMentionsField fname fuel idx
      | .entityField base idx _ => base == fname || declExprMentionsField fname fuel idx
      | .fieldGet base _ => declExprMentionsField fname fuel base
      | .sliceAll base _ => base == fname
      | .vec3Lit x y z =>
          declExprMentionsField fname fuel x || declExprMentionsField fname fuel y || declExprMentionsField fname fuel z
      | .binop _ a b => declExprMentionsField fname fuel a || declExprMentionsField fname fuel b
      | .unop _ a => declExprMentionsField fname fuel a
      | .call _ args => args.any (declExprMentionsField fname fuel)
      | .letE _ v b => declExprMentionsField fname fuel v || declExprMentionsField fname fuel b
      | .ifE c t e =>
          declExprMentionsField fname fuel c || declExprMentionsField fname fuel t || declExprMentionsField fname fuel e
      | .matchE sc arms =>
          declExprMentionsField fname fuel sc || arms.any (fun p => declExprMentionsField fname fuel p.2)
      | .repeatE _ _ init b => declExprMentionsField fname fuel init || declExprMentionsField fname fuel b
      | .foldE _ _ _ init b => declExprMentionsField fname fuel init || declExprMentionsField fname fuel b
      | .forExpr _ _ b => declExprMentionsField fname fuel b
      | .soacMap _ _ b => declExprMentionsField fname fuel b
      | .soacReduce _ init src => declExprMentionsField fname fuel init || declExprMentionsField fname fuel src
      | .soacScan _ init src => declExprMentionsField fname fuel init || declExprMentionsField fname fuel src
      | .soacScatter _ dst iv src =>
          dst == fname || declExprMentionsField fname fuel iv || declExprMentionsField fname fuel src
      | .lit _ | .boolLit _ | .strLit _ => false

private def dynStmtMentionsField (fname : String) : Nat → DynStmt → Bool
  | 0, _ => true  -- conservative fail-closed on deep nesting
  | fuel + 1, st =>
      match st with
      | .letS _ v => declExprMentionsField fname fuel v
      | .shear tgt _ rhs =>
          let tHit :=
            match tgt with
            | .fieldT fn _ => fn == fname
            | .varT vn => vn == fname
            | .entityT en _ _ => en == fname
          tHit || declExprMentionsField fname fuel rhs
      | .flux fn _ _ amt => fn == fname || declExprMentionsField fname fuel amt
      | .forEach _ _ body => body.any (dynStmtMentionsField fname fuel)
      | .forEdge _ _ _ body => body.any (dynStmtMentionsField fname fuel)
      | .spawn _ init => declExprMentionsField fname fuel init
      | .retire _ _ => false
      | .pushChan _ v => declExprMentionsField fname fuel v
      | .popChan _ _ => false

private def dynStmtModifiesVar (v : String) : Nat → DynStmt → Bool
  | 0, _ => true  -- conservative fail-closed on deep nesting
  | fuel + 1, st =>
      match st with
      | .letS nm _ => nm == v
      | .popChan nm _ => nm == v
      | .shear (.varT nm) _ _ => nm == v
      | .forEach iv _ body => iv == v || body.any (dynStmtModifiesVar v fuel)
      | .forEdge uv vv _ body => uv == v || vv == v || body.any (dynStmtModifiesVar v fuel)
      | _ => false

private def isSimdRate1xClock (items : List WorldItem) (clkName : String) : Bool :=
  items.any (fun it =>
    match it with
    | .clockDecl cd => cd.name == clkName && cd.rate == .rate1x
    | _ => false)

private def widthOfSimdDeclTy : DeclTy → Option VecLaneWidth
  | .i32 | .u32 => some .i32x4
  | .i16 | .u16 | .fix16 => some .i16x8
  | .i8 | .u8 => some .i8x16
  | _ => none  -- excludes `.bool`, `.i64`, `.u64`, `.hv4k`, compound types

private def findSimdFieldCol (items : List WorldItem) (abi : RichAbiMap)
    (fname dom : String) : Option (SoaColumn × VecLaneWidth) := do
  let fd ← items.findSome? (fun it =>
    match it with
    | .fieldDecl fd => if fd.name == fname then some fd else none
    | _ => none)
  if fd.indexSet != dom then none
  let w ← widthOfSimdDeclTy fd.ty
  let col ← abi.columns.find? (fun c => c.colName == "field." ++ fname && c.seg == .state)
  if col.card == 0 || col.elemBytes != w.elemBytes then none
  some (col, w)

private def dropAtPos (pos cur : Nat) : List DynStmt → List DynStmt
  | [] => []
  | x :: xs => if cur == pos then dropAtPos pos (cur + 1) xs else x :: dropAtPos pos (cur + 1) xs

private def extractSimdFromBody (items : List WorldItem) (abi : RichAbiMap)
    (idxVar dom : String) (fullBody : List DynStmt) : Nat → List DynStmt → List SoaVecLoop
  | _, [] => []
  | pos, st :: rest =>
      let siblings := dropAtPos pos 0 fullBody
      let one : Option SoaVecLoop :=
        match st with
        | .shear (.fieldT fname targetIdx) sop rhs => do
            if targetIdx != idxVar then none
            if siblings.any (dynStmtModifiesVar idxVar 64) then none
            if siblings.any (dynStmtMentionsField fname 64) then none
            let (col, w) ← findSimdFieldCol items abi fname dom
            match sop, rhs with
            | .addEq, .lit k =>
                some { width := w, op := .wrapAddConst k, dstOff := col.off, srcOff := col.off, card := col.card }
            | .xorEq, .lit k =>
                some { width := w, op := .xorConst k, dstOff := col.off, srcOff := col.off, card := col.card }
            | .addEq, .indexGet srcName (.var srcIdx) => do
                if srcIdx != idxVar || srcName == fname then none
                if siblings.any (dynStmtMentionsField srcName 64) then none
                let (srcCol, srcW) ← findSimdFieldCol items abi srcName dom
                if srcW != w || srcCol.card != col.card then none
                let loop : SoaVecLoop :=
                  { width := w, op := .wrapAddSrc, dstOff := col.off, srcOff := srcCol.off, card := col.card }
                if simdLoopDisjoint loop then some loop else none
            | .xorEq, .indexGet srcName (.var srcIdx) => do
                if srcIdx != idxVar || srcName == fname then none
                if siblings.any (dynStmtMentionsField srcName 64) then none
                let (srcCol, srcW) ← findSimdFieldCol items abi srcName dom
                if srcW != w || srcCol.card != col.card then none
                let loop : SoaVecLoop :=
                  { width := w, op := .xorSrc, dstOff := col.off, srcOff := srcCol.off, card := col.card }
                if simdLoopDisjoint loop then some loop else none
            | _, _ => none
        | _ => none
      let tail := extractSimdFromBody items abi idxVar dom fullBody (pos + 1) rest
      match one with
      | some lp => lp :: tail
      | none => tail

/-- Auto-detect vectorizable unit-stride `for a: Dom { shear f[a] += k / ^= k / += g[a] / ^= g[a] }`
    loops directly from a checked `.Wrela 2.0` `DeclProg` via `buildRichAbi`:
    - Explicitly gates on `checkDeclProg p = true` and `.rate1x` clocks,
    - Excludes `.bool` fields (only integer/fixed-point `i8`/`u8`/`i16`/`u16`/`fix16`/`i32`/`u32`),
    - Verifies exact index variable binding (`targetIdx == idxVar`) and exact domain (`fd.indexSet == dom`),
    - Rejects any sibling statement that mutates/rebinds `idxVar` (`shear i += 1`, `let i = ...`, etc.)
      or reads/writes `f` (or `g`),
    - Enforces `simdLoopDisjoint` on every two-operand loop. -/
def detectSimdLoopsFromDecl (p : DeclProg) : Option (MemoryLayout × List SoaVecLoop) := do
  if !checkDeclProg p then none
  let (abi, L) ← buildRichAbi p
  let loops := p.items.flatMap (fun it =>
    match it with
    | .dynamicsDecl d =>
        if !isSimdRate1xClock p.items d.clk then []
        else
          d.body.flatMap (fun st =>
            match st with
            | .forEach idxVar dom body => extractSimdFromBody p.items abi idxVar dom body 0 body
            | _ => [])
    | _ => [])
  some (L, loops)

end WrelaSpec
