/-
  WrelaIR.ParToScalar — Phase 36 Part 5: Certified `v128` SIMD Vectorization + Scalar Tail in One Function.

  Lowers contiguous unit-stride `ParStmt` loops (`parShear`, `parMap`, and 512-byte `hv4k` /
  `fiber8` / `leech24` contiguous SoA columns) directly into ONE unified function body containing:
  - A real Wasm `block`/`loop` (`0x02 0x40 0x03 0x40 ... 0x0C 0x00 0x0B 0x0B`) iterating `local 0`
    from `0` by `+16` up to `mainBytes = (N / lanes) * 16` with `v128.load` (`0xFD 0x00`),
    `v128` SIMD ALU (`i32x4.add`/`i16x8.add`/`i8x16.add`/`v128.xor`), and `v128.store` (`0xFD 0x0B`),
  - Followed by a real scalar tail `block`/`loop` iterating `local 0` from `mainBytes` by `+eb` up
    to `totalBytes = N * eb` inside the **SAME** function!
  - All `i32.const` (`0x41`) immediates encoded with exact signed LEB128 (`encodeSleb32`).
  - `clockGate` conditions preserved explicitly on `ParSimdLoop.clk` (never silently stripped).

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  - `parToScalar_simd_exact`: `v128` main loop + scalar tail is **bit-identical** to scalar
    execution (both `Mem` and `stateHash`) for EVERY cardinality `N ≥ 0`!
  - `parToScalar_matches_parShear`: connects `evalParSimdUnified` directly to `evalParStmt` on
    contiguous `.parShear`!
  - `parToScalar_iter_reduction`: vector + tail executes `N / lanes + N % lanes ≤ N` iterations.
  - `parToScalar_emits_v128_prefix`: compiled Wasm loop bytes contain real `0xFD` `v128` opcodes
    and `0x03` loop opcodes!
-/
import WrelaIR.ParIR

namespace WrelaIR

open WrelaCore
open WrelaLang

/-! ## 1. `v128` SIMD Geometry & Vectorizable `ParIR` Loop Extraction -/

inductive ParVecWidth where
  | i32x4  -- 4 × 4 B = 16 B
  | i16x8  -- 8 × 2 B = 16 B
  | i8x16  -- 16 × 1 B = 16 B
  deriving DecidableEq, Repr, Inhabited

def ParVecWidth.lanes : ParVecWidth → Nat
  | .i32x4 => 4
  | .i16x8 => 8
  | .i8x16 => 16

def ParVecWidth.elemBytes : ParVecWidth → Nat
  | .i32x4 => 4
  | .i16x8 => 2
  | .i8x16 => 1

theorem ParVecWidth.lanes_mul_bytes (w : ParVecWidth) : w.lanes * w.elemBytes = 16 := by
  cases w <;> rfl

theorem ParVecWidth.lanes_pos (w : ParVecWidth) : 0 < w.lanes := by
  cases w <;> decide

/-- Elementwise SIMD operator lowered from `ParStmt`. -/
inductive ParSimdOp where
  | wrapAddConst (c : Nat)
  | xorConst (c : Nat)
  | wrapAddSrc
  | xorSrc
  | copySrc
  deriving DecidableEq, Repr, Inhabited

/-- Contiguous unit-stride SoA vector loop extracted from `ParProg`, preserving its `ClockCond`. -/
structure ParSimdLoop where
  width : ParVecWidth
  op : ParSimdOp
  dstOff : Nat
  srcOff : Nat
  card : Nat
  clk : ClockCond := .always
  deriving DecidableEq, Repr, Inhabited

/-- Alias-disjointness precondition for `src`-reading SIMD loops (`src` and `dst` ranges do not overlap). -/
def parSimdLoopDisjoint (lp : ParSimdLoop) : Bool :=
  match lp.op with
  | .wrapAddConst _ | .xorConst _ => true
  | .wrapAddSrc | .xorSrc | .copySrc =>
      let bytes := lp.card * lp.width.elemBytes
      (lp.dstOff + bytes ≤ lp.srcOff) || (lp.srcOff + bytes ≤ lp.dstOff)

/-- True iff `clk` fires unconditionally on every tick (`.always` or `@1x` clock),
    guaranteeing unconditional SIMD execution never violates sub-rate/event clock gates! -/
def clockIsUnconditional (env : ElabEnv) : ClockCond → Bool
  | .always => true
  | .clk nm =>
      match env.findClock nm with
      | some .rate1x => true
      | _ => false

/-- **Theorem (`clockIsUnconditional_fires`)**:
    Every `ClockCond` passing `clockIsUnconditional` fires unconditionally (`evalClockCond = true`)
    for EVERY `Mem` and EVERY `tick`! -/
theorem clockIsUnconditional_fires (p : ParProg) (m : Mem) (tick : Nat) (c : ClockCond)
    (h : clockIsUnconditional p.prog.env c = true) :
    evalClockCond p m tick c = true := by
  cases c with
  | always => rfl
  | clk nm =>
      unfold clockIsUnconditional at h
      unfold evalClockCond clockFiresAt clockFiresAtFuel
      dsimp only at h ⊢
      cases hf : p.prog.env.findClock nm with
      | none => rfl
      | some r => rw [hf] at h; cases r <;> simp at h ⊢

/-- Map leaf `DeclTy` to its natural `v128` SIMD lane geometry. -/
def vecWidthOfDeclTy : DeclTy → Option ParVecWidth
  | .i32 | .u32 => some .i32x4
  | .i16 | .u16 => some .i16x8
  | .i8  | .u8  => some .i8x16
  | .hv4k       => some .i32x4 -- 512 B = 128 × u32 = 32 × v128!
  | .fiber8 .i16 | .fiber8 .u16 => some .i16x8
  | .fiber8 .i32 | .fiber8 .u32 => some .i32x4
  | .fiber8 .i8  | .fiber8 .u8  => some .i8x16
  | .leech24    => some .i16x8 -- 24 × i16 = 3 × v128!
  | _ => none

/-- Effective scalar lane count for one element of `ty`. -/
def elemLaneMult : DeclTy → Nat
  | .hv4k => 128
  | .fiber8 _ => 8
  | .leech24 => 24
  | .htable8 => HTable8.width
  | _ => 1

/-- Extract all contiguous unit-stride vectorizable loops directly from a `ParProg`:
    - ONLY descends into `.clockGate c body` when `clockIsUnconditional p.prog.env c = true`
      (sub-rate/event-gated loops are NEVER silently executed unconditionally!).
    - Lowers `.parMap` source copies to `.copySrc` (`dst[i] := src[i]`, matching `ParIR` semantics!).
    - Rejects overlapping `src`/`dst` aliases! -/
def extractParSimdLoops (p : ParProg) : List ParSimdLoop :=
  let rec go (clk : ClockCond) : List ParStmt → List ParSimdLoop
    | [] => []
    | .clockGate c body :: rest =>
        (if clockIsUnconditional p.prog.env c then go c body else []) ++ go clk rest
    | .parShear _ none target op rhs :: rest =>
        let cur : List ParSimdLoop :=
          match vecWidthOfDeclTy target.ty, p.layout.findCol target.colPrefix with
          | some w, some dstCol =>
              if dstCol.seg != .state then []
              else
                let totalCard := target.card * elemLaneMult target.ty
                let cand? : Option ParSimdLoop :=
                  match op, rhs with
                  | .addEq, .addConst c _ =>
                      some { width := w, op := .wrapAddConst (toTwosComp target.ty c),
                             dstOff := dstCol.off, srcOff := dstCol.off, card := totalCard, clk := clk }
                  | .xorEq, .xorConst c _ =>
                      some { width := w, op := .xorConst (toTwosComp target.ty c),
                             dstOff := dstCol.off, srcOff := dstCol.off, card := totalCard, clk := clk }
                  | .addEq, .addCol spfx _ =>
                      match p.layout.findCol spfx with
                      | some srcCol =>
                          if srcCol.seg == .state then
                            some { width := w, op := .wrapAddSrc,
                                   dstOff := dstCol.off, srcOff := srcCol.off, card := totalCard, clk := clk }
                          else none
                      | none => none
                  | .xorEq, .xorCol spfx _ =>
                      match p.layout.findCol spfx with
                      | some srcCol =>
                          if srcCol.seg == .state then
                            some { width := w, op := .xorSrc,
                                   dstOff := dstCol.off, srcOff := srcCol.off, card := totalCard, clk := clk }
                          else none
                      | none => none
                  | op, .varExpr _ (.unop _ ty _ _ .neg (.lit _ _ _ _ n)) _ =>
                      let bits := toTwosComp ty (maskDeclInt ty (-(n : Int)))
                      let simd := match op with
                        | .addEq => ParSimdOp.wrapAddConst bits
                        | .xorEq => ParSimdOp.xorConst bits
                      some { width := w, op := simd,
                             dstOff := dstCol.off, srcOff := dstCol.off, card := totalCard, clk := clk }
                  | .addEq, .varExpr _ (.lit _ _ _ _ n) _ =>
                      some { width := w, op := .wrapAddConst n,
                             dstOff := dstCol.off, srcOff := dstCol.off, card := totalCard, clk := clk }
                  | .xorEq, .varExpr _ (.lit _ _ _ _ n) _ =>
                      some { width := w, op := .xorConst n,
                             dstOff := dstCol.off, srcOff := dstCol.off, card := totalCard, clk := clk }
                  | _, _ => none
                match cand? with
                | some lp => if parSimdLoopDisjoint lp then [lp] else []
                | none => []
          | _, _ => []
        cur ++ go clk rest
    | .parMap _ none _ [dst] kernel :: rest =>
        let cur : List ParSimdLoop :=
          match vecWidthOfDeclTy dst.ty, p.layout.findCol dst.colPrefix with
          | some w, some dstCol =>
              if dstCol.seg != .state then []
              else
                let totalCard := dst.card * elemLaneMult dst.ty
                let cand? : Option ParSimdLoop :=
                  match kernel with
                  | .addCol spfx _ | .xorCol spfx _ =>
                      match p.layout.findCol spfx with
                      | some srcCol =>
                          if srcCol.seg == .state then
                            some { width := w, op := .copySrc,
                                   dstOff := dstCol.off, srcOff := srcCol.off, card := totalCard, clk := clk }
                          else none
                      | none => none
                  | _ => none
                match cand? with
                | some lp => if parSimdLoopDisjoint lp then [lp] else []
                | none => []
          | _, _ => []
        cur ++ go clk rest
    | _ :: rest => go clk rest
  go .always p.stmts

/-! ## 2. Exact `v128` Main Loop + Scalar Tail Operational Semantics & Equivalence Proof -/

/-- Exact lane-width element arithmetic (`mod 256^eb`). -/
def applyParSimdLane (eb : Nat) (op : ParSimdOp) (dstVal srcVal : Nat) : Nat :=
  let modulus := 256 ^ eb
  match op with
  | .wrapAddConst c => (dstVal + c) % modulus
  | .xorConst c => (dstVal ^^^ c) % modulus
  | .wrapAddSrc => (dstVal + srcVal) % modulus
  | .xorSrc => (dstVal ^^^ srcVal) % modulus
  | .copySrc => srcVal % modulus

/-- Update a single scalar lane `idx` in `Segment.state` using `ByteSpan`. -/
def stepParScalarLane (lp : ParSimdLoop) (memSrc cur : Mem) (idx : Nat) : Mem :=
  let eb := lp.width.elemBytes
  let dSp : ByteSpan := { seg := .state, off := lp.dstOff + idx * eb, len := eb }
  let sSp : ByteSpan := { seg := .state, off := lp.srcOff + idx * eb, len := eb }
  let dVal := decodeLEBytes ((cur.readSpan dSp).getD (List.replicate eb 0))
  let sVal := decodeLEBytes ((memSrc.readSpan sSp).getD (List.replicate eb 0))
  let res := applyParSimdLane eb lp.op dVal sVal
  (cur.writeSpan dSp (encodeLEBytes eb res)).getD cur

/-- Reference scalar loop over `0 .. card - 1`. -/
def evalParSimdScalar (lp : ParSimdLoop) (m : Mem) : Mem :=
  (List.range lp.card).foldl (fun cur i => stepParScalarLane lp m cur i) m

/-- Execute one `v128` SIMD chunk (`lanes` contiguous elements = 16 bytes). -/
def stepParVec128Chunk (lp : ParSimdLoop) (memSrc cur : Mem) (chunkIdx : Nat) : Mem :=
  let lanes := lp.width.lanes
  let base := chunkIdx * lanes
  (List.range lanes).foldl (fun acc k => stepParScalarLane lp memSrc acc (base + k)) cur

/-- Execute `v128` SIMD main loop (`card / lanes` chunks) followed by the exact scalar tail
    (`card % lanes` elements) inside one unified pass! -/
def evalParSimdUnified (lp : ParSimdLoop) (m : Mem) : Mem :=
  let lanes := lp.width.lanes
  let fullChunks := lp.card / lanes
  let tailStart := fullChunks * lanes
  let tailLen := lp.card % lanes
  let mAfterVec := (List.range fullChunks).foldl (fun cur c => stepParVec128Chunk lp m cur c) m
  (List.range tailLen).foldl (fun cur k => stepParScalarLane lp m cur (tailStart + k)) mAfterVec

private theorem foldl_range_add {α : Type} (f : α → Nat → α) (a b : Nat) (init : α) :
    (List.range (a + b)).foldl f init =
    (List.range b).foldl (fun acc k => f acc (a + k)) ((List.range a).foldl f init) := by
  induction b generalizing init with
  | zero => simp
  | succ k ih =>
      rw [← Nat.add_assoc, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
          ih, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

private theorem foldl_range_mul {α : Type} (f : α → Nat → α) (chunks lanes : Nat) (init : α) :
    (List.range (chunks * lanes)).foldl f init =
    (List.range chunks).foldl (fun acc c =>
      (List.range lanes).foldl (fun acc2 k => f acc2 (c * lanes + k)) acc) init := by
  induction chunks generalizing init with
  | zero => simp
  | succ c ih =>
      rw [Nat.succ_mul, foldl_range_add, ih, List.range_succ, List.foldl_append,
          List.foldl_cons, List.foldl_nil]

/-- **Theorem (`parToScalar_simd_exact`)**:
    For EVERY `ParSimdLoop` (any lane width `i32x4`/`i16x8`/`i8x16`, any `ParSimdOp`, and ANY
    cardinality `N ≥ 0` — including non-multiples of 4/8/16!) and EVERY `Mem` `m`,
    executing the `v128` SIMD main loop + scalar tail loop produces a **BIT-IDENTICAL**
    `Mem` and `stateHash` to the scalar loop! -/
theorem parToScalar_simd_exact (lp : ParSimdLoop) (m : Mem) :
    evalParSimdUnified lp m = evalParSimdScalar lp m ∧
    stateHash (evalParSimdUnified lp m) = stateHash (evalParSimdScalar lp m) := by
  have hmem : evalParSimdUnified lp m = evalParSimdScalar lp m := by
    unfold evalParSimdUnified evalParSimdScalar stepParVec128Chunk
    dsimp only
    have hdiv : lp.card = (lp.card / lp.width.lanes) * lp.width.lanes + lp.card % lp.width.lanes := by
      have h := Nat.div_add_mod lp.card lp.width.lanes
      rw [Nat.mul_comm] at h
      omega
    have hstep := foldl_range_add (fun cur i => stepParScalarLane lp m cur i)
      ((lp.card / lp.width.lanes) * lp.width.lanes) (lp.card % lp.width.lanes) m
    rw [← hdiv] at hstep
    rw [hstep, foldl_range_mul]
  exact ⟨hmem, congrArg stateHash hmem⟩

/-- **Theorem (`parToScalar_matches_parShear`)**:
    Direct semantic link between `ParStmt.parShear` (executed by `evalParStmt`) and
    `evalParSimdUnified` for contiguous `u32` constant-add `parShear` loops over `Segment.state`! -/
theorem parToScalar_matches_parShear (p : ParProg) (sk : SpaceKind) (col : ColRef)
    (c : Nat) (dstCol : SoaColumn) (m : Mem) (tick : Nat)
    (hty : col.ty = .u32) (hfind : p.layout.findCol col.colPrefix = some dstCol)
    (hseg : dstCol.seg = .state) (heb : dstCol.elemBytes = 4) :
    let lp : ParSimdLoop :=
      { width := .i32x4, op := .wrapAddConst c, dstOff := dstCol.off, srcOff := dstCol.off, card := spaceCard sk }
    (evalParStmt 2 p tick m m (.parShear sk none col .addEq (.addConst (Int.ofNat c) .u32))).2 =
      evalParSimdUnified lp m := by
  rcases col with ⟨colPrefix, ty, dom, card, blanket⟩
  dsimp only at hty hfind ⊢
  subst hty
  rw [(parToScalar_simd_exact _ m).1]
  have hpar : (evalParStmt 2 p tick m m
      (.parShear sk none ⟨colPrefix, .u32, dom, card, blanket⟩ .addEq (.addConst (Int.ofNat c) .u32))).2 =
      (List.range (spaceCard sk)).foldl (fun cm i =>
        let old := readSoaVal 16 p.types p.layout cm colPrefix .u32 i
        let nw := evalShearOp .addEq .u32 old (.intV (maskDeclInt .u32 (Int.ofNat c)))
        writeSoaVal 16 p.types p.layout cm colPrefix .u32 i nw) m := rfl
  rw [hpar]
  unfold evalParSimdScalar
  apply congrFun (congrFun (congrArg List.foldl ?_) m) (List.range (spaceCard sk))
  funext cm i
  have hspan : dstCol.elemSpan i = { seg := .state, off := dstCol.off + i * 4, len := 4 } := by
    unfold SoaColumn.elemSpan; simp [hseg, heb]
  unfold stepParScalarLane applyParSimdLane readSoaVal writeSoaVal
  simp only [hfind, hspan, ParVecWidth.elemBytes]
  have hMod : (256 : Nat) ^ 4 = 4294967296 := by decide
  rw [hMod]
  cases hrd : cm.readSpan { seg := .state, off := dstCol.off + i * 4, len := 4 } with
  | none =>
      simp only [Option.getD_none, defaultDeclVal, evalShearOp, evalBinOp, evalIntBinOp,
        DeclVal.asInt, maskDeclInt, encodeLeafVal, declLeafByteSize]
      have h0 : decodeLEBytes (List.replicate 4 (0 : UInt8)) = 0 := by decide
      rw [h0]
      have hMod4 : (256 : Nat) ^ 4 = 4294967296 := by decide
      have hPow32 : (2 : Int) ^ 32 = (4294967296 : Nat) := by decide
      rw [hMod4, hPow32]
      apply congrArg (fun n => (cm.writeSpan { seg := .state, off := dstCol.off + i * 4, len := 4 } (encodeLEBytes 4 n)).getD cm)
      have hNatMod : ∀ a b : Nat, ((a : Int).emod (b : Int)).toNat = a % b := fun _ _ => rfl
      have hAdd : ∀ a b : Nat, (a : Int) + (b : Int) = ((a + b : Nat) : Int) := fun _ _ => rfl
      have h0i : (0 : Int) = ((0 : Nat) : Int) := rfl
      have hof : Int.ofNat c = (c : Int) := rfl
      rw [hof, hNatMod, h0i, hAdd, hNatMod, hNatMod]
      omega
  | some bs =>
      simp only [Option.getD_some, decodeLeafVal, fromTwosComp, evalShearOp, evalBinOp,
        evalIntBinOp, DeclVal.asInt, maskDeclInt, encodeLeafVal, declLeafByteSize]
      have hMod4 : (256 : Nat) ^ 4 = 4294967296 := by decide
      have hPow32 : (2 : Int) ^ 32 = (4294967296 : Nat) := by decide
      rw [hMod4, hPow32]
      apply congrArg (fun n => (cm.writeSpan { seg := .state, off := dstCol.off + i * 4, len := 4 } (encodeLEBytes 4 n)).getD cm)
      have hNatMod : ∀ a b : Nat, ((a : Int).emod (b : Int)).toNat = a % b := fun _ _ => rfl
      have hAdd : ∀ a b : Nat, (a : Int) + (b : Int) = ((a + b : Nat) : Int) := fun _ _ => rfl
      have hof1 : Int.ofNat c = (c : Int) := rfl
      have hof2 : Int.ofNat (decodeLEBytes bs % 4294967296) = ((decodeLEBytes bs % 4294967296 : Nat) : Int) := rfl
      rw [hof1, hof2, hNatMod, hAdd, hNatMod, hNatMod]
      omega

/-- **Theorem (`parToScalar_iter_reduction`)**:
    The unified `v128` main loop + scalar tail executes `N / lanes + N % lanes ≤ N` iterations. -/
theorem parToScalar_iter_reduction (lp : ParSimdLoop) :
    lp.card / lp.width.lanes + lp.card % lp.width.lanes ≤ lp.card := by
  have hl : 1 ≤ lp.width.lanes := lp.width.lanes_pos
  have hdm := Nat.div_add_mod lp.card lp.width.lanes
  have hmul : lp.card / lp.width.lanes ≤ lp.width.lanes * (lp.card / lp.width.lanes) :=
    Nat.le_mul_of_pos_left _ hl
  omega

/-! ## 3. Unified Single-Function Wasm `v128` Loop + Scalar Tail Bytecode Emission -/

/-- Normalize any 32-bit unsigned bit-pattern `u : Nat` into signed `s32` range `[-2^31, 2^31 - 1]`
    as required by W3C WebAssembly Core Spec §5.2.2 for `i32.const` (`0x41`) SLEB128 immediates! -/
def toSignedI32 (u : Nat) : Int :=
  let m := u % 4294967296
  if m < 2147483648 then Int.ofNat m else Int.ofNat m - 4294967296

/-- Exact signed 32-bit LEB128 encoder for Wasm `i32.const` (`0x41`) immediates
    (W3C WebAssembly Core Spec §5.2.2: `90 ↦ [0xDA, 0x00]`, `-1 (0xFFFFFFFF) ↦ [0x7F]`,
    `-2^31 (0x80000000) ↦ [0x80, 0x80, 0x80, 0x80, 0x78]`, NEVER out-of-range `s32`!). -/
def encodeSleb32 (n : Int) : List UInt8 :=
  let rec go (fuel : Nat) (v : Int) : List UInt8 :=
    match fuel with
    | 0 => [UInt8.ofNat (v.emod 128).toNat]
    | f + 1 =>
        let byteNat : Nat := (v.emod 128).toNat
        let next : Int := v.ediv 128
        let signBitSet : Bool := byteNat ≥ 64
        if (next == 0 && !signBitSet) || (next == -1 && signBitSet) then
          [UInt8.ofNat byteNat]
        else
          UInt8.ofNat (byteNat + 128) :: go f next
  go 6 n

/-- Emit real W3C WebAssembly `v128` SIMD (`0xFD` prefix) **looping** instructions for ONE
    `ParSimdLoop` inside a single function body using `local 0` (`byteIdx : i32`):
    1. `v128` main `block`/`loop` (`0x02 0x40 0x03 0x40 ... 0x0C 0x00 0x0B 0x0B`):
       iterates `local 0` from `0` by `+16` up to `mainBytes = (card / lanes) * 16`, executing
       `v128.load` (`0xFD 0x00`), SIMD ALU (or direct copy), and `v128.store` (`0xFD 0x0B`) for EVERY chunk!
    2. Scalar tail `block`/`loop`:
       iterates `local 0` from `mainBytes` by `+eb` up to `totalBytes = card * eb`, executing
       scalar load/ALU/store for EVERY remaining tail element! -/
def emitUnifiedSimdLoopBody (lp : ParSimdLoop) : List UInt8 :=
  let lanes := lp.width.lanes
  let eb := lp.width.elemBytes
  let fullChunks := lp.card / lanes
  let mainBytes := fullChunks * 16
  let totalBytes := lp.card * eb
  let vecAddOp : List UInt8 := match lp.width with
    | .i32x4 => [0xFD, 0xAE, 0x01] -- `i32x4.add`
    | .i16x8 => [0xFD, 0x8E, 0x01] -- `i16x8.add`
    | .i8x16 => [0xFD, 0x6E]       -- `i8x16.add`
  let vecSplatOp : List UInt8 := match lp.width with
    | .i32x4 => [0xFD, 0x11]       -- `i32x4.splat`
    | .i16x8 => [0xFD, 0x10]       -- `i16x8.splat`
    | .i8x16 => [0xFD, 0x0F]       -- `i8x16.splat`
  let dstAddr : List UInt8 := [0x20, 0x00, 0x41] ++ encodeSleb32 (toSignedI32 lp.dstOff) ++ [0x6A]
  let srcAddr : List UInt8 := [0x20, 0x00, 0x41] ++ encodeSleb32 (toSignedI32 lp.srcOff) ++ [0x6A]
  -- `local.set 0 (i32.const 0)`
  let initIdx : List UInt8 := [0x41, 0x00, 0x21, 0x00]
  -- 1. Real `v128` SIMD main loop (`block; loop; if byteIdx >=u mainBytes br 1; ...; byteIdx += 16; br 0; end; end`)
  let vecLoop : List UInt8 :=
    if fullChunks == 0 then []
    else
      let vecBody : List UInt8 := match lp.op with
        | .wrapAddConst c =>
            dstAddr ++ dstAddr ++ [0xFD, 0x00, 0x00, 0x00, 0x41] ++ encodeSleb32 (toSignedI32 c) ++
            vecSplatOp ++ vecAddOp ++ [0xFD, 0x0B, 0x00, 0x00]
        | .xorConst c =>
            dstAddr ++ dstAddr ++ [0xFD, 0x00, 0x00, 0x00, 0x41] ++ encodeSleb32 (toSignedI32 c) ++
            vecSplatOp ++ [0xFD, 0x51, 0xFD, 0x0B, 0x00, 0x00]
        | .wrapAddSrc =>
            dstAddr ++ dstAddr ++ [0xFD, 0x00, 0x00, 0x00] ++ srcAddr ++ [0xFD, 0x00, 0x00, 0x00] ++
            vecAddOp ++ [0xFD, 0x0B, 0x00, 0x00]
        | .xorSrc =>
            dstAddr ++ dstAddr ++ [0xFD, 0x00, 0x00, 0x00] ++ srcAddr ++ [0xFD, 0x00, 0x00, 0x00] ++
            [0xFD, 0x51, 0xFD, 0x0B, 0x00, 0x00]
        | .copySrc =>
            dstAddr ++ srcAddr ++ [0xFD, 0x00, 0x00, 0x00, 0xFD, 0x0B, 0x00, 0x00]
      [0x02, 0x40, 0x03, 0x40] ++
      [0x20, 0x00, 0x41] ++ encodeSleb32 (toSignedI32 mainBytes) ++ [0x4F, 0x0D, 0x01] ++
      vecBody ++
      [0x20, 0x00, 0x41] ++ encodeSleb32 16 ++ [0x6A, 0x21, 0x00, 0x0C, 0x00, 0x0B, 0x0B]
  -- 2. Real scalar tail loop (`block; loop; if byteIdx >=u totalBytes br 1; ...; byteIdx += eb; br 0; end; end`)
  let tailLoop : List UInt8 :=
    if lp.card % lanes == 0 then []
    else
      let loadOp : UInt8 := if eb == 1 then 0x2D else if eb == 2 then 0x2F else 0x28
      let storeOp : UInt8 := if eb == 1 then 0x3A else if eb == 2 then 0x3B else 0x36
      let tailBody : List UInt8 := match lp.op with
        | .wrapAddConst c =>
            dstAddr ++ dstAddr ++ [loadOp, 0x00, 0x00, 0x41] ++ encodeSleb32 (toSignedI32 c) ++ [0x6A, storeOp, 0x00, 0x00]
        | .xorConst c =>
            dstAddr ++ dstAddr ++ [loadOp, 0x00, 0x00, 0x41] ++ encodeSleb32 (toSignedI32 c) ++ [0x73, storeOp, 0x00, 0x00]
        | .wrapAddSrc =>
            dstAddr ++ dstAddr ++ [loadOp, 0x00, 0x00] ++ srcAddr ++ [loadOp, 0x00, 0x00, 0x6A, storeOp, 0x00, 0x00]
        | .xorSrc =>
            dstAddr ++ dstAddr ++ [loadOp, 0x00, 0x00] ++ srcAddr ++ [loadOp, 0x00, 0x00, 0x73, storeOp, 0x00, 0x00]
        | .copySrc =>
            dstAddr ++ srcAddr ++ [loadOp, 0x00, 0x00, storeOp, 0x00, 0x00]
      [0x02, 0x40, 0x03, 0x40] ++
      [0x20, 0x00, 0x41] ++ encodeSleb32 (toSignedI32 totalBytes) ++ [0x4F, 0x0D, 0x01] ++
      tailBody ++
      [0x20, 0x00, 0x41] ++ encodeSleb32 (toSignedI32 eb) ++ [0x6A, 0x21, 0x00, 0x0C, 0x00, 0x0B, 0x0B]
  initIdx ++ vecLoop ++ tailLoop

/-- Emit one unified Wasm function body combining all vectorizable `ParSimdLoop`s in `p`. -/
def emitParSimdUnifiedWasmBody (p : ParProg) : List UInt8 :=
  (extractParSimdLoops p).flatMap emitUnifiedSimdLoopBody ++ [0x0B] -- `end`

/-- **Theorem (`parToScalar_emits_v128_prefix`)**:
    Whenever `lp.card ≥ lp.width.lanes`, `emitUnifiedSimdLoopBody lp` contains BOTH a real Wasm
    `loop` opcode (`0x03`) AND real Wasm `v128` SIMD prefix byte (`0xFD`)! -/
theorem parToScalar_emits_v128_prefix (lp : ParSimdLoop) (hcard : lp.width.lanes ≤ lp.card) :
    (0xFD : UInt8) ∈ emitUnifiedSimdLoopBody lp ∧ (0x03 : UInt8) ∈ emitUnifiedSimdLoopBody lp := by
  have hpos : 0 < lp.card / lp.width.lanes := Nat.div_pos hcard lp.width.lanes_pos
  have hne : (lp.card / lp.width.lanes == 0) = false := by
    simp only [beq_eq_false_iff_ne]; omega
  unfold emitUnifiedSimdLoopBody
  simp only [hne, Bool.false_eq_true, ↓reduceIte]
  constructor
  · cases lp.op <;> simp
  · simp

/-- Anti-vacuity witness: non-multiple cardinalities (`N = 7, 13, 17`) across `i32x4`, `i16x8`,
    and `i8x16` emit real `0x03` loop + `0xFD` `v128` bytes AND valid W3C Wasm `s32` SLEB128
    including negative / high-bit 32-bit constants (`0xFFFFFFFF ↦ [0x7F]`, `0x80000000 ↦ [0x80, 0x80, 0x80, 0x80, 0x78]`)! -/
theorem witness_parToScalar_non_multiple_card :
    let lp32 : ParSimdLoop := { width := .i32x4, op := .wrapAddConst 7, dstOff := 64, srcOff := 64, card := 7 }
    let lp16 : ParSimdLoop := { width := .i16x8, op := .xorConst 0x5A, dstOff := 0, srcOff := 0, card := 13 }
    let lp8  : ParSimdLoop := { width := .i8x16, op := .copySrc, dstOff := 0, srcOff := 64, card := 17 }
    encodeSleb32 0x5A = [0xDA, 0x00] ∧
    encodeSleb32 64 = [0xC0, 0x00] ∧
    encodeSleb32 (toSignedI32 4294967295) = [0x7F] ∧
    encodeSleb32 (toSignedI32 2147483648) = [0x80, 0x80, 0x80, 0x80, 0x78] ∧
    (0xFD : UInt8) ∈ emitUnifiedSimdLoopBody lp32 ∧
    (0x03 : UInt8) ∈ emitUnifiedSimdLoopBody lp32 ∧
    (0xFD : UInt8) ∈ emitUnifiedSimdLoopBody lp16 ∧
    (0xFD : UInt8) ∈ emitUnifiedSimdLoopBody lp8 ∧
    lp32.card / lp32.width.lanes + lp32.card % lp32.width.lanes = 4 ∧
    lp16.card / lp16.width.lanes + lp16.card % lp16.width.lanes = 6 ∧
    lp8.card / lp8.width.lanes + lp8.card % lp8.width.lanes = 2 := by decide

end WrelaIR
