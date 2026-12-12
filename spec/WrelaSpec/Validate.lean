/-
  WrelaSpec.Validate — proof-checked translation validation of
  compiled audit kernels against the core semantics.

  For each kernel we exhibit (a) a post-elaboration `CoreProg`
  fragment evaluated by `evalPure`, and (b) an `AuditModule`
  accepted by the `WasmAudit` decoder discipline, and prove
  the two agree on all inputs (as `BitVec` values), together
  with the plan's relational goals (`@reversible` involution,
  `@bounds_fn` range preservation) checked directly against
  both semantics. Table-carrying kernels additionally require
  `verifyTableBytes`: exact equality of the baked core table
  bytes with the module's active data segments.

  Deviation from the plan: the QF_BV equivalence goals are
  discharged by kernel-checked extensionality/order lemmas,
  not `bv_decide`. In this toolchain, nontrivial `bv_decide`
  goals depend on generated `._native.bv_decide.ax_*` axioms,
  violating TCB rule 1 (zero unapproved axioms); see the
  Phase 6 Morton note in the README. No solver output is
  trusted unchecked — every equivalence below is a Lean proof
  term depending only on the core axioms.
-/
import WrelaSpec.WasmAudit
import WrelaSpec.Contracts

namespace WrelaSpec

/-- The all-zero memory. -/
def emptyMem : Mem :=
  ⟨ofBytesList [], ofBytesList [], ofBytesList [],
   ofBytesList [], ofBytesList [], ofBytesList []⟩

/-! ## Table-byte verification -/

/-- Concatenated active data-segment bytes of a module, in
    segment order. -/
def tableBytesOf (mod : AuditModule) : List UInt8 :=
  mod.dataSegs.flatMap Prod.snd

/-- Exact byte equality between a core program's baked table
    bytes and the module's table segments. -/
def verifyTableBytes (coreBytes : List UInt8) (mod : AuditModule) :
    Bool :=
  tableBytesOf mod == coreBytes

theorem verifyTableBytes_eq_true_iff (coreBytes : List UInt8)
    (mod : AuditModule) :
    verifyTableBytes coreBytes mod = true ↔
      tableBytesOf mod = coreBytes := by
  simp [verifyTableBytes]

/-- `verifyTableBytes` against a whole core program. -/
def verifyProgTable (prog : CoreProg) (mod : AuditModule) : Bool :=
  verifyTableBytes (byteList prog.tableBytes) mod

theorem verifyProgTable_eq_true_iff (prog : CoreProg)
    (mod : AuditModule) :
    verifyProgTable prog mod = true ↔
      tableBytesOf mod = byteList prog.tableBytes :=
  verifyTableBytes_eq_true_iff _ _

/-! ## Kernel 1: reversible xor (`@reversible`) -/

/-- Core kernel: `rev x = x xor 23130` on i32. -/
def revFn : CoreFn :=
  ⟨"rev", .pure, false, [("x", .i32)], [], [],
   .returnStmt (.binop .i32 .bxor (.var "x")
     (.lit .i32 (BitVec.ofNat 128 23130))), .i32⟩

/-- Core program containing only the reversible kernel. -/
def revCoreProg : CoreProg :=
  ⟨[revFn], ofBytesList []⟩

/-- The core reversible kernel computes xor with the key
    (in widened `BitVec 128` form). -/
theorem eval_revCore (x : BitVec 32) :
    evalPure revCoreProg "rev" [.scalar (BitVec.ofNat 128 x.toNat)]
        emptyMem 10 =
      some (.scalar (BitVec.ofNat 128 (x ^^^ revKey).toNat)) := by
  have h1 : evalPure revCoreProg "rev"
        [.scalar (BitVec.ofNat 128 x.toNat)] emptyMem 10 =
      some (.scalar (Val.maskToWidth 32
        (BitVec.ofNat 128 x.toNat ^^^ BitVec.ofNat 128 23130))) := rfl
  rw [h1]
  congr 2
  unfold Val.maskToWidth
  congr 1
  rw [BitVec.toNat_xor, BitVec.toNat_ofNat, BitVec.toNat_ofNat]
  have h32 : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
  have hx128 : x.toNat < 2 ^ 128 := by omega
  rw [Nat.mod_eq_of_lt hx128,
    Nat.mod_eq_of_lt (by decide : 23130 < 2 ^ 128),
    BitVec.toNat_xor]
  have hrev : revKey.toNat = 23130 := by decide
  rw [hrev, Nat.mod_eq_of_lt (Nat.xor_lt_two_pow x.isLt (by decide))]

/-- Kernel equivalence for the reversible kernel: core and
    audit-Wasm agree on every input. -/
theorem rev_kernel_equiv (x : BitVec 32) :
    (evalWasmCall revWasmMod "rev" [.i32 x] 10).map Prod.fst =
        some [.i32 (x ^^^ revKey)] ∧
      evalPure revCoreProg "rev" [.scalar (BitVec.ofNat 128 x.toNat)]
          emptyMem 10 =
        some (.scalar (BitVec.ofNat 128 (x ^^^ revKey).toNat)) :=
  ⟨eval_revWasm x, eval_revCore x⟩

/-- Relational `@reversible` goal on the Wasm side: applying
    the compiled kernel twice is the identity. -/
theorem rev_wasm_involution (x : BitVec 32) :
    (x ^^^ revKey) ^^^ revKey = x := by
  simp [BitVec.xor_assoc]

/-- Relational `@reversible` goal on the core side. -/
theorem rev_core_involution (x : BitVec 32) :
    evalPure revCoreProg "rev"
        [.scalar (BitVec.ofNat 128 (x ^^^ revKey).toNat)] emptyMem 10 =
      some (.scalar (BitVec.ofNat 128 x.toNat)) := by
  rw [eval_revCore, rev_wasm_involution]

/-! ## Kernel 2: signed clamp (`@bounds_fn`) -/

/-- Bridge: core `toIntOf` on i32 agrees with the audit
    machine's signed interpretation. -/
theorem toIntOf32 (b : BitVec 32) :
    Val.toIntOf .i32 (BitVec.ofNat 128 b.toNat) = WVal.s32 b := by
  have hb32 : b.toNat < 2 ^ 32 := b.isLt
  have hb128 : b.toNat < 2 ^ 128 := by
    have h : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
    omega
  unfold Val.toIntOf Val.toSigned WVal.s32
  simp only [Ty.isSigned, Ty.scalarWidth, Val.maskToWidth,
    BitVec.toNat_ofNat, Nat.mod_eq_of_lt hb128, Nat.mod_eq_of_lt hb32]
  by_cases h : b.toNat < 2 ^ 31 <;> simp [h]

/-- Bridge for the `setWidth` form produced by simp. -/
theorem toIntOf32set (b : BitVec 32) :
    Val.toIntOf .i32 (BitVec.setWidth 128 b) = WVal.s32 b := by
  rw [← BitVec.ofNat_toNat]
  exact toIntOf32 b

/-- Bridge for the masked-literal form. -/
theorem toIntOf32mod (b : BitVec 32) :
    Val.toIntOf .i32 (BitVec.ofNat 128 (b.toNat % 2 ^ 32)) = WVal.s32 b := by
  rw [Nat.mod_eq_of_lt b.isLt]
  exact toIntOf32 b

/-- Signed clamp value: `min hi (max lo x)` by signed order. -/
def clampVal (lo hi x : BitVec 32) : BitVec 32 :=
  if WVal.s32 lo < WVal.s32 x then
    (if WVal.s32 hi < WVal.s32 x then hi else x)
  else
    (if WVal.s32 hi < WVal.s32 lo then hi else lo)

/-- Compiled clamp kernel (audit module): two
    `lt_s`/`select` stages through a local. -/
def clampWasmMod (lo hi : BitVec 32) : AuditModule :=
  ⟨[([.i32], [.i32])], [0], [[.i32]],
   [[.localGet 0, .i32Const lo, .i32Const lo, .localGet 0, .i32LtS,
     .select, .localSet 1,
     .i32Const hi, .localGet 1, .i32Const hi, .localGet 1, .i32LtS,
     .select]],
   0, [], [("clamp", 0)], []⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
theorem eval_clampWasm (lo hi x : BitVec 32) :
    (evalWasmCall (clampWasmMod lo hi) "clamp" [.i32 x] 20).map Prod.fst =
      some [.i32 (clampVal lo hi x)] := by
  have s0 : wasmStep (clampWasmMod lo hi)
      ⟨0, 0, [.i32 x, .i32 0], [], [], [], [], []⟩ =
    .cont ⟨0, 1, [.i32 x, .i32 0], [.i32 x], [], [], [], []⟩ := rfl
  have s1 : wasmStep (clampWasmMod lo hi)
      ⟨0, 1, [.i32 x, .i32 0], [.i32 x], [], [], [], []⟩ =
    .cont ⟨0, 2, [.i32 x, .i32 0], [.i32 x, .i32 lo], [], [], [], []⟩ := rfl
  have s2 : wasmStep (clampWasmMod lo hi)
      ⟨0, 2, [.i32 x, .i32 0], [.i32 x, .i32 lo], [], [], [], []⟩ =
    .cont ⟨0, 3, [.i32 x, .i32 0], [.i32 x, .i32 lo, .i32 lo],
      [], [], [], []⟩ := rfl
  have s3 : wasmStep (clampWasmMod lo hi)
      ⟨0, 3, [.i32 x, .i32 0], [.i32 x, .i32 lo, .i32 lo], [], [], [], []⟩ =
    .cont ⟨0, 4, [.i32 x, .i32 0], [.i32 x, .i32 lo, .i32 lo, .i32 x],
      [], [], [], []⟩ := rfl
  have s4 : wasmStep (clampWasmMod lo hi)
      ⟨0, 4, [.i32 x, .i32 0], [.i32 x, .i32 lo, .i32 lo, .i32 x],
        [], [], [], []⟩ =
    .cont ⟨0, 5, [.i32 x, .i32 0], [.i32 x, .i32 lo,
      .i32 (if WVal.s32 lo < WVal.s32 x then 1 else 0)], [], [], [], []⟩ := by
    simp [wasmStep, clampWasmMod, i32Cmp, i32Bin, popN]
  have hcall : evalWasmCall (clampWasmMod lo hi) "clamp" [.i32 x] 20 =
      evalWasmFuel (clampWasmMod lo hi) 20
        ⟨0, 0, [.i32 x, .i32 0], [], [], [], [], []⟩ := by
    simp [evalWasmCall, clampWasmMod, funcSig, initialMem, WVal.ty,
      WVal.zeroOf]
  by_cases h1 : WVal.s32 lo < WVal.s32 x
  · by_cases h2 : WVal.s32 hi < WVal.s32 x
    ·   have s5 : wasmStep (clampWasmMod lo hi)
            ⟨0, 5, [.i32 x, .i32 0], [.i32 x, .i32 lo, .i32 (if WVal.s32 lo < WVal.s32 x then 1 else 0)], [], [], [], []⟩ =
          .cont ⟨0, 6, [.i32 x, .i32 0], [.i32 x], [], [], [], []⟩ := by
          simp [wasmStep, popN, h1, clampWasmMod, WVal.ty]
        have s6 : wasmStep (clampWasmMod lo hi)
            ⟨0, 6, [.i32 x, .i32 0], [.i32 x], [], [], [], []⟩ =
          .cont ⟨0, 7, [.i32 x, .i32 x], [], [], [], [], []⟩ := rfl
        have s7 : wasmStep (clampWasmMod lo hi)
            ⟨0, 7, [.i32 x, .i32 x], [], [], [], [], []⟩ =
          .cont ⟨0, 8, [.i32 x, .i32 x], [.i32 hi], [], [], [], []⟩ := rfl
        have s8 : wasmStep (clampWasmMod lo hi)
            ⟨0, 8, [.i32 x, .i32 x], [.i32 hi], [], [], [], []⟩ =
          .cont ⟨0, 9, [.i32 x, .i32 x], [.i32 hi, .i32 x], [], [], [], []⟩ := rfl
        have s9 : wasmStep (clampWasmMod lo hi)
            ⟨0, 9, [.i32 x, .i32 x], [.i32 hi, .i32 x], [], [], [], []⟩ =
          .cont ⟨0, 10, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 hi], [], [], [], []⟩ := rfl
        have s10 : wasmStep (clampWasmMod lo hi)
            ⟨0, 10, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 hi], [], [], [], []⟩ =
          .cont ⟨0, 11, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 hi, .i32 x], [], [], [], []⟩ := rfl
        have s11 : wasmStep (clampWasmMod lo hi)
            ⟨0, 11, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 hi, .i32 x], [], [], [], []⟩ =
          .cont ⟨0, 12, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 (if WVal.s32 hi < WVal.s32 x then 1 else 0)], [], [], [], []⟩ := by
          simp [wasmStep, clampWasmMod, i32Cmp, i32Bin, popN]
        have s12 : wasmStep (clampWasmMod lo hi)
            ⟨0, 12, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 (if WVal.s32 hi < WVal.s32 x then 1 else 0)], [], [], [], []⟩ =
          .cont ⟨0, 13, [.i32 x, .i32 x], [.i32 hi], [], [], [], []⟩ := by
          simp [wasmStep, popN, h2, clampWasmMod, WVal.ty]
        have s13 : wasmStep (clampWasmMod lo hi)
            ⟨0, 13, [.i32 x, .i32 x], [.i32 hi], [], [], [], []⟩ =
          .done [.i32 hi] := by
          simp [wasmStep, funcSig, clampWasmMod, popN, doReturn]
        have hrun : evalWasmFuel (clampWasmMod lo hi) 20
              ⟨0, 0, [.i32 x, .i32 0], [], [], [], [], []⟩ =
            some ([.i32 (clampVal lo hi x)], []) := by
          simp only [evalWasmFuel, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9,
            s10, s11, s12, s13]
          simp only [clampVal, h1, h2, ite_true, ite_false]
        rw [hcall, hrun]
        rfl
    ·   have s5 : wasmStep (clampWasmMod lo hi)
            ⟨0, 5, [.i32 x, .i32 0], [.i32 x, .i32 lo, .i32 (if WVal.s32 lo < WVal.s32 x then 1 else 0)], [], [], [], []⟩ =
          .cont ⟨0, 6, [.i32 x, .i32 0], [.i32 x], [], [], [], []⟩ := by
          simp [wasmStep, popN, h1, clampWasmMod, WVal.ty]
        have s6 : wasmStep (clampWasmMod lo hi)
            ⟨0, 6, [.i32 x, .i32 0], [.i32 x], [], [], [], []⟩ =
          .cont ⟨0, 7, [.i32 x, .i32 x], [], [], [], [], []⟩ := rfl
        have s7 : wasmStep (clampWasmMod lo hi)
            ⟨0, 7, [.i32 x, .i32 x], [], [], [], [], []⟩ =
          .cont ⟨0, 8, [.i32 x, .i32 x], [.i32 hi], [], [], [], []⟩ := rfl
        have s8 : wasmStep (clampWasmMod lo hi)
            ⟨0, 8, [.i32 x, .i32 x], [.i32 hi], [], [], [], []⟩ =
          .cont ⟨0, 9, [.i32 x, .i32 x], [.i32 hi, .i32 x], [], [], [], []⟩ := rfl
        have s9 : wasmStep (clampWasmMod lo hi)
            ⟨0, 9, [.i32 x, .i32 x], [.i32 hi, .i32 x], [], [], [], []⟩ =
          .cont ⟨0, 10, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 hi], [], [], [], []⟩ := rfl
        have s10 : wasmStep (clampWasmMod lo hi)
            ⟨0, 10, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 hi], [], [], [], []⟩ =
          .cont ⟨0, 11, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 hi, .i32 x], [], [], [], []⟩ := rfl
        have s11 : wasmStep (clampWasmMod lo hi)
            ⟨0, 11, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 hi, .i32 x], [], [], [], []⟩ =
          .cont ⟨0, 12, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 (if WVal.s32 hi < WVal.s32 x then 1 else 0)], [], [], [], []⟩ := by
          simp [wasmStep, clampWasmMod, i32Cmp, i32Bin, popN]
        have s12 : wasmStep (clampWasmMod lo hi)
            ⟨0, 12, [.i32 x, .i32 x], [.i32 hi, .i32 x, .i32 (if WVal.s32 hi < WVal.s32 x then 1 else 0)], [], [], [], []⟩ =
          .cont ⟨0, 13, [.i32 x, .i32 x], [.i32 x], [], [], [], []⟩ := by
          simp [wasmStep, popN, h2, clampWasmMod, WVal.ty]
        have s13 : wasmStep (clampWasmMod lo hi)
            ⟨0, 13, [.i32 x, .i32 x], [.i32 x], [], [], [], []⟩ =
          .done [.i32 x] := by
          simp [wasmStep, funcSig, clampWasmMod, popN, doReturn]
        have hrun : evalWasmFuel (clampWasmMod lo hi) 20
              ⟨0, 0, [.i32 x, .i32 0], [], [], [], [], []⟩ =
            some ([.i32 (clampVal lo hi x)], []) := by
          simp only [evalWasmFuel, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9,
            s10, s11, s12, s13]
          simp only [clampVal, h1, h2, ite_true, ite_false]
        rw [hcall, hrun]
        rfl
  · by_cases h2 : WVal.s32 hi < WVal.s32 lo
    ·   have s5 : wasmStep (clampWasmMod lo hi)
            ⟨0, 5, [.i32 x, .i32 0], [.i32 x, .i32 lo, .i32 (if WVal.s32 lo < WVal.s32 x then 1 else 0)], [], [], [], []⟩ =
          .cont ⟨0, 6, [.i32 x, .i32 0], [.i32 lo], [], [], [], []⟩ := by
          simp [wasmStep, popN, h1, clampWasmMod, WVal.ty]
        have s6 : wasmStep (clampWasmMod lo hi)
            ⟨0, 6, [.i32 x, .i32 0], [.i32 lo], [], [], [], []⟩ =
          .cont ⟨0, 7, [.i32 x, .i32 lo], [], [], [], [], []⟩ := rfl
        have s7 : wasmStep (clampWasmMod lo hi)
            ⟨0, 7, [.i32 x, .i32 lo], [], [], [], [], []⟩ =
          .cont ⟨0, 8, [.i32 x, .i32 lo], [.i32 hi], [], [], [], []⟩ := rfl
        have s8 : wasmStep (clampWasmMod lo hi)
            ⟨0, 8, [.i32 x, .i32 lo], [.i32 hi], [], [], [], []⟩ =
          .cont ⟨0, 9, [.i32 x, .i32 lo], [.i32 hi, .i32 lo], [], [], [], []⟩ := rfl
        have s9 : wasmStep (clampWasmMod lo hi)
            ⟨0, 9, [.i32 x, .i32 lo], [.i32 hi, .i32 lo], [], [], [], []⟩ =
          .cont ⟨0, 10, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 hi], [], [], [], []⟩ := rfl
        have s10 : wasmStep (clampWasmMod lo hi)
            ⟨0, 10, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 hi], [], [], [], []⟩ =
          .cont ⟨0, 11, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 hi, .i32 lo], [], [], [], []⟩ := rfl
        have s11 : wasmStep (clampWasmMod lo hi)
            ⟨0, 11, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 hi, .i32 lo], [], [], [], []⟩ =
          .cont ⟨0, 12, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 (if WVal.s32 hi < WVal.s32 lo then 1 else 0)], [], [], [], []⟩ := by
          simp [wasmStep, clampWasmMod, i32Cmp, i32Bin, popN]
        have s12 : wasmStep (clampWasmMod lo hi)
            ⟨0, 12, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 (if WVal.s32 hi < WVal.s32 lo then 1 else 0)], [], [], [], []⟩ =
          .cont ⟨0, 13, [.i32 x, .i32 lo], [.i32 hi], [], [], [], []⟩ := by
          simp [wasmStep, popN, h2, clampWasmMod, WVal.ty]
        have s13 : wasmStep (clampWasmMod lo hi)
            ⟨0, 13, [.i32 x, .i32 lo], [.i32 hi], [], [], [], []⟩ =
          .done [.i32 hi] := by
          simp [wasmStep, funcSig, clampWasmMod, popN, doReturn]
        have hrun : evalWasmFuel (clampWasmMod lo hi) 20
              ⟨0, 0, [.i32 x, .i32 0], [], [], [], [], []⟩ =
            some ([.i32 (clampVal lo hi x)], []) := by
          simp only [evalWasmFuel, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9,
            s10, s11, s12, s13]
          simp only [clampVal, h1, h2, ite_true, ite_false]
        rw [hcall, hrun]
        rfl
    ·   have s5 : wasmStep (clampWasmMod lo hi)
            ⟨0, 5, [.i32 x, .i32 0], [.i32 x, .i32 lo, .i32 (if WVal.s32 lo < WVal.s32 x then 1 else 0)], [], [], [], []⟩ =
          .cont ⟨0, 6, [.i32 x, .i32 0], [.i32 lo], [], [], [], []⟩ := by
          simp [wasmStep, popN, h1, clampWasmMod, WVal.ty]
        have s6 : wasmStep (clampWasmMod lo hi)
            ⟨0, 6, [.i32 x, .i32 0], [.i32 lo], [], [], [], []⟩ =
          .cont ⟨0, 7, [.i32 x, .i32 lo], [], [], [], [], []⟩ := rfl
        have s7 : wasmStep (clampWasmMod lo hi)
            ⟨0, 7, [.i32 x, .i32 lo], [], [], [], [], []⟩ =
          .cont ⟨0, 8, [.i32 x, .i32 lo], [.i32 hi], [], [], [], []⟩ := rfl
        have s8 : wasmStep (clampWasmMod lo hi)
            ⟨0, 8, [.i32 x, .i32 lo], [.i32 hi], [], [], [], []⟩ =
          .cont ⟨0, 9, [.i32 x, .i32 lo], [.i32 hi, .i32 lo], [], [], [], []⟩ := rfl
        have s9 : wasmStep (clampWasmMod lo hi)
            ⟨0, 9, [.i32 x, .i32 lo], [.i32 hi, .i32 lo], [], [], [], []⟩ =
          .cont ⟨0, 10, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 hi], [], [], [], []⟩ := rfl
        have s10 : wasmStep (clampWasmMod lo hi)
            ⟨0, 10, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 hi], [], [], [], []⟩ =
          .cont ⟨0, 11, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 hi, .i32 lo], [], [], [], []⟩ := rfl
        have s11 : wasmStep (clampWasmMod lo hi)
            ⟨0, 11, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 hi, .i32 lo], [], [], [], []⟩ =
          .cont ⟨0, 12, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 (if WVal.s32 hi < WVal.s32 lo then 1 else 0)], [], [], [], []⟩ := by
          simp [wasmStep, clampWasmMod, i32Cmp, i32Bin, popN]
        have s12 : wasmStep (clampWasmMod lo hi)
            ⟨0, 12, [.i32 x, .i32 lo], [.i32 hi, .i32 lo, .i32 (if WVal.s32 hi < WVal.s32 lo then 1 else 0)], [], [], [], []⟩ =
          .cont ⟨0, 13, [.i32 x, .i32 lo], [.i32 lo], [], [], [], []⟩ := by
          simp [wasmStep, popN, h2, clampWasmMod, WVal.ty]
        have s13 : wasmStep (clampWasmMod lo hi)
            ⟨0, 13, [.i32 x, .i32 lo], [.i32 lo], [], [], [], []⟩ =
          .done [.i32 lo] := by
          simp [wasmStep, funcSig, clampWasmMod, popN, doReturn]
        have hrun : evalWasmFuel (clampWasmMod lo hi) 20
              ⟨0, 0, [.i32 x, .i32 0], [], [], [], [], []⟩ =
            some ([.i32 (clampVal lo hi x)], []) := by
          simp only [evalWasmFuel, s0, s1, s2, s3, s4, s5, s6, s7, s8, s9,
            s10, s11, s12, s13]
          simp only [clampVal, h1, h2, ite_true, ite_false]
        rw [hcall, hrun]
        rfl

/-- Core clamp kernel function. -/
def clampFn (lo hi : BitVec 32) : CoreFn :=
  ⟨"clamp", .pure, false, [("x", .i32)], [("r", .i32)], [],
   .seq (.assign "r" (.lit .i32 (BitVec.ofNat 128 lo.toNat)))
     (.seq
       (.ifStmt (.binop .i32 .lt (.lit .i32 (BitVec.ofNat 128 lo.toNat))
          (.var "x"))
         (.assign "r" (.var "x")) .skip)
       (.seq
         (.ifStmt (.binop .i32 .lt (.lit .i32 (BitVec.ofNat 128 hi.toNat))
            (.var "r"))
           (.assign "r" (.lit .i32 (BitVec.ofNat 128 hi.toNat))) .skip)
         (.returnStmt (.var "r")))), .i32⟩

def clampCoreProg (lo hi : BitVec 32) : CoreProg :=
  ⟨[clampFn lo hi], ofBytesList []⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
/-- Core clamp kernel computes the signed clamp. -/
theorem eval_clampCore (lo hi x : BitVec 32) :
    evalPure (clampCoreProg lo hi) "clamp"
        [.scalar (BitVec.ofNat 128 x.toNat)] emptyMem 20 =
      some (.scalar (BitVec.ofNat 128 (clampVal lo hi x).toNat)) := by
  have h128 : ∀ b : BitVec 32, b.toNat < 2 ^ 128 := by
    intro b
    have hle : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
    have hb := b.isLt
    omega
  by_cases h1 : WVal.s32 lo < WVal.s32 x
  · by_cases h2 : WVal.s32 hi < WVal.s32 x
    all_goals
      (have hmap : (evalStmt (clampCoreProg lo hi) 20 .pure []
            (envInit (clampFn lo hi) [.scalar (BitVec.ofNat 128 x.toNat)])
            emptyMem (clampFn lo hi).body).map (fun r => r.2.2.2) =
          some (.returnF
            (.scalar (BitVec.ofNat 128 (clampVal lo hi x).toNat))) := by
        simp only [clampFn, evalStmt, evalExpr, evalBinop, envInit,
          envOfParams, envLookup, envSet, scalarOf, zeroValOfTy, Val.ofTy,
          Val.maskToWidth, Ty.scalarWidth, toIntOf32, toIntOf32set,
          toIntOf32mod, h1, h2, clampVal, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt lo.isLt, Nat.mod_eq_of_lt hi.isLt,
          Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt (h128 lo),
          Nat.mod_eq_of_lt (h128 hi), Nat.mod_eq_of_lt (h128 x),
          List.find?, List.map_cons, List.map_nil, Option.map_some,
          List.append, List.cons_append, List.nil_append,
          (show ((1 : BitVec 128) = 0) ↔ False by decide),
          (show ((32 : Nat) = 0) ↔ False by decide),
          (show (Ty.i32 = Ty.void) ↔ False by decide),
          (show ((0 : BitVec 128).toNat = 0) by decide),
          Nat.zero_mod, ite_true, ite_false, Option.getD_some,
          (show ((("r" : String) == "x") = false) by decide),
          (show ((("r" : String) == "r") = true) by decide),
          (show ((("x" : String) == "r") = false) by decide),
          (show ((("x" : String) == "x") = true) by decide)]
       obtain ⟨⟨e', m', c', f'⟩, hr, hrf⟩ := Option.map_eq_some_iff.mp hmap
       simp only [] at hrf
       subst hrf
       show (match evalStmt (clampCoreProg lo hi) 20 .pure []
           (envInit (clampFn lo hi) [.scalar (BitVec.ofNat 128 x.toNat)])
           emptyMem (clampFn lo hi).body with
         | some (_, _, _, .returnF v) => some v
         | some (_, _, _, .normal) => some .voidVal
         | _ => none) = _
       rw [hr])
  · by_cases h2 : WVal.s32 hi < WVal.s32 lo
    all_goals
      (have hmap : (evalStmt (clampCoreProg lo hi) 20 .pure []
            (envInit (clampFn lo hi) [.scalar (BitVec.ofNat 128 x.toNat)])
            emptyMem (clampFn lo hi).body).map (fun r => r.2.2.2) =
          some (.returnF
            (.scalar (BitVec.ofNat 128 (clampVal lo hi x).toNat))) := by
        simp only [clampFn, evalStmt, evalExpr, evalBinop, envInit,
          envOfParams, envLookup, envSet, scalarOf, zeroValOfTy, Val.ofTy,
          Val.maskToWidth, Ty.scalarWidth, toIntOf32, toIntOf32set,
          toIntOf32mod, h1, h2, clampVal, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt lo.isLt, Nat.mod_eq_of_lt hi.isLt,
          Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt (h128 lo),
          Nat.mod_eq_of_lt (h128 hi), Nat.mod_eq_of_lt (h128 x),
          List.find?, List.map_cons, List.map_nil, Option.map_some,
          List.append, List.cons_append, List.nil_append,
          (show ((1 : BitVec 128) = 0) ↔ False by decide),
          (show ((32 : Nat) = 0) ↔ False by decide),
          (show (Ty.i32 = Ty.void) ↔ False by decide),
          (show ((0 : BitVec 128).toNat = 0) by decide),
          Nat.zero_mod, ite_true, ite_false, Option.getD_some,
          (show ((("r" : String) == "x") = false) by decide),
          (show ((("r" : String) == "r") = true) by decide),
          (show ((("x" : String) == "r") = false) by decide),
          (show ((("x" : String) == "x") = true) by decide)]
       obtain ⟨⟨e', m', c', f'⟩, hr, hrf⟩ := Option.map_eq_some_iff.mp hmap
       simp only [] at hrf
       subst hrf
       show (match evalStmt (clampCoreProg lo hi) 20 .pure []
           (envInit (clampFn lo hi) [.scalar (BitVec.ofNat 128 x.toNat)])
           emptyMem (clampFn lo hi).body with
         | some (_, _, _, .returnF v) => some v
         | some (_, _, _, .normal) => some .voidVal
         | _ => none) = _
       rw [hr])

/-- Kernel equivalence for the signed clamp: core and
    audit-Wasm agree on every input. -/
theorem clamp_kernel_equiv (lo hi x : BitVec 32) :
    (evalWasmCall (clampWasmMod lo hi) "clamp" [.i32 x] 20).map Prod.fst =
        some [.i32 (clampVal lo hi x)] ∧
      evalPure (clampCoreProg lo hi) "clamp"
          [.scalar (BitVec.ofNat 128 x.toNat)] emptyMem 20 =
        some (.scalar (BitVec.ofNat 128 (clampVal lo hi x).toNat)) :=
  ⟨eval_clampWasm lo hi x, eval_clampCore lo hi x⟩

/-- Relational `@bounds_fn` goal: the clamp maps the signed
    interval into itself. -/
theorem clamp_bounds (lo hi x : BitVec 32)
    (h : WVal.s32 lo ≤ WVal.s32 hi) :
    WVal.s32 lo ≤ WVal.s32 (clampVal lo hi x) ∧
      WVal.s32 (clampVal lo hi x) ≤ WVal.s32 hi := by
  unfold clampVal
  by_cases h1 : WVal.s32 lo < WVal.s32 x
  · by_cases h2 : WVal.s32 hi < WVal.s32 x <;> simp [h1, h2] <;> omega
  · by_cases h2 : WVal.s32 hi < WVal.s32 lo <;> simp [h1, h2] <;> omega

/-! ## Kernel 3: baked-table lookup (E8P-style) -/

/-- Concrete baked table used by the lookup kernel. -/
def lookupTable : List UInt8 :=
  [3, 17, 42, 99, 128, 201, 7, 250, 64, 33, 90, 12, 177, 55, 8, 240]

/-- Core lookup kernel: read one byte of the table segment. -/
def lookupKernelFn : CoreFn :=
  ⟨"lookup", .pure, false, [("idx", .i32)], [],
   [{ seg := .table, off := 0, len := 4096, isMut := false }],
   .returnStmt (.loadE .table (.var "idx") .u8), .u8⟩

/-- Core program whose baked table bytes are `lookupTable`. -/
def lookupCoreProg : CoreProg :=
  ⟨[lookupKernelFn], ofBytesList lookupTable⟩

/-- Compiled lookup kernel (audit module): active data
    segment holding the same table bytes. -/
def lookupWasmMod : AuditModule :=
  ⟨[([.i32], [.i32])], [0], [[]],
   [[.localGet 0, .i32Load8u 0 0]],
   1, [], [("lookup", 0)], [(0, lookupTable)]⟩

/-- The baked core table and the module table segment agree
    byte-for-byte. -/
theorem verify_lookup_table :
    verifyProgTable lookupCoreProg lookupWasmMod = true := by
  decide

set_option maxRecDepth 200000 in
set_option maxHeartbeats 6400000 in
/-- Core lookup on concrete indices (kernel-checked). -/
theorem lookupCore_eval_all :
    ∀ k ∈ List.range 16,
      evalPure lookupCoreProg "lookup"
          [.scalar (BitVec.ofNat 128 k)]
          (withTable lookupCoreProg emptyMem) 10 =
        some (.scalar (BitVec.ofNat 128
          (lookupTable.getD k 0).toNat)) := by
  decide

set_option maxRecDepth 400000 in
set_option maxHeartbeats 6400000 in
/-- Wasm lookup on concrete indices (kernel-checked). -/
theorem lookupWasm_eval_all :
    ∀ k ∈ List.range 16,
      (evalWasmCall lookupWasmMod "lookup"
          [.i32 (BitVec.ofNat 32 k)] 10).map Prod.fst =
        some [.i32 (BitVec.ofNat 32 (lookupTable.getD k 0).toNat)] := by
  decide

/-- Kernel equivalence for table lookup on every in-range
    index, together with the table-byte verification. -/
theorem lookup_kernel_equiv (idx : BitVec 32) (h : idx.toNat < 16) :
    verifyProgTable lookupCoreProg lookupWasmMod = true ∧
      (evalWasmCall lookupWasmMod "lookup" [.i32 idx] 10).map Prod.fst =
        some [.i32 (BitVec.ofNat 32
          (lookupTable.getD idx.toNat 0).toNat)] ∧
      evalPure lookupCoreProg "lookup"
          [.scalar (BitVec.ofNat 128 idx.toNat)]
          (withTable lookupCoreProg emptyMem) 10 =
        some (.scalar (BitVec.ofNat 128
          (lookupTable.getD idx.toNat 0).toNat)) := by
  have hidx : BitVec.ofNat 32 idx.toNat = idx := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt idx.isLt]
  have hk : idx.toNat ∈ List.range 16 := List.mem_range.mpr h
  refine ⟨verify_lookup_table, ?_, ?_⟩
  · have h := lookupWasm_eval_all idx.toNat hk
    rw [hidx] at h
    exact h
  · exact lookupCore_eval_all idx.toNat hk

/-! ## Kernel 4: conservative SDF step (fix16-style arithmetic) -/

/-- Arithmetic right shift on `Int` is floor division by a
    power of two. -/
theorem intShiftRightDiv (v : Int) (n : Nat) : (v >>> n) = v / 2^n := by
  cases v with
  | ofNat m =>
      rw [Int.shiftRight_eq]
      show Int.ofNat (m >>> n) = Int.ofNat m / 2^n
      rw [Nat.shiftRight_eq_div_pow]
      simp
  | negSucc m =>
      rw [Int.shiftRight_eq]
      show Int.negSucc (m >>> n) = Int.negSucc m / 2^n
      rw [Nat.shiftRight_eq_div_pow]
      have h2s : (0 : Int) < 2^n := by
        have h : ((2^n : Nat) : Int) = (2^n : Int) := by simp
        have h2 : 0 < 2^n := Nat.pow_pos (a := 2) (n := n) (by decide)
        omega
      have hdm0 : (2^n) * (m / 2^n) + m % 2^n = m := Nat.div_add_mod m (2^n)
      have hdm : (2^n : Int) * ((m / 2^n : Nat) : Int) +
          ((m % 2^n : Nat) : Int) = (m : Int) := by
        have h := congrArg (fun k : Nat => (k : Int)) hdm0
        simpa using h
      have hlt : ((m % 2^n : Nat) : Int) < (2^n : Int) := by
        have h := Nat.mod_lt m (Nat.pow_pos (a := 2) (n := n) (by decide))
        have hcast : ((2^n : Nat) : Int) = (2^n : Int) := by simp
        omega
      have e1 : Int.negSucc (m / 2^n) = -((m / 2^n : Nat) : Int) - 1 := by
        simp only [Int.negSucc_eq]
        omega
      have e2 : Int.negSucc m = -((m : Int) + 1) := by simp [Int.negSucc_eq]
      rw [e1, e2]
      have hprod : (2^n : Int) * (-((m / 2^n : Nat) : Int) - 1) =
          -((2^n : Int) * ((m / 2^n : Nat) : Int)) - 2^n := by
        simp [Int.mul_sub, Int.mul_neg]
      have hdecomp : -((m : Int) + 1) =
          ((2^n : Int) - 1 - ((m % 2^n : Nat) : Int)) +
            (2^n : Int) * (-((m / 2^n : Nat) : Int) - 1) := by omega
      rw [hdecomp, Int.add_mul_ediv_left _ _ (by omega : (2^n : Int) ≠ 0),
        Int.ediv_eq_zero_of_lt (by omega) (by omega)]
      simp

/-- Signed interpretation of `BitVec.ofInt` in range. -/
theorem s32_ofInt32 (v : Int) (h1 : -(2^31 : Int) ≤ v)
    (h2 : v < 2^31) : WVal.s32 (BitVec.ofInt 32 v) = v := by
  unfold WVal.s32
  rw [BitVec.toNat_ofInt]
  have hcast : ((2^32 : Nat) : Int) = (2^32 : Int) := by simp
  by_cases hv : 0 ≤ v
  · have hem : v % ((2^32 : Nat) : Int) = v := by
      rw [hcast]
      exact Int.emod_eq_of_lt hv (by omega)
    rw [hem]
    have hlt : v.toNat < 2^31 := by omega
    simp [hlt, Int.toNat_of_nonneg hv]
  · have hem : v % ((2^32 : Nat) : Int) = v + 2^32 := by
      rw [hcast]
      have h1' : (v + 2^32) % (2^32 : Int) = v + 2^32 :=
        Int.emod_eq_of_lt (by omega) (by omega)
      have h2' : (v + 2^32) % (2^32 : Int) = v % (2^32 : Int) := by
        have h := Int.add_mul_emod_self_left v (2^32 : Int) 1
        simpa using h
      omega
    rw [hem]
    have hge : ¬ (v + 2^32).toNat < 2^31 := by omega
    have hcast2 : (((v + 2^32).toNat : Nat) : Int) = v + 2^32 :=
      Int.toNat_of_nonneg (by omega)
    rw [if_neg hge, hcast2]
    omega

/-- Signed interpretation respects subtraction within range. -/
theorem s32_sub_of_bound (d r : BitVec 32)
    (hlo : -(2^31 : Int) ≤ WVal.s32 d - WVal.s32 r)
    (hhi : WVal.s32 d - WVal.s32 r < 2^31) :
    WVal.s32 (d - r) = WVal.s32 d - WVal.s32 r := by
  have hEq : (d - r) = BitVec.ofInt 32 (WVal.s32 d - WVal.s32 r) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_sub, BitVec.toNat_ofInt]
    have hcast : ((2^32 : Nat) : Int) = (2^32 : Int) := by simp
    unfold WVal.s32 at hlo hhi ⊢
    rw [hcast]
    by_cases hd : d.toNat < 2^31 <;> by_cases hr : r.toNat < 2^31 <;>
      simp [hd, hr] <;> omega
  rw [hEq]
  exact s32_ofInt32 _ hlo hhi

/-- `clampPack` at 32 bits signed is the identity in range. -/
theorem clampPack32 (v : Int) (h1 : -(2^31 : Int) ≤ v)
    (h2 : v < 2^31) :
    (clampPack 32 true v).toNat = (BitVec.ofInt 32 v).toNat := by
  have hmax : max (-2147483648 : Int) (min (2147483647 : Int) v) = v := by
    omega
  have hcp : clampPack 32 true v = BitVec.ofInt 32 v := by
    simp [clampPack, hmax]
  rw [hcp]

/-- Core saturating subtraction agrees with mathematical
    subtraction on i32 when the result is in range. -/
theorem satSub32 (d r : BitVec 32)
    (hlo : -(2^31 : Int) ≤ WVal.s32 d - WVal.s32 r)
    (hhi : WVal.s32 d - WVal.s32 r < 2^31) :
    Val.toIntOf .i32 (satSub .i32 (BitVec.ofNat 128 d.toNat)
      (BitVec.ofNat 128 r.toNat)) =
      WVal.s32 d - WVal.s32 r := by
  unfold satSub
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned,
    (show ((32 : Nat) = 0) ↔ False by decide),
    (show ((!true) = true) ↔ False by decide), ite_false]
  have hmax : max (-2147483648 : Int)
      (min (2147483647 : Int) (WVal.s32 d - WVal.s32 r)) =
      WVal.s32 d - WVal.s32 r := by
    omega
  have hcp : clampPack 32 true (WVal.s32 d - WVal.s32 r) =
      BitVec.ofInt 32 (WVal.s32 d - WVal.s32 r) := by
    simp [clampPack, hmax]
  simp only [toIntOf32]
  rw [hcp]
  exact s32_ofInt32 _ hlo hhi

/-- SDF step value: `(d - r) >>> 8` in signed arithmetic. -/
def sdfVal (d r : BitVec 32) : BitVec 32 :=
  BitVec.ofInt 32 ((WVal.s32 d - WVal.s32 r) >>> 8)

/-- Compiled SDF step kernel (audit module). -/
def sdfWasmMod : AuditModule :=
  ⟨[([.i32, .i32], [.i32])], [0], [[]],
   [[.localGet 0, .localGet 1, .i32Sub, .i32Const 8, .i32ShrS]],
   0, [], [("sdf", 0)], []⟩

/-- Core SDF step kernel function. -/
def sdfFn : CoreFn :=
  ⟨"sdf", .pure, false, [("d", .i32), ("r", .i32)], [], [],
   .returnStmt (.binop .i32 .shr
     (.binop .i32 .sub (.var "d") (.var "r"))
     (.lit .i32 (BitVec.ofNat 128 8))), .i32⟩

/-- Core program containing only the SDF kernel. -/
def sdfCoreProg : CoreProg :=
  ⟨[sdfFn], ofBytesList []⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
theorem eval_sdfWasm (d r : BitVec 32)
    (hlo : -(2^31 : Int) ≤ WVal.s32 d - WVal.s32 r)
    (hhi : WVal.s32 d - WVal.s32 r < 2^31) :
    (evalWasmCall sdfWasmMod "sdf" [.i32 d, .i32 r] 20).map Prod.fst =
      some [.i32 (sdfVal d r)] := by
  have hsub : WVal.s32 (d - r) = WVal.s32 d - WVal.s32 r :=
    s32_sub_of_bound d r hlo hhi
  have t0 : wasmStep sdfWasmMod
      ⟨0, 0, [.i32 d, .i32 r], [], [], [], [], []⟩ =
    .cont ⟨0, 1, [.i32 d, .i32 r], [.i32 d], [], [], [], []⟩ := rfl
  have t1 : wasmStep sdfWasmMod
      ⟨0, 1, [.i32 d, .i32 r], [.i32 d], [], [], [], []⟩ =
    .cont ⟨0, 2, [.i32 d, .i32 r], [.i32 d, .i32 r], [], [], [], []⟩ := rfl
  have t2 : wasmStep sdfWasmMod
      ⟨0, 2, [.i32 d, .i32 r], [.i32 d, .i32 r], [], [], [], []⟩ =
    .cont ⟨0, 3, [.i32 d, .i32 r], [.i32 (d - r)], [], [], [], []⟩ := rfl
  have t3 : wasmStep sdfWasmMod
      ⟨0, 3, [.i32 d, .i32 r], [.i32 (d - r)], [], [], [], []⟩ =
    .cont ⟨0, 4, [.i32 d, .i32 r], [.i32 (d - r), .i32 8],
      [], [], [], []⟩ := rfl
  have t4 : wasmStep sdfWasmMod
      ⟨0, 4, [.i32 d, .i32 r], [.i32 (d - r), .i32 8], [], [], [], []⟩ =
    .cont ⟨0, 5, [.i32 d, .i32 r],
      [.i32 (BitVec.ofInt 32 (WVal.s32 (d - r) / 256))],
      [], [], [], []⟩ := by
    simp [wasmStep, sdfWasmMod, i32Bin, popN]
  have t5 : wasmStep sdfWasmMod
      ⟨0, 5, [.i32 d, .i32 r],
        [.i32 (BitVec.ofInt 32 (WVal.s32 (d - r) / 256))],
        [], [], [], []⟩ =
    .done [.i32 (BitVec.ofInt 32 (WVal.s32 (d - r) / 256))] := by
    simp [wasmStep, funcSig, sdfWasmMod, popN, doReturn]
  have hcall : evalWasmCall sdfWasmMod "sdf" [.i32 d, .i32 r] 20 =
      evalWasmFuel sdfWasmMod 20
        ⟨0, 0, [.i32 d, .i32 r], [], [], [], [], []⟩ := by
    simp [evalWasmCall, sdfWasmMod, funcSig, initialMem, WVal.ty,
      WVal.zeroOf]
  have hrun : evalWasmFuel sdfWasmMod 20
        ⟨0, 0, [.i32 d, .i32 r], [], [], [], [], []⟩ =
      some ([.i32 (sdfVal d r)], []) := by
    simp only [evalWasmFuel, t0, t1, t2, t3, t4, t5]
    simp only [hsub, sdfVal, intShiftRightDiv,
      (show ((2 : Int) ^ 8) = 256 by decide)]
  rw [hcall, hrun]
  rfl

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
/-- Core SDF kernel computes the same truncated step (when
    the saturating subtraction does not clamp). -/
theorem eval_sdfCore (d r : BitVec 32)
    (hlo : -(2^31 : Int) ≤ WVal.s32 d - WVal.s32 r)
    (hhi : WVal.s32 d - WVal.s32 r < 2^31) :
    evalPure sdfCoreProg "sdf"
        [.scalar (BitVec.ofNat 128 d.toNat),
         .scalar (BitVec.ofNat 128 r.toNat)] emptyMem 20 =
      some (.scalar (BitVec.ofNat 128 (sdfVal d r).toNat)) := by
  have h128 : ∀ b : BitVec 32, b.toNat < 2 ^ 128 := by
    intro b
    have hle : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
    have hb := b.isLt
    omega
  have hsat := satSub32 d r hlo hhi
  have hrng : -(2^31 : Int) ≤ (WVal.s32 d - WVal.s32 r) >>> 8 ∧
      (WVal.s32 d - WVal.s32 r) >>> 8 < 2^31 := by
    rw [intShiftRightDiv]
    omega
  have hcp := clampPack32 _ hrng.1 hrng.2
  have hmap : (evalStmt sdfCoreProg 20 .pure []
        (envInit sdfFn [.scalar (BitVec.ofNat 128 d.toNat),
          .scalar (BitVec.ofNat 128 r.toNat)])
        emptyMem sdfFn.body).map (fun r => r.2.2.2) =
      some (.returnF (.scalar (BitVec.ofNat 128 (sdfVal d r).toNat))) := by
    simp only [sdfFn, evalStmt, evalExpr, evalBinop, envInit,
      envOfParams, envLookup, envSet, scalarOf, zeroValOfTy, Val.ofTy,
      Val.maskToWidth, Ty.scalarWidth, Ty.isSigned, toIntOf32, hsat,
      hcp, sdfVal, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt d.isLt, Nat.mod_eq_of_lt r.isLt,
      Nat.mod_eq_of_lt (h128 d), Nat.mod_eq_of_lt (h128 r),
      Nat.mod_eq_of_lt (show (8 : Nat) < 2 ^ 32 by decide),
      Nat.mod_eq_of_lt (show (8 : Nat) < 2 ^ 128 by decide),
      List.find?, List.map_cons, List.map_nil, Option.map_some,
      List.append, List.cons_append, List.nil_append,
      (show ((1 : BitVec 128) = 0) ↔ False by decide),
      (show ((32 : Nat) = 0) ↔ False by decide),
      (show (Ty.i32 = Ty.void) ↔ False by decide),
      (show ((0 : BitVec 128).toNat = 0) by decide),
      (show (8 % 32) = 8 by decide),
      (show max 32 1 = 32 by decide),
      Nat.zero_mod, ite_true, ite_false, Option.getD_some,
      (show ((("d" : String) == "d") = true) by decide),
      (show ((("d" : String) == "r") = false) by decide),
      (show ((("r" : String) == "d") = false) by decide),
      (show ((("r" : String) == "r") = true) by decide)]
  obtain ⟨⟨e', m', c', f'⟩, hr, hrf⟩ := Option.map_eq_some_iff.mp hmap
  simp only [] at hrf
  subst hrf
  show (match evalStmt sdfCoreProg 20 .pure []
      (envInit sdfFn [.scalar (BitVec.ofNat 128 d.toNat),
        .scalar (BitVec.ofNat 128 r.toNat)])
      emptyMem sdfFn.body with
    | some (_, _, _, .returnF v) => some v
    | some (_, _, _, .normal) => some .voidVal
    | _ => none) = _
  rw [hr]

/-- Kernel equivalence for the SDF step: core and audit-Wasm
    agree whenever the intermediate subtraction is in range. -/
theorem sdf_kernel_equiv (d r : BitVec 32)
    (hlo : -(2^31 : Int) ≤ WVal.s32 d - WVal.s32 r)
    (hhi : WVal.s32 d - WVal.s32 r < 2^31) :
    (evalWasmCall sdfWasmMod "sdf" [.i32 d, .i32 r] 20).map Prod.fst =
        some [.i32 (sdfVal d r)] ∧
      evalPure sdfCoreProg "sdf"
          [.scalar (BitVec.ofNat 128 d.toNat),
           .scalar (BitVec.ofNat 128 r.toNat)] emptyMem 20 =
        some (.scalar (BitVec.ofNat 128 (sdfVal d r).toNat)) :=
  ⟨eval_sdfWasm d r hlo hhi, eval_sdfCore d r hlo hhi⟩

/-- The truncated SDF step never exceeds the conservative
    (untruncated) step. -/
theorem sdfStep_le (d r : BitVec 32)
    (hlo : -(2^31 : Int) ≤ WVal.s32 d - WVal.s32 r)
    (hhi : WVal.s32 d - WVal.s32 r < 2^31)
    (hpos : 0 ≤ WVal.s32 d - WVal.s32 r) :
    WVal.s32 (sdfVal d r) ≤ WVal.s32 d - WVal.s32 r := by
  have hrng : -(2^31 : Int) ≤ (WVal.s32 d - WVal.s32 r) >>> 8 ∧
      (WVal.s32 d - WVal.s32 r) >>> 8 < 2^31 := by
    rw [intShiftRightDiv]
    omega
  unfold sdfVal
  rw [s32_ofInt32 _ hrng.1 hrng.2, intShiftRightDiv]
  omega

end WrelaSpec
