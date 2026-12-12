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

/-- Exact (offset-sensitive) table verification: the module's
    active segments must be exactly the expected segment list. -/
def verifyTableBytesAt (offset : Nat) (bytes : List UInt8)
    (mod : AuditModule) : Bool :=
  mod.dataSegs == [(offset, bytes)]

theorem verifyTableBytesAt_eq_true_iff (offset : Nat)
    (bytes : List UInt8) (mod : AuditModule) :
    verifyTableBytesAt offset bytes mod = true ↔
      mod.dataSegs = [(offset, bytes)] := by
  simp [verifyTableBytesAt]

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

/-- The lookup module's table segment is exactly the baked
    core table at offset 0 (offset-sensitive). -/
theorem verify_lookup_exact :
    verifyTableBytesAt 0 lookupTable lookupWasmMod = true := by
  decide

/-- Kernel equivalence for table lookup on every in-range
    index, together with the table-byte verification. -/
theorem lookup_kernel_equiv (idx : BitVec 32) (h : idx.toNat < 16) :
    verifyProgTable lookupCoreProg lookupWasmMod = true ∧
      verifyTableBytesAt 0 lookupTable lookupWasmMod = true ∧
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
  refine ⟨verify_lookup_table, verify_lookup_exact, ?_, ?_⟩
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

/-- Signed interpretation of `BitVec.ofInt` at width 64. -/
theorem s64_ofInt64 (v : Int) (h1 : -(2^63 : Int) ≤ v)
    (h2 : v < 2^63) : WVal.s64 (BitVec.ofInt 64 v) = v := by
  unfold WVal.s64
  rw [BitVec.toNat_ofInt]
  have hcast : ((2^64 : Nat) : Int) = (2^64 : Int) := by simp
  by_cases hv : 0 ≤ v
  · have hem : v % ((2^64 : Nat) : Int) = v := by
      rw [hcast]
      exact Int.emod_eq_of_lt hv (by omega)
    rw [hem]
    have hlt : v.toNat < 2^63 := by omega
    simp [hlt, Int.toNat_of_nonneg hv]
  · have hem : v % ((2^64 : Nat) : Int) = v + 2^64 := by
      rw [hcast]
      have h1' : (v + 2^64) % (2^64 : Int) = v + 2^64 :=
        Int.emod_eq_of_lt (by omega) (by omega)
      have h2' : (v + 2^64) % (2^64 : Int) = v % (2^64 : Int) := by
        have h := Int.add_mul_emod_self_left v (2^64 : Int) 1
        simpa using h
      omega
    rw [hem]
    have hge : ¬ (v + 2^64).toNat < 2^63 := by omega
    have hcast2 : (((v + 2^64).toNat : Nat) : Int) = v + 2^64 :=
      Int.toNat_of_nonneg (by omega)
    rw [if_neg hge, hcast2]
    omega

/-- Subtraction of sign-extended i64 values is exact. -/
theorem ofInt64_sub_ofInt64 (d r : BitVec 32) :
    (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) =
      BitVec.ofInt 64 (WVal.s32 d - WVal.s32 r) := by
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_sub, BitVec.toNat_ofInt, BitVec.toNat_ofInt,
    BitVec.toNat_ofInt]
  have hcast : ((2^64 : Nat) : Int) = (2^64 : Int) := by simp
  unfold WVal.s32
  rw [hcast]
  by_cases hd : d.toNat < 2^31 <;> by_cases hr : r.toNat < 2^31 <;>
    simp [hd, hr] <;> omega

/-- Core saturating subtraction, stated totally: the result
    is the clamped mathematical difference. -/
theorem satSub32_total (d r : BitVec 32) :
    Val.toIntOf .i32 (satSub .i32 (BitVec.ofNat 128 d.toNat)
      (BitVec.ofNat 128 r.toNat)) =
      max (-(2^31 : Int)) (min (2^31 - 1 : Int)
        (WVal.s32 d - WVal.s32 r)) := by
  unfold satSub
  simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned,
    (show ((32 : Nat) = 0) ↔ False by decide),
    (show ((!true) = true) ↔ False by decide), ite_false]
  have hcp : clampPack 32 true (WVal.s32 d - WVal.s32 r) =
      BitVec.ofInt 32 (max (-2147483648 : Int)
        (min (2147483647 : Int) (WVal.s32 d - WVal.s32 r))) := by
    simp [clampPack]
  simp only [toIntOf32]
  rw [hcp]
  have hc1 : -(2^31 : Int) ≤ max (-2147483648 : Int)
      (min (2147483647 : Int) (WVal.s32 d - WVal.s32 r)) := by omega
  have hc2 : max (-2147483648 : Int)
      (min (2147483647 : Int) (WVal.s32 d - WVal.s32 r)) < 2^31 := by
    omega
  rw [s32_ofInt32 _ hc1 hc2]
  omega


/-- SDF step value: the clamped (saturating) difference
    shifted right by 8, matching the core `fix16` shape. -/
def sdfVal (d r : BitVec 32) : BitVec 32 :=
  BitVec.ofInt 32
    ((max (-(2^31 : Int)) (min (2^31 - 1 : Int)
      (WVal.s32 d - WVal.s32 r))) >>> 8)

/-- Compiled SDF step kernel (audit module). -/
def sdfWasmMod : AuditModule :=
  ⟨[([.i32, .i32], [.i32])], [0], [[.i32, .i32]],
   [[.localGet 0, .i64ExtendI32S, .localGet 1, .i64ExtendI32S, .i64Sub,
     .localTee 2,
     .i32Const (BitVec.ofInt 32 (-2147483648)), .localGet 2, .i32WrapI64,
     .localGet 2, .i64Const (BitVec.ofInt 64 (-2147483648)), .i64LtS,
     .select, .localTee 3,
     .i32Const (BitVec.ofInt 32 2147483647), .localGet 3,
     .i64Const (BitVec.ofInt 64 2147483647), .localGet 2, .i64LtS,
     .select, .i32Const 8, .i32ShrS]],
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
theorem eval_sdfWasm (d r : BitVec 32) :
    (evalWasmCall sdfWasmMod "sdf" [.i32 d, .i32 r] 30).map Prod.fst =
      some [.i32 (sdfVal d r)] := by
  have hdiff64 : (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) =
      BitVec.ofInt 64 (WVal.s32 d - WVal.s32 r) :=
    ofInt64_sub_ofInt64 d r
  have hs64diff : WVal.s64 (BitVec.ofInt 64 (WVal.s32 d - WVal.s32 r)) =
      WVal.s32 d - WVal.s32 r := by
    apply s64_ofInt64 <;> unfold WVal.s32 at * <;> omega
  have hs64min : WVal.s64 (BitVec.ofInt 64 (-2147483648)) =
      -2147483648 := s64_ofInt64 _ (by decide) (by decide)
  have hs64max : WVal.s64 (BitVec.ofInt 64 2147483647) =
      2147483647 := s64_ofInt64 _ (by decide) (by decide)
  have w0 : wasmStep sdfWasmMod
      ⟨0, 0, [.i32 d, .i32 r, .i32 0, .i32 0], [], [], [], [], []⟩ =
    .cont ⟨0, 1, [.i32 d, .i32 r, .i32 0, .i32 0], [.i32 d], [], [], [], []⟩ := rfl
  have w1 : wasmStep sdfWasmMod
      ⟨0, 1, [.i32 d, .i32 r, .i32 0, .i32 0], [.i32 d], [], [], [], []⟩ =
    .cont ⟨0, 2, [.i32 d, .i32 r, .i32 0, .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d))], [], [], [], []⟩ := by
    simp [wasmStep, sdfWasmMod, popN]
  have w2 : wasmStep sdfWasmMod
      ⟨0, 2, [.i32 d, .i32 r, .i32 0, .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d))], [], [], [], []⟩ =
    .cont ⟨0, 3, [.i32 d, .i32 r, .i32 0, .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d)), .i32 r], [], [], [], []⟩ := rfl
  have w3 : wasmStep sdfWasmMod
      ⟨0, 3, [.i32 d, .i32 r, .i32 0, .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d)), .i32 r], [], [], [], []⟩ =
    .cont ⟨0, 4, [.i32 d, .i32 r, .i32 0, .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d)), .i64 (BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ := by
    simp [wasmStep, sdfWasmMod, popN]
  have w4 : wasmStep sdfWasmMod
      ⟨0, 4, [.i32 d, .i32 r, .i32 0, .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d)), .i64 (BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ =
    .cont ⟨0, 5, [.i32 d, .i32 r, .i32 0, .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ := by
    simp [wasmStep, sdfWasmMod, i64Bin, popN]
  have w5 : wasmStep sdfWasmMod
      ⟨0, 5, [.i32 d, .i32 r, .i32 0, .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ =
    .cont ⟨0, 6, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ := by
    simp [wasmStep, sdfWasmMod, popN]
  have w6 : wasmStep sdfWasmMod
      ⟨0, 6, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ =
    .cont ⟨0, 7, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ := rfl
  have w7 : wasmStep sdfWasmMod
      ⟨0, 7, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ =
    .cont ⟨0, 8, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ := rfl
  have w8 : wasmStep sdfWasmMod
      ⟨0, 8, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ =
    .cont ⟨0, 9, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ := by
    simp [wasmStep, sdfWasmMod, popN]
  have w9 : wasmStep sdfWasmMod
      ⟨0, 9, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ =
    .cont ⟨0, 10, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ := rfl
  have w10 : wasmStep sdfWasmMod
      ⟨0, 10, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ =
    .cont ⟨0, 11, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i64 (BitVec.ofInt 64 (-2147483648))], [], [], [], []⟩ := rfl
  have w11 : wasmStep sdfWasmMod
      ⟨0, 11, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i64 (BitVec.ofInt 64 (-2147483648))], [], [], [], []⟩ =
    .cont ⟨0, 12, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (if WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) < WVal.s64 (BitVec.ofInt 64 (-2147483648)) then 1 else 0)], [], [], [], []⟩ := by
    simp [wasmStep, sdfWasmMod, i64Cmp, popN]
  have hcall : evalWasmCall sdfWasmMod "sdf" [.i32 d, .i32 r] 30 =
      evalWasmFuel sdfWasmMod 30
        ⟨0, 0, [.i32 d, .i32 r, .i32 0, .i32 0], [], [], [], [], []⟩ := by
    simp [evalWasmCall, sdfWasmMod, funcSig, initialMem, WVal.ty,
      WVal.zeroOf]
  by_cases hpos : (2147483647 : Int) < WVal.s32 d - WVal.s32 r
  · by_cases hneg : WVal.s32 d - WVal.s32 r < -2147483648
    · exfalso
      omega
    · have hc1 : ¬ (WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) -
          BitVec.ofInt 64 (WVal.s32 r)) <
          WVal.s64 (BitVec.ofInt 64 (-2147483648))) := by
        rw [hdiff64, hs64diff, hs64min]
        omega
      have hc2 : WVal.s64 (BitVec.ofInt 64 2147483647) <
          WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) -
            BitVec.ofInt 64 (WVal.s32 r)) := by
        rw [hdiff64, hs64diff, hs64max]
        omega
      have w12 : wasmStep sdfWasmMod
          ⟨0, 12, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (if WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) < WVal.s64 (BitVec.ofInt 64 (-2147483648)) then 1 else 0)], [], [], [], []⟩ =
        .cont ⟨0, 13, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ := by
        have hcondVal : (if WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) < WVal.s64 (BitVec.ofInt 64 (-2147483648))
            then (1 : BitVec 32) else 0) = 0 := by
          simp only [hc1, ite_false, ite_true]
        rw [hcondVal]
        exact rfl
      have w13 : wasmStep sdfWasmMod
          ⟨0, 13, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ =
        .cont ⟨0, 14, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ := by
        simp [wasmStep, sdfWasmMod, popN]
      have w14 : wasmStep sdfWasmMod
          ⟨0, 14, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ =
        .cont ⟨0, 15, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647)], [], [], [], []⟩ := rfl
      have w15 : wasmStep sdfWasmMod
          ⟨0, 15, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647)], [], [], [], []⟩ =
        .cont ⟨0, 16, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ := rfl
      have w16 : wasmStep sdfWasmMod
          ⟨0, 16, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ =
        .cont ⟨0, 17, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 2147483647)], [], [], [], []⟩ := rfl
      have w17 : wasmStep sdfWasmMod
          ⟨0, 17, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 2147483647)], [], [], [], []⟩ =
        .cont ⟨0, 18, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 2147483647), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ := rfl
      have w18 : wasmStep sdfWasmMod
          ⟨0, 18, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 2147483647), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ =
        .cont ⟨0, 19, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (if WVal.s64 (BitVec.ofInt 64 2147483647) < WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) then 1 else 0)], [], [], [], []⟩ := by
        simp [wasmStep, sdfWasmMod, i64Cmp, popN]
      have w19 : wasmStep sdfWasmMod
          ⟨0, 19, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (if WVal.s64 (BitVec.ofInt 64 2147483647) < WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) then 1 else 0)], [], [], [], []⟩ =
        .cont ⟨0, 20, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647)], [], [], [], []⟩ := by
        have hcondVal2 : (if WVal.s64 (BitVec.ofInt 64 2147483647) < WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))
            then (1 : BitVec 32) else 0) = 1 := by
          simp only [hc2, ite_false, ite_true]
        rw [hcondVal2]
        exact rfl
      have w20 : wasmStep sdfWasmMod
          ⟨0, 20, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647)], [], [], [], []⟩ =
        .cont ⟨0, 21, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 8], [], [], [], []⟩ := rfl
      have w21 : wasmStep sdfWasmMod
          ⟨0, 21, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 8], [], [], [], []⟩ =
        .cont ⟨0, 22, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofInt 32 2147483647) / 256))], [], [], [], []⟩ := rfl
      have w22 : wasmStep sdfWasmMod
          ⟨0, 22, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofInt 32 2147483647) / 256))], [], [], [], []⟩ =
        .done [.i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofInt 32 2147483647) / 256))] := by
        simp [wasmStep, funcSig, sdfWasmMod, popN, doReturn]
      have hclampEq : max (-(2^31 : Int))
            (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r)) =
          2147483647 := by omega
      have hshr : ((2147483647 : Int) >>> 8) = 8388607 := by decide
      have hs32max : WVal.s32 (BitVec.ofInt 32 2147483647) =
          2147483647 := s32_ofInt32 _ (by decide) (by decide)
      have hrun : evalWasmFuel sdfWasmMod 30
            ⟨0, 0, [.i32 d, .i32 r, .i32 0, .i32 0], [], [], [], [], []⟩ =
          some ([.i32 (sdfVal d r)], []) := by
        simp only [evalWasmFuel, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9,
          w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21, w22]
        simp only [hs32max, sdfVal, hclampEq, hshr,
          (show ((2147483647 : Int) / 256) = 8388607 by decide)]
      rw [hcall, hrun]
      rfl
  · by_cases hneg : WVal.s32 d - WVal.s32 r < -2147483648
    · have hc1 : WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) -
          BitVec.ofInt 64 (WVal.s32 r)) <
          WVal.s64 (BitVec.ofInt 64 (-2147483648)) := by
        rw [hdiff64, hs64diff, hs64min]
        omega
      have hc2 : ¬ (WVal.s64 (BitVec.ofInt 64 2147483647) <
          WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) -
            BitVec.ofInt 64 (WVal.s32 r))) := by
        rw [hdiff64, hs64diff, hs64max]
        omega
      have w12 : wasmStep sdfWasmMod
          ⟨0, 12, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (if WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) < WVal.s64 (BitVec.ofInt 64 (-2147483648)) then 1 else 0)], [], [], [], []⟩ =
        .cont ⟨0, 13, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ := by
        have hcondVal : (if WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) < WVal.s64 (BitVec.ofInt 64 (-2147483648))
            then (1 : BitVec 32) else 0) = 1 := by
          simp only [hc1, ite_false, ite_true]
        rw [hcondVal]
        exact rfl
      have w13 : wasmStep sdfWasmMod
          ⟨0, 13, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ =
        .cont ⟨0, 14, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ := by
        simp [wasmStep, sdfWasmMod, popN]
      have w14 : wasmStep sdfWasmMod
          ⟨0, 14, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ =
        .cont ⟨0, 15, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647)], [], [], [], []⟩ := rfl
      have w15 : wasmStep sdfWasmMod
          ⟨0, 15, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647)], [], [], [], []⟩ =
        .cont ⟨0, 16, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ := rfl
      have w16 : wasmStep sdfWasmMod
          ⟨0, 16, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ =
        .cont ⟨0, 17, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofInt 32 (-2147483648)), .i64 (BitVec.ofInt 64 2147483647)], [], [], [], []⟩ := rfl
      have w17 : wasmStep sdfWasmMod
          ⟨0, 17, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofInt 32 (-2147483648)), .i64 (BitVec.ofInt 64 2147483647)], [], [], [], []⟩ =
        .cont ⟨0, 18, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofInt 32 (-2147483648)), .i64 (BitVec.ofInt 64 2147483647), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ := rfl
      have w18 : wasmStep sdfWasmMod
          ⟨0, 18, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofInt 32 (-2147483648)), .i64 (BitVec.ofInt 64 2147483647), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ =
        .cont ⟨0, 19, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (if WVal.s64 (BitVec.ofInt 64 2147483647) < WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) then 1 else 0)], [], [], [], []⟩ := by
        simp [wasmStep, sdfWasmMod, i64Cmp, popN]
      have w19 : wasmStep sdfWasmMod
          ⟨0, 19, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (if WVal.s64 (BitVec.ofInt 64 2147483647) < WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) then 1 else 0)], [], [], [], []⟩ =
        .cont ⟨0, 20, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ := by
        have hcondVal2 : (if WVal.s64 (BitVec.ofInt 64 2147483647) < WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))
            then (1 : BitVec 32) else 0) = 0 := by
          simp only [hc2, ite_false, ite_true]
        rw [hcondVal2]
        exact rfl
      have w20 : wasmStep sdfWasmMod
          ⟨0, 20, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 (-2147483648))], [], [], [], []⟩ =
        .cont ⟨0, 21, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 8], [], [], [], []⟩ := rfl
      have w21 : wasmStep sdfWasmMod
          ⟨0, 21, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 8], [], [], [], []⟩ =
        .cont ⟨0, 22, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofInt 32 (-2147483648)) / 256))], [], [], [], []⟩ := rfl
      have w22 : wasmStep sdfWasmMod
          ⟨0, 22, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofInt 32 (-2147483648)) / 256))], [], [], [], []⟩ =
        .done [.i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofInt 32 (-2147483648)) / 256))] := by
        simp [wasmStep, funcSig, sdfWasmMod, popN, doReturn]
      have hclampEq : max (-(2^31 : Int))
            (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r)) =
          -2147483648 := by omega
      have hshr : ((-2147483648 : Int) >>> 8) = -8388608 := by decide
      have hs32min : WVal.s32 (BitVec.ofInt 32 (-2147483648)) =
          -2147483648 := s32_ofInt32 _ (by decide) (by decide)
      have hrun : evalWasmFuel sdfWasmMod 30
            ⟨0, 0, [.i32 d, .i32 r, .i32 0, .i32 0], [], [], [], [], []⟩ =
          some ([.i32 (sdfVal d r)], []) := by
        simp only [evalWasmFuel, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9,
          w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21, w22]
        simp only [hs32min, sdfVal, hclampEq, hshr,
          (show ((-2147483648 : Int) / 256) = -8388608 by decide)]
      rw [hcall, hrun]
      rfl
    · have hc1 : ¬ (WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) -
          BitVec.ofInt 64 (WVal.s32 r)) <
          WVal.s64 (BitVec.ofInt 64 (-2147483648))) := by
        rw [hdiff64, hs64diff, hs64min]
        omega
      have hc2 : ¬ (WVal.s64 (BitVec.ofInt 64 2147483647) <
          WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) -
            BitVec.ofInt 64 (WVal.s32 r))) := by
        rw [hdiff64, hs64diff, hs64max]
        omega
      have w12 : wasmStep sdfWasmMod
          ⟨0, 12, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofInt 32 (-2147483648)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (if WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) < WVal.s64 (BitVec.ofInt 64 (-2147483648)) then 1 else 0)], [], [], [], []⟩ =
        .cont ⟨0, 13, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ := by
        have hcondVal : (if WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) < WVal.s64 (BitVec.ofInt 64 (-2147483648))
            then (1 : BitVec 32) else 0) = 0 := by
          simp only [hc1, ite_false, ite_true]
        rw [hcondVal]
        exact rfl
      have w13 : wasmStep sdfWasmMod
          ⟨0, 13, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 0], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ =
        .cont ⟨0, 14, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ := by
        simp [wasmStep, sdfWasmMod, popN]
      have w14 : wasmStep sdfWasmMod
          ⟨0, 14, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ =
        .cont ⟨0, 15, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647)], [], [], [], []⟩ := rfl
      have w15 : wasmStep sdfWasmMod
          ⟨0, 15, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647)], [], [], [], []⟩ =
        .cont ⟨0, 16, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ := rfl
      have w16 : wasmStep sdfWasmMod
          ⟨0, 16, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ =
        .cont ⟨0, 17, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 2147483647)], [], [], [], []⟩ := rfl
      have w17 : wasmStep sdfWasmMod
          ⟨0, 17, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 2147483647)], [], [], [], []⟩ =
        .cont ⟨0, 18, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 2147483647), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ := rfl
      have w18 : wasmStep sdfWasmMod
          ⟨0, 18, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i64 (BitVec.ofInt 64 2147483647), .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))], [], [], [], []⟩ =
        .cont ⟨0, 19, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (if WVal.s64 (BitVec.ofInt 64 2147483647) < WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) then 1 else 0)], [], [], [], []⟩ := by
        simp [wasmStep, sdfWasmMod, i64Cmp, popN]
      have w19 : wasmStep sdfWasmMod
          ⟨0, 19, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 2147483647), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (if WVal.s64 (BitVec.ofInt 64 2147483647) < WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)) then 1 else 0)], [], [], [], []⟩ =
        .cont ⟨0, 20, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ := by
        have hcondVal2 : (if WVal.s64 (BitVec.ofInt 64 2147483647) < WVal.s64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r))
            then (1 : BitVec 32) else 0) = 0 := by
          simp only [hc2, ite_false, ite_true]
        rw [hcondVal2]
        exact rfl
      have w20 : wasmStep sdfWasmMod
          ⟨0, 20, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [], [], [], []⟩ =
        .cont ⟨0, 21, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 8], [], [], [], []⟩ := rfl
      have w21 : wasmStep sdfWasmMod
          ⟨0, 21, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 8], [], [], [], []⟩ =
        .cont ⟨0, 22, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)) / 256))], [], [], [], []⟩ := rfl
      have w22 : wasmStep sdfWasmMod
          ⟨0, 22, [.i32 d, .i32 r, .i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32))], [.i64 (BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)), .i32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)), .i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)) / 256))], [], [], [], []⟩ =
        .done [.i32 (BitVec.ofInt 32 (WVal.s32 (BitVec.ofNat 32 ((BitVec.ofInt 64 (WVal.s32 d) - BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)) / 256))] := by
        simp [wasmStep, funcSig, sdfWasmMod, popN, doReturn]
      have hclampEq : max (-(2^31 : Int))
            (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r)) =
          WVal.s32 d - WVal.s32 r := by omega
      have hwrapEq : BitVec.ofNat 32
            ((BitVec.ofInt 64 (WVal.s32 d) -
              BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32) =
          BitVec.ofInt 32 (WVal.s32 d - WVal.s32 r) := by
        apply BitVec.eq_of_toNat_eq
        rw [BitVec.toNat_ofNat, ofInt64_sub_ofInt64, BitVec.toNat_ofInt,
          BitVec.toNat_ofInt]
        have hcast64 : ((2^64 : Nat) : Int) = 18446744073709551616 := by
          decide
        have hcast32 : ((2^32 : Nat) : Int) = 4294967296 := by decide
        rw [hcast64, hcast32]
        omega
      have hs32wrap : WVal.s32 (BitVec.ofNat 32
            ((BitVec.ofInt 64 (WVal.s32 d) -
              BitVec.ofInt 64 (WVal.s32 r)).toNat % 2^32)) =
          WVal.s32 d - WVal.s32 r := by
        rw [hwrapEq]
        exact s32_ofInt32 _ (by omega) (by omega)
      have hrun : evalWasmFuel sdfWasmMod 30
            ⟨0, 0, [.i32 d, .i32 r, .i32 0, .i32 0], [], [], [], [], []⟩ =
          some ([.i32 (sdfVal d r)], []) := by
        simp only [evalWasmFuel, w0, w1, w2, w3, w4, w5, w6, w7, w8, w9,
          w10, w11, w12, w13, w14, w15, w16, w17, w18, w19, w20, w21, w22]
        simp only [hs32wrap, sdfVal, hclampEq, intShiftRightDiv,
          (show ((2 : Int) ^ 8) = 256 by decide)]
      rw [hcall, hrun]
      rfl


set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
/-- Core SDF kernel computes the same truncated step. -/
theorem eval_sdfCore (d r : BitVec 32) :
    evalPure sdfCoreProg "sdf"
        [.scalar (BitVec.ofNat 128 d.toNat),
         .scalar (BitVec.ofNat 128 r.toNat)] emptyMem 20 =
      some (.scalar (BitVec.ofNat 128 (sdfVal d r).toNat)) := by
  have h128 : ∀ b : BitVec 32, b.toNat < 2 ^ 128 := by
    intro b
    have hle : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
    have hb := b.isLt
    omega
  have hsat := satSub32_total d r
  have hcl1 : -(2^31 : Int) ≤ max (-(2^31 : Int))
      (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r)) := by omega
  have hcl2 : max (-(2^31 : Int))
      (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r)) < 2^31 := by omega
  have hrng : -(2^31 : Int) ≤ (max (-(2^31 : Int))
        (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r))) >>> 8 ∧
      (max (-(2^31 : Int))
        (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r))) >>> 8 <
      2^31 := by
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

set_option maxHeartbeats 6400000 in
/-- Kernel equivalence for the SDF step: core and audit-Wasm
    agree on all inputs. -/
theorem sdf_kernel_equiv (d r : BitVec 32) :
    (evalWasmCall sdfWasmMod "sdf" [.i32 d, .i32 r] 30).map Prod.fst =
        some [.i32 (sdfVal d r)] ∧
      evalPure sdfCoreProg "sdf"
          [.scalar (BitVec.ofNat 128 d.toNat),
           .scalar (BitVec.ofNat 128 r.toNat)] emptyMem 20 =
        some (.scalar (BitVec.ofNat 128 (sdfVal d r).toNat)) :=
  ⟨eval_sdfWasm d r, eval_sdfCore d r⟩

/-- The truncated SDF step never exceeds the conservative
    (untruncated) step. -/
theorem sdfStep_le (d r : BitVec 32)
    (hlo : -(2^31 : Int) ≤ WVal.s32 d - WVal.s32 r)
    (hhi : WVal.s32 d - WVal.s32 r < 2^31)
    (hpos : 0 ≤ WVal.s32 d - WVal.s32 r) :
    WVal.s32 (sdfVal d r) ≤ WVal.s32 d - WVal.s32 r := by
  have hcl1 : -(2^31 : Int) ≤ max (-(2^31 : Int))
      (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r)) := by omega
  have hcl2 : max (-(2^31 : Int))
      (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r)) < 2^31 := by omega
  have hrng : -(2^31 : Int) ≤ (max (-(2^31 : Int))
        (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r))) >>> 8 ∧
      (max (-(2^31 : Int))
        (min (2^31 - 1 : Int) (WVal.s32 d - WVal.s32 r))) >>> 8 <
      2^31 := by
    rw [intShiftRightDiv]
    omega
  unfold sdfVal
  rw [s32_ofInt32 _ hrng.1 hrng.2, intShiftRightDiv]
  omega

/-- `(l.drop n).take 1` is the `n`-th element when in range. -/
theorem drop_take_one : ∀ (l : List UInt8) (n : Nat) (d : UInt8),
    n < l.length → (l.drop n).take 1 = [l.getD n d] := by
  intro l
  induction l with
  | nil =>
      intro n d h
      simp at h
  | cons a l ih =>
      intro n d h
      cases n with
      | zero => simp
      | succ n =>
          simp only [List.length_cons] at h
          have h' : n < l.length := by omega
          simp only [List.drop_cons, List.getD_cons_succ]
          exact ih n d h'

/-- `getD` on an append looks into the left list when in range. -/
theorem getD_append_left : ∀ (l1 l2 : List UInt8) (n : Nat) (d : UInt8),
    n < l1.length → (l1 ++ l2).getD n d = l1.getD n d := by
  intro l1
  induction l1 with
  | nil =>
      intro l2 n d h
      simp at h
  | cons a l1 ih =>
      intro l2 n d h
      cases n with
      | zero => simp
      | succ n =>
          simp only [List.length_cons] at h
          have h' : n < l1.length := by omega
          simp only [List.append_cons, List.getD_cons_succ]
          exact ih l2 n d h'

/-- `getD` in range is a member. -/
theorem getD_mem : ∀ (l : List UInt8) (n : Nat) (d : UInt8),
    n < l.length → l.getD n d ∈ l := by
  intro l
  induction l with
  | nil =>
      intro n d h
      simp at h
  | cons a l ih =>
      intro n d h
      cases n with
      | zero =>
          simp only [List.getD_cons_zero]
          exact List.mem_cons_self
      | succ n =>
          simp only [List.length_cons] at h
          have h' : n < l.length := by omega
          simp only [List.getD_cons_succ]
          exact List.mem_cons_of_mem a (ih n d h')

/-! ## Kernel 5: E8P sign-mask decode over the codeword table -/

/-- Core E8P kernel: load a codeword byte from the baked
    table and XOR it with the sign mask. -/
def e8pFn : CoreFn :=
  ⟨"e8pMask", .pure, false, [("idx", .i32), ("mask", .i32)], [],
   [{ seg := .table, off := 0, len := 4096, isMut := false }],
   .returnStmt (.binop .i32 .bxor
     (.loadE .table (.var "idx") .u8) (.var "mask")), .i32⟩

/-- Core program whose baked table is the Hamming codeword
    table. -/
def e8pCoreProg : CoreProg :=
  ⟨[e8pFn], ofBytesList hammingCodewords⟩

/-- Compiled E8P kernel (audit module). -/
def e8pWasmMod : AuditModule :=
  ⟨[([.i32, .i32], [.i32])], [0], [[]],
   [[.localGet 0, .i32Load8u 0 0, .localGet 1, .i32Xor]],
   1, [], [("e8pMask", 0)], [(0, hammingCodewords)]⟩

/-- The module's table segment is exactly the baked core
    table at offset 0. -/
theorem verify_e8p_exact :
    verifyProgTable e8pCoreProg e8pWasmMod = true ∧
      verifyTableBytesAt 0 hammingCodewords e8pWasmMod = true := by
  constructor <;> decide

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
theorem eval_e8pCore (idx mask : BitVec 32) (hidx : idx.toNat < 16) :
    evalPure e8pCoreProg "e8pMask"
        [.scalar (BitVec.ofNat 128 idx.toNat),
         .scalar (BitVec.ofNat 128 mask.toNat)]
        (withTable e8pCoreProg emptyMem) 20 =
      some (.scalar (BitVec.ofNat 128
        ((hammingCodewords.getD idx.toNat 0).toNat ^^^ mask.toNat))) := by
  have hlen16 : hammingCodewords.length = 16 := by decide
  have h128 : ∀ b : BitVec 32, b.toNat < 2 ^ 128 := by
    intro b
    have hle : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
    have hb := b.isLt
    omega
  have htab : byteList (getSeg (withTable e8pCoreProg emptyMem)
        .table) =
      hammingCodewords ++ List.replicate (4096 - 16) 0 := by
    unfold withTable paddedTable
    simp only [setSeg, getSeg, byteList_ofBytesList, hlen16, segSize,
      e8pCoreProg, (show ((16 : Nat) ≤ 4096) ↔ True by decide), ite_true]
  have hseglen : (byteList (getSeg (withTable e8pCoreProg emptyMem)
        .table)).length = 4096 := by
    rw [htab]
    simp only [List.length_append, hlen16, List.length_replicate]
  have hbyte : ((byteList (getSeg (withTable e8pCoreProg emptyMem)
        .table)).drop idx.toNat).take 1 =
      [hammingCodewords.getD idx.toNat 0] := by
    rw [htab, drop_take_one _ _ 0 (by simp only [List.length_append, hlen16, List.length_replicate]; omega)]
    congr 1
    exact getD_append_left _ _ _ _ (by rw [hlen16]; exact hidx)
  have hle4096 : idx.toNat + 1 ≤ 4096 := by omega
  have hle4095 : idx.toNat ≤ 4095 := by omega
  have hx : Val.maskToWidth 32
        (BitVec.ofNat 128 (hammingCodewords.getD idx.toNat 0).toNat^^^
          BitVec.ofNat 128 mask.toNat) =
      BitVec.ofNat 128
        ((hammingCodewords.getD idx.toNat 0).toNat ^^^ mask.toNat) := by
    have hbyte128 : (hammingCodewords.getD idx.toNat 0).toNat < 2 ^ 128 := by
      have hb := UInt8.toNat_lt (hammingCodewords.getD idx.toNat 0)
      have hle : (2 : Nat) ^ 8 ≤ 2 ^ 128 := by decide
      omega
    have hbyte32 : (hammingCodewords.getD idx.toNat 0).toNat < 2 ^ 32 := by
      have hb := UInt8.toNat_lt (hammingCodewords.getD idx.toNat 0)
      have hle : (2 : Nat) ^ 8 ≤ 2 ^ 32 := by decide
      omega
    unfold Val.maskToWidth
    congr 1
    rw [BitVec.toNat_xor, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hbyte128, Nat.mod_eq_of_lt (h128 mask),
      Nat.mod_eq_of_lt (Nat.xor_lt_two_pow hbyte32 mask.isLt)]
  have hbyte128 : (hammingCodewords.getD idx.toNat 0).toNat < 2 ^ 128 := by
    have hb := UInt8.toNat_lt (hammingCodewords.getD idx.toNat 0)
    have hle : (2 : Nat) ^ 8 ≤ 2 ^ 128 := by decide
    omega
  have hmask8 : Val.maskToWidth 8
        (BitVec.ofNat 128 (hammingCodewords.getD idx.toNat 0).toNat) =
      BitVec.ofNat 128 (hammingCodewords.getD idx.toNat 0).toNat := by
    unfold Val.maskToWidth
    congr 1
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hbyte128,
      Nat.mod_eq_of_lt (UInt8.toNat_lt (hammingCodewords.getD idx.toNat 0))]
  have hmap : (evalStmt e8pCoreProg 20 .pure
        [{ seg := .table, off := 0, len := 4096, isMut := false }]
        (envInit e8pFn [.scalar (BitVec.ofNat 128 idx.toNat),
          .scalar (BitVec.ofNat 128 mask.toNat)])
        (withTable e8pCoreProg emptyMem) e8pFn.body).map
        (fun r => r.2.2.2) =
      some (.returnF (.scalar (BitVec.ofNat 128
        ((hammingCodewords.getD idx.toNat 0).toNat ^^^ mask.toNat)))) := by
    simp only [e8pFn, evalStmt, evalExpr, evalBinop, envInit,
      envOfParams, envLookup, envSet, scalarOf, zeroValOfTy, Val.ofTy,
      Ty.scalarWidth, Ty.isSigned, toIntOf32, hx, hmask8,
      SliceRef.containsSlice, loadBytes, canRead, canAccess,
      SliceRef.inBounds, SliceRef.disjointFromLiveMut, hseglen,
      hle4096, hbyte, decodeScalar, decodeLE, segSize, byteList_ofBytesList,
      List.any_cons, List.any_nil, Bool.or_false, List.all_cons,
      List.all_nil, Bool.not_false, Bool.true_or, Bool.and_true,
      Option.bind_some, Ty.sizeOf, Nat.mul_zero, Nat.add_zero,
      (show decide True = true from rfl),
      (show decide (Segment.table = Segment.table) = true from rfl),
      (show decide (0 ≤ idx.toNat) = true from by simp),
      (show decide (idx.toNat + 1 ≤ 0 + 4096) = true from by simp [hle4096]),
      (show decide (idx.toNat + 1 ≤ 4096) = true from by simp [hle4096]),
      (show ((AccessPerm.read != AccessPerm.none) = true) from by decide),
      Nat.mod_eq_of_lt (UInt8.toNat_lt (hammingCodewords.getD idx.toNat 0)),
      Nat.mod_eq_of_lt hbyte128, List.take,
      (show ((1 : Nat) * 8) = 8 from rfl),
      BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt idx.isLt, Nat.mod_eq_of_lt mask.isLt,
      Nat.mod_eq_of_lt (h128 idx), Nat.mod_eq_of_lt (h128 mask),
      List.find?, List.map_cons, List.map_nil, Option.map_some,
      List.append, List.cons_append, List.nil_append,
      (show ((1 : BitVec 128) = 0) ↔ False by decide),
      (show ((32 : Nat) = 0) ↔ False by decide),
      (show (Ty.i32 = Ty.void) ↔ False by decide),
      (show ((0 : BitVec 128).toNat = 0) by decide),
      Nat.zero_mod, ite_true, ite_false, Option.getD_some,
      (show ((("idx" : String) == "idx") = true) by decide),
      (show ((("idx" : String) == "mask") = false) by decide),
      (show ((("mask" : String) == "idx") = false) by decide),
      (show ((("mask" : String) == "mask") = true) by decide)]
  obtain ⟨⟨e', m', c', f'⟩, hr, hrf⟩ := Option.map_eq_some_iff.mp hmap
  simp only [] at hrf
  subst hrf
  show (match evalStmt e8pCoreProg 20 .pure
      [{ seg := .table, off := 0, len := 4096, isMut := false }]
      (envInit e8pFn [.scalar (BitVec.ofNat 128 idx.toNat),
        .scalar (BitVec.ofNat 128 mask.toNat)])
      (withTable e8pCoreProg emptyMem) e8pFn.body with
    | some (_, _, _, .returnF v) => some v
    | some (_, _, _, .normal) => some .voidVal
    | _ => none) = _
  rw [hr]

set_option maxRecDepth 400000 in
set_option maxHeartbeats 6400000 in
theorem eval_e8pWasm (idx mask : BitVec 32) (hidx : idx.toNat < 16) :
    (evalWasmCall e8pWasmMod "e8pMask" [.i32 idx, .i32 mask] 20).map
        Prod.fst =
      some [.i32 (BitVec.ofNat 32
        ((hammingCodewords.getD idx.toNat 0).toNat ^^^ mask.toNat))] := by
  have hlen16 : hammingCodewords.length = 16 := by decide
  have hmem : initialMem e8pWasmMod =
      some (hammingCodewords ++ List.replicate (65536 - 16) 0) := by
    decide
  have hmemidx : (hammingCodewords ++
        List.replicate (65536 - 16) 0).getD idx.toNat 0 =
      hammingCodewords.getD idx.toNat 0 :=
    getD_append_left _ _ _ _ (by rw [hlen16]; exact hidx)
  have hmemlen : (hammingCodewords ++
        List.replicate (65536 - 16) 0).length = 65536 := by
    simp only [hlen16, List.length_append, List.length_replicate]
  have hle65536 : idx.toNat + 1 ≤ 65536 := by omega
  have hbyte32 : (hammingCodewords.getD idx.toNat 0).toNat < 2 ^ 32 := by
    have hb := UInt8.toNat_lt (hammingCodewords.getD idx.toNat 0)
    have hle : (2 : Nat) ^ 8 ≤ 2 ^ 32 := by decide
    omega
  have hx32 : (BitVec.ofNat 32 (hammingCodewords.getD idx.toNat 0).toNat^^^
        mask) =
      BitVec.ofNat 32
        ((hammingCodewords.getD idx.toNat 0).toNat ^^^ mask.toNat) := by
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_xor, BitVec.toNat_ofNat, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt hbyte32,
      Nat.mod_eq_of_lt (Nat.xor_lt_two_pow hbyte32 mask.isLt)]
  have u0 : wasmStep e8pWasmMod
      ⟨0, 0, [.i32 idx, .i32 mask], [], [], [],
        hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ =
    .cont ⟨0, 1, [.i32 idx, .i32 mask], [.i32 idx], [], [],
      hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ := rfl
  have hread : WVal.readLE
        (hammingCodewords ++ List.replicate (65536 - 16) 0) idx.toNat 1 =
      (hammingCodewords.getD idx.toNat 0).toNat := by
    unfold WVal.readLE
    simp only [List.range_one, List.foldl_cons, List.foldl_nil,
      Nat.mul_zero, (show ((2 : Nat) ^ 0) = 1 from rfl), Nat.mul_one,
      Nat.add_zero, Nat.zero_add, hmemidx]
  have u1 : wasmStep e8pWasmMod
      ⟨0, 1, [.i32 idx, .i32 mask], [.i32 idx], [], [],
        hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ =
    .cont ⟨0, 2, [.i32 idx, .i32 mask],
      [.i32 (BitVec.ofNat 32 (hammingCodewords.getD idx.toNat 0).toNat)],
      [], [], hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ := by
    have hbody1 : (e8pWasmMod.funcBodies.getD 0 [])[1]? =
        some (.i32Load8u 0 0) := by decide
    simp only [wasmStep, doLoad, popN, hread, hmemlen, hle65536,
      hbody1, Nat.add_zero, ite_true, List.length_cons, List.length_nil,
      List.drop_zero, List.take_zero, Nat.zero_add,
      (show ((1 : Nat) - 1) = 0 from rfl),
      (show ((1 : Nat) ≤ 0 + 1) ↔ True by decide),
      List.nil_append, (show ((1 : Nat) + 1) = 2 from rfl)]
  have u2 : wasmStep e8pWasmMod
      ⟨0, 2, [.i32 idx, .i32 mask],
        [.i32 (BitVec.ofNat 32 (hammingCodewords.getD idx.toNat 0).toNat)],
        [], [], hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ =
    .cont ⟨0, 3, [.i32 idx, .i32 mask],
      [.i32 (BitVec.ofNat 32 (hammingCodewords.getD idx.toNat 0).toNat),
       .i32 mask], [], [],
      hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ := rfl
  have u3 : wasmStep e8pWasmMod
      ⟨0, 3, [.i32 idx, .i32 mask],
        [.i32 (BitVec.ofNat 32 (hammingCodewords.getD idx.toNat 0).toNat),
         .i32 mask], [], [],
        hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ =
    .cont ⟨0, 4, [.i32 idx, .i32 mask],
      [.i32 (BitVec.ofNat 32 (hammingCodewords.getD idx.toNat 0).toNat^^^
        mask)], [], [],
      hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ := rfl
  have u4 : wasmStep e8pWasmMod
      ⟨0, 4, [.i32 idx, .i32 mask],
        [.i32 (BitVec.ofNat 32 (hammingCodewords.getD idx.toNat 0).toNat^^^
          mask)], [], [],
        hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ =
    .done [.i32 (BitVec.ofNat 32 (hammingCodewords.getD idx.toNat 0).toNat^^^
      mask)] := by
    simp [wasmStep, funcSig, e8pWasmMod, popN, doReturn]
  have hcall : evalWasmCall e8pWasmMod "e8pMask" [.i32 idx, .i32 mask] 20 =
      evalWasmFuel e8pWasmMod 20
        ⟨0, 0, [.i32 idx, .i32 mask], [], [], [],
          hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ := by
    unfold evalWasmCall
    rw [hmem]
    simp only [e8pWasmMod, funcSig, WVal.ty, WVal.zeroOf, List.find?,
      List.map_cons, List.map_nil, List.getD_eq_getElem?_getD,
      List.getElem?_cons_zero, Option.map_some, Option.getD_some,
      List.append_nil,
      (show ((("e8pMask" : String) == "e8pMask") = true) by decide),
      (show (([.i32, .i32] : List WTy) = [.i32, .i32]) ↔ True from
        ⟨fun _ => trivial, fun _ => rfl⟩), ite_true]
  have hrun : evalWasmFuel e8pWasmMod 20
        ⟨0, 0, [.i32 idx, .i32 mask], [], [], [],
          hammingCodewords ++ List.replicate (65536 - 16) 0, []⟩ =
      some ([.i32 (BitVec.ofNat 32
        ((hammingCodewords.getD idx.toNat 0).toNat ^^^ mask.toNat))],
        hammingCodewords ++ List.replicate (65536 - 16) 0) := by
    simp only [evalWasmFuel, u0, u1, u2, u3, u4]
    simp only [hx32]
  rw [hcall, hrun]
  rfl

/-- Kernel equivalence for the E8P sign-mask kernel: core
    and audit-Wasm agree on every in-range codeword index
    and every mask, and the table segments match exactly. -/
theorem e8p_kernel_equiv (idx mask : BitVec 32) (hidx : idx.toNat < 16) :
    verifyProgTable e8pCoreProg e8pWasmMod = true ∧
      verifyTableBytesAt 0 hammingCodewords e8pWasmMod = true ∧
      (evalWasmCall e8pWasmMod "e8pMask" [.i32 idx, .i32 mask] 20).map
          Prod.fst =
        some [.i32 (BitVec.ofNat 32
          ((hammingCodewords.getD idx.toNat 0).toNat ^^^ mask.toNat))] ∧
      evalPure e8pCoreProg "e8pMask"
          [.scalar (BitVec.ofNat 128 idx.toNat),
           .scalar (BitVec.ofNat 128 mask.toNat)]
          (withTable e8pCoreProg emptyMem) 20 =
        some (.scalar (BitVec.ofNat 128
          ((hammingCodewords.getD idx.toNat 0).toNat ^^^ mask.toNat))) :=
  ⟨verify_e8p_exact.1, verify_e8p_exact.2, eval_e8pWasm idx mask hidx,
    eval_e8pCore idx mask hidx⟩

/-- Lattice tie-in: the byte loaded by the kernel at index
    `k` is the `k`-th Hamming codeword, and even-weight
    sign-mask decoding of it (the `Vec8` operation the byte
    kernel feeds) lands in the scaled E8 lattice. -/
theorem e8pMask_mem (k : Nat) (hk : k < 16) (mask : Nat)
    (hm256 : mask < 256)
    (hev : ((List.range 8).filter
      (fun i => mask.testBit i)).length % 2 = 0) :
    inE8Scaled (e8pDecodeVec (hammingCodewords.getD k 0) mask) :=
  e8pDecodeVec_mem _ (getD_mem _ _ _ (by
    have hlen16 : hammingCodewords.length = 16 := by decide
    omega)) mask (List.mem_range.mpr hm256) hev

/-! ## Byte-level modules: every kernel passes the audit decoder -/

/-- Hand-assembled bytes of the clamp module at
    `lo = -100`, `hi = 100`. -/
def clampBytes : List UInt8 :=
  [0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 96, 1, 127, 1, 127, 3, 2, 1, 0,
   7, 9, 1, 5, 99, 108, 97, 109, 112, 0, 0, 10, 32, 1, 30, 1, 1, 127, 32, 0,
   65, 156, 127, 65, 156, 127, 32, 0, 72, 27, 33, 1, 65, 228, 0, 32, 1,
   65, 228, 0, 32, 1, 72, 27, 11]

theorem decode_clampBytes :
    decodeAuditWasm (ofBytesList clampBytes) =
      some (clampWasmMod (BitVec.ofInt 32 (-100)) (BitVec.ofInt 32 100)) := by
  decide

/-- Hand-assembled bytes of the SDF module. -/
def sdfBytes : List UInt8 :=
  [0, 97, 115, 109, 1, 0, 0, 0, 1, 7, 1, 96, 2, 127, 127, 1, 127, 3, 2,
   1, 0, 7, 7, 1, 3, 115, 100, 102, 0, 0, 10, 57, 1, 55, 1, 2, 127, 32, 0,
   172, 32, 1, 172, 125, 34, 2, 65, 128, 128, 128, 128, 120, 32, 2, 167, 32,
   2, 66, 128, 128, 128, 128, 120, 83, 27, 34, 3, 65, 255, 255, 255, 255, 7,
   32, 3, 66, 255, 255, 255, 255, 7, 32, 2, 83, 27, 65, 8, 117, 11]

set_option maxRecDepth 400000 in
theorem decode_sdfBytes :
    decodeAuditWasm (ofBytesList sdfBytes) = some sdfWasmMod := by
  simp [decodeAuditWasm, sdfBytes, sdfWasmMod, parseSectionsAux,
    foldSectionsAux, applySection, parseTypes, parseTypesAux,
    parseIdxVec, parseIdxVecAux, parseExports, parseExportsAux,
    parseCode, parseCodeAux, parseBody, parseLocalsAux, decodeInstrs,
    decodeInstrsAux, decodeInstr1, decodeV128Instr, decodeBlocktype,
    decodeMemarg, decodeValtyVec, decodeValtyVecAux, decodeBytes,
    uleb32, uleb64, decodeUleb, decodeSleb, decodeSlebAux, readValty,
    sectionRank, ModBuild.empty, byteList_ofBytesList]

/-- Hand-assembled bytes of the table-lookup module. -/
def lookupBytes : List UInt8 :=
  [0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 96, 1, 127, 1, 127, 3, 2, 1, 0,
   5, 3, 1, 0, 1, 7, 10, 1, 6, 108, 111, 111, 107, 117, 112, 0, 0, 10, 9,
   1, 7, 0, 32, 0, 45, 0, 0, 11, 11, 22, 1, 0, 65, 0, 11, 16] ++
    lookupTable

theorem decode_lookupBytes :
    decodeAuditWasm (ofBytesList lookupBytes) = some lookupWasmMod := by
  decide

/-- Hand-assembled bytes of the E8P module. -/
def e8pBytes : List UInt8 :=
  [0, 97, 115, 109, 1, 0, 0, 0, 1, 7, 1, 96, 2, 127, 127, 1, 127, 3, 2,
   1, 0, 5, 3, 1, 0, 1, 7, 11, 1, 7, 101, 56, 112, 77, 97, 115, 107, 0, 0,
   10, 12, 1, 10, 0, 32, 0, 45, 0, 0, 32, 1, 115, 11, 11, 22, 1, 0, 65, 0,
   11, 16] ++
    hammingCodewords

theorem decode_e8pBytes :
    decodeAuditWasm (ofBytesList e8pBytes) = some e8pWasmMod := by
  decide

/-! ## Relational goals stated through the semantics -/

/-- `@reversible` through the compiled Wasm semantics:
    applying the kernel twice (via `evalWasmCall` bind) is
    the identity. -/
theorem rev_wasm_twice (x : BitVec 32) :
    ((evalWasmCall revWasmMod "rev" [.i32 x] 10).bind
      (fun r => evalWasmCall revWasmMod "rev" r.1 10)).map Prod.fst =
      some [.i32 x] := by
  obtain ⟨r, hr, hr1⟩ := Option.map_eq_some_iff.mp (eval_revWasm x)
  rw [hr]
  simp only [Option.bind_some]
  rw [hr1, eval_revWasm]
  simp [BitVec.xor_assoc]

/-- `@bounds_fn` through the compiled Wasm semantics. -/
theorem clamp_bounds_wasm (lo hi x r : BitVec 32)
    (h : WVal.s32 lo ≤ WVal.s32 hi)
    (hr : (evalWasmCall (clampWasmMod lo hi) "clamp" [.i32 x] 20).map
        Prod.fst = some [.i32 r]) :
    WVal.s32 lo ≤ WVal.s32 r ∧ WVal.s32 r ≤ WVal.s32 hi := by
  rw [eval_clampWasm] at hr
  simp at hr
  subst hr
  exact clamp_bounds lo hi x h

/-- `@bounds_fn` through the core semantics. -/
theorem clamp_bounds_core (lo hi x r : BitVec 32)
    (h : WVal.s32 lo ≤ WVal.s32 hi)
    (hr : evalPure (clampCoreProg lo hi) "clamp"
        [.scalar (BitVec.ofNat 128 x.toNat)] emptyMem 20 =
      some (.scalar (BitVec.ofNat 128 r.toNat))) :
    WVal.s32 lo ≤ WVal.s32 r ∧ WVal.s32 r ≤ WVal.s32 hi := by
  rw [eval_clampCore] at hr
  simp only [Option.some.injEq, Val.scalar.injEq] at hr
  have hreq : (BitVec.ofNat 128 (clampVal lo hi x).toNat) =
      BitVec.ofNat 128 r.toNat := hr
  have : (BitVec.ofNat 128 (clampVal lo hi x).toNat).toNat =
      (BitVec.ofNat 128 r.toNat).toNat := by rw [hreq]
  rw [BitVec.toNat_ofNat, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt (by
      have hb := (clampVal lo hi x).isLt
      have hle : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
      omega),
    Nat.mod_eq_of_lt (by
      have hb := r.isLt
      have hle : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
      omega)] at this
  have hrr : r = clampVal lo hi x := by
    apply BitVec.eq_of_toNat_eq
    rw [this]
  subst hrr
  exact clamp_bounds lo hi x h


/-! ## Kernel 6: structured control flow (if/block/br/call) -/

/-- Compiled structured-control kernel plus its `bump`
    helper (function 1). -/
def selWasmMod : AuditModule :=
  ⟨[([.i32], [.i32])], [0, 0], [[], []],
   [[.localGet 0, .i32Const 10, .i32LtS, .if_ [] [.i32],
     .i32Const 99, .else_, .block [] [.i32], .i32Const 6, .br 1,
     .end_, .end_, .call 1],
    [.localGet 0, .i32Const 1, .i32Add]],
   0, [], [("sel", 0)], []⟩

/-- Core helper: `bump a = a + 1`. -/
def bumpFn : CoreFn :=
  ⟨"bump", .pure, false, [("a", .i32)], [], [],
   .returnStmt (.binop .i32 .add (.var "a")
     (.lit .i32 (BitVec.ofNat 128 1))), .i32⟩

/-- Core structured-control kernel. -/
def selFn : CoreFn :=
  ⟨"sel", .pure, false, [("x", .i32)], [("r", .i32), ("t", .i32)], [],
   .seq (.ifStmt (.binop .i32 .lt (.var "x")
        (.lit .i32 (BitVec.ofNat 128 10)))
      (.callStmt "bump"
        (.cons (.lit .i32 (BitVec.ofNat 128 99)) .nil) "r")
      (.seq (.assign "t" (.lit .i32 (BitVec.ofNat 128 6)))
        (.callStmt "bump" (.cons (.var "t") .nil) "r")))
    (.returnStmt (.var "r")), .i32⟩

/-- Core program for the structured-control kernel. -/
def selCoreProg : CoreProg :=
  ⟨[selFn, bumpFn], ofBytesList []⟩

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
theorem eval_selWasm (x : BitVec 32) :
    (evalWasmCall selWasmMod "sel" [.i32 x] 30).map Prod.fst =
      some [.i32 (if WVal.s32 x < 10 then 100 else 7)] := by
  have v0 : wasmStep selWasmMod
      ⟨0, 0, [.i32 x], [], [], [], [], []⟩ =
    .cont ⟨0, 1, [.i32 x], [.i32 x], [], [], [], []⟩ := rfl
  have v1 : wasmStep selWasmMod
      ⟨0, 1, [.i32 x], [.i32 x], [], [], [], []⟩ =
    .cont ⟨0, 2, [.i32 x], [.i32 x, .i32 10], [], [], [], []⟩ := rfl
  have h10 : WVal.s32 (10 : BitVec 32) = 10 := by decide
  have v2 : wasmStep selWasmMod
      ⟨0, 2, [.i32 x], [.i32 x, .i32 10], [], [], [], []⟩ =
    .cont ⟨0, 3, [.i32 x],
      [.i32 (if WVal.s32 x < WVal.s32 10 then 1 else 0)],
      [], [], [], []⟩ := by
    simp [wasmStep, selWasmMod, i32Cmp, i32Bin, popN, h10]
  have hcall : evalWasmCall selWasmMod "sel" [.i32 x] 30 =
      evalWasmFuel selWasmMod 30
        ⟨0, 0, [.i32 x], [], [], [], [], []⟩ := by
    simp [evalWasmCall, selWasmMod, funcSig, initialMem, WVal.ty,
      WVal.zeroOf]
  by_cases h : WVal.s32 x < 10
  · have v3 : wasmStep selWasmMod
        ⟨0, 3, [.i32 x],
          [.i32 (if WVal.s32 x < WVal.s32 10 then 1 else 0)],
          [], [], [], []⟩ =
      .cont ⟨0, 4, [.i32 x], [],
        [⟨11, 1, 0, false⟩], [], [], []⟩ := by
      have hc : WVal.s32 x < WVal.s32 (10 : BitVec 32) := by
        rw [h10]
        exact h
      have hcondVal : (if WVal.s32 x < WVal.s32 10
          then (1 : BitVec 32) else 0) = 1 := by
        simp only [hc, ite_true]
      rw [hcondVal]
      simp [wasmStep, selWasmMod, popN, matchTables, matchTablesAux,
        tableLookup]
    have v4 : wasmStep selWasmMod
        ⟨0, 4, [.i32 x], [], [⟨11, 1, 0, false⟩], [], [], []⟩ =
      .cont ⟨0, 5, [.i32 x], [.i32 99],
        [⟨11, 1, 0, false⟩], [], [], []⟩ := rfl
    have v5 : wasmStep selWasmMod
        ⟨0, 5, [.i32 x], [.i32 99],
          [⟨11, 1, 0, false⟩], [], [], []⟩ =
      .cont ⟨0, 11, [.i32 x], [.i32 99], [], [], [], []⟩ := by
      simp [wasmStep, selWasmMod]
    have v6 : wasmStep selWasmMod
        ⟨0, 11, [.i32 x], [.i32 99], [], [], [], []⟩ =
      .cont ⟨1, 0, [.i32 99], [], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ := by
      simp [wasmStep, selWasmMod, funcSig, popN, WVal.ty]
    have h0 : wasmStep selWasmMod
        ⟨1, 0, [.i32 99], [], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ =
      .cont ⟨1, 1, [.i32 99], [.i32 99], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ := rfl
    have h1 : wasmStep selWasmMod
        ⟨1, 1, [.i32 99], [.i32 99], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ =
      .cont ⟨1, 2, [.i32 99], [.i32 99, .i32 1], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ := rfl
    have h2 : wasmStep selWasmMod
        ⟨1, 2, [.i32 99], [.i32 99, .i32 1], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ =
      .cont ⟨1, 3, [.i32 99], [.i32 100], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ := by
      simp [wasmStep, selWasmMod, i32Bin, popN]
    have h3 : wasmStep selWasmMod
        ⟨1, 3, [.i32 99], [.i32 100], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ =
      .cont ⟨0, 12, [.i32 x], [.i32 100], [], [], [], []⟩ := by
      simp [wasmStep, funcSig, selWasmMod, popN, doReturn]
    have h4 : wasmStep selWasmMod
        ⟨0, 12, [.i32 x], [.i32 100], [], [], [], []⟩ =
      .done [.i32 100] := by
      simp [wasmStep, funcSig, selWasmMod, popN, doReturn]
    have hrun : evalWasmFuel selWasmMod 30
          ⟨0, 0, [.i32 x], [], [], [], [], []⟩ =
        some ([.i32 (if WVal.s32 x < 10 then 100 else 7)], []) := by
      simp only [evalWasmFuel, v0, v1, v2, v3, v4, v5, v6, h0, h1, h2,
        h3, h4]
      simp only [h, ite_true]
    rw [hcall, hrun]
    rfl
  · have v3 : wasmStep selWasmMod
        ⟨0, 3, [.i32 x],
          [.i32 (if WVal.s32 x < WVal.s32 10 then 1 else 0)],
          [], [], [], []⟩ =
      .cont ⟨0, 6, [.i32 x], [],
        [⟨11, 1, 0, false⟩], [], [], []⟩ := by
      have hc : ¬ (WVal.s32 x < WVal.s32 (10 : BitVec 32)) := by
        rw [h10]
        exact h
      have hcondVal : (if WVal.s32 x < WVal.s32 10
          then (1 : BitVec 32) else 0) = 0 := by
        simp only [hc, ite_false]
      rw [hcondVal]
      simp [wasmStep, selWasmMod, popN, matchTables, matchTablesAux,
        tableLookup]
    have v4 : wasmStep selWasmMod
        ⟨0, 6, [.i32 x], [], [⟨11, 1, 0, false⟩], [], [], []⟩ =
      .cont ⟨0, 7, [.i32 x], [],
        [⟨10, 1, 0, false⟩, ⟨11, 1, 0, false⟩], [], [], []⟩ := by
      simp [wasmStep, selWasmMod, popN, matchTables, matchTablesAux,
        tableLookup]
    have v5 : wasmStep selWasmMod
        ⟨0, 7, [.i32 x], [],
          [⟨10, 1, 0, false⟩, ⟨11, 1, 0, false⟩], [], [], []⟩ =
      .cont ⟨0, 8, [.i32 x], [.i32 6],
        [⟨10, 1, 0, false⟩, ⟨11, 1, 0, false⟩], [], [], []⟩ := rfl
    have v6 : wasmStep selWasmMod
        ⟨0, 8, [.i32 x], [.i32 6],
          [⟨10, 1, 0, false⟩, ⟨11, 1, 0, false⟩], [], [], []⟩ =
      .cont ⟨0, 11, [.i32 x], [.i32 6], [], [], [], []⟩ := by
      simp [wasmStep, selWasmMod, doBr, popN]
    have v7 : wasmStep selWasmMod
        ⟨0, 11, [.i32 x], [.i32 6], [], [], [], []⟩ =
      .cont ⟨1, 0, [.i32 6], [], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ := by
      simp [wasmStep, selWasmMod, funcSig, popN, WVal.ty]
    have h0 : wasmStep selWasmMod
        ⟨1, 0, [.i32 6], [], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ =
      .cont ⟨1, 1, [.i32 6], [.i32 6], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ := rfl
    have h1 : wasmStep selWasmMod
        ⟨1, 1, [.i32 6], [.i32 6], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ =
      .cont ⟨1, 2, [.i32 6], [.i32 6, .i32 1], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ := rfl
    have h2 : wasmStep selWasmMod
        ⟨1, 2, [.i32 6], [.i32 6, .i32 1], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ =
      .cont ⟨1, 3, [.i32 6], [.i32 7], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ := by
      simp [wasmStep, selWasmMod, i32Bin, popN]
    have h3 : wasmStep selWasmMod
        ⟨1, 3, [.i32 6], [.i32 7], [], [⟨0, 12, [.i32 x], [], []⟩], [], []⟩ =
      .cont ⟨0, 12, [.i32 x], [.i32 7], [], [], [], []⟩ := by
      simp [wasmStep, funcSig, selWasmMod, popN, doReturn]
    have h4 : wasmStep selWasmMod
        ⟨0, 12, [.i32 x], [.i32 7], [], [], [], []⟩ =
      .done [.i32 7] := by
      simp [wasmStep, funcSig, selWasmMod, popN, doReturn]
    have hrun : evalWasmFuel selWasmMod 30
          ⟨0, 0, [.i32 x], [], [], [], [], []⟩ =
        some ([.i32 (if WVal.s32 x < 10 then 100 else 7)], []) := by
      simp only [evalWasmFuel, v0, v1, v2, v3, v4, v5, v6, v7, h0, h1,
        h2, h3, h4]
      simp only [h, ite_false]
    rw [hcall, hrun]
    rfl

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
/-- Core structured-control kernel matches the compiled
    module. -/
theorem eval_selCore (x : BitVec 32) :
    evalPure selCoreProg "sel" [.scalar (BitVec.ofNat 128 x.toNat)]
        emptyMem 20 =
      some (.scalar (BitVec.ofNat 128
        (if WVal.s32 x < 10 then (100 : BitVec 32) else 7).toNat)) := by
  have h128 : ∀ b : BitVec 32, b.toNat < 2 ^ 128 := by
    intro b
    have hle : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
    have hb := b.isLt
    omega
  have hsat99 : satAdd .i32 (BitVec.ofNat 128 99)
      (BitVec.ofNat 128 1) = BitVec.ofNat 128 100 := by decide
  have hsat6 : satAdd .i32 (BitVec.ofNat 128 6)
      (BitVec.ofNat 128 1) = BitVec.ofNat 128 7 := by decide
  have h10 : WVal.s32 (10 : BitVec 32) = 10 := by decide
  have h10b : WVal.s32 (BitVec.ofNat 32 10) = 10 := by decide
  have hlit : ∀ (n : Nat) (hn : n < 2 ^ 32),
      Val.toIntOf .i32 (BitVec.ofNat 128 n) =
        WVal.s32 (BitVec.ofNat 32 n) := by
    intro n hn
    have h := toIntOf32 (BitVec.ofNat 32 n)
    rwa [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hn] at h
  have h10' := hlit 10 (by decide)
  have h99' := hlit 99 (by decide)
  have h6' := hlit 6 (by decide)
  have h1' := hlit 1 (by decide)
  by_cases h : WVal.s32 x < 10
  · have hmap : (evalStmt selCoreProg 20 .pure []
          (envInit selFn [.scalar (BitVec.ofNat 128 x.toNat)])
          emptyMem selFn.body).map (fun r => r.2.2.2) =
        some (.returnF (.scalar (BitVec.ofNat 128
          (if WVal.s32 x < 10 then (100 : BitVec 32) else 7).toNat))) := by
        simp only [selFn, bumpFn, selCoreProg, evalStmt, evalExpr, evalExprList, evalBinop, envInit,
    envOfParams, envLookup, envSet, scalarOf, zeroValOfTy, Val.ofTy,
    Ty.scalarWidth, Ty.isSigned, toIntOf32, hsat99, Val.maskToWidth, h10', h99', h6', h1',
    hsat6, lookupFn, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt (h128 x),
    Nat.mod_eq_of_lt (show (10 : Nat) < 2 ^ 32 by decide),
    Nat.mod_eq_of_lt (show (10 : Nat) < 2 ^ 128 by decide),
    Nat.mod_eq_of_lt (show (99 : Nat) < 2 ^ 32 by decide),
    Nat.mod_eq_of_lt (show (99 : Nat) < 2 ^ 128 by decide),
    Nat.mod_eq_of_lt (show (6 : Nat) < 2 ^ 32 by decide),
    Nat.mod_eq_of_lt (show (6 : Nat) < 2 ^ 128 by decide),
    Nat.mod_eq_of_lt (show (1 : Nat) < 2 ^ 32 by decide),
    Nat.mod_eq_of_lt (show (1 : Nat) < 2 ^ 128 by decide),
    List.find?, List.map_cons, List.map_nil, Option.map_some,
    List.append, List.cons_append, List.nil_append,
    (show ((1 : BitVec 128) = 0) ↔ False by decide),
    (show ((32 : Nat) = 0) ↔ False by decide),
    (show (Ty.i32 = Ty.void) ↔ False by decide),
    (show ((0 : BitVec 128).toNat = 0) by decide),
    (show ((100 : BitVec 32).toNat) = 100 from rfl),
    (show ((7 : BitVec 32).toNat) = 7 from rfl),
    Nat.zero_mod, ite_true, ite_false, Option.getD_some,
    (show ((("sel" : String) == "sel") = true) by decide),
    (show ((("sel" : String) == "bump") = false) by decide),
    (show ((("bump" : String) == "bump") = true) by decide),
    (show ((("x" : String) == "x") = true) by decide),
    (show ((("r" : String) == "r") = true) by decide),
    (show ((("r" : String) == "x") = false) by decide),
    (show ((("t" : String) == "t") = true) by decide),
    (show ((("t" : String) == "r") = false) by decide),
    (show ((("t" : String) == "x") = false) by decide),
    (show ((("a" : String) == "a") = true) by decide)]
        simp only [h10b, h, ite_true, ite_false, List.find?, Option.map_some,
        (show ((("r" : String) == "r") = true) by decide),
        (show ((("x" : String) == "x") = true) by decide),
        (show ((("t" : String) == "t") = true) by decide),
        (show ((("r" : String) == "x") = false) by decide),
        (show ((("t" : String) == "r") = false) by decide),
        (show ((("t" : String) == "x") = false) by decide),
        (show ((("a" : String) == "a") = true) by decide),
        (show ((1 : BitVec 128) = 0) ↔ False by decide),
        (show ((0 : BitVec 128) = 0) ↔ True by decide),
        (show ((100 : BitVec 32).toNat) = 100 from rfl),
        (show ((7 : BitVec 32).toNat) = 7 from rfl)]
    obtain ⟨⟨e', m', c', f'⟩, hr, hrf⟩ := Option.map_eq_some_iff.mp hmap
    simp only [] at hrf
    subst hrf
    show (match evalStmt selCoreProg 20 .pure []
        (envInit selFn [.scalar (BitVec.ofNat 128 x.toNat)])
        emptyMem selFn.body with
      | some (_, _, _, .returnF v) => some v
      | some (_, _, _, .normal) => some .voidVal
      | _ => none) = _
    rw [hr]
  · have hmap : (evalStmt selCoreProg 20 .pure []
          (envInit selFn [.scalar (BitVec.ofNat 128 x.toNat)])
          emptyMem selFn.body).map (fun r => r.2.2.2) =
        some (.returnF (.scalar (BitVec.ofNat 128
          (if WVal.s32 x < 10 then (100 : BitVec 32) else 7).toNat))) := by
        simp only [selFn, bumpFn, selCoreProg, evalStmt, evalExpr, evalExprList, evalBinop, envInit,
    envOfParams, envLookup, envSet, scalarOf, zeroValOfTy, Val.ofTy,
    Ty.scalarWidth, Ty.isSigned, toIntOf32, hsat99, Val.maskToWidth, h10', h99', h6', h1',
    hsat6, lookupFn, BitVec.toNat_ofNat,
    Nat.mod_eq_of_lt x.isLt, Nat.mod_eq_of_lt (h128 x),
    Nat.mod_eq_of_lt (show (10 : Nat) < 2 ^ 32 by decide),
    Nat.mod_eq_of_lt (show (10 : Nat) < 2 ^ 128 by decide),
    Nat.mod_eq_of_lt (show (99 : Nat) < 2 ^ 32 by decide),
    Nat.mod_eq_of_lt (show (99 : Nat) < 2 ^ 128 by decide),
    Nat.mod_eq_of_lt (show (6 : Nat) < 2 ^ 32 by decide),
    Nat.mod_eq_of_lt (show (6 : Nat) < 2 ^ 128 by decide),
    Nat.mod_eq_of_lt (show (1 : Nat) < 2 ^ 32 by decide),
    Nat.mod_eq_of_lt (show (1 : Nat) < 2 ^ 128 by decide),
    List.find?, List.map_cons, List.map_nil, Option.map_some,
    List.append, List.cons_append, List.nil_append,
    (show ((1 : BitVec 128) = 0) ↔ False by decide),
    (show ((32 : Nat) = 0) ↔ False by decide),
    (show (Ty.i32 = Ty.void) ↔ False by decide),
    (show ((0 : BitVec 128).toNat = 0) by decide),
    (show ((100 : BitVec 32).toNat) = 100 from rfl),
    (show ((7 : BitVec 32).toNat) = 7 from rfl),
    Nat.zero_mod, ite_true, ite_false, Option.getD_some,
    (show ((("sel" : String) == "sel") = true) by decide),
    (show ((("sel" : String) == "bump") = false) by decide),
    (show ((("bump" : String) == "bump") = true) by decide),
    (show ((("x" : String) == "x") = true) by decide),
    (show ((("r" : String) == "r") = true) by decide),
    (show ((("r" : String) == "x") = false) by decide),
    (show ((("t" : String) == "t") = true) by decide),
    (show ((("t" : String) == "r") = false) by decide),
    (show ((("t" : String) == "x") = false) by decide),
    (show ((("a" : String) == "a") = true) by decide)]
        simp only [h10b, h, ite_true, ite_false, List.find?, Option.map_some,
        (show ((("r" : String) == "r") = true) by decide),
        (show ((("x" : String) == "x") = true) by decide),
        (show ((("t" : String) == "t") = true) by decide),
        (show ((("r" : String) == "x") = false) by decide),
        (show ((("t" : String) == "r") = false) by decide),
        (show ((("t" : String) == "x") = false) by decide),
        (show ((("a" : String) == "a") = true) by decide),
        (show ((1 : BitVec 128) = 0) ↔ False by decide),
        (show ((0 : BitVec 128) = 0) ↔ True by decide),
        (show ((100 : BitVec 32).toNat) = 100 from rfl),
        (show ((7 : BitVec 32).toNat) = 7 from rfl)]
    obtain ⟨⟨e', m', c', f'⟩, hr, hrf⟩ := Option.map_eq_some_iff.mp hmap
    simp only [] at hrf
    subst hrf
    show (match evalStmt selCoreProg 20 .pure []
        (envInit selFn [.scalar (BitVec.ofNat 128 x.toNat)])
        emptyMem selFn.body with
      | some (_, _, _, .returnF v) => some v
      | some (_, _, _, .normal) => some .voidVal
      | _ => none) = _
    rw [hr]

/-- Kernel equivalence for structured control flow. -/
theorem sel_kernel_equiv (x : BitVec 32) :
    (evalWasmCall selWasmMod "sel" [.i32 x] 30).map Prod.fst =
        some [.i32 (if WVal.s32 x < 10 then 100 else 7)] ∧
      evalPure selCoreProg "sel" [.scalar (BitVec.ofNat 128 x.toNat)]
          emptyMem 20 =
        some (.scalar (BitVec.ofNat 128
          (if WVal.s32 x < 10 then (100 : BitVec 32) else 7).toNat)) :=
  ⟨eval_selWasm x, eval_selCore x⟩

/-! ## Loop and `br_table` execution tests -/

/-- Countdown loop module: decrements its argument to zero
    in a `loop`, exiting via `br_if` to the enclosing block,
    then returns 42. -/
def loopWasmMod : AuditModule :=
  ⟨[([.i32], [.i32])], [0], [[]],
   [[.block [] [], .loop [] [], .localGet 0, .i32Eqz, .brIf 1,
     .localGet 0, .i32Const 1, .i32Sub, .localSet 0, .br 0, .end_,
     .end_, .i32Const 42]],
   0, [], [("loop", 0)], []⟩

set_option maxRecDepth 65536 in
set_option maxHeartbeats 6400000 in
theorem eval_loop_three :
    (evalWasmCallIdx loopWasmMod 0 [.i32 3] 200).map Prod.fst =
      some [.i32 42] := by
  decide

set_option maxRecDepth 65536 in
set_option maxHeartbeats 6400000 in
theorem eval_loop_zero :
    (evalWasmCallIdx loopWasmMod 0 [.i32 0] 200).map Prod.fst =
      some [.i32 42] := by
  decide

/-- `br_table` module: index 0 exits the inner block (then
    the outer yields 20), any other index (including the
    default) exits the outer block with the pushed 5. -/
def brtWasmMod : AuditModule :=
  ⟨[([.i32], [.i32])], [0], [[]],
   [[.block [] [.i32], .block [] [.i32], .i32Const 5, .localGet 0,
     .brTable [0] 1, .i32Const 10, .br 1, .end_, .i32Const 20, .br 0,
     .end_]],
   0, [], [("brt", 0)], []⟩

set_option maxRecDepth 65536 in
set_option maxHeartbeats 6400000 in
theorem eval_brt_zero :
    (evalWasmCallIdx brtWasmMod 0 [.i32 0] 100).map Prod.fst =
      some [.i32 20] := by
  decide

set_option maxRecDepth 65536 in
set_option maxHeartbeats 6400000 in
theorem eval_brt_one :
    (evalWasmCallIdx brtWasmMod 0 [.i32 1] 100).map Prod.fst =
      some [.i32 5] := by
  decide

set_option maxRecDepth 65536 in
set_option maxHeartbeats 6400000 in
theorem eval_brt_default :
    (evalWasmCallIdx brtWasmMod 0 [.i32 7] 100).map Prod.fst =
      some [.i32 5] := by
  decide

/-! ## Byte encodings for the control-flow modules -/

def selBytes : List UInt8 :=
  [0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 96, 1, 127, 1, 127, 3, 3, 2, 0, 0,
   7, 7, 1, 3, 115, 101, 108, 0, 0, 10, 33, 2, 23, 0, 32, 0, 65, 10, 72, 4,
   127, 65, 227, 0, 5, 2, 127, 65, 6, 12, 1, 11, 11, 16, 1, 11, 7, 0, 32, 0, 65,
   1, 106, 11]

theorem decode_selBytes :
    decodeAuditWasm (ofBytesList selBytes) = some selWasmMod := by
  decide

def loopBytes : List UInt8 :=
  [0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 96, 1, 127, 1, 127, 3, 2, 1, 0,
   7, 8, 1, 4, 108, 111, 111, 112, 0, 0, 10, 26, 1, 24, 0, 2, 64, 3, 64,
   32, 0, 69, 13, 1, 32, 0, 65, 1, 107, 33, 0, 12, 0, 11, 11, 65, 42, 11]

theorem decode_loopBytes :
    decodeAuditWasm (ofBytesList loopBytes) = some loopWasmMod := by
  decide

def brtBytes : List UInt8 :=
  [0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 96, 1, 127, 1, 127, 3, 2, 1, 0,
   7, 7, 1, 3, 98, 114, 116, 0, 0, 10, 26, 1, 24, 0, 2, 127, 2, 127, 65, 5,
   32, 0, 14, 1, 0, 1, 65, 10, 12, 1, 11, 65, 20, 12, 0, 11, 11]

theorem decode_brtBytes :
    decodeAuditWasm (ofBytesList brtBytes) = some brtWasmMod := by
  decide

/-- `getD` on an append looks into the right list past the
    left list's length. -/
theorem getD_append_right : ∀ (l1 l2 : List UInt8) (n : Nat) (d : UInt8),
    l1.length ≤ n → (l1 ++ l2).getD n d = l2.getD (n - l1.length) d := by
  intro l1
  induction l1 with
  | nil =>
      intro l2 n d _
      simp
  | cons a l1 ih =>
      intro l2 n d h
      cases n with
      | zero =>
          simp at h
      | succ n =>
          simp only [List.length_cons] at h
          have h' : l1.length ≤ n := by omega
          simp only [List.append_cons, List.getD_cons_succ,
            List.length_cons, Nat.succ_sub_succ]
          exact ih l2 n d h'

/-- `getD` on a zero replicate is always zero. -/
theorem getD_replicate_zero : ∀ (k n : Nat),
    (List.replicate k (0 : UInt8)).getD n (0 : UInt8) = (0 : UInt8) := by
  intro k
  induction k with
  | zero =>
      intro n
      cases n <;> simp
  | succ k ih =>
      intro n
      cases n with
      | zero => simp
      | succ n =>
          rw [List.replicate_succ]
          simp only [List.getD_cons_succ]
          exact ih n

/-- The two padded tables (4096-byte core, 65536-byte Wasm
    memory) agree on the core table's range. -/
theorem lookup_getD_eq (idx : Nat) (h : idx < 4096) :
    (lookupTable ++ List.replicate (65536 - 16) 0).getD idx 0 =
      (lookupTable ++ List.replicate (4096 - 16) 0).getD idx 0 := by
  have hlen16 : lookupTable.length = 16 := by decide
  by_cases h16 : idx < 16
  · rw [getD_append_left _ _ _ _ (by rw [hlen16]; exact h16),
      getD_append_left _ _ _ _ (by rw [hlen16]; exact h16)]
  · rw [getD_append_right _ _ _ _ (by rw [hlen16]; omega),
      getD_append_right _ _ _ _ (by rw [hlen16]; omega)]
    simp only [getD_replicate_zero]

set_option maxRecDepth 8192 in
set_option maxHeartbeats 6400000 in
theorem eval_lookupCore_full (idx : BitVec 32) (hidx : idx.toNat < 4096) :
    evalPure lookupCoreProg "lookup"
        [.scalar (BitVec.ofNat 128 idx.toNat)]
        (withTable lookupCoreProg emptyMem) 20 =
      some (.scalar (BitVec.ofNat 128
        ((lookupTable ++ List.replicate (4096 - 16) 0).getD
          idx.toNat 0).toNat)) := by
  have hlen16 : lookupTable.length = 16 := by decide
  have h128 : ∀ b : BitVec 32, b.toNat < 2 ^ 128 := by
    intro b
    have hle : (2 : Nat) ^ 32 ≤ 2 ^ 128 := by decide
    have hb := b.isLt
    omega
  have htab : byteList (getSeg (withTable lookupCoreProg emptyMem)
        .table) =
      lookupTable ++ List.replicate (4096 - 16) 0 := by
    unfold withTable paddedTable
    simp only [setSeg, getSeg, byteList_ofBytesList, hlen16, segSize,
      lookupCoreProg, (show ((16 : Nat) ≤ 4096) ↔ True by decide),
      ite_true]
  have hseglen : (byteList (getSeg (withTable lookupCoreProg emptyMem)
        .table)).length = 4096 := by
    rw [htab]
    simp only [List.length_append, hlen16, List.length_replicate]
  have hbyte : ((byteList (getSeg (withTable lookupCoreProg emptyMem)
        .table)).drop idx.toNat).take 1 =
      [(lookupTable ++ List.replicate (4096 - 16) 0).getD idx.toNat 0] := by
    rw [htab]
    exact drop_take_one _ _ 0 (by
      simp only [List.length_append, hlen16, List.length_replicate]
      omega)
  have hle4096 : idx.toNat + 1 ≤ 4096 := by omega
  have hle4095 : idx.toNat ≤ 4095 := by omega
  have hbyte128 : ((lookupTable ++ List.replicate (4096 - 16) 0).getD
        idx.toNat 0).toNat < 2 ^ 128 := by
    have hb := UInt8.toNat_lt
      ((lookupTable ++ List.replicate (4096 - 16) 0).getD idx.toNat 0)
    have hle : (2 : Nat) ^ 8 ≤ 2 ^ 128 := by decide
    omega
  have hmask8 : Val.maskToWidth 8
        (BitVec.ofNat 128
          ((lookupTable ++ List.replicate (4096 - 16) 0).getD
            idx.toNat 0).toNat) =
      BitVec.ofNat 128
        ((lookupTable ++ List.replicate (4096 - 16) 0).getD
          idx.toNat 0).toNat := by
    unfold Val.maskToWidth
    congr 1
    rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt hbyte128,
      Nat.mod_eq_of_lt (UInt8.toNat_lt _)]
  have hmap : (evalStmt lookupCoreProg 20 .pure
        [{ seg := .table, off := 0, len := 4096, isMut := false }]
        (envInit lookupKernelFn [.scalar (BitVec.ofNat 128 idx.toNat)])
        (withTable lookupCoreProg emptyMem)
        lookupKernelFn.body).map (fun r => r.2.2.2) =
      some (.returnF (.scalar (BitVec.ofNat 128
        ((lookupTable ++ List.replicate (4096 - 16) 0).getD
          idx.toNat 0).toNat))) := by
    simp only [lookupKernelFn, evalStmt, evalExpr, evalBinop, envInit,
      envOfParams, envLookup, envSet, scalarOf, zeroValOfTy, Val.ofTy,
      Ty.scalarWidth, Ty.isSigned, toIntOf32, hmask8,
      SliceRef.containsSlice, loadBytes, canRead, canAccess,
      SliceRef.inBounds, SliceRef.disjointFromLiveMut, hseglen,
      hle4096, hbyte, decodeScalar, decodeLE, segSize, byteList_ofBytesList,
      List.any_cons, List.any_nil, Bool.or_false, List.all_cons,
      List.all_nil, Bool.not_false, Bool.true_or, Bool.and_true,
      Option.bind_some, Ty.sizeOf, Nat.mul_zero, Nat.add_zero,
      (show decide True = true from rfl),
      (show decide (Segment.table = Segment.table) = true from rfl),
      (show decide (0 ≤ idx.toNat) = true from by simp),
      (show decide (idx.toNat + 1 ≤ 0 + 4096) = true from by simp [hle4096]),
      (show decide (idx.toNat + 1 ≤ 4096) = true from by simp [hle4096]),
      (show ((AccessPerm.read != AccessPerm.none) = true) from by decide),
      Nat.mod_eq_of_lt (UInt8.toNat_lt
        ((lookupTable ++ List.replicate (4096 - 16) 0).getD idx.toNat 0)),
      Nat.mod_eq_of_lt hbyte128, List.take,
      (show ((1 : Nat) * 8) = 8 from rfl),
      BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt idx.isLt, Nat.mod_eq_of_lt (h128 idx),
      List.find?, List.map_cons, List.map_nil, Option.map_some,
      List.append, List.cons_append, List.nil_append,
      (show ((1 : BitVec 128) = 0) ↔ False by decide),
      (show ((32 : Nat) = 0) ↔ False by decide),
      (show (Ty.i32 = Ty.void) ↔ False by decide),
      (show ((0 : BitVec 128).toNat = 0) by decide),
      Nat.zero_mod, ite_true, ite_false, Option.getD_some,
      (show ((("idx" : String) == "idx") = true) by decide)]
  obtain ⟨⟨e', m', c', f'⟩, hr, hrf⟩ := Option.map_eq_some_iff.mp hmap
  simp only [] at hrf
  subst hrf
  show (match evalStmt lookupCoreProg 20 .pure
      [{ seg := .table, off := 0, len := 4096, isMut := false }]
      (envInit lookupKernelFn [.scalar (BitVec.ofNat 128 idx.toNat)])
      (withTable lookupCoreProg emptyMem) lookupKernelFn.body with
    | some (_, _, _, .returnF v) => some v
    | some (_, _, _, .normal) => some .voidVal
    | _ => none) = _
  rw [hr]

set_option maxRecDepth 400000 in
set_option maxHeartbeats 6400000 in
theorem eval_lookupWasm_full (idx : BitVec 32) (hidx : idx.toNat < 4096) :
    (evalWasmCall lookupWasmMod "lookup" [.i32 idx] 20).map Prod.fst =
      some [.i32 (BitVec.ofNat 32
        ((lookupTable ++ List.replicate (4096 - 16) 0).getD
          idx.toNat 0).toNat)] := by
  have hlen16 : lookupTable.length = 16 := by decide
  have hmem : initialMem lookupWasmMod =
      some (lookupTable ++ List.replicate (65536 - 16) 0) := by
    decide
  have hmemlen : (lookupTable ++
        List.replicate (65536 - 16) 0).length = 65536 := by
    simp only [hlen16, List.length_append, List.length_replicate]
  have hle65536 : idx.toNat + 1 ≤ 65536 := by omega
  have hread : WVal.readLE
        (lookupTable ++ List.replicate (65536 - 16) 0) idx.toNat 1 =
      ((lookupTable ++ List.replicate (4096 - 16) 0).getD
        idx.toNat 0).toNat := by
    unfold WVal.readLE
    simp only [List.range_one, List.foldl_cons, List.foldl_nil,
      Nat.mul_zero, (show ((2 : Nat) ^ 0) = 1 from rfl), Nat.mul_one,
      Nat.add_zero, Nat.zero_add, lookup_getD_eq idx.toNat hidx]
  have u0 : wasmStep lookupWasmMod
      ⟨0, 0, [.i32 idx], [], [], [],
        lookupTable ++ List.replicate (65536 - 16) 0, []⟩ =
    .cont ⟨0, 1, [.i32 idx], [.i32 idx], [], [],
      lookupTable ++ List.replicate (65536 - 16) 0, []⟩ := rfl
  have u1 : wasmStep lookupWasmMod
      ⟨0, 1, [.i32 idx], [.i32 idx], [], [],
        lookupTable ++ List.replicate (65536 - 16) 0, []⟩ =
    .cont ⟨0, 2, [.i32 idx],
      [.i32 (BitVec.ofNat 32
        ((lookupTable ++ List.replicate (4096 - 16) 0).getD
          idx.toNat 0).toNat)], [], [],
      lookupTable ++ List.replicate (65536 - 16) 0, []⟩ := by
    have hbody1 : (lookupWasmMod.funcBodies.getD 0 [])[1]? =
        some (.i32Load8u 0 0) := by decide
    simp only [wasmStep, doLoad, popN, hread, hmemlen, hle65536,
      hbody1, Nat.add_zero, ite_true, List.length_cons, List.length_nil,
      List.drop_zero, List.take_zero, Nat.zero_add,
      (show ((1 : Nat) - 1) = 0 from rfl),
      (show ((1 : Nat) ≤ 0 + 1) ↔ True by decide),
      List.nil_append, (show ((1 : Nat) + 1) = 2 from rfl)]
  have u2 : wasmStep lookupWasmMod
      ⟨0, 2, [.i32 idx],
        [.i32 (BitVec.ofNat 32
          ((lookupTable ++ List.replicate (4096 - 16) 0).getD
            idx.toNat 0).toNat)], [], [],
        lookupTable ++ List.replicate (65536 - 16) 0, []⟩ =
    .done [.i32 (BitVec.ofNat 32
      ((lookupTable ++ List.replicate (4096 - 16) 0).getD
        idx.toNat 0).toNat)] := by
    simp [wasmStep, funcSig, lookupWasmMod, popN, doReturn]
  have hcall : evalWasmCall lookupWasmMod "lookup" [.i32 idx] 20 =
      evalWasmFuel lookupWasmMod 20
        ⟨0, 0, [.i32 idx], [], [], [],
          lookupTable ++ List.replicate (65536 - 16) 0, []⟩ := by
    unfold evalWasmCall
    rw [hmem]
    simp only [lookupWasmMod, funcSig, WVal.ty, WVal.zeroOf, List.find?,
      List.map_cons, List.map_nil, List.getD_eq_getElem?_getD,
      List.getElem?_cons_zero, Option.map_some, Option.getD_some,
      List.append_nil,
      (show ((("lookup" : String) == "lookup") = true) by decide),
      (show (([.i32] : List WTy) = [.i32]) ↔ True from
        ⟨fun _ => trivial, fun _ => rfl⟩), ite_true]
  have hrun : evalWasmFuel lookupWasmMod 20
        ⟨0, 0, [.i32 idx], [], [], [],
          lookupTable ++ List.replicate (65536 - 16) 0, []⟩ =
      some ([.i32 (BitVec.ofNat 32
        ((lookupTable ++ List.replicate (4096 - 16) 0).getD
          idx.toNat 0).toNat)],
        lookupTable ++ List.replicate (65536 - 16) 0) := by
    simp only [evalWasmFuel, u0, u1, u2]
  rw [hcall, hrun]
  rfl

/-- Full-range lookup equivalence: core and audit-Wasm
    agree on the whole core table range. -/
theorem lookup_kernel_equiv_full (idx : BitVec 32)
    (hidx : idx.toNat < 4096) :
    (evalWasmCall lookupWasmMod "lookup" [.i32 idx] 20).map Prod.fst =
        some [.i32 (BitVec.ofNat 32
          ((lookupTable ++ List.replicate (4096 - 16) 0).getD
            idx.toNat 0).toNat)] ∧
      evalPure lookupCoreProg "lookup"
          [.scalar (BitVec.ofNat 128 idx.toNat)]
          (withTable lookupCoreProg emptyMem) 20 =
        some (.scalar (BitVec.ofNat 128
          ((lookupTable ++ List.replicate (4096 - 16) 0).getD
            idx.toNat 0).toNat)) :=
  ⟨eval_lookupWasm_full idx hidx, eval_lookupCore_full idx hidx⟩

end WrelaSpec
