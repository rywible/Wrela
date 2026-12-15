import WrelaBackends.WasmCodec

namespace WrelaBackends
open WrelaCore WrelaLang WrelaIR

/-! ### Bit-Exact Bridge Lemmas (`WasmV2` Memory & SIMD128 ↔ `SoaLayout` / `ParIR`) -/

abbrev WFLayout (L : MemoryLayout) (m : Mem) : Prop := m.WFLayout L

theorem wfLayout_state_size {L : MemoryLayout} {m : Mem} (h : WFLayout L m) :
    m.state.size = L.stateBytes := by
  have h1 := h .state
  rw [byteList_length] at h1
  exact h1

theorem wfWasmInstrListFuel_append (d : Nat) (a b : List WasmInstrV2)
    (ha : wfWasmInstrListFuel d a = true) (hb : wfWasmInstrListFuel d b = true) :
    wfWasmInstrListFuel d (a ++ b) = true := by
  cases d with
  | zero => simp [wfWasmInstrListFuel] at ha
  | succ d' =>
      induction a with
      | nil => exact hb
      | cons i tl ih =>
          simp only [wfWasmInstrListFuel, wfWasmInstrListWith, List.cons_append, Bool.and_eq_true] at ha ⊢
          exact ⟨ha.1, ih ha.2⟩

theorem wfWasmInstrListFuel_mono :
    ∀ (d1 d2 : Nat), d1 ≤ d2 → ∀ is, wfWasmInstrListFuel d1 is = true → wfWasmInstrListFuel d2 is = true := by
  intro d1
  induction d1 with
  | zero => intro _ _ is h; simp [wfWasmInstrListFuel] at h
  | succ d1' ih =>
      intro d2 hle is h
      cases d2 with
      | zero => omega
      | succ d2' =>
          induction is with
          | nil => rfl
          | cons i tl ihtl =>
              simp only [wfWasmInstrListFuel, wfWasmInstrListWith, Bool.and_eq_true] at h ⊢
              refine ⟨?_, ihtl h.2⟩
              cases i with
              | block b | loop b => exact ih d2' (by omega) b h.1
              | ifElse tb eb =>
                  simp only [wfWasmInstrWith, Bool.and_eq_true] at h ⊢
                  exact ⟨ih d2' (by omega) tb h.1.1, ih d2' (by omega) eb h.1.2⟩
              | _ => exact h.1

private theorem bitVec32_toInt_bounds (v : BitVec 32) :
    -(2 ^ 31 : Int) ≤ v.toInt ∧ v.toInt < 2 ^ 31 := by
  have h1 : -(2 ^ (32 - 1) : Int) ≤ v.toInt := BitVec.le_toInt v
  have h2 : v.toInt < (2 ^ (32 - 1) : Int) := BitVec.toInt_lt
  exact ⟨h1, h2⟩

theorem emitWasmShear_wf (baseOff card : Nat) (op : ShearOp) (rhsC : Int)
    (hbnd : baseOff + card * 4 < 2 ^ 30) :
    wfWasmInstrListFuel 4 (emitWasmShearI32SimdAndTail baseOff card op rhsC) = true := by
  have hcB := bitVec32_toInt_bounds (BitVec.ofInt 32 rhsC)
  have h1 : -(2 ^ 31 : Int) ≤ (BitVec.ofInt 32 rhsC).toInt := hcB.1
  have h2 : (BitVec.ofInt 32 rhsC).toInt < 2 ^ 31 := hcB.2
  have hbo : -(2 ^ 31 : Int) ≤ (baseOff : Int) ∧ (baseOff : Int) < 2 ^ 31 := by omega
  have hve : -(2 ^ 31 : Int) ≤ ((baseOff + card / 4 * 16 : Nat) : Int) ∧ ((baseOff + card / 4 * 16 : Nat) : Int) < 2 ^ 31 := by omega
  have hte : -(2 ^ 31 : Int) ≤ ((baseOff + card * 4 : Nat) : Int) ∧ ((baseOff + card * 4 : Nat) : Int) < 2 ^ 31 := by omega
  have hbo' : -(2 ^ 31 : Int) ≤ Int.ofNat baseOff ∧ Int.ofNat baseOff < 2 ^ 31 := hbo
  have hve' : -(2 ^ 31 : Int) ≤ Int.ofNat (baseOff + card / 4 * 16) ∧ Int.ofNat (baseOff + card / 4 * 16) < 2 ^ 31 := hve
  have hte' : -(2 ^ 31 : Int) ≤ Int.ofNat (baseOff + card * 4) ∧ Int.ofNat (baseOff + card * 4) < 2 ^ 31 := hte
  unfold emitWasmShearI32SimdAndTail
  apply wfWasmInstrListFuel_append
  · split
    · rfl
    · cases op <;> (simp only [wfWasmInstrListFuel, wfWasmInstrListWith, wfWasmInstrWith,
                               Bool.and_eq_true, decide_eq_true_eq, h1, h2, hbo', hve']; decide)
  · split
    · rfl
    · cases op <;> (simp only [wfWasmInstrListFuel, wfWasmInstrListWith, wfWasmInstrWith,
                               Bool.and_eq_true, decide_eq_true_eq, h1, h2, hve', hte']; decide)

theorem emitWasmMap_wf (baseOff card : Nat) (rhsC : Int)
    (hbnd : baseOff + card * 4 < 2 ^ 30) :
    wfWasmInstrListFuel 4 (emitWasmMapConstI32 baseOff card rhsC) = true := by
  have hcB := bitVec32_toInt_bounds (BitVec.ofInt 32 rhsC)
  have h1 := hcB.1; have h2 := hcB.2
  have hbo : -(2 ^ 31 : Int) ≤ (baseOff : Int) ∧ (baseOff : Int) < 2 ^ 31 := by omega
  have hte : -(2 ^ 31 : Int) ≤ ((baseOff + card * 4 : Nat) : Int) ∧ ((baseOff + card * 4 : Nat) : Int) < 2 ^ 31 := by omega
  have hbo' : -(2 ^ 31 : Int) ≤ Int.ofNat baseOff ∧ Int.ofNat baseOff < 2 ^ 31 := hbo
  have hte' : -(2 ^ 31 : Int) ≤ Int.ofNat (baseOff + card * 4) ∧ Int.ofNat (baseOff + card * 4) < 2 ^ 31 := hte
  unfold emitWasmMapConstI32
  split
  · rfl
  · simp only [wfWasmInstrListFuel, wfWasmInstrListWith, wfWasmInstrWith,
               Bool.and_eq_true, decide_eq_true_eq, h1, h2, hbo', hte']; decide

theorem wasmAddrToSpan_state (L : MemoryLayout) (addr len : Nat) (h : addr < L.stateBytes) :
    wasmAddrToSpan L addr len = { seg := .state, off := addr, len := len } := by
  unfold wasmAddrToSpan; rw [ite_eq_left h]

theorem evalWasmSeq_append (L : MemoryLayout) (sub loopF : List WasmInstrV2 → WasmStateV2 → WasmStateV2)
    (a b : List WasmInstrV2) (st : WasmStateV2) :
    evalWasmSeqWith L sub loopF (a ++ b) st =
    evalWasmSeqWith L sub loopF b (evalWasmSeqWith L sub loopF a st) := by
  induction a generalizing st with
  | nil => rfl
  | cons i tl ih =>
      simp only [List.cons_append, evalWasmSeqWith]
      by_cases hc : (st.ctrl != .normal) = true
      · simp only [hc, ↓reduceIte]
        cases b with
        | nil => rfl
        | cons _ _ => simp [evalWasmSeqWith, hc]
      · simp only [hc, Bool.false_eq_true, ↓reduceIte]; exact ih _

private theorem encodeLEBytes_4_of_bitvec_add_eq (a : Nat) (c : Int) :
    encodeLEBytes 4 ((BitVec.ofNat 32 a + BitVec.ofInt 32 c).toNat) =
    encodeLEBytes 4 ((((a : Int) + c) % (2 ^ 32 : Int)).toNat) := by
  congr 1
  have h1 : (BitVec.ofNat 32 a + BitVec.ofInt 32 c).toNat =
      (a + (c % (2 ^ 32 : Int)).toNat) % 2 ^ 32 := by
    simp only [BitVec.toNat_add, BitVec.toNat_ofNat, BitVec.toNat_ofInt]
    have hc : (c % ((2 ^ 32 : Nat) : Int)) = c % (2 ^ 32 : Int) := rfl
    rw [hc, Nat.mod_add_mod]
  have hc0 : (0 : Int) ≤ c % (2 ^ 32 : Int) := Int.emod_nonneg c (by decide)
  have hc1 : c % (2 ^ 32 : Int) < (2 ^ 32 : Int) := Int.emod_lt_of_pos c (by decide)
  have heq : ((a : Int) + c) % (2 ^ 32 : Int) =
      ((a : Int) + c % (2 ^ 32 : Int)) % (2 ^ 32 : Int) := by
    rw [Int.add_emod, Int.add_emod (a : Int) (c % (2 ^ 32 : Int)), Int.emod_emod]
  have hpos : (a : Int) + c % (2 ^ 32 : Int) = ((a + (c % (2 ^ 32 : Int)).toNat : Nat) : Int) := by omega
  have hnatMod : (((a + (c % (2 ^ 32 : Int)).toNat : Nat) : Int) % (2 ^ 32 : Int)).toNat =
      (a + (c % (2 ^ 32 : Int)).toNat) % 2 ^ 32 := by
    rw [show (2 ^ 32 : Int) = ((2 ^ 32 : Nat) : Int) from rfl, ← Int.natCast_emod]; rfl
  rw [h1, heq, hpos, hnatMod]

private theorem encodeLEBytes_4_of_bitvec_xor_eq (a : Nat) (c : Int) (ha : a < 2 ^ 32) :
    encodeLEBytes 4 ((BitVec.ofNat 32 a ^^^ BitVec.ofInt 32 c).toNat) =
    encodeLEBytes 4 ((a ^^^ (c % (2 ^ 32 : Int)).toNat) % 2 ^ 32) := by
  congr 1
  simp only [BitVec.toNat_xor, BitVec.toNat_ofNat, BitVec.toNat_ofInt, Nat.mod_eq_of_lt ha]
  have hc : (c % ((2 ^ 32 : Nat) : Int)) = c % (2 ^ 32 : Int) := rfl
  rw [hc]
  have hc0 : (0 : Int) ≤ c % (2 ^ 32 : Int) := Int.emod_nonneg c (by decide)
  have hc1 : c % (2 ^ 32 : Int) < (2 ^ 32 : Int) := Int.emod_lt_of_pos c (by decide)
  have hcn : (c % (2 ^ 32 : Int)).toNat < 2 ^ 32 := by omega
  have hlt : a ^^^ (c % (2 ^ 32 : Int)).toNat < 2 ^ 32 := Nat.xor_lt_two_pow (n := 32) ha hcn
  rw [Nat.mod_eq_of_lt hlt]

theorem decodeLEBytes_lt (bs : List UInt8) : decodeLEBytes bs < 256 ^ bs.length := by
  induction bs with
  | nil => decide
  | cons b tl ih =>
      simp only [decodeLEBytes, List.length_cons, Nat.pow_succ]
      have hb : b.toNat < 256 := b.toBitVec.isLt
      omega

theorem fromTwosComp_i32_emod (u : Nat) (hu : u < 2 ^ 32) :
    (fromTwosComp .i32 u) % (2 ^ 32 : Int) = (u : Int) := by
  unfold fromTwosComp
  dsimp only
  rw [Nat.mod_eq_of_lt hu]
  split
  · rw [Int.sub_emod_right]; exact Int.emod_eq_of_lt (by omega) (by omega)
  · exact Int.emod_eq_of_lt (by omega) (by omega)

private theorem maskDeclInt_i32_emod (x : Int) :
    (maskDeclInt .i32 x) % (2 ^ 32 : Int) = x % (2 ^ 32 : Int) := by
  have h0 : (0 : Int) ≤ x % (2 ^ 32 : Int) := Int.emod_nonneg x (by decide)
  have h1 : x % (2 ^ 32 : Int) < (2 ^ 32 : Int) := Int.emod_lt_of_pos x (by decide)
  unfold maskDeclInt
  dsimp only
  have hemod : x.emod (2 ^ 32 : Int) = x % (2 ^ 32 : Int) := rfl
  rw [hemod]
  split
  · rw [Int.sub_emod_right]
    rw [Int.emod_eq_of_lt (by omega) (by omega)]; omega
  · rw [Int.emod_eq_of_lt (by omega) (by omega)]; omega

private theorem maskDeclInt_u32_emod (x : Int) :
    (maskDeclInt .u32 x) % (2 ^ 32 : Int) = x % (2 ^ 32 : Int) := by
  have h0 : (0 : Int) ≤ x % (2 ^ 32 : Int) := Int.emod_nonneg x (by decide)
  have h1 : x % (2 ^ 32 : Int) < (2 ^ 32 : Int) := Int.emod_lt_of_pos x (by decide)
  unfold maskDeclInt
  dsimp only
  have hemod : x.emod (2 ^ 32 : Int) = x % (2 ^ 32 : Int) := rfl
  rw [hemod]
  rw [Int.emod_eq_of_lt (by omega) (by omega)]; omega

/-- Single-element step equality: 4-byte `wasmMemReadU32` + `i32.add`/`i32.xor` + `wasmMemWriteU32`
    equals `readSoaVal` + `evalShearOp` + `writeSoaVal` for `.i32` / `.u32` columns in `.state`! -/
theorem wasmShearSingle_eq_soa (types : List TypeDecl) (lay : SoaLayout)
    (col : SoaColumn) (pfx : String) (ty : DeclTy) (op : ShearOp) (rhsC : Int)
    (hFind : lay.findCol pfx = some col)
    (hSeg : col.seg = .state)
    (hTy : ty = .i32 ∨ ty = .u32)
    (hEb : col.elemBytes = 4)
    (m : Mem) (hWf : WFLayout lay.memLayout m)
    (i : Nat) (hBound : col.off + i * 4 + 4 ≤ lay.memLayout.stateBytes) :
    let addr := col.off + i * 4
    let cur := wasmMemReadU32 lay.memLayout m addr
    let c32 := BitVec.ofInt 32 rhsC
    let nxt := match op with | .addEq => cur + c32 | .xorEq => cur ^^^ c32
    wasmMemWriteU32 lay.memLayout m addr nxt =
    writeSoaVal 16 types lay m pfx ty i
      (evalShearOp op ty (readSoaVal 16 types lay m pfx ty i) (.intV (maskDeclInt ty rhsC))) := by
  dsimp only
  have hAddrLt : col.off + i * 4 < lay.memLayout.stateBytes := by omega
  have hSpanEq : wasmAddrToSpan lay.memLayout (col.off + i * 4) 4 = col.elemSpan i := by
    rw [wasmAddrToSpan_state _ _ _ hAddrLt]
    unfold SoaColumn.elemSpan; rw [hSeg, hEb]
  have hInBnd : (col.elemSpan i).off + (col.elemSpan i).len ≤ (byteList (getSeg m (col.elemSpan i).seg)).length := by
    unfold SoaColumn.elemSpan; rw [hSeg, hEb, getSeg, byteList_length, wfLayout_state_size hWf]; exact hBound
  have hReadSome : ∃ bs, m.readSpan (col.elemSpan i) = some bs ∧ bs.length = 4 := by
    unfold Mem.readSpan
    rw [ite_eq_left hInBnd]
    refine ⟨_, rfl, ?_⟩
    simp only [List.length_take, List.length_drop]
    have hLen4 : (col.elemSpan i).len = 4 := by unfold SoaColumn.elemSpan; exact hEb
    omega
  rcases hReadSome with ⟨bs, hRead, hBsLen⟩
  have huLt : decodeLEBytes bs < 2 ^ 32 := by
    have h1 := decodeLEBytes_lt bs; rw [hBsLen] at h1; exact lt_of_lt_of_eq h1 (by decide)
  have hCurEq : wasmMemReadU32 lay.memLayout m (col.off + i * 4) = BitVec.ofNat 32 (decodeLEBytes bs) := by
    unfold wasmMemReadU32; rw [hSpanEq, hRead]
  rw [hCurEq]
  have hBytesEq :
      encodeLEBytes 4 ((match op with
        | .addEq => BitVec.ofNat 32 (decodeLEBytes bs) + BitVec.ofInt 32 rhsC
        | .xorEq => BitVec.ofNat 32 (decodeLEBytes bs) ^^^ BitVec.ofInt 32 rhsC).toNat) =
      encodeLeafVal ty (evalShearOp op ty (decodeLeafVal ty bs) (.intV (maskDeclInt ty rhsC))) := by
    have hemodEq : ∀ x : Int, x.emod (2 ^ 32 : Int) = x % (2 ^ 32 : Int) := fun _ => rfl
    have h256 : ((256 ^ 4 : Nat) : Int) = (2 ^ 32 : Int) := by decide
    rcases hTy with rfl | rfl
    · cases op with
      | addEq =>
          dsimp only
          rw [encodeLEBytes_4_of_bitvec_add_eq]
          simp only [decodeLeafVal, evalShearOp, evalBinOp, evalIntBinOp, encodeLeafVal, declLeafByteSize,
                     DeclVal.asInt, h256, hemodEq]
          congr 1; congr 1
          rw [maskDeclInt_i32_emod, Int.add_emod (fromTwosComp .i32 (decodeLEBytes bs)),
              fromTwosComp_i32_emod _ huLt, maskDeclInt_i32_emod]
          rw [Int.add_emod (decodeLEBytes bs : Int) rhsC,
              Int.emod_eq_of_lt (by omega : (0 : Int) ≤ (decodeLEBytes bs : Int)) (by omega : (decodeLEBytes bs : Int) < 2 ^ 32)]
      | xorEq =>
          dsimp only
          rw [encodeLEBytes_4_of_bitvec_xor_eq _ _ huLt]
          simp only [decodeLeafVal, evalShearOp, evalBinOp, evalIntBinOp, encodeLeafVal, declLeafByteSize,
                     DeclVal.asInt, toTwosComp, h256, hemodEq]
          congr 1
          rw [fromTwosComp_i32_emod _ huLt, maskDeclInt_i32_emod]
          have hnn : (0 : Int) ≤ rhsC % (2 ^ 32 : Int) := Int.emod_nonneg rhsC (by decide)
          have hlt : rhsC % (2 ^ 32 : Int) < (2 ^ 32 : Int) := Int.emod_lt_of_pos rhsC (by decide)
          have hxorLt : decodeLEBytes bs ^^^ (rhsC % (2 ^ 32 : Int)).toNat < 2 ^ 32 :=
            Nat.xor_lt_two_pow (n := 32) huLt (by omega)
          have hNat : ((decodeLEBytes bs : Int)).toNat = decodeLEBytes bs := rfl
          rw [hNat, fromTwosComp_i32_emod _ hxorLt, Nat.mod_eq_of_lt hxorLt]; rfl
    · cases op with
      | addEq =>
          dsimp only
          rw [encodeLEBytes_4_of_bitvec_add_eq]
          simp only [decodeLeafVal, evalShearOp, evalBinOp, evalIntBinOp, encodeLeafVal, declLeafByteSize,
                     DeclVal.asInt, fromTwosComp, h256, hemodEq]
          congr 1; congr 1
          rw [maskDeclInt_u32_emod, Nat.mod_eq_of_lt huLt]
          change ((decodeLEBytes bs : Int) + rhsC) % (2 ^ 32 : Int) =
            ((decodeLEBytes bs : Int) + maskDeclInt .u32 rhsC) % (2 ^ 32 : Int)
          rw [Int.add_emod (decodeLEBytes bs : Int) (maskDeclInt .u32 rhsC),
              maskDeclInt_u32_emod, ← Int.add_emod]
      | xorEq =>
          dsimp only
          rw [encodeLEBytes_4_of_bitvec_xor_eq _ _ huLt]
          simp only [decodeLeafVal, evalShearOp, evalBinOp, evalIntBinOp, encodeLeafVal, declLeafByteSize,
                     DeclVal.asInt, fromTwosComp, toTwosComp, h256, hemodEq]
          congr 1
          rw [Nat.mod_eq_of_lt huLt, maskDeclInt_u32_emod]
          have hnn : (0 : Int) ≤ rhsC % (2 ^ 32 : Int) := Int.emod_nonneg rhsC (by decide)
          have hlt : rhsC % (2 ^ 32 : Int) < (2 ^ 32 : Int) := Int.emod_lt_of_pos rhsC (by decide)
          have hxorLt : decodeLEBytes bs ^^^ (rhsC % (2 ^ 32 : Int)).toNat < 2 ^ 32 :=
            Nat.xor_lt_two_pow (n := 32) huLt (by omega)
          have hmod : ((decodeLEBytes bs : Int)) % (2 ^ 32 : Int) = (decodeLEBytes bs : Int) :=
            Int.emod_eq_of_lt (by omega) (by omega)
          change (decodeLEBytes bs ^^^ (rhsC % (2 ^ 32 : Int)).toNat) % 2 ^ 32 =
            (((decodeLEBytes bs : Int) % (2 ^ 32 : Int)).toNat ^^^ (rhsC % (2 ^ 32 : Int)).toNat) % 2 ^ 32 % 2 ^ 32
          rw [hmod]
          have hNat : ((decodeLEBytes bs : Int)).toNat = decodeLEBytes bs := rfl
          rw [hNat, Nat.mod_eq_of_lt hxorLt, Nat.mod_eq_of_lt hxorLt]
  unfold wasmMemWriteU32
  rw [hSpanEq, hBytesEq]
  rcases hTy with rfl | rfl <;>
  · simp only [readSoaVal, writeSoaVal, hFind, hRead]
    cases m.writeSpan (col.elemSpan i) _ <;> rfl

/-! ### Top-Level Factored SIMD128 Helpers (Keep Every Theorem < 5k Heartbeats!) -/

private theorem spliceSlice_2_contig (orig p q : List UInt8) (addr : Nat)
    (hb : addr + p.length + q.length ≤ orig.length) :
    spliceSlice (spliceSlice orig addr p) (addr + p.length) q =
    spliceSlice orig addr (p ++ q) := by
  have hl1 : (spliceSlice orig addr p).length = orig.length := spliceSlice_length orig p addr (by omega)
  have hl2 : (spliceSlice (spliceSlice orig addr p) (addr + p.length) q).length = orig.length := by
    rw [spliceSlice_length _ q (addr + p.length) (by omega), hl1]
  have hlR : (spliceSlice orig addr (p ++ q)).length = orig.length :=
    spliceSlice_length orig (p ++ q) addr (by simp [List.length_append]; omega)
  apply List.ext_getElem
  · rw [hl2, hlR]
  · intro idx hIdx1 hIdx2
    have hIdx : idx < orig.length := by omega
    rw [spliceSlice_getElem _ q (addr + p.length) idx (by omega) (by omega),
        spliceSlice_getElem orig (p ++ q) addr idx (by simp [List.length_append]; omega) hIdx]
    by_cases hq : addr + p.length ≤ idx ∧ idx < addr + p.length + q.length
    · rw [dite_eq_left hq, dite_eq_left (by simp [List.length_append]; omega)]
      rw [List.getElem_append_right (by omega)]
      congr 1; omega
    · rw [dite_eq_right hq, spliceSlice_getElem orig p addr idx (by omega) hIdx]
      by_cases hp : addr ≤ idx ∧ idx < addr + p.length
      · rw [dite_eq_left hp, dite_eq_left (by simp [List.length_append]; omega)]
        rw [List.getElem_append_left (by omega)]
      · rw [dite_eq_right hp, dite_eq_right (by simp [List.length_append]; omega)]

private theorem spliceSlice_4_contig (orig p0 p1 p2 p3 : List UInt8) (addr : Nat)
    (hb : addr + 16 ≤ orig.length) (h0 : p0.length = 4) (h1 : p1.length = 4)
    (h2 : p2.length = 4) (h3 : p3.length = 4) :
    spliceSlice (spliceSlice (spliceSlice (spliceSlice orig addr p0) (addr + 4) p1) (addr + 8) p2) (addr + 12) p3 =
    spliceSlice orig addr (p0 ++ p1 ++ p2 ++ p3) := by
  have s1 : spliceSlice (spliceSlice orig addr p0) (addr + 4) p1 = spliceSlice orig addr (p0 ++ p1) := by
    rw [← h0]; exact spliceSlice_2_contig orig p0 p1 addr (by omega)
  have s2 : spliceSlice (spliceSlice orig addr (p0 ++ p1)) (addr + 8) p2 = spliceSlice orig addr (p0 ++ p1 ++ p2) := by
    have h8 : addr + 8 = addr + (p0 ++ p1).length := by simp [List.length_append, h0, h1]
    rw [h8]; exact spliceSlice_2_contig orig (p0 ++ p1) p2 addr (by simp [List.length_append, h0, h1, h2]; omega)
  have s3 : spliceSlice (spliceSlice orig addr (p0 ++ p1 ++ p2)) (addr + 12) p3 = spliceSlice orig addr (p0 ++ p1 ++ p2 ++ p3) := by
    have h12 : addr + 12 = addr + (p0 ++ p1 ++ p2).length := by simp [List.length_append, h0, h1, h2]
    rw [h12]; exact spliceSlice_2_contig orig (p0 ++ p1 ++ p2) p3 addr (by simp [List.length_append, h0, h1, h2, h3]; omega)
  rw [s1, s2, s3]

private theorem encodeLEBytes_8_split (a b : Nat) (ha : a < 2 ^ 32) (_hb : b < 2 ^ 32) :
    encodeLEBytes 8 (a + b * 4294967296) = encodeLEBytes 4 a ++ encodeLEBytes 4 b := by
  have hstep : ∀ k (x y : Nat), x < 256 ^ k →
      encodeLEBytes (k + 4) (x + y * 256 ^ k) = encodeLEBytes k x ++ encodeLEBytes 4 y := by
    intro k
    induction k with
    | zero => intro x y hx; have : x = 0 := by simpa using hx
              subst this; simp [encodeLEBytes]
    | succ k' ih =>
        intro x y hx
        unfold encodeLEBytes
        have hpow : 256 ^ (k' + 1) = 256 * 256 ^ k' := by rw [Nat.pow_succ, Nat.mul_comm]
        have hmod : (x + y * 256 ^ (k' + 1)) % 256 = x % 256 := by
          rw [hpow, ← Nat.mul_assoc, Nat.mul_comm y 256, Nat.mul_assoc, Nat.add_mul_mod_self_left]
        have hdiv : (x + y * 256 ^ (k' + 1)) / 256 = x / 256 + y * 256 ^ k' := by
          rw [hpow, ← Nat.mul_assoc, Nat.mul_comm y 256, Nat.mul_assoc, Nat.add_mul_div_left x _ (by decide)]
        have hlt : x / 256 < 256 ^ k' := by
          rw [hpow] at hx; exact Nat.div_lt_of_lt_mul hx
        simp only [List.cons_append, hmod, hdiv]
        exact congrArg (UInt8.ofNat (x % 256) :: ·) (ih (x / 256) y hlt)
  have h256 : (256 : Nat) ^ 4 = 4294967296 := by decide
  rw [← h256]
  exact hstep 4 a b (by rw [h256]; exact ha)

private theorem decodeLEBytes_append (x y : List UInt8) :
    decodeLEBytes (x ++ y) = decodeLEBytes x + decodeLEBytes y * 256 ^ x.length := by
  induction x with
  | nil => simp [decodeLEBytes]
  | cons b tl ih =>
      simp only [List.cons_append, List.length_cons, decodeLEBytes, ih, Nat.pow_succ]
      rw [Nat.mul_add, ← Nat.add_assoc, Nat.mul_comm (256 ^ tl.length) 256, Nat.mul_left_comm]

private theorem decodeLEBytes_8_split (x y : List UInt8) (hx : x.length = 4) (_hy : y.length = 4) :
    decodeLEBytes (x ++ y) = decodeLEBytes x + decodeLEBytes y * 4294967296 := by
  rw [decodeLEBytes_append, hx]

private theorem testBit_add_mul_pow2 (u v k : Nat) (hu : u < 2 ^ 32) :
    (u + v * 2 ^ 32).testBit k = if k < 32 then u.testBit k else v.testBit (k - 32) := by
  simp only [Nat.testBit, Nat.shiftRight_eq_div_pow]
  by_cases hk : k < 32
  · rw [ite_eq_left hk]
    have hpow : 2 ^ 32 = 2 ^ k * 2 ^ (32 - k) := by rw [← Nat.pow_add]; congr 1; omega
    have h2 : ∃ m, 2 ^ (32 - k) = 2 * m := by
      have hpos : 32 - k = (32 - k - 1) + 1 := by omega
      refine ⟨2 ^ (32 - k - 1), ?_⟩
      conv => lhs; rw [hpos, Nat.pow_succ, Nat.mul_comm]
    have hdiv : (u + v * 2 ^ 32) / 2 ^ k = u / 2 ^ k + v * 2 ^ (32 - k) := by
      rw [hpow, ← Nat.mul_assoc, Nat.mul_comm v (2 ^ k), Nat.mul_assoc,
          Nat.add_mul_div_left u _ (Nat.pow_pos (by decide))]
    rw [hdiv]
    rcases h2 with ⟨m, hm⟩
    have heven : (u / 2 ^ k + v * (2 * m)) % 2 = (u / 2 ^ k) % 2 := by
      rw [← Nat.mul_assoc, Nat.mul_comm v 2, Nat.mul_assoc, Nat.add_mul_mod_self_left]
    rw [hm, Nat.and_comm 1 (u / 2 ^ k + v * (2 * m)), Nat.and_comm 1 (u / 2 ^ k),
        Nat.and_one_is_mod, Nat.and_one_is_mod, heven]
  · rw [ite_eq_right hk]
    have hpow : 2 ^ k = 2 ^ 32 * 2 ^ (k - 32) := by rw [← Nat.pow_add]; congr 1; omega
    have hdiv : (u + v * 2 ^ 32) / 2 ^ k = v / 2 ^ (k - 32) := by
      rw [hpow, ← Nat.div_div_eq_div_mul, Nat.add_mul_div_right u v (Nat.pow_pos (by decide)),
          Nat.div_eq_of_lt hu, Nat.zero_add]
    rw [hdiv]

private theorem xor_split_64 (a b d e : Nat) (ha : a < 2 ^ 32) (_hb : b < 2 ^ 32) (hd : d < 2 ^ 32) (_he : e < 2 ^ 32) :
    (a + b * 4294967296) ^^^ (d + e * 4294967296) = (a ^^^ d) + (b ^^^ e) * 4294967296 := by
  have h429 : (4294967296 : Nat) = 2 ^ 32 := by decide
  rw [h429]
  apply Nat.eq_of_testBit_eq
  intro k
  rw [Nat.testBit_xor, testBit_add_mul_pow2 a b k ha, testBit_add_mul_pow2 d e k hd,
      testBit_add_mul_pow2 (a ^^^ d) (b ^^^ e) k (Nat.xor_lt_two_pow ha hd)]
  split <;> simp [Nat.testBit_xor]

private theorem wasmV128_pair_op_bytes (op : ShearOp) (c d : BitVec 32) (x y : Nat)
    (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) :
    let px := BitVec.ofNat 64 (x + y * 4294967296)
    let pc := BitVec.ofNat 64 (c.toNat + d.toNat * 4294967296)
    let res := match op with
      | .addEq => wasmAddPair px pc
      | .xorEq => px ^^^ pc
    let rx := match op with | .addEq => BitVec.ofNat 32 x + c | .xorEq => BitVec.ofNat 32 x ^^^ c
    let ry := match op with | .addEq => BitVec.ofNat 32 y + d | .xorEq => BitVec.ofNat 32 y ^^^ d
    encodeLEBytes 8 res.toNat = encodeLEBytes 4 rx.toNat ++ encodeLEBytes 4 ry.toNat := by
  have hcLt : c.toNat < 2 ^ 32 := c.isLt
  have hdLt : d.toNat < 2 ^ 32 := d.isLt
  have hpx : (BitVec.ofNat 64 (x + y * 4294967296)).toNat = x + y * 4294967296 := by
    simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  have hpc : (BitVec.ofNat 64 (c.toNat + d.toNat * 4294967296)).toNat = c.toNat + d.toNat * 4294967296 := by
    simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
  cases op with
  | addEq =>
      dsimp only [wasmAddPair]
      rw [hpx, hpc]
      have hm1 : (x + y * 4294967296) % 4294967296 = x := by omega
      have hd1 : (x + y * 4294967296) / 4294967296 = y := by omega
      have hm2 : (c.toNat + d.toNat * 4294967296) % 4294967296 = c.toNat := by omega
      have hd2 : (c.toNat + d.toNat * 4294967296) / 4294967296 = d.toNat := by omega
      rw [hm1, hd1, hm2, hd2]
      have hres : (BitVec.ofNat 64 ((x + c.toNat) % 4294967296 + (y + d.toNat) % 4294967296 * 4294967296)).toNat =
          (x + c.toNat) % 4294967296 + (y + d.toNat) % 4294967296 * 4294967296 := by
        simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
      rw [hres, encodeLEBytes_8_split _ _ (by omega) (by omega)]
      simp only [BitVec.toNat_add, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx, Nat.mod_eq_of_lt hy]
  | xorEq =>
      dsimp only
      have hrx : (BitVec.ofNat 32 x ^^^ c).toNat = x ^^^ c.toNat := by
        simp only [BitVec.toNat_xor, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hx]
      have hry : (BitVec.ofNat 32 y ^^^ d).toNat = y ^^^ d.toNat := by
        simp only [BitVec.toNat_xor, BitVec.toNat_ofNat, Nat.mod_eq_of_lt hy]
      have htop : (BitVec.ofNat 64 (x + y * 4294967296) ^^^ BitVec.ofNat 64 (c.toNat + d.toNat * 4294967296)).toNat =
          (x ^^^ c.toNat) + (y ^^^ d.toNat) * 4294967296 := by
        rw [BitVec.toNat_xor, hpx, hpc]
        exact xor_split_64 x y c.toNat d.toNat hx hy hcLt hdLt
      rw [htop, hrx, hry]
      exact encodeLEBytes_8_split _ _ (Nat.xor_lt_two_pow hx hcLt) (Nat.xor_lt_two_pow hy hdLt)

def pack32x4 (a b c d : BitVec 32) : BitVec 64 × BitVec 64 :=
  (BitVec.ofNat 64 (a.toNat + b.toNat * 4294967296),
   BitVec.ofNat 64 (c.toNat + d.toNat * 4294967296))

private theorem fourLaneBytes (op : ShearOp) (a b c d : BitVec 32) (x y z w : Nat)
    (hx : x < 2 ^ 32) (hy : y < 2 ^ 32) (hz : z < 2 ^ 32) (hw : w < 2 ^ 32) :
    let p := BitVec.ofNat 64 (x + y * 4294967296)
    let q := BitVec.ofNat 64 (z + w * 4294967296)
    let t := pack32x4 a b c d
    let lo := match op with | .addEq => wasmAddPair p t.1 | .xorEq => p ^^^ t.1
    let hi := match op with | .addEq => wasmAddPair q t.2 | .xorEq => q ^^^ t.2
    let lane (v : Nat) (r : BitVec 32) :=
      match op with | .addEq => BitVec.ofNat 32 v + r | .xorEq => BitVec.ofNat 32 v ^^^ r
    encodeLEBytes 8 lo.toNat ++ encodeLEBytes 8 hi.toNat =
     (encodeLEBytes 4 (lane x a).toNat ++ encodeLEBytes 4 (lane y b).toNat) ++
     (encodeLEBytes 4 (lane z c).toNat ++ encodeLEBytes 4 (lane w d).toNat) := by
  exact congr (congrArg List.append (wasmV128_pair_op_bytes op a b x y hx hy))
    (wasmV128_pair_op_bytes op c d z w hz hw)

def shearAt (L : MemoryLayout) (op : ShearOp) (c : BitVec 32) (m : Mem) (addr : Nat) : Mem :=
  let cur := wasmMemReadU32 L m addr
  let nxt := match op with | .addEq => cur + c | .xorEq => cur ^^^ c
  wasmMemWriteU32 L m addr nxt

private theorem read128Bytes (L : MemoryLayout) (m : Mem) (hWf : WFLayout L m)
    (addr : Nat) (hBound : addr + 16 ≤ L.stateBytes) :
    let orig := byteList m.state
    let s0 := (orig.drop addr).take 4
    let s1 := (orig.drop (addr + 4)).take 4
    let s2 := (orig.drop (addr + 8)).take 4
    let s3 := (orig.drop (addr + 12)).take 4
  wasmMemReadV128 L m addr =
      (BitVec.ofNat 64 (decodeLEBytes s0 + decodeLEBytes s1 * 4294967296),
       BitVec.ofNat 64 (decodeLEBytes s2 + decodeLEBytes s3 * 4294967296)) := by
  intro orig s0 s1 s2 s3
  have hSz : m.state.size = L.stateBytes := wfLayout_state_size hWf
  have hBl : (byteList m.state).length = L.stateBytes := by rw [byteList_length, hSz]
  have hSpan16 : wasmAddrToSpan L addr 16 = { seg := .state, off := addr, len := 16 } :=
    wasmAddrToSpan_state L addr 16 (by omega)
  have hs0Len : s0.length = 4 := by simp only [s0, List.length_take, List.length_drop, orig, hBl]; omega
  have hs1Len : s1.length = 4 := by simp only [s1, List.length_take, List.length_drop, orig, hBl]; omega
  have hs2Len : s2.length = 4 := by simp only [s2, List.length_take, List.length_drop, orig, hBl]; omega
  have hs3Len : s3.length = 4 := by simp only [s3, List.length_take, List.length_drop, orig, hBl]; omega
  have hS16 : (orig.drop addr).take 16 = (s0 ++ s1) ++ (s2 ++ s3) := by
    apply List.ext_getElem
    · simp only [List.length_take, List.length_drop, List.length_append, hs0Len, hs1Len, hs2Len, hs3Len, orig, hBl]; omega
    · intro k hk1 hk2
      rw [List.getElem_take, List.getElem_drop]
      have hk16 : k < 16 := by simp only [List.length_append, hs0Len, hs1Len, hs2Len, hs3Len] at hk2; omega
      by_cases h1 : k < 8
      · rw [List.getElem_append_left (by simp [List.length_append, hs0Len, hs1Len]; omega)]
        by_cases h0 : k < 4
        · rw [List.getElem_append_left (by omega)]; simp only [s0, List.getElem_take, List.getElem_drop]
        · rw [List.getElem_append_right (by omega)]; simp only [s1, List.getElem_take, List.getElem_drop, hs0Len]; congr 1; omega
      · rw [List.getElem_append_right (by simp [List.length_append, hs0Len, hs1Len]; omega)]
        have hk8 : k - (s0 ++ s1).length = k - 8 := by simp [List.length_append, hs0Len, hs1Len]
        by_cases h2 : k < 12
        · rw [List.getElem_append_left (by simp [List.length_append, hs0Len, hs1Len, hs2Len]; omega)]
          simp only [s2, List.getElem_take, List.getElem_drop, hk8]; congr 1; omega
        · rw [List.getElem_append_right (by simp [List.length_append, hs0Len, hs1Len, hs2Len]; omega)]
          simp only [s3, List.getElem_take, List.getElem_drop, List.length_append, hs0Len, hs1Len, hs2Len]; congr 1; omega
  unfold wasmMemReadV128; rw [hSpan16]
  have hR : m.readSpan { seg := .state, off := addr, len := 16 } = some ((s0 ++ s1) ++ (s2 ++ s3)) := by
    unfold Mem.readSpan; simp only [getSeg, byteList_length, hSz]; rw [ite_eq_left hBound]; exact congrArg some hS16
  rw [hR]; dsimp only
  have hL8 : (s0 ++ s1).length = 8 := by simp [List.length_append, hs0Len, hs1Len]
  rw [List.take_append_of_le_length (by omega), List.take_of_length_le (by omega),
      List.drop_append_of_le_length (by omega), List.drop_of_length_le (by omega), List.nil_append,
      decodeLEBytes_8_split s0 s1 hs0Len hs1Len, decodeLEBytes_8_split s2 s3 hs2Len hs3Len]

private theorem read32Bytes (L : MemoryLayout) (m : Mem) (hWf : WFLayout L m)
    (addr : Nat) (hBound : addr + 4 ≤ L.stateBytes) :
    (wasmMemReadU32 L m addr).toNat = decodeLEBytes (((byteList m.state).drop addr).take 4) := by
  have len : (((byteList m.state).drop addr).take 4).length = 4 := by
    rw [List.length_take,List.length_drop,byteList_length,wfLayout_state_size hWf]
    omega
  have lt := decodeLEBytes_lt (((byteList m.state).drop addr).take 4)
  rw [len] at lt
  unfold wasmMemReadU32
  rw [wasmAddrToSpan_state _ _ _ (by omega)]
  simp only [Mem.readSpan,getSeg,byteList_length,wfLayout_state_size hWf,hBound,↓reduceIte,
    BitVec.toNat_ofNat,Nat.mod_eq_of_lt (show _ < 2^32 from lt)]

theorem wasmMemReadV128_lanes (L : MemoryLayout) (m : Mem) (hWf : WFLayout L m)
    (addr : Nat) (hBound : addr + 16 ≤ L.stateBytes) :
    wasmMemReadV128 L m addr = pack32x4 (wasmMemReadU32 L m addr)
      (wasmMemReadU32 L m (addr+4)) (wasmMemReadU32 L m (addr+8))
      (wasmMemReadU32 L m (addr+12)) := by
  unfold pack32x4
  rw [read128Bytes _ _ hWf _ hBound,read32Bytes _ _ hWf _ (by omega),
    read32Bytes _ _ hWf (addr+4) (by omega),read32Bytes _ _ hWf (addr+8) (by omega),
    read32Bytes _ _ hWf (addr+12) (by omega)]

/-- Four independent right-hand lanes.
    One W3C Wasm 128-bit SIMD operation (`v128.load` → `i32x4.add`/`v128.xor` → `v128.store`)
    at byte address `addr` produces a **BIT-IDENTICAL** `Mem` to four consecutive 32-bit scalar
    `wasmMemReadU32`/`wasmMemWriteU32` updates at `addr, addr+4, addr+8, addr+12`! -/
theorem wasmV128Shear_four (L : MemoryLayout) (m : Mem) (hWf : WFLayout L m)
    (addr : Nat) (hBound : addr + 16 ≤ L.stateBytes) (op : ShearOp) (c0 c1 c2 c3 : BitVec 32) :
    wasmMemWriteV128 L m addr
        (match op with
         | .addEq => (wasmI32x4Add (wasmMemReadV128 L m addr) (pack32x4 c0 c1 c2 c3)).1
         | .xorEq => (wasmMemReadV128 L m addr).1 ^^^ (pack32x4 c0 c1 c2 c3).1)
        (match op with
         | .addEq => (wasmI32x4Add (wasmMemReadV128 L m addr) (pack32x4 c0 c1 c2 c3)).2
         | .xorEq => (wasmMemReadV128 L m addr).2 ^^^ (pack32x4 c0 c1 c2 c3).2) =
    shearAt L op c3 (shearAt L op c2 (shearAt L op c1 (shearAt L op c0 m addr)
      (addr + 4)) (addr + 8)) (addr + 12) := by

  have hSz : m.state.size = L.stateBytes := wfLayout_state_size hWf
  have hBl : (byteList m.state).length = L.stateBytes := by rw [byteList_length, hSz]
  have hSpan16 : wasmAddrToSpan L addr 16 = { seg := .state, off := addr, len := 16 } :=
    wasmAddrToSpan_state L addr 16 (by omega)
  have hSpan0 : wasmAddrToSpan L addr 4 = { seg := .state, off := addr, len := 4 } :=
    wasmAddrToSpan_state L _ 4 (by omega)
  have hSpan1 : wasmAddrToSpan L (addr + 4) 4 = { seg := .state, off := addr + 4, len := 4 } :=
    wasmAddrToSpan_state L _ 4 (by omega)
  have hSpan2 : wasmAddrToSpan L (addr + 8) 4 = { seg := .state, off := addr + 8, len := 4 } :=
    wasmAddrToSpan_state L _ 4 (by omega)
  have hSpan3 : wasmAddrToSpan L (addr + 12) 4 = { seg := .state, off := addr + 12, len := 4 } :=
    wasmAddrToSpan_state L _ 4 (by omega)
  let orig := byteList m.state
  let s0 := (orig.drop addr).take 4
  let s1 := (orig.drop (addr + 4)).take 4
  let s2 := (orig.drop (addr + 8)).take 4
  let s3 := (orig.drop (addr + 12)).take 4
  have hs0Len : s0.length = 4 := by simp only [s0, List.length_take, List.length_drop, orig, hBl]; omega
  have hs1Len : s1.length = 4 := by simp only [s1, List.length_take, List.length_drop, orig, hBl]; omega
  have hs2Len : s2.length = 4 := by simp only [s2, List.length_take, List.length_drop, orig, hBl]; omega
  have hs3Len : s3.length = 4 := by simp only [s3, List.length_take, List.length_drop, orig, hBl]; omega
  have hw0 : decodeLEBytes s0 < 2 ^ 32 := lt_of_lt_of_eq (hs0Len ▸ decodeLEBytes_lt s0) (by decide)
  have hw1 : decodeLEBytes s1 < 2 ^ 32 := lt_of_lt_of_eq (hs1Len ▸ decodeLEBytes_lt s1) (by decide)
  have hw2 : decodeLEBytes s2 < 2 ^ 32 := lt_of_lt_of_eq (hs2Len ▸ decodeLEBytes_lt s2) (by decide)
  have hw3 : decodeLEBytes s3 < 2 ^ 32 := lt_of_lt_of_eq (hs3Len ▸ decodeLEBytes_lt s3) (by decide)
  let v0 := match op with | .addEq => BitVec.ofNat 32 (decodeLEBytes s0) + c0 | .xorEq => BitVec.ofNat 32 (decodeLEBytes s0) ^^^ c0
  let v1 := match op with | .addEq => BitVec.ofNat 32 (decodeLEBytes s1) + c1 | .xorEq => BitVec.ofNat 32 (decodeLEBytes s1) ^^^ c1
  let v2 := match op with | .addEq => BitVec.ofNat 32 (decodeLEBytes s2) + c2 | .xorEq => BitVec.ofNat 32 (decodeLEBytes s2) ^^^ c2
  let v3 := match op with | .addEq => BitVec.ofNat 32 (decodeLEBytes s3) + c3 | .xorEq => BitVec.ofNat 32 (decodeLEBytes s3) ^^^ c3
  have hEncLen : ∀ n, (encodeLEBytes 4 n).length = 4 := fun _ => rfl
  have hLhs :
      wasmMemWriteV128 L m addr
        (match op with
         | .addEq => (wasmI32x4Add (wasmMemReadV128 L m addr) (pack32x4 c0 c1 c2 c3)).1
         | .xorEq => (wasmMemReadV128 L m addr).1 ^^^ (pack32x4 c0 c1 c2 c3).1)
        (match op with
         | .addEq => (wasmI32x4Add (wasmMemReadV128 L m addr) (pack32x4 c0 c1 c2 c3)).2
         | .xorEq => (wasmMemReadV128 L m addr).2 ^^^ (pack32x4 c0 c1 c2 c3).2) =
      setSeg m .state (ofBytesList (spliceSlice orig addr
        (encodeLEBytes 4 v0.toNat ++ encodeLEBytes 4 v1.toNat ++
         encodeLEBytes 4 v2.toNat ++ encodeLEBytes 4 v3.toNat))) := by
    as_aux_lemma =>
    rw [read128Bytes _ _ hWf addr hBound]
    unfold wasmMemWriteV128; rw [hSpan16]
    have he := fourLaneBytes op c0 c1 c2 c3 _ _ _ _ hw0 hw1 hw2 hw3
    dsimp only at he
    dsimp only [wasmI32x4Add]
    rw [he, ← List.append_assoc]
    unfold Mem.writeSpan
    simp only [getSeg, byteList_length, hSz, List.length_append, hEncLen]
    rw [ite_eq_left (by simp; omega)]

  refine hLhs.trans ?_
  clear hLhs
  as_aux_lemma =>
  let m1 := setSeg m .state (ofBytesList (spliceSlice orig addr (encodeLEBytes 4 v0.toNat)))
  have hW0 : m.writeSpan { seg := .state, off := addr, len := 4 } (encodeLEBytes 4 v0.toNat) = some m1 := by
    unfold Mem.writeSpan; simp only [getSeg, byteList_length, hSz, hEncLen]; rw [ite_eq_left (by simp; omega)]
  have hStep0 : shearAt L op c0 m addr = m1 := by

    dsimp only [shearAt, wasmMemReadU32, wasmMemWriteU32]; rw [hSpan0]
    have hR0 : m.readSpan { seg := .state, off := addr, len := 4 } = some s0 := by
      unfold Mem.readSpan; simp only [getSeg, byteList_length, hSz]; rw [ite_eq_left (by omega)]
    rw [hR0]; dsimp only; rw [hW0]
  have hR1 : m1.readSpan { seg := .state, off := addr + 4, len := 4 } = some s1 := by
    rw [readSpan_writeSpan_disjoint hW0 (by unfold ByteSpan.disjoint; simp)]
    unfold Mem.readSpan; simp only [getSeg, byteList_length, hSz]; rw [ite_eq_left (by omega)]
  have hSz1 : m1.state.size = L.stateBytes := by
    exact wfLayout_state_size (writeSpan_preserves_WFLayout hWf hW0)
  let m2 := setSeg m1 .state (ofBytesList (spliceSlice (byteList m1.state) (addr + 4) (encodeLEBytes 4 v1.toNat)))
  have hW1 : m1.writeSpan { seg := .state, off := addr + 4, len := 4 } (encodeLEBytes 4 v1.toNat) = some m2 := by
    unfold Mem.writeSpan; simp only [getSeg, byteList_length, hSz1, hEncLen]; rw [ite_eq_left (by simp; omega)]
  have hR2 : m2.readSpan { seg := .state, off := addr + 8, len := 4 } = some s2 := by
    rw [readSpan_writeSpan_disjoint hW1 (by unfold ByteSpan.disjoint; simp),
        readSpan_writeSpan_disjoint hW0 (by unfold ByteSpan.disjoint; simp)]
    unfold Mem.readSpan; simp only [getSeg, byteList_length, hSz]; rw [ite_eq_left (by omega)]
  have hSz2 : m2.state.size = L.stateBytes := by
    exact wfLayout_state_size (writeSpan_preserves_WFLayout (writeSpan_preserves_WFLayout hWf hW0) hW1)
  let m3 := setSeg m2 .state (ofBytesList (spliceSlice (byteList m2.state) (addr + 8) (encodeLEBytes 4 v2.toNat)))
  have hW2 : m2.writeSpan { seg := .state, off := addr + 8, len := 4 } (encodeLEBytes 4 v2.toNat) = some m3 := by
    unfold Mem.writeSpan; simp only [getSeg, byteList_length, hSz2, hEncLen]; rw [ite_eq_left (by simp; omega)]
  have hR3 : m3.readSpan { seg := .state, off := addr + 12, len := 4 } = some s3 := by
    rw [readSpan_writeSpan_disjoint hW2 (by unfold ByteSpan.disjoint; simp),
        readSpan_writeSpan_disjoint hW1 (by unfold ByteSpan.disjoint; simp),
        readSpan_writeSpan_disjoint hW0 (by unfold ByteSpan.disjoint; simp)]
    unfold Mem.readSpan; simp only [getSeg, byteList_length, hSz]; rw [ite_eq_left (by omega)]
  have hSz3 : m3.state.size = L.stateBytes := by
    exact wfLayout_state_size (writeSpan_preserves_WFLayout (writeSpan_preserves_WFLayout (writeSpan_preserves_WFLayout hWf hW0) hW1) hW2)
  rw [hStep0]
  as_aux_lemma =>
  have hStep1 : shearAt L op c1 m1 (addr + 4) = m2 := by

    dsimp only [shearAt, wasmMemReadU32, wasmMemWriteU32]; rw [hSpan1, hR1]; dsimp only; rw [hW1]
  have hStep2 : shearAt L op c2 m2 (addr + 8) = m3 := by

    dsimp only [shearAt, wasmMemReadU32, wasmMemWriteU32]; rw [hSpan2, hR2]; dsimp only; rw [hW2]
  rw [hStep1, hStep2]
  dsimp only [shearAt, wasmMemReadU32, wasmMemWriteU32]
  rw [hSpan3, hR3]
  unfold Mem.writeSpan
  simp only [getSeg, byteList_length, hSz3, hEncLen]
  rw [ite_eq_left (by simp; omega)]
  simp only [m3, m2, m1, setSeg, byteList_ofBytesList]
  rw [spliceSlice_4_contig orig (encodeLEBytes 4 v0.toNat) (encodeLEBytes 4 v1.toNat) (encodeLEBytes 4 v2.toNat) (encodeLEBytes 4 v3.toNat) addr (by unfold orig; omega) rfl rfl rfl rfl]



private theorem wasmV128Shear_eq_4_scalars (L : MemoryLayout) (m : Mem) (hWf : WFLayout L m)
    (addr : Nat) (hBound : addr + 16 ≤ L.stateBytes) (op : ShearOp) (c : BitVec 32) :
    wasmMemWriteV128 L m addr
        (match op with
         | .addEq => (wasmI32x4Add (wasmMemReadV128 L m addr) (wasmI32x4Splat c)).1
         | .xorEq => (wasmMemReadV128 L m addr).1 ^^^ (wasmI32x4Splat c).1)
        (match op with
         | .addEq => (wasmI32x4Add (wasmMemReadV128 L m addr) (wasmI32x4Splat c)).2
         | .xorEq => (wasmMemReadV128 L m addr).2 ^^^ (wasmI32x4Splat c).2) =
    shearAt L op c (shearAt L op c (shearAt L op c (shearAt L op c m addr)
      (addr + 4)) (addr + 8)) (addr + 12) := by

  exact wasmV128Shear_four L m hWf addr hBound op c c c c

theorem wasmMemWriteU32_preserves_WF (L : MemoryLayout) (m : Mem) (hWf : WFLayout L m)
    (addr : Nat) (v : BitVec 32) : WFLayout L (wasmMemWriteU32 L m addr v) := by
  unfold wasmMemWriteU32
  cases h : m.writeSpan (wasmAddrToSpan L addr 4) (encodeLEBytes 4 v.toNat) with
  | none => exact hWf
  | some m' => exact writeSpan_preserves_WFLayout hWf h

private theorem wasmMemWriteV128_preserves_WF (L : MemoryLayout) (m : Mem) (hWf : WFLayout L m)
    (addr : Nat) (lo hi : BitVec 64) : WFLayout L (wasmMemWriteV128 L m addr lo hi) := by
  unfold wasmMemWriteV128
  dsimp only
  cases h : m.writeSpan (wasmAddrToSpan L addr 16) (encodeLEBytes 8 lo.toNat ++ encodeLEBytes 8 hi.toNat) with
  | none => exact hWf
  | some m' => exact writeSpan_preserves_WFLayout hWf h

/-! ### Micro Step Lemmas for `evalWasmSeqWith` (Avoids Expanding 60-Way `evalWasmInstrWith` Match!) -/

theorem evalWasmSeq_nil (L : MemoryLayout) (sub loopF : List WasmInstrV2 → WasmStateV2 → WasmStateV2) (st : WasmStateV2) :
    evalWasmSeqWith L sub loopF [] st = st := rfl

theorem evalWasmSeq_cons_normal (L : MemoryLayout) (sub loopF : List WasmInstrV2 → WasmStateV2 → WasmStateV2)
    (i : WasmInstrV2) (tl : List WasmInstrV2) (st : WasmStateV2) (hc : st.ctrl = .normal) :
    evalWasmSeqWith L sub loopF (i :: tl) st =
    evalWasmSeqWith L sub loopF tl (evalWasmInstrWith L sub loopF st i) := by
  simp only [evalWasmSeqWith, hc, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte]

theorem evalWasmInstr_localGet (L : MemoryLayout) (sub loopF) (stk locs : List WasmValV2) (m : Mem) (i : Nat) :
    evalWasmInstrWith L sub loopF { stack := stk, locals := locs, mem := m, ctrl := .normal } (.localGet i) =
    { stack := locs.getD i (.i32 0#32) :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_localSet (L : MemoryLayout) (sub loopF) (v : WasmValV2) (stk locs : List WasmValV2) (m : Mem) (i : Nat) :
    evalWasmInstrWith L sub loopF { stack := v :: stk, locals := locs, mem := m, ctrl := .normal } (.localSet i) =
    { stack := stk, locals := listSetAt locs i v, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_localTee (L : MemoryLayout) (sub loopF) (v : WasmValV2) (stk locs : List WasmValV2) (m : Mem) (i : Nat) :
    evalWasmInstrWith L sub loopF { stack := v :: stk, locals := locs, mem := m, ctrl := .normal } (.localTee i) =
    { stack := v :: stk, locals := listSetAt locs i v, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_i32Const (L : MemoryLayout) (sub loopF) (stk locs : List WasmValV2) (m : Mem) (v : Int) :
    evalWasmInstrWith L sub loopF { stack := stk, locals := locs, mem := m, ctrl := .normal } (.i32Const v) =
    { stack := .i32 (BitVec.ofInt 32 v) :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_i32Load (L : MemoryLayout) (sub loopF) (a : BitVec 32) (stk locs : List WasmValV2) (m : Mem) (al o : Nat) :
    evalWasmInstrWith L sub loopF { stack := .i32 a :: stk, locals := locs, mem := m, ctrl := .normal } (.i32Load al o) =
    { stack := .i32 (wasmMemReadU32 L m (a.toNat + o)) :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_i32Store (L : MemoryLayout) (sub loopF) (v a : BitVec 32) (stk locs : List WasmValV2) (m : Mem) (al o : Nat) :
    evalWasmInstrWith L sub loopF { stack := .i32 v :: .i32 a :: stk, locals := locs, mem := m, ctrl := .normal } (.i32Store al o) =
    { stack := stk, locals := locs, mem := wasmMemWriteU32 L m (a.toNat + o) v, ctrl := .normal } := rfl

theorem evalWasmInstr_i32Add (L : MemoryLayout) (sub loopF) (b a : BitVec 32) (stk locs : List WasmValV2) (m : Mem) :
    evalWasmInstrWith L sub loopF { stack := .i32 b :: .i32 a :: stk, locals := locs, mem := m, ctrl := .normal } .i32Add =
    { stack := .i32 (a + b) :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_i32Xor (L : MemoryLayout) (sub loopF) (b a : BitVec 32) (stk locs : List WasmValV2) (m : Mem) :
    evalWasmInstrWith L sub loopF { stack := .i32 b :: .i32 a :: stk, locals := locs, mem := m, ctrl := .normal } .i32Xor =
    { stack := .i32 (a ^^^ b) :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_i32LtU (L : MemoryLayout) (sub loopF) (b a : BitVec 32) (stk locs : List WasmValV2) (m : Mem) :
    evalWasmInstrWith L sub loopF { stack := .i32 b :: .i32 a :: stk, locals := locs, mem := m, ctrl := .normal } .i32LtU =
    { stack := .i32 (if a.toNat < b.toNat then 1#32 else 0#32) :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_brIf (L : MemoryLayout) (sub loopF) (c : BitVec 32) (stk locs : List WasmValV2) (m : Mem) (l : Nat) :
    evalWasmInstrWith L sub loopF { stack := .i32 c :: stk, locals := locs, mem := m, ctrl := .normal } (.brIf l) =
    (if c != 0#32 then { stack := stk, locals := locs, mem := m, ctrl := .branch l }
     else { stack := stk, locals := locs, mem := m, ctrl := .normal }) := rfl

theorem evalWasmInstr_i32x4Splat (L : MemoryLayout) (sub loopF) (v : BitVec 32) (stk locs : List WasmValV2) (m : Mem) :
    evalWasmInstrWith L sub loopF { stack := .i32 v :: stk, locals := locs, mem := m, ctrl := .normal } .i32x4Splat =
    { stack := .v128 (wasmI32x4Splat v).1 (wasmI32x4Splat v).2 :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_v128Load (L : MemoryLayout) (sub loopF) (a : BitVec 32) (stk locs : List WasmValV2) (m : Mem) (al o : Nat) :
    evalWasmInstrWith L sub loopF { stack := .i32 a :: stk, locals := locs, mem := m, ctrl := .normal } (.v128Load al o) =
    { stack := .v128 (wasmMemReadV128 L m (a.toNat + o)).1 (wasmMemReadV128 L m (a.toNat + o)).2 :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_v128Store (L : MemoryLayout) (sub loopF) (lo hi : BitVec 64) (a : BitVec 32) (stk locs : List WasmValV2) (m : Mem) (al o : Nat) :
    evalWasmInstrWith L sub loopF { stack := .v128 lo hi :: .i32 a :: stk, locals := locs, mem := m, ctrl := .normal } (.v128Store al o) =
    { stack := stk, locals := locs, mem := wasmMemWriteV128 L m (a.toNat + o) lo hi, ctrl := .normal } := rfl

theorem evalWasmInstr_i32x4Add (L : MemoryLayout) (sub loopF) (bl bh al ah : BitVec 64) (stk locs : List WasmValV2) (m : Mem) :
    evalWasmInstrWith L sub loopF { stack := .v128 bl bh :: .v128 al ah :: stk, locals := locs, mem := m, ctrl := .normal } .i32x4Add =
    { stack := .v128 (wasmI32x4Add (al, ah) (bl, bh)).1 (wasmI32x4Add (al, ah) (bl, bh)).2 :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_v128Xor (L : MemoryLayout) (sub loopF) (bl bh al ah : BitVec 64) (stk locs : List WasmValV2) (m : Mem) :
    evalWasmInstrWith L sub loopF { stack := .v128 bl bh :: .v128 al ah :: stk, locals := locs, mem := m, ctrl := .normal } .v128Xor =
    { stack := .v128 (al ^^^ bl) (ah ^^^ bh) :: stk, locals := locs, mem := m, ctrl := .normal } := rfl

theorem evalWasmInstr_loop (L : MemoryLayout) (sub loopF) (st : WasmStateV2) (body : List WasmInstrV2) :
    evalWasmInstrWith L sub loopF st (.loop body) = loopF body st := rfl

private def wasmStepScalar (L : MemoryLayout) (baseOff : Nat) (op : ShearOp) (rhsC : Int) (cm : Mem) (i : Nat) : Mem :=
  shearAt L op (BitVec.ofInt 32 rhsC) cm (baseOff + i * 4)

private theorem evalWasmTailLoop_eq (L : MemoryLayout) (baseOff card : Nat)
    (op : ShearOp) (rhsC : Int)
    (hSmall : baseOff + card * 4 < 2 ^ 30)
    (budget depth : Nat) (hDep : 2 ≤ depth) :
    let tailBody : List WasmInstrV2 :=
      [.localGet 1, .localGet 1, .i32Load 2 0,
       .i32Const (BitVec.ofInt 32 rhsC).toInt, wasmShearScalOp op,
       .i32Store 2 0, .localGet 1, .i32Const 4, .i32Add, .localTee 1,
       .i32Const (Int.ofNat (baseOff + card * 4)), .i32LtU, .brIf 0]
    ∀ (rem b start : Nat) (s0 : WasmStateV2),
      rem ≤ b → start + rem = card → 1 ≤ rem →
      s0.ctrl = .normal → s0.stack = [] → 3 ≤ s0.locals.length →
      s0.locals.getD 1 (.i32 0#32) = .i32 (BitVec.ofNat 32 (baseOff + start * 4)) →
      WFLayout L s0.mem →
      let sf := evalWasmLoopFuel L (evalWasmFuel L budget (depth - 1)) b tailBody s0
      sf.ctrl = .normal ∧ sf.stack = [] ∧ sf.locals.length = s0.locals.length ∧
      WFLayout L sf.mem ∧
      sf.mem = (List.range rem).foldl (fun cm k => wasmStepScalar L baseOff op rhsC cm (start + k)) s0.mem := by
  intro tailBody rem
  induction rem with
  | zero => intro _ _ _ _ _ h1; omega
  | succ r' ih =>
      intro b start s0 hrb hsum _ hC hS hL hPtr hWfS
      cases b with
      | zero => omega
      | succ b' =>
          have hd1 : ∃ d', depth - 1 = d' + 1 := ⟨depth - 2, by omega⟩
          rcases hd1 with ⟨d', hdEq⟩
          have hAddrNat : (BitVec.ofNat 32 (baseOff + start * 4)).toNat = baseOff + start * 4 := by
            simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
          have hNextNat : (BitVec.ofNat 32 (baseOff + start * 4) + BitVec.ofInt 32 4).toNat =
              baseOff + (start + 1) * 4 := by
            have h4 : (BitVec.ofInt 32 4).toNat = 4 := rfl
            simp only [BitVec.toNat_add, hAddrNat, h4]
            rw [Nat.mod_eq_of_lt (by omega)]; omega
          have hEndNat : (BitVec.ofInt 32 (Int.ofNat (baseOff + card * 4))).toNat = baseOff + card * 4 := by
            simp only [BitVec.toNat_ofInt]
            change ((baseOff + card * 4 : Nat) % (2 ^ 32 : Int)).toNat = baseOff + card * 4
            rw [Int.emod_eq_of_lt (by omega) (by omega)]; rfl
          have hC32 : BitVec.ofInt 32 (BitVec.ofInt 32 rhsC).toInt = BitVec.ofInt 32 rhsC := BitVec.ofInt_toInt
          have hNextEq : BitVec.ofNat 32 (baseOff + start * 4) + BitVec.ofInt 32 4 =
              BitVec.ofNat 32 (baseOff + (start + 1) * 4) := by
            apply BitVec.eq_of_toNat_eq; rw [hNextNat]; simp only [BitVec.toNat_ofNat]; exact (Nat.mod_eq_of_lt (by omega)).symm
          have hNextNat2 : (BitVec.ofNat 32 (baseOff + (start + 1) * 4)).toNat = baseOff + (start + 1) * 4 := by
            simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
          have hStepOnce :
              evalWasmFuel L budget (depth - 1) tailBody s0 =
              { stack := [],
                locals := listSetAt s0.locals 1 (.i32 (BitVec.ofNat 32 (baseOff + (start + 1) * 4))),
                mem := wasmStepScalar L baseOff op rhsC s0.mem start,
                ctrl := if baseOff + (start + 1) * 4 < baseOff + card * 4 then .branch 0 else .normal } := by
            cases s0 with | mk stk locs mem ctrl =>
            simp only at hC hS hPtr; subst hC; subst hS
            rw [hdEq]; unfold evalWasmFuel; dsimp only [tailBody]
            cases op with
            | addEq =>
                simp only [wasmShearScalOp, evalWasmSeq_cons_normal, evalWasmSeq_nil,
                           evalWasmInstr_localGet, evalWasmInstr_i32Load, evalWasmInstr_i32Const,
                           evalWasmInstr_i32Add, evalWasmInstr_i32Store, evalWasmInstr_localTee,
                           evalWasmInstr_i32LtU, evalWasmInstr_brIf,
                           hPtr, hAddrNat, Nat.add_zero, hC32, hNextEq, hEndNat, hNextNat2]
                by_cases hcmp : baseOff + (start + 1) * 4 < baseOff + card * 4
                · simp only [hcmp, ↓reduceIte, show (1#32 != 0#32) = true from rfl]; rfl
                · simp only [hcmp, ↓reduceIte, show (0#32 != 0#32) = false from rfl, Bool.false_eq_true]; rfl
            | xorEq =>
                simp only [wasmShearScalOp, evalWasmSeq_cons_normal, evalWasmSeq_nil,
                           evalWasmInstr_localGet, evalWasmInstr_i32Load, evalWasmInstr_i32Const,
                           evalWasmInstr_i32Add, evalWasmInstr_i32Xor, evalWasmInstr_i32Store, evalWasmInstr_localTee,
                           evalWasmInstr_i32LtU, evalWasmInstr_brIf,
                           hPtr, hAddrNat, Nat.add_zero, hC32, hNextEq, hEndNat, hNextNat2]
                by_cases hcmp : baseOff + (start + 1) * 4 < baseOff + card * 4
                · simp only [hcmp, ↓reduceIte, show (1#32 != 0#32) = true from rfl]; rfl
                · simp only [hcmp, ↓reduceIte, show (0#32 != 0#32) = false from rfl, Bool.false_eq_true]; rfl
          dsimp only [evalWasmLoopFuel]
          rw [hStepOnce]
          have hWf1 : WFLayout L (wasmStepScalar L baseOff op rhsC s0.mem start) :=
            wasmMemWriteU32_preserves_WF L s0.mem hWfS _ _
          cases r' with
          | zero =>
              have hnot : ¬ (baseOff + (start + 1) * 4 < baseOff + card * 4) := by omega
              rw [ite_eq_right hnot]
              simp [listSetAt_length, hWf1, List.range_one]
          | succ r'' =>
              have hlt : baseOff + (start + 1) * 4 < baseOff + card * 4 := by omega
              rw [ite_eq_left hlt]
              dsimp only
              have hrec := ih b' (start + 1)
                { stack := [],
                  locals := listSetAt s0.locals 1 (.i32 (BitVec.ofNat 32 (baseOff + (start + 1) * 4))),
                  mem := wasmStepScalar L baseOff op rhsC s0.mem start, ctrl := .normal }
                (by omega) (by omega) (by omega) rfl rfl (by rw [listSetAt_length]; omega)
                (listSetAt_getD s0.locals 1 _ (.i32 0#32) (by omega)) hWf1
              have hRangeShift :
                  (List.range (r'' + 1 + 1)).foldl (fun cm k => wasmStepScalar L baseOff op rhsC cm (start + k)) s0.mem =
                  (List.range (r'' + 1)).foldl (fun cm k => wasmStepScalar L baseOff op rhsC cm (start + 1 + k))
                    (wasmStepScalar L baseOff op rhsC s0.mem start) := by
                rw [List.range_succ_eq_map, List.foldl_cons, List.foldl_map]
                have h0 : start + 0 = start := Nat.add_zero start
                rw [h0]
                have hf : (fun cm k => wasmStepScalar L baseOff op rhsC cm (start + (k + 1))) =
                    (fun cm k => wasmStepScalar L baseOff op rhsC cm (start + 1 + k)) := by
                  funext cm k; exact congrArg (wasmStepScalar L baseOff op rhsC cm) (by omega)
                rw [hf]
              refine ⟨hrec.1, hrec.2.1, by rw [hrec.2.2.1, listSetAt_length], hrec.2.2.2.1, ?_⟩
              rw [hrec.2.2.2.2, ← hRangeShift]

private theorem evalWasmSimdLoop_eq (L : MemoryLayout) (baseOff card : Nat)
    (op : ShearOp) (rhsC : Int)
    (hBnd : baseOff + card * 4 ≤ L.stateBytes) (hSmall : baseOff + card * 4 < 2 ^ 30)
    (budget depth : Nat) (hDep : 2 ≤ depth) :
    let simdBody : List WasmInstrV2 :=
      [.localGet 1, .localGet 1, .v128Load 4 0,
       .localGet 2, wasmShearSimdOp op,
       .v128Store 4 0, .localGet 1, .i32Const 16, .i32Add, .localTee 1,
       .i32Const (Int.ofNat (baseOff + card / 4 * 16)), .i32LtU, .brIf 0]
    ∀ (rem b chunkStart : Nat) (s0 : WasmStateV2),
      rem ≤ b → chunkStart + rem = card / 4 → 1 ≤ rem →
      s0.ctrl = .normal → s0.stack = [] → 3 ≤ s0.locals.length →
      s0.locals.getD 1 (.i32 0#32) = .i32 (BitVec.ofNat 32 (baseOff + chunkStart * 16)) →
      s0.locals.getD 2 (.i32 0#32) = .v128 (wasmI32x4Splat (BitVec.ofInt 32 rhsC)).1 (wasmI32x4Splat (BitVec.ofInt 32 rhsC)).2 →
      WFLayout L s0.mem →
      let sf := evalWasmLoopFuel L (evalWasmFuel L budget (depth - 1)) b simdBody s0
      sf.ctrl = .normal ∧ sf.stack = [] ∧ sf.locals.length = s0.locals.length ∧
      WFLayout L sf.mem ∧
      sf.mem = (List.range (rem * 4)).foldl (fun cm k => wasmStepScalar L baseOff op rhsC cm (chunkStart * 4 + k)) s0.mem := by
  intro simdBody rem
  induction rem with
  | zero => intro _ _ _ _ _ h1; omega
  | succ r' ih =>
      intro b cs s0 hrb hsum _ hC hS hL hPtr hSplat hWfS
      cases b with
      | zero => omega
      | succ b' =>
          have hd1 : ∃ d', depth - 1 = d' + 1 := ⟨depth - 2, by omega⟩
          rcases hd1 with ⟨d', hdEq⟩
          have hAddrNat : (BitVec.ofNat 32 (baseOff + cs * 16)).toNat = baseOff + cs * 16 := by
            simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
          have hNextNat : (BitVec.ofNat 32 (baseOff + cs * 16) + BitVec.ofInt 32 16).toNat =
              baseOff + (cs + 1) * 16 := by
            have h16 : (BitVec.ofInt 32 16).toNat = 16 := rfl
            simp only [BitVec.toNat_add, hAddrNat, h16]
            rw [Nat.mod_eq_of_lt (by omega)]; omega
          have hEndNat : (BitVec.ofInt 32 (Int.ofNat (baseOff + card / 4 * 16))).toNat =
              baseOff + card / 4 * 16 := by
            simp only [BitVec.toNat_ofInt]
            change ((baseOff + card / 4 * 16 : Nat) % (2 ^ 32 : Int)).toNat = baseOff + card / 4 * 16
            rw [Int.emod_eq_of_lt (by omega) (by omega)]; rfl
          have hNextEq : BitVec.ofNat 32 (baseOff + cs * 16) + BitVec.ofInt 32 16 =
              BitVec.ofNat 32 (baseOff + (cs + 1) * 16) := by
            apply BitVec.eq_of_toNat_eq; rw [hNextNat]; simp only [BitVec.toNat_ofNat]; exact (Nat.mod_eq_of_lt (by omega)).symm
          have hNextNat2 : (BitVec.ofNat 32 (baseOff + (cs + 1) * 16)).toNat = baseOff + (cs + 1) * 16 := by
            simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
          have hV128Step := wasmV128Shear_eq_4_scalars L s0.mem hWfS
            (baseOff + cs * 16) (by omega) op (BitVec.ofInt 32 rhsC)
          let m4 := wasmStepScalar L baseOff op rhsC (wasmStepScalar L baseOff op rhsC
            (wasmStepScalar L baseOff op rhsC (wasmStepScalar L baseOff op rhsC s0.mem (cs * 4))
              (cs * 4 + 1)) (cs * 4 + 2)) (cs * 4 + 3)
          have hMemEq :
              wasmMemWriteV128 L s0.mem (baseOff + cs * 16)
                (match (generalizing := false) op with
                 | .addEq => (wasmI32x4Add (wasmMemReadV128 L s0.mem (baseOff + cs * 16)) (wasmI32x4Splat (BitVec.ofInt 32 rhsC))).1
                 | .xorEq => (wasmMemReadV128 L s0.mem (baseOff + cs * 16)).1 ^^^ (wasmI32x4Splat (BitVec.ofInt 32 rhsC)).1)
                (match (generalizing := false) op with
                 | .addEq => (wasmI32x4Add (wasmMemReadV128 L s0.mem (baseOff + cs * 16)) (wasmI32x4Splat (BitVec.ofInt 32 rhsC))).2
                 | .xorEq => (wasmMemReadV128 L s0.mem (baseOff + cs * 16)).2 ^^^ (wasmI32x4Splat (BitVec.ofInt 32 rhsC)).2) = m4 := by
            rw [hV128Step]
            dsimp only [m4, wasmStepScalar]
            rw [show baseOff + cs * 16 = baseOff + cs * 4 * 4 by omega,
                show baseOff + cs * 4 * 4 + 4 = baseOff + (cs * 4 + 1) * 4 by omega,
                show baseOff + cs * 4 * 4 + 8 = baseOff + (cs * 4 + 2) * 4 by omega,
                show baseOff + cs * 4 * 4 + 12 = baseOff + (cs * 4 + 3) * 4 by omega]

          have hStepOnce :
              evalWasmFuel L budget (depth - 1) simdBody s0 =
              { stack := [],
                locals := listSetAt s0.locals 1 (.i32 (BitVec.ofNat 32 (baseOff + (cs + 1) * 16))),
                mem := m4,
                ctrl := if baseOff + (cs + 1) * 16 < baseOff + card / 4 * 16 then .branch 0 else .normal } := by
            cases s0 with | mk stk locs mem ctrl =>
            simp only at hC hS hPtr hSplat hMemEq; subst hC; subst hS
            rw [hdEq]; unfold evalWasmFuel; dsimp only [simdBody]
            cases op with
            | addEq =>
                simp only [wasmShearSimdOp, evalWasmSeq_cons_normal, evalWasmSeq_nil,
                           evalWasmInstr_localGet, evalWasmInstr_v128Load, evalWasmInstr_i32x4Add,
                           evalWasmInstr_v128Store, evalWasmInstr_i32Const, evalWasmInstr_i32Add,
                           evalWasmInstr_localTee, evalWasmInstr_i32LtU, evalWasmInstr_brIf,
                           hPtr, hSplat, hAddrNat, Nat.add_zero, hNextEq, hEndNat, hNextNat2]
                dsimp only at hMemEq; rw [hMemEq]
                by_cases hcmp : baseOff + (cs + 1) * 16 < baseOff + card / 4 * 16
                · simp only [hcmp, ↓reduceIte, show (1#32 != 0#32) = true from rfl]
                · simp only [hcmp, ↓reduceIte, show (0#32 != 0#32) = false from rfl, Bool.false_eq_true]
            | xorEq =>
                simp only [wasmShearSimdOp, evalWasmSeq_cons_normal, evalWasmSeq_nil,
                           evalWasmInstr_localGet, evalWasmInstr_v128Load, evalWasmInstr_v128Xor,
                           evalWasmInstr_v128Store, evalWasmInstr_i32Const, evalWasmInstr_i32Add,
                           evalWasmInstr_localTee, evalWasmInstr_i32LtU, evalWasmInstr_brIf,
                           hPtr, hSplat, hAddrNat, Nat.add_zero, hNextEq, hEndNat, hNextNat2]
                dsimp only at hMemEq; rw [hMemEq]
                by_cases hcmp : baseOff + (cs + 1) * 16 < baseOff + card / 4 * 16
                · simp only [hcmp, ↓reduceIte, show (1#32 != 0#32) = true from rfl]
                · simp only [hcmp, ↓reduceIte, show (0#32 != 0#32) = false from rfl, Bool.false_eq_true]
          dsimp only [evalWasmLoopFuel]
          rw [hStepOnce]
          have hWf1 : WFLayout L m4 :=
            wasmMemWriteU32_preserves_WF _ _ (wasmMemWriteU32_preserves_WF _ _
              (wasmMemWriteU32_preserves_WF _ _ (wasmMemWriteU32_preserves_WF _ _ hWfS _ _) _ _) _ _) _ _
          cases r' with
          | zero =>
              have hnot : ¬ (baseOff + (cs + 1) * 16 < baseOff + card / 4 * 16) := by omega
              rw [ite_eq_right hnot]
              simp [listSetAt_length, hWf1, m4, List.range_succ]
          | succ r'' =>
              have hlt : baseOff + (cs + 1) * 16 < baseOff + card / 4 * 16 := by omega
              rw [ite_eq_left hlt]
              dsimp only
              have hrec := ih b' (cs + 1)
                { stack := [],
                  locals := listSetAt s0.locals 1 (.i32 (BitVec.ofNat 32 (baseOff + (cs + 1) * 16))),
                  mem := m4, ctrl := .normal }
                (by omega) (by omega) (by omega) rfl rfl (by rw [listSetAt_length]; omega)
                (listSetAt_getD s0.locals 1 _ (.i32 0#32) (by omega))
                (by dsimp only; rw [listSetAt_getD_ne s0.locals 1 2 _ (.i32 0#32) (by decide)]; exact hSplat) hWf1
              have hRange4 :
                  (List.range ((r'' + 1 + 1) * 4)).foldl (fun cm k => wasmStepScalar L baseOff op rhsC cm (cs * 4 + k)) s0.mem =
                  (List.range ((r'' + 1) * 4)).foldl (fun cm k => wasmStepScalar L baseOff op rhsC cm ((cs + 1) * 4 + k)) m4 := by
                have hsplit : (r'' + 1 + 1) * 4 = 4 + (r'' + 1) * 4 := by omega
                rw [hsplit, List.range_add, List.foldl_append, List.foldl_map]
                have hHead : (List.range 4).foldl (fun cm k => wasmStepScalar L baseOff op rhsC cm (cs * 4 + k)) s0.mem = m4 := by
                  simp [List.range_succ, m4]
                rw [hHead]
                have hf : (fun cm k => wasmStepScalar L baseOff op rhsC cm (cs * 4 + (4 + k))) =
                    (fun cm k => wasmStepScalar L baseOff op rhsC cm ((cs + 1) * 4 + k)) := by
                  funext cm k; exact congrArg (wasmStepScalar L baseOff op rhsC cm) (by omega)
                rw [hf]
              refine ⟨hrec.1, hrec.2.1, by rw [hrec.2.2.1, listSetAt_length], hrec.2.2.2.1, ?_⟩
              rw [hrec.2.2.2.2, ← hRange4]

/-- Executing `emitWasmShearI32SimdAndTail` on our genuine Wasm stack machine produces a
    **BIT-IDENTICAL** `Mem` to `List.range card |>.foldl` of `evalShearOp` (for ANY `card ≤ 4096`,
    including non-multiples of 4 where BOTH the `v128` SIMD loop AND scalar tail run!). -/
theorem evalWasmShearSimdAndTail_eq (types : List TypeDecl) (lay : SoaLayout)
    (col : SoaColumn) (pfx : String) (ty : DeclTy) (op : ShearOp) (rhsC : Int)
    (hFind : lay.findCol pfx = some col)
    (hSeg : col.seg = .state)
    (hTy : ty = .i32 ∨ ty = .u32)
    (hEb : col.elemBytes = 4)
    (card : Nat) (hCard : card ≤ 4096)
    (hBnd : col.off + card * 4 ≤ lay.memLayout.stateBytes)
    (hSmall : col.off + card * 4 < 2 ^ 30)
    (st : WasmStateV2) (hWf : WFLayout lay.memLayout st.mem)
    (hCtrl : st.ctrl = .normal) (hLocs : 3 ≤ st.locals.length) (hStk : st.stack = [])
    (budget depth : Nat) (hBud : card + 1 ≤ budget) (hDep : 2 ≤ depth) :
    let st' := evalWasmFuel lay.memLayout budget depth
      (emitWasmShearI32SimdAndTail col.off card op rhsC) st
    st'.ctrl = .normal ∧ st'.stack = [] ∧ st'.locals.length = st.locals.length ∧
    WFLayout lay.memLayout st'.mem ∧
    st'.mem = (List.range card).foldl (fun cm i =>
      writeSoaVal 16 types lay cm pfx ty i
        (evalShearOp op ty (readSoaVal 16 types lay cm pfx ty i) (.intV (maskDeclInt ty rhsC)))) st.mem := by
  have hScalarToSoa : ∀ (start n : Nat) (mm : Mem),
      WFLayout lay.memLayout mm → start + n ≤ card →
      (List.range n).foldl (fun cm k => wasmStepScalar lay.memLayout col.off op rhsC cm (start + k)) mm =
      (List.range n).foldl (fun cm k =>
        writeSoaVal 16 types lay cm pfx ty (start + k)
          (evalShearOp op ty (readSoaVal 16 types lay cm pfx ty (start + k)) (.intV (maskDeclInt ty rhsC)))) mm := by
    intro start n
    induction n with
    | zero => intro mm _ _; rfl
    | succ n' ih =>
        intro mm hWfM hle
        rw [List.range_succ, List.foldl_append, List.foldl_append]
        simp only [List.foldl_cons, List.foldl_nil]
        have hrec := ih mm hWfM (by omega)
        have hWfRec : WFLayout lay.memLayout ((List.range n').foldl (fun cm k => wasmStepScalar lay.memLayout col.off op rhsC cm (start + k)) mm) := by
          have hP : ∀ (xs : List Nat) (m0 : Mem), WFLayout lay.memLayout m0 →
              WFLayout lay.memLayout (xs.foldl (fun cm k => wasmStepScalar lay.memLayout col.off op rhsC cm (start + k)) m0) := by
            intro xs; induction xs with
            | nil => intro m0 hm0; exact hm0
            | cons x tl ihx => intro m0 hm0; exact ihx _ (wasmMemWriteU32_preserves_WF _ _ hm0 _ _)
          exact hP _ mm hWfM
        rw [← hrec]
        exact wasmShearSingle_eq_soa types lay col pfx ty op rhsC hFind hSeg hTy hEb _ hWfRec (start + n') (by omega)
  have hd1 : ∃ d', depth = d' + 1 := ⟨depth - 1, by omega⟩
  rcases hd1 with ⟨d', hdEq⟩
  dsimp only [emitWasmShearI32SimdAndTail]
  rw [hdEq, evalWasmFuel, evalWasmSeq_append]
  have hPhaseA :
      let stA := evalWasmSeqWith lay.memLayout (evalWasmFuel lay.memLayout budget d')
        (evalWasmLoopFuel lay.memLayout (evalWasmFuel lay.memLayout budget d') budget)
        (if (card / 4 == 0) = true then []
         else [.i32Const (BitVec.ofInt 32 rhsC).toInt, .i32x4Splat, .localSet 2,
               .i32Const (Int.ofNat col.off), .localSet 1,
               .loop [.localGet 1, .localGet 1, .v128Load 4 0, .localGet 2,
                      wasmShearSimdOp op,
                      .v128Store 4 0, .localGet 1, .i32Const 16, .i32Add, .localTee 1,
                      .i32Const (Int.ofNat (col.off + card / 4 * 16)), .i32LtU, .brIf 0]]) st
      stA.ctrl = .normal ∧ stA.stack = [] ∧ stA.locals.length = st.locals.length ∧
      WFLayout lay.memLayout stA.mem ∧
      stA.mem = (List.range (card / 4 * 4)).foldl (fun cm k => wasmStepScalar lay.memLayout col.off op rhsC cm k) st.mem := by
    by_cases hq : card / 4 = 0
    · simp [hq, evalWasmSeqWith, hCtrl, hStk, hWf]
    · have hqF : (card / 4 == 0) = false := by simp [hq]
      rw [ite_eq_right (by simp [hqF])]
      have hC32 : BitVec.ofInt 32 (BitVec.ofInt 32 rhsC).toInt = BitVec.ofInt 32 rhsC := BitVec.ofInt_toInt
      have hOff32 : BitVec.ofInt 32 (Int.ofNat col.off) = BitVec.ofNat 32 col.off := by
        apply BitVec.eq_of_toNat_eq; simp only [BitVec.toNat_ofInt, BitVec.toNat_ofNat]
        change ((col.off : Int) % (2 ^ 32 : Int)).toNat = col.off % 2 ^ 32
        rw [Int.emod_eq_of_lt (by omega) (by omega), Nat.mod_eq_of_lt (by omega)]; rfl
      cases st with | mk stk locs mem ctrl =>
      simp only at hCtrl hStk hLocs hWf; subst hCtrl; subst hStk
      simp only [evalWasmSeq_cons_normal, evalWasmSeq_nil,
                 evalWasmInstr_i32Const, evalWasmInstr_i32x4Splat, evalWasmInstr_localSet,
                 evalWasmInstr_loop, hC32, hOff32]
      let splatVal : WasmValV2 :=
        .v128 (wasmI32x4Splat (BitVec.ofInt 32 rhsC)).1 (wasmI32x4Splat (BitVec.ofInt 32 rhsC)).2
      let sMid : WasmStateV2 :=
        { stack := [],
          locals := listSetAt (listSetAt locs 2 splatVal) 1 (.i32 (BitVec.ofNat 32 col.off)),
          mem := mem, ctrl := .normal }
      have hL1 : 1 < (listSetAt locs 2 splatVal).length := by rw [listSetAt_length]; omega
      have hL2 : 2 < locs.length := by omega
      have hPtrMid : sMid.locals.getD 1 (.i32 0#32) = .i32 (BitVec.ofNat 32 (col.off + 0 * 16)) := by
        simpa [sMid] using listSetAt_getD (listSetAt locs 2 splatVal) 1 (.i32 (BitVec.ofNat 32 col.off)) (.i32 0#32) hL1
      have hSplMid : sMid.locals.getD 2 (.i32 0#32) = splatVal := by
        simpa [sMid] using (listSetAt_getD_ne (listSetAt locs 2 splatVal) 1 2 (.i32 (BitVec.ofNat 32 col.off)) (.i32 0#32) (by decide)).trans
          (listSetAt_getD locs 2 splatVal (.i32 0#32) hL2)
      have hSL := evalWasmSimdLoop_eq lay.memLayout col.off card op rhsC hBnd hSmall budget depth hDep
        (card / 4) budget 0 sMid (by omega) (by omega) (by omega) rfl rfl
        (by simp [sMid, listSetAt_length]; omega) hPtrMid hSplMid hWf
      have hdSub : depth - 1 = d' := by omega
      rw [hdSub] at hSL
      refine ⟨hSL.1, hSL.2.1, by rw [hSL.2.2.1]; simp [sMid, listSetAt_length], hSL.2.2.2.1, ?_⟩
      simpa using hSL.2.2.2.2
  rcases hPhaseA with ⟨hAC, hAS, hAL, hAWf, hAMem⟩
  let stA : WasmStateV2 := evalWasmSeqWith lay.memLayout (evalWasmFuel lay.memLayout budget d')
    (evalWasmLoopFuel lay.memLayout (evalWasmFuel lay.memLayout budget d') budget)
    (if (card / 4 == 0) = true then []
     else [.i32Const (BitVec.ofInt 32 rhsC).toInt, .i32x4Splat, .localSet 2,
           .i32Const (Int.ofNat col.off), .localSet 1,
           .loop [.localGet 1, .localGet 1, .v128Load 4 0, .localGet 2,
                  wasmShearSimdOp op,
                  .v128Store 4 0, .localGet 1, .i32Const 16, .i32Add, .localTee 1,
                  .i32Const (Int.ofNat (col.off + card / 4 * 16)), .i32LtU, .brIf 0]]) st
  by_cases hrem : col.off + card / 4 * 16 = col.off + card * 4
  · rw [ite_eq_left (by simp [hrem])]
    have hCardEq : card / 4 * 4 = card := by omega
    refine ⟨hAC, hAS, hAL, hAWf, ?_⟩
    change stA.mem = _
    rw [hAMem, hCardEq]
    have hS := hScalarToSoa 0 card st.mem hWf (by omega)
    simpa using hS
  · rw [ite_eq_right (by simp only [beq_iff_eq]; exact hrem)]
    have hOffVec : BitVec.ofInt 32 (Int.ofNat (col.off + card / 4 * 16)) =
        BitVec.ofNat 32 (col.off + card / 4 * 4 * 4) := by
      apply BitVec.eq_of_toNat_eq; simp only [BitVec.toNat_ofInt, BitVec.toNat_ofNat]
      change (((col.off + card / 4 * 16 : Nat) : Int) % (2 ^ 32 : Int)).toNat = (col.off + card / 4 * 4 * 4) % 2 ^ 32
      rw [Int.emod_eq_of_lt (by omega) (by omega), Nat.mod_eq_of_lt (by omega)]
      show col.off + card / 4 * 16 = col.off + card / 4 * 4 * 4; omega
    have hStAForm : stA = { stack := [], locals := stA.locals, mem := stA.mem, ctrl := .normal } := by
      exact (show ∀ s : WasmStateV2, s.ctrl = .normal → s.stack = [] →
          s = { stack := [], locals := s.locals, mem := s.mem, ctrl := .normal } from
          by rintro ⟨stk, locs, mem, ctrl⟩ hc hs; dsimp at *; subst ctrl; subst stk; rfl) stA hAC hAS
    change stA.locals.length = st.locals.length at hAL

    let sf : WasmStateV2 := evalWasmSeqWith lay.memLayout (evalWasmFuel lay.memLayout budget d')
      (evalWasmLoopFuel lay.memLayout (evalWasmFuel lay.memLayout budget d') budget)
      [.i32Const (Int.ofNat (col.off + card / 4 * 16)), .localSet 1,
       .loop [.localGet 1, .localGet 1, .i32Load 2 0, .i32Const (BitVec.ofInt 32 rhsC).toInt,
              wasmShearScalOp op, .i32Store 2 0,
              .localGet 1, .i32Const 4, .i32Add, .localTee 1, .i32Const (Int.ofNat (col.off + card * 4)), .i32LtU, .brIf 0]] stA
    change sf.ctrl = .normal ∧ sf.stack = [] ∧ sf.locals.length = st.locals.length ∧
      WFLayout lay.memLayout sf.mem ∧
      sf.mem = (List.range card).foldl (fun cm i =>
        writeSoaVal 16 types lay cm pfx ty i
          (evalShearOp op ty (readSoaVal 16 types lay cm pfx ty i) (.intV (maskDeclInt ty rhsC)))) st.mem
    have hSfEq : sf = evalWasmLoopFuel lay.memLayout (evalWasmFuel lay.memLayout budget d') budget
        [.localGet 1, .localGet 1, .i32Load 2 0, .i32Const (BitVec.ofInt 32 rhsC).toInt,
         wasmShearScalOp op, .i32Store 2 0,
         .localGet 1, .i32Const 4, .i32Add, .localTee 1, .i32Const (Int.ofNat (col.off + card * 4)), .i32LtU, .brIf 0]
        { stack := [], locals := listSetAt stA.locals 1 (.i32 (BitVec.ofNat 32 (col.off + card / 4 * 4 * 4))),
          mem := stA.mem, ctrl := .normal } := by
      dsimp only [sf]
      rw [hStAForm]
      simp only [evalWasmSeq_cons_normal, evalWasmSeq_nil, evalWasmInstr_i32Const,
                 evalWasmInstr_localSet, evalWasmInstr_loop, hOffVec]
    rw [hSfEq]
    let sTail0 : WasmStateV2 :=
      { stack := [], locals := listSetAt stA.locals 1 (.i32 (BitVec.ofNat 32 (col.off + card / 4 * 4 * 4))),
        mem := stA.mem, ctrl := .normal }
    have hL1 : 1 < stA.locals.length := by omega
    have hPtrTail : sTail0.locals.getD 1 (.i32 0#32) = .i32 (BitVec.ofNat 32 (col.off + card / 4 * 4 * 4)) := by
      simpa [sTail0] using listSetAt_getD stA.locals 1 (.i32 (BitVec.ofNat 32 (col.off + card / 4 * 4 * 4))) (.i32 0#32) hL1
    have hTL := evalWasmTailLoop_eq lay.memLayout col.off card op rhsC hSmall budget depth hDep
      (card - card / 4 * 4) budget (card / 4 * 4) sTail0
      (by omega) (by omega) (by omega) rfl rfl (by simp [sTail0, listSetAt_length, hAL]; omega) hPtrTail hAWf
    have hdSub : depth - 1 = d' := by omega
    rw [hdSub] at hTL
    refine ⟨hTL.1, hTL.2.1, by rw [hTL.2.2.1]; simp [sTail0, listSetAt_length, hAL], hTL.2.2.2.1, ?_⟩
    rw [hTL.2.2.2.2]
    change (List.range (card - card / 4 * 4)).foldl (fun cm k => wasmStepScalar lay.memLayout col.off op rhsC cm (card / 4 * 4 + k)) stA.mem = _
    rw [hAMem]
    have hComb : (List.range (card - card / 4 * 4)).foldl (fun cm k => wasmStepScalar lay.memLayout col.off op rhsC cm (card / 4 * 4 + k))
        ((List.range (card / 4 * 4)).foldl (fun cm k => wasmStepScalar lay.memLayout col.off op rhsC cm k) st.mem) =
        (List.range card).foldl (fun cm k => wasmStepScalar lay.memLayout col.off op rhsC cm k) st.mem := by
      have hadd : card = card / 4 * 4 + (card - card / 4 * 4) := by omega
      conv => rhs; rw [hadd, List.range_add, List.foldl_append, List.foldl_map]
    rw [hComb]
    have hS := hScalarToSoa 0 card st.mem hWf (by omega)
    simpa using hS

theorem wasmMapSingle_eq_soa (types : List TypeDecl) (lay : SoaLayout)
    (col : SoaColumn) (pfx : String) (ty : DeclTy) (rhsC : Int)
    (hFind : lay.findCol pfx = some col)
    (hSeg : col.seg = .state)
    (hTy : ty = .i32 ∨ ty = .u32)
    (hEb : col.elemBytes = 4)
    (mm : Mem) (i : Nat) (fits : col.off + i * 4 + 4 ≤ lay.memLayout.stateBytes) :
    wasmMemWriteU32 lay.memLayout mm (col.off + i * 4) (BitVec.ofInt 32 rhsC) =
    writeSoaVal 16 types lay mm pfx ty i (.intV rhsC) := by
    dsimp only [wasmMemWriteU32]
    have hSpan : wasmAddrToSpan lay.memLayout (col.off + i * 4) 4 = col.elemSpan i := by
      rw [wasmAddrToSpan_state _ _ _ (by omega)]
      unfold SoaColumn.elemSpan; rw [hSeg, hEb]
    rw [hSpan]
    have hBV : (BitVec.ofInt 32 rhsC).toNat = (rhsC.emod ((256 ^ 4 : Nat) : Int)).toNat := by
      simp only [BitVec.toNat_ofInt]; rfl
    rcases hTy with rfl | rfl <;>
    · simp only [writeSoaVal, hFind, encodeLeafVal, declLeafByteSize, hBV]
      cases mm.writeSpan (col.elemSpan i) _ <;> rfl

/-- Executing `emitWasmMapConstI32` on our genuine Wasm stack machine produces a
    **BIT-IDENTICAL** `Mem` to `List.range card |>.foldl` of `writeSoaVal`! -/
theorem evalWasmMapConst_eq (types : List TypeDecl) (lay : SoaLayout)
    (col : SoaColumn) (pfx : String) (ty : DeclTy) (rhsC : Int)
    (hFind : lay.findCol pfx = some col)
    (hSeg : col.seg = .state)
    (hTy : ty = .i32 ∨ ty = .u32)
    (hEb : col.elemBytes = 4)
    (card : Nat) (hCard : card ≤ 4096)
    (hBnd : col.off + card * 4 ≤ lay.memLayout.stateBytes)
    (hSmall : col.off + card * 4 < 2 ^ 30)
    (st : WasmStateV2) (hWf : WFLayout lay.memLayout st.mem)
    (hCtrl : st.ctrl = .normal) (hLocs : 3 ≤ st.locals.length) (hStk : st.stack = [])
    (budget depth : Nat) (hBud : card + 1 ≤ budget) (hDep : 2 ≤ depth) :
    let st' := evalWasmFuel lay.memLayout budget depth (emitWasmMapConstI32 col.off card rhsC) st
    st'.ctrl = .normal ∧ st'.stack = [] ∧ st'.locals.length = st.locals.length ∧
    WFLayout lay.memLayout st'.mem ∧
    st'.mem = (List.range card).foldl (fun cm i =>
      writeSoaVal 16 types lay cm pfx ty i (.intV rhsC)) st.mem := by
  let stepW (cm : Mem) (i : Nat) : Mem :=
    wasmMemWriteU32 lay.memLayout cm (col.off + i * 4) (BitVec.ofInt 32 rhsC)
  have hSingle : ∀ (mm : Mem) (i : Nat), i < card →
      stepW mm i = writeSoaVal 16 types lay mm pfx ty i (.intV rhsC) := by
    intro mm i hi
    exact wasmMapSingle_eq_soa types lay col pfx ty rhsC hFind hSeg hTy hEb mm i (by omega)
  have hFoldEq : ∀ (start n : Nat) (mm : Mem), start + n ≤ card →
      (List.range n).foldl (fun cm k => stepW cm (start + k)) mm =
      (List.range n).foldl (fun cm k => writeSoaVal 16 types lay cm pfx ty (start + k) (.intV rhsC)) mm := by
    intro start n
    induction n with
    | zero => intro _ _; rfl
    | succ n' ih =>
        intro mm hle
        rw [List.range_succ, List.foldl_append, List.foldl_append]
        simp only [List.foldl_cons, List.foldl_nil, ih mm (by omega)]
        exact hSingle _ (start + n') (by omega)
  by_cases hc0 : card = 0
  · subst hc0
    cases depth with
    | zero => omega
    | succ d' => simp [emitWasmMapConstI32, evalWasmFuel, evalWasmSeqWith, hCtrl, hStk, hWf]
  · have hcF : (card == 0) = false := by simp [hc0]
    have hd1 : ∃ d', depth = d' + 1 := ⟨depth - 1, by omega⟩
    rcases hd1 with ⟨d', hdEq⟩
    have hLoop : ∀ (rem b start : Nat) (s0 : WasmStateV2),
        rem ≤ b → start + rem = card → 1 ≤ rem →
        s0.ctrl = .normal → s0.stack = [] → 3 ≤ s0.locals.length →
        s0.locals.getD 1 (.i32 0#32) = .i32 (BitVec.ofNat 32 (col.off + start * 4)) →
        WFLayout lay.memLayout s0.mem →
        let body : List WasmInstrV2 :=
          [.localGet 1, .i32Const (BitVec.ofInt 32 rhsC).toInt, .i32Store 2 0,
           .localGet 1, .i32Const 4, .i32Add, .localTee 1,
           .i32Const (Int.ofNat (col.off + card * 4)), .i32LtU, .brIf 0]
        let sf := evalWasmLoopFuel lay.memLayout (evalWasmFuel lay.memLayout budget d') b body s0
        sf.ctrl = .normal ∧ sf.stack = [] ∧ sf.locals.length = s0.locals.length ∧
        WFLayout lay.memLayout sf.mem ∧
        sf.mem = (List.range rem).foldl (fun cm k => stepW cm (start + k)) s0.mem := by
      intro rem
      induction rem with
      | zero => intro _ _ _ _ _ h1; omega
      | succ r' ih =>
          intro b start s0 hrb hsum _ hC hS hL hPtr hWfS
          cases b with
          | zero => omega
          | succ b' =>
              have hd2 : ∃ d'', d' = d'' + 1 := ⟨d' - 1, by omega⟩
              rcases hd2 with ⟨d'', hd2Eq⟩
              have hAddrNat : (BitVec.ofNat 32 (col.off + start * 4)).toNat = col.off + start * 4 := by
                simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
              have hNextNat : (BitVec.ofNat 32 (col.off + start * 4) + BitVec.ofInt 32 4).toNat =
                  col.off + (start + 1) * 4 := by
                have h4 : (BitVec.ofInt 32 4).toNat = 4 := rfl
                simp only [BitVec.toNat_add, hAddrNat, h4]; rw [Nat.mod_eq_of_lt (by omega)]; omega
              have hNextEq : BitVec.ofNat 32 (col.off + start * 4) + BitVec.ofInt 32 4 =
                  BitVec.ofNat 32 (col.off + (start + 1) * 4) := by
                apply BitVec.eq_of_toNat_eq; rw [hNextNat]; simp only [BitVec.toNat_ofNat]; exact (Nat.mod_eq_of_lt (by omega)).symm
              have hNextNat2 : (BitVec.ofNat 32 (col.off + (start + 1) * 4)).toNat = col.off + (start + 1) * 4 := by
                simp only [BitVec.toNat_ofNat]; exact Nat.mod_eq_of_lt (by omega)
              have hEndNat : (BitVec.ofInt 32 (Int.ofNat (col.off + card * 4))).toNat = col.off + card * 4 := by
                simp only [BitVec.toNat_ofInt]
                change ((col.off + card * 4 : Nat) % (2 ^ 32 : Int)).toNat = col.off + card * 4
                rw [Int.emod_eq_of_lt (by omega) (by omega)]; rfl
              have hC32 : BitVec.ofInt 32 (BitVec.ofInt 32 rhsC).toInt = BitVec.ofInt 32 rhsC := BitVec.ofInt_toInt
              have hOnce :
                  evalWasmFuel lay.memLayout budget d'
                    [.localGet 1, .i32Const (BitVec.ofInt 32 rhsC).toInt, .i32Store 2 0,
                     .localGet 1, .i32Const 4, .i32Add, .localTee 1,
                     .i32Const (Int.ofNat (col.off + card * 4)), .i32LtU, .brIf 0] s0 =
                  { stack := [], locals := listSetAt s0.locals 1 (.i32 (BitVec.ofNat 32 (col.off + (start + 1) * 4))),
                    mem := stepW s0.mem start,
                    ctrl := if col.off + (start + 1) * 4 < col.off + card * 4 then .branch 0 else .normal } := by
                cases s0 with | mk stk locs mem ctrl =>
                simp only at hC hS hPtr; subst hC; subst hS
                rw [hd2Eq]; unfold evalWasmFuel
                simp only [evalWasmSeq_cons_normal, evalWasmSeq_nil,
                           evalWasmInstr_localGet, evalWasmInstr_i32Const, evalWasmInstr_i32Store,
                           evalWasmInstr_i32Add, evalWasmInstr_localTee, evalWasmInstr_i32LtU,
                           evalWasmInstr_brIf, hPtr, hAddrNat, Nat.add_zero, hC32, hNextEq, hEndNat, hNextNat2]
                by_cases hcmp : col.off + (start + 1) * 4 < col.off + card * 4
                · simp only [hcmp, ↓reduceIte, show (1#32 != 0#32) = true from rfl]; rfl
                · simp only [hcmp, ↓reduceIte, show (0#32 != 0#32) = false from rfl, Bool.false_eq_true]; rfl
              dsimp only [evalWasmLoopFuel]
              rw [hOnce]
              have hWf1 := wasmMemWriteU32_preserves_WF lay.memLayout s0.mem hWfS (col.off + start * 4) (BitVec.ofInt 32 rhsC)
              cases r' with
              | zero =>
                  rw [ite_eq_right (by omega)]
                  refine ⟨rfl, rfl, by simp [listSetAt_length], hWf1, by simp [List.range_one]⟩
              | succ r'' =>
                  rw [ite_eq_left (by omega)]; dsimp only
                  have hrec := ih b' (start + 1)
                    { stack := [], locals := listSetAt s0.locals 1 (.i32 (BitVec.ofNat 32 (col.off + (start + 1) * 4))),
                      mem := stepW s0.mem start, ctrl := .normal }
                    (by omega) (by omega) (by omega) rfl rfl (by rw [listSetAt_length]; omega)
                    (listSetAt_getD s0.locals 1 _ (.i32 0#32) (by omega)) hWf1
                  have hRS : (List.range (r'' + 1 + 1)).foldl (fun cm k => stepW cm (start + k)) s0.mem =
                      (List.range (r'' + 1)).foldl (fun cm k => stepW cm (start + 1 + k)) (stepW s0.mem start) := by
                    rw [List.range_succ_eq_map, List.foldl_cons, List.foldl_map]
                    have h0 : start + 0 = start := Nat.add_zero start
                    rw [h0]; congr 1; funext cm k; congr 1; omega
                  refine ⟨hrec.1, hrec.2.1, by rw [hrec.2.2.1, listSetAt_length], hrec.2.2.2.1, ?_⟩
                  rw [hrec.2.2.2.2, ← hRS]
    have hOff32 : BitVec.ofInt 32 (Int.ofNat col.off) = BitVec.ofNat 32 col.off := by
      apply BitVec.eq_of_toNat_eq; simp only [BitVec.toNat_ofInt, BitVec.toNat_ofNat]
      change ((col.off : Int) % (2 ^ 32 : Int)).toNat = col.off % 2 ^ 32
      rw [Int.emod_eq_of_lt (by omega) (by omega), Nat.mod_eq_of_lt (by omega)]; rfl
    dsimp only [emitWasmMapConstI32]
    rw [ite_eq_right (by simp [hcF]), hdEq]
    cases st with | mk stk locs mem ctrl =>
    simp only at hCtrl hStk hLocs hWf; subst hCtrl; subst hStk
    unfold evalWasmFuel
    simp only [evalWasmSeq_cons_normal, evalWasmSeq_nil, evalWasmInstr_i32Const,
               evalWasmInstr_localSet, evalWasmInstr_loop, hOff32]
    let s0 : WasmStateV2 :=
      { stack := [], locals := listSetAt locs 1 (.i32 (BitVec.ofNat 32 col.off)),
        mem := mem, ctrl := .normal }
    have hL1 : 1 < locs.length := by omega
    have hPtr0 : s0.locals.getD 1 (.i32 0#32) = .i32 (BitVec.ofNat 32 (col.off + 0 * 4)) := by
      simpa [s0] using listSetAt_getD locs 1 (.i32 (BitVec.ofNat 32 col.off)) (.i32 0#32) hL1
    have hL := hLoop card budget 0 s0 (by omega) (by omega) (by omega) rfl rfl
      (by simp [s0, listSetAt_length]; omega) hPtr0 hWf
    refine ⟨hL.1, hL.2.1, by rw [hL.2.2.1]; simp [s0, listSetAt_length], hL.2.2.2.1, ?_⟩
    rw [hL.2.2.2.2]
    simpa using hFoldEq 0 card mem (by omega)

/-- Executing `emitWasmAdvanceTick` (`mem[0] := local.get 0 + 1`) on our genuine Wasm stack machine
    writes `BitVec.ofNat 32 (tick + 1)` to `tickLens` BIT-IDENTICALLY to `evalParIR`! -/
theorem evalWasmAdvanceTick_eq (L : MemoryLayout) (h4 : 4 ≤ L.stateBytes)
    (tick : Nat) (st : WasmStateV2) (hWf : WFLayout L st.mem)
    (hCtrl : st.ctrl = .normal) (hStk : st.stack = [])
    (hLoc0 : st.locals.getD 0 (.i32 0#32) = .i32 (BitVec.ofNat 32 tick))
    (budget depth : Nat) (hDep : 1 ≤ depth) :
    let st' := evalWasmFuel L budget depth emitWasmAdvanceTick st
    st'.ctrl = .normal ∧ st'.stack = [] ∧ st'.locals = st.locals ∧
    WFLayout L st'.mem ∧
    st'.mem = (tickLens.write st.mem (BitVec.ofNat 32 (tick + 1))).getD st.mem := by
  have hd1 : ∃ d', depth = d' + 1 := ⟨depth - 1, by omega⟩
  rcases hd1 with ⟨d', hdEq⟩
  have hSpan0 : wasmAddrToSpan L 0 4 = { seg := .state, off := 0, len := 4 } :=
    wasmAddrToSpan_state L 0 4 (by omega)
  have hWrite0 : ∀ v : BitVec 32,
      wasmMemWriteU32 L st.mem 0 v = (tickLens.write st.mem v).getD st.mem := by
    intro v
    unfold wasmMemWriteU32 tickLens MemLens.u32Lens MemLens.write
    rw [hSpan0]
    cases st.mem.writeSpan { seg := .state, off := 0, len := 4 } (encodeLEBytes 4 v.toNat) <;> rfl
  have hAdd1 : BitVec.ofNat 32 tick + 1#32 = BitVec.ofNat 32 (tick + 1) := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_add, BitVec.toNat_ofNat, show (1#32).toNat = 1 from rfl, Nat.mod_add_mod]
  cases st with | mk stk locs mem ctrl =>
  simp only at hCtrl hStk hWf hLoc0 hWrite0; subst hCtrl; subst hStk
  rw [hdEq]; unfold evalWasmFuel emitWasmAdvanceTick
  simp only [evalWasmSeq_cons_normal, evalWasmSeq_nil,
             evalWasmInstr_i32Const, evalWasmInstr_localGet, evalWasmInstr_i32Add, evalWasmInstr_i32Store,
             show (BitVec.ofInt 32 0).toNat = 0 from rfl, Nat.add_zero,
             show BitVec.ofInt 32 1 = 1#32 from rfl, hLoc0, hAdd1, hWrite0]
  refine ⟨trivial, trivial, trivial, ?_, trivial⟩
  rw [← hWrite0]
  exact wasmMemWriteU32_preserves_WF L mem hWf 0 _

private theorem maskDeclInt_i32_congr (a b : Int) (h : a % (2 ^ 32 : Int) = b % (2 ^ 32 : Int)) :
    maskDeclInt .i32 a = maskDeclInt .i32 b := by
  unfold maskDeclInt; dsimp only
  have ha : a.emod (2 ^ 32 : Int) = a % (2 ^ 32 : Int) := rfl
  have hb : b.emod (2 ^ 32 : Int) = b % (2 ^ 32 : Int) := rfl
  rw [ha, hb, h]

private theorem maskDeclInt_u32_congr (a b : Int) (h : a % (2 ^ 32 : Int) = b % (2 ^ 32 : Int)) :
    maskDeclInt .u32 a = maskDeclInt .u32 b := by
  unfold maskDeclInt; dsimp only
  have ha : a.emod (2 ^ 32 : Int) = a % (2 ^ 32 : Int) := rfl
  have hb : b.emod (2 ^ 32 : Int) = b % (2 ^ 32 : Int) := rfl
  rw [ha, hb, h]

theorem evalShearOp_mask_rhs (op : ShearOp) (ty : DeclTy) (hTy : ty = .i32 ∨ ty = .u32)
    (old : Int) (rhsC : Int) :
    evalShearOp op ty (.intV old) (.intV (maskDeclInt ty rhsC)) = evalShearOp op ty (.intV old) (.intV rhsC) := by
  have hemodEq : ∀ x : Int, x.emod (2 ^ 32 : Int) = x % (2 ^ 32 : Int) := fun _ => rfl
  have h232 : ((2 ^ (8 * 4) : Nat) : Int) = (2 ^ 32 : Int) := by decide
  rcases hTy with rfl | rfl
  · cases op with
    | addEq =>
        simp only [evalShearOp, evalBinOp, evalIntBinOp, DeclVal.asInt]
        congr 1
        apply maskDeclInt_i32_congr
        rw [Int.add_emod, maskDeclInt_i32_emod, ← Int.add_emod]
    | xorEq =>
        simp only [evalShearOp, evalBinOp, evalIntBinOp, DeclVal.asInt, toTwosComp, declLeafByteSize, h232, hemodEq]
        rw [maskDeclInt_i32_emod]
  · cases op with
    | addEq =>
        simp only [evalShearOp, evalBinOp, evalIntBinOp, DeclVal.asInt]
        congr 1
        apply maskDeclInt_u32_congr
        rw [Int.add_emod, maskDeclInt_u32_emod, ← Int.add_emod]
    | xorEq =>
        simp only [evalShearOp, evalBinOp, evalIntBinOp, DeclVal.asInt, toTwosComp, declLeafByteSize, h232, hemodEq]
        rw [maskDeclInt_u32_emod]

theorem readSoaVal_i32_u32_is_intV (types : List TypeDecl) (lay : SoaLayout) (m : Mem)
    (pfx : String) (ty : DeclTy) (hTy : ty = .i32 ∨ ty = .u32) (i : Nat) :
    ∃ z : Int, readSoaVal 16 types lay m pfx ty i = .intV z := by
  rcases hTy with rfl | rfl <;>
  · unfold readSoaVal; dsimp only
    cases lay.findCol pfx with
    | none => exact ⟨0, rfl⟩
    | some col =>
        dsimp only
        cases m.readSpan (col.elemSpan i) with
        | none => exact ⟨0, rfl⟩
        | some bs => exact ⟨_, rfl⟩

theorem declTy_i32_or_u32_of_beq (ty : DeclTy) (h : (ty == .i32) = true ∨ (ty == .u32) = true) :
    ty = .i32 ∨ ty = .u32 := by
  cases ty with
  | i32 => exact Or.inl rfl
  | u32 => exact Or.inr rfl
  | _ => rcases h with h | h <;> cases h

end WrelaBackends
