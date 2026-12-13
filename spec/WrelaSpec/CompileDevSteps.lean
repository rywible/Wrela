/-
  WrelaSpec.CompileDevSteps — O(1) `FlatExec` combinators and certified
  `stepN` lemmas for 64-bit saturating `add`/`sub`/`mul`, software
  Euclidean `div`/`rem` (64-iteration restoring division loop), and
  unrolled `v128` lane loops (`popcnt8`, `shl8`, `shr8`, `shrS8`,
  `shl16`, `shr16`, `shrS16`).
-/
import WrelaSpec.CompileDev

namespace WrelaSpec

/-! ## 1. `FlatExec`: O(1) straight-line Wasm execution combinators -/

/-- `FlatExec L locs stack locs' stack'` asserts that in any module where `L`
    is embedded as `pre ++ L ++ post`, starting at `pre.length` with
    `(locs, stack)` executes in `L.length` steps to `(locs', stack')` at
    `pre.length + L.length` without modifying memory, globals, labels, or calls. -/
def FlatExec (L : List AuditInstr) (locs stack locs' stack' : List WVal) : Prop :=
  ∀ (mod : AuditModule) (pre post : List AuditInstr) (st : WState),
    mod.funcBodies.getD st.func [] = pre ++ L ++ post →
    st.pc = pre.length →
    st.locals = locs →
    st.stack = stack →
    stepN mod L.length st =
      some { st with pc := pre.length + L.length, locals := locs', stack := stack' }

theorem fe_nil {l s : List WVal} : FlatExec [] l s l s := by
  intro mod pre post st _ hpc hl hs
  cases st; simp at hpc hl hs; subst hpc hl hs; rfl

theorem fe_append {a b : List AuditInstr} {l s l1 s1 l2 s2 : List WVal}
    (ha : FlatExec a l s l1 s1) (hb : FlatExec b l1 s1 l2 s2) :
    FlatExec (a ++ b) l s l2 s2 := by
  intro mod pre post st hbody hpc hl hs
  have hba : mod.funcBodies.getD st.func [] = pre ++ a ++ (b ++ post) := by
    simpa [List.append_assoc] using hbody
  have h1 := ha mod pre (b ++ post) st hba hpc hl hs
  have hbb : mod.funcBodies.getD ({ st with pc := pre.length + a.length, locals := l1, stack := s1 }).func [] =
      (pre ++ a) ++ b ++ post := by
    simpa [List.append_assoc] using hbody
  have h2 := hb mod (pre ++ a) post { st with pc := pre.length + a.length, locals := l1, stack := s1 }
    hbb (by simp) rfl rfl
  have htr := stepN_trans h1 h2
  have heq : (pre ++ a).length + b.length = pre.length + (a ++ b).length := by simp; omega
  rw [List.length_append]
  rw [heq] at htr
  simpa using htr

theorem fe_step {i : AuditInstr} {is : List AuditInstr} {l s l1 s1 l2 s2 : List WVal}
    (h1 : ∀ (mod : AuditModule) (st : WState),
      (mod.funcBodies.getD st.func [])[st.pc]? = some i →
      st.locals = l → st.stack = s →
      wasmStep mod st = .cont { st with pc := st.pc + 1, locals := l1, stack := s1 })
    (h2 : FlatExec is l1 s1 l2 s2) :
    FlatExec (i :: is) l s l2 s2 := by
  intro mod pre post st hbody hpc hl hs
  have hpc0 : (mod.funcBodies.getD st.func [])[st.pc]? = some i := by
    rw [hpc, hbody]; simpa using getElem?_pre_mid_post pre (i :: is) post 0 (by simp)
  have hw := h1 mod st hpc0 hl hs
  have hbody' : mod.funcBodies.getD ({ st with pc := st.pc + 1, locals := l1, stack := s1 }).func [] =
      (pre ++ [i]) ++ is ++ post := by simpa [List.append_assoc] using hbody
  have hih := h2 mod (pre ++ [i]) post { st with pc := st.pc + 1, locals := l1, stack := s1 }
    hbody' (by simp [hpc]) rfl rfl
  simp only [List.length_cons, stepN, hw]
  have heq : (pre ++ [i]).length + is.length = pre.length + (is.length + 1) := by simp; omega
  rw [heq] at hih; exact hih

theorem fe_single {i : AuditInstr} {l s l1 s1 : List WVal}
    (h1 : ∀ (mod : AuditModule) (st : WState),
      (mod.funcBodies.getD st.func [])[st.pc]? = some i →
      st.locals = l → st.stack = s →
      wasmStep mod st = .cont { st with pc := st.pc + 1, locals := l1, stack := s1 }) :
    FlatExec [i] l s l1 s1 := fe_step h1 fe_nil

-- Constants & stack/local ops
theorem fe_i32Const {is l s l' s'} {v : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 v]) l' s') :
    FlatExec (.i32Const v :: is) l s l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs]) h

theorem fe_i64Const {is l s l' s'} {v : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 v]) l' s') :
    FlatExec (.i64Const v :: is) l s l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs]) h

theorem fe_v128Const {is l s l' s'} {v : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 v]) l' s') :
    FlatExec (.v128Const v :: is) l s l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs]) h

theorem fe_drop {is l s l' s'} {v : WVal}
    (h : FlatExec is l s l' s') :
    FlatExec (.drop_ :: is) l (s ++ [v]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

theorem fe_localGet {is l s l' s'} {idx : Nat} {v : WVal}
    (hg : l[idx]? = some v) (h : FlatExec is l (s ++ [v]) l' s') :
    FlatExec (.localGet idx :: is) l s l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, hg]) h

theorem fe_localSet {is l s l' s'} {idx : Nat} {v : WVal}
    (hi : idx < l.length) (h : FlatExec is (l.set idx v) s l' s') :
    FlatExec (.localSet idx :: is) l (s ++ [v]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, popN_1, hi, ↓reduceIte]) h

theorem fe_localTee {is l s l' s'} {idx : Nat} {v : WVal}
    (hi : idx < l.length) (h : FlatExec is (l.set idx v) (s ++ [v]) l' s') :
    FlatExec (.localTee idx :: is) l (s ++ [v]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    have hsome : l[idx]?.isSome = true := by simp [hi]
    obtain ⟨w, hw⟩ := Option.isSome_iff_exists.mp hsome
    have hlast : (s ++ [v]).getLast? = some v := by simp
    unfold wasmStep
    simp only [hpc, hl, hs, hlast, hw, hi, ↓reduceIte]) h

theorem fe_select_i64 {is l s l' s'} {v1 v2 : BitVec 64} {c : BitVec 32}
    (h : FlatExec is l (s ++ [.i64 (if c ≠ 0 then v1 else v2)]) l' s') :
    FlatExec (.select :: is) l (s ++ [.i64 v1] ++ [.i64 v2] ++ [.i32 c]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    have hp : popN 3 (s ++ [.i64 v1] ++ [.i64 v2] ++ [.i32 c]) = some ([.i64 v1, .i64 v2, .i32 c], s) := by
      rw [List.append_assoc, List.append_assoc]; exact popN_3 s _ _ _
    unfold wasmStep
    simp only [hpc, hl, hs, hp, WVal.ty, ↓reduceIte]
    split <;> rfl) h

-- i32 ops
theorem fe_i32Eqz {is l s l' s'} {a : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (if a = 0 then 1 else 0)]) l' s') :
    FlatExec (.i32Eqz :: is) l (s ++ [.i32 a]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Un, popN_1]) h

theorem fe_i32Eq {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (if a = b then 1 else 0)]) l' s') :
    FlatExec (.i32Eq :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Cmp, i32Bin, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : a = b <;> simp [hab]) h

theorem fe_i32Ne {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (if a ≠ b then 1 else 0)]) l' s') :
    FlatExec (.i32Ne :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Cmp, i32Bin, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : a = b <;> simp [hab]) h

theorem fe_i32LtS {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (if WVal.s32 a < WVal.s32 b then 1 else 0)]) l' s') :
    FlatExec (.i32LtS :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Cmp, i32Bin, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : WVal.s32 a < WVal.s32 b <;> simp [hab]) h

theorem fe_i32GtS {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (if WVal.s32 a > WVal.s32 b then 1 else 0)]) l' s') :
    FlatExec (.i32GtS :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Cmp, i32Bin, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : WVal.s32 a > WVal.s32 b <;> simp [hab]) h

theorem fe_i32LeS {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (if WVal.s32 a ≤ WVal.s32 b then 1 else 0)]) l' s') :
    FlatExec (.i32LeS :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Cmp, i32Bin, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : WVal.s32 a ≤ WVal.s32 b <;> simp [hab]) h

theorem fe_i32GeS {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (if WVal.s32 a ≥ WVal.s32 b then 1 else 0)]) l' s') :
    FlatExec (.i32GeS :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Cmp, i32Bin, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : WVal.s32 a ≥ WVal.s32 b <;> simp [hab]) h

theorem fe_i32Add {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (a + b)]) l' s') :
    FlatExec (.i32Add :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i32Sub {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (a - b)]) l' s') :
    FlatExec (.i32Sub :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i32And {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (a &&& b)]) l' s') :
    FlatExec (.i32And :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i32Or {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (a ||| b)]) l' s') :
    FlatExec (.i32Or :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i32Xor {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (a ^^^ b)]) l' s') :
    FlatExec (.i32Xor :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i32Shl {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (a <<< (b.toNat % 32))]) l' s') :
    FlatExec (.i32Shl :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i32ShrU {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (a >>> (b.toNat % 32))]) l' s') :
    FlatExec (.i32ShrU :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i32ShrS {is l s l' s'} {a b : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (BitVec.ofInt 32 (WVal.s32 a / 2 ^ (b.toNat % 32)))]) l' s') :
    FlatExec (.i32ShrS :: is) l (s ++ [.i32 a] ++ [.i32 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i32Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i32Popcnt {is l s l' s'} {a : BitVec 32}
    (h : FlatExec is l (s ++ [.i32 (BitVec.ofNat 32 (WVal.popcnt 32 a.toNat))]) l' s') :
    FlatExec (.i32Popcnt :: is) l (s ++ [.i32 a]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, i32Un, popN_1]) h

-- i64 ops
theorem fe_i64Eqz {is l s l' s'} {a : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if a = 0 then 1 else 0)]) l' s') :
    FlatExec (.i64Eqz :: is) l (s ++ [.i64 a]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Test, popN_1]; by_cases ha : a = 0 <;> simp [ha]) h

theorem fe_i64Eq {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if a = b then 1 else 0)]) l' s') :
    FlatExec (.i64Eq :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Cmp, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : a = b <;> simp [hab]) h

theorem fe_i64Ne {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if a ≠ b then 1 else 0)]) l' s') :
    FlatExec (.i64Ne :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Cmp, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : a = b <;> simp [hab]) h

theorem fe_i64LtS {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if WVal.s64 a < WVal.s64 b then 1 else 0)]) l' s') :
    FlatExec (.i64LtS :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Cmp, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : WVal.s64 a < WVal.s64 b <;> simp [hab]) h

theorem fe_i64LtU {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if a.toNat < b.toNat then 1 else 0)]) l' s') :
    FlatExec (.i64LtU :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Cmp, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : a.toNat < b.toNat <;> simp [hab]) h

theorem fe_i64GtS {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if WVal.s64 a > WVal.s64 b then 1 else 0)]) l' s') :
    FlatExec (.i64GtS :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Cmp, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : WVal.s64 a > WVal.s64 b <;> simp [hab]) h

theorem fe_i64GtU {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if a.toNat > b.toNat then 1 else 0)]) l' s') :
    FlatExec (.i64GtU :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Cmp, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : a.toNat > b.toNat <;> simp [hab]) h

theorem fe_i64LeS {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if WVal.s64 a ≤ WVal.s64 b then 1 else 0)]) l' s') :
    FlatExec (.i64LeS :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Cmp, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : WVal.s64 a ≤ WVal.s64 b <;> simp [hab]) h

theorem fe_i64GeS {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if WVal.s64 a ≥ WVal.s64 b then 1 else 0)]) l' s') :
    FlatExec (.i64GeS :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Cmp, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : WVal.s64 a ≥ WVal.s64 b <;> simp [hab]) h

theorem fe_i64GeU {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (if a.toNat ≥ b.toNat then 1 else 0)]) l' s') :
    FlatExec (.i64GeU :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Cmp, List.append_assoc, List.singleton_append, popN_2]
    by_cases hab : a.toNat ≥ b.toNat <;> simp [hab]) h

theorem fe_i64Add {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 (a + b)]) l' s') :
    FlatExec (.i64Add :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i64Sub {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 (a - b)]) l' s') :
    FlatExec (.i64Sub :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i64Mul {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 (a * b)]) l' s') :
    FlatExec (.i64Mul :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i64And {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 (a &&& b)]) l' s') :
    FlatExec (.i64And :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i64Or {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 (a ||| b)]) l' s') :
    FlatExec (.i64Or :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i64Xor {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 (a ^^^ b)]) l' s') :
    FlatExec (.i64Xor :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i64Shl {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 (a <<< (b.toNat % 64))]) l' s') :
    FlatExec (.i64Shl :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i64ShrU {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 (a >>> (b.toNat % 64))]) l' s') :
    FlatExec (.i64ShrU :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i64ShrS {is l s l' s'} {a b : BitVec 64}
    (h : FlatExec is l (s ++ [.i64 (BitVec.ofInt 64 (WVal.s64 a / 2 ^ (b.toNat % 64)))]) l' s') :
    FlatExec (.i64ShrS :: is) l (s ++ [.i64 a] ++ [.i64 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, i64Bin, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_i64ExtendI32S {is l s l' s'} {a : BitVec 32}
    (h : FlatExec is l (s ++ [.i64 (BitVec.ofInt 64 (WVal.s32 a))]) l' s') :
    FlatExec (.i64ExtendI32S :: is) l (s ++ [.i32 a]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

theorem fe_i32WrapI64 {is l s l' s'} {a : BitVec 64}
    (h : FlatExec is l (s ++ [.i32 (BitVec.ofNat 32 (a.toNat % 2 ^ 32))]) l' s') :
    FlatExec (.i32WrapI64 :: is) l (s ++ [.i64 a]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

-- v128 extract/replace ops
theorem fe_v128Extract8u {is l s l' s'} {x : BitVec 128} {lane : Nat}
    (h : FlatExec is l (s ++ [.i32 (BitVec.ofNat 32 ((x.toNat / 2 ^ (8 * lane)) % 256))]) l' s') :
    FlatExec (.v128Extract8u lane :: is) l (s ++ [.v128 x]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

theorem fe_v128Extract8s {is l s l' s'} {x : BitVec 128} {lane : Nat}
    (h : FlatExec is l (s ++ [.i32 (BitVec.ofInt 32 (let b := (x.toNat / 2 ^ (8 * lane)) % 256;
      if b < 128 then (b : Int) else (b : Int) - 256))]) l' s') :
    FlatExec (.v128Extract8s lane :: is) l (s ++ [.v128 x]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

theorem fe_v128Extract16u {is l s l' s'} {x : BitVec 128} {lane : Nat}
    (h : FlatExec is l (s ++ [.i32 (BitVec.ofNat 32 ((x.toNat / 2 ^ (16 * lane)) % 65536))]) l' s') :
    FlatExec (.v128Extract16u lane :: is) l (s ++ [.v128 x]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

theorem fe_v128Extract16s {is l s l' s'} {x : BitVec 128} {lane : Nat}
    (h : FlatExec is l (s ++ [.i32 (BitVec.ofInt 32 (let b := (x.toNat / 2 ^ (16 * lane)) % 65536;
      if b < 32768 then (b : Int) else (b : Int) - 65536))]) l' s') :
    FlatExec (.v128Extract16s lane :: is) l (s ++ [.v128 x]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

theorem fe_v128Extract32 {is l s l' s'} {x : BitVec 128} {lane : Nat}
    (h : FlatExec is l (s ++ [.i32 (BitVec.ofNat 32 ((x.toNat / 2 ^ (32 * lane)) % 2 ^ 32))]) l' s') :
    FlatExec (.v128Extract32 lane :: is) l (s ++ [.v128 x]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

theorem fe_v128Extract64 {is l s l' s'} {x : BitVec 128} {lane : Nat}
    (h : FlatExec is l (s ++ [.i64 (BitVec.ofNat 64 ((x.toNat / 2 ^ (64 * lane)) % 2 ^ 64))]) l' s') :
    FlatExec (.v128Extract64 lane :: is) l (s ++ [.v128 x]) l' s' :=
  fe_step (fun mod st hpc hl hs => by unfold wasmStep; simp only [hpc, hl, hs, popN_1]) h

theorem fe_v128Replace8 {is l s l' s'} {x : BitVec 128} {v : BitVec 32} {lane : Nat}
    (h : FlatExec is l (s ++ [.v128 (BitVec.ofNat 128
      (x.toNat % 2 ^ (8 * lane) + x.toNat / 2 ^ (8 * lane + 8) * 2 ^ (8 * lane + 8) +
        (v.toNat % 256) * 2 ^ (8 * lane)))]) l' s') :
    FlatExec (.v128Replace8 lane :: is) l (s ++ [.v128 x] ++ [.i32 v]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_v128Replace16 {is l s l' s'} {x : BitVec 128} {v : BitVec 32} {lane : Nat}
    (h : FlatExec is l (s ++ [.v128 (BitVec.ofNat 128
      (x.toNat % 2 ^ (16 * lane) + x.toNat / 2 ^ (16 * lane + 16) * 2 ^ (16 * lane + 16) +
        (v.toNat % 65536) * 2 ^ (16 * lane)))]) l' s') :
    FlatExec (.v128Replace16 lane :: is) l (s ++ [.v128 x] ++ [.i32 v]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_v128Replace32 {is l s l' s'} {x : BitVec 128} {v : BitVec 32} {lane : Nat}
    (h : FlatExec is l (s ++ [.v128 (BitVec.ofNat 128
      (x.toNat % 2 ^ (32 * lane) + x.toNat / 2 ^ (32 * lane + 32) * 2 ^ (32 * lane + 32) +
        v.toNat * 2 ^ (32 * lane)))]) l' s') :
    FlatExec (.v128Replace32 lane :: is) l (s ++ [.v128 x] ++ [.i32 v]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_v128Replace64 {is l s l' s'} {x : BitVec 128} {v : BitVec 64} {lane : Nat}
    (h : FlatExec is l (s ++ [.v128 (BitVec.ofNat 128
      (x.toNat % 2 ^ (64 * lane) + x.toNat / 2 ^ (64 * lane + 64) * 2 ^ (64 * lane + 64) +
        v.toNat * 2 ^ (64 * lane)))]) l' s') :
    FlatExec (.v128Replace64 lane :: is) l (s ++ [.v128 x] ++ [.i64 v]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_v128And {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (a &&& b)]) l' s') :
    FlatExec (.v128And :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_v128Or {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (a ||| b)]) l' s') :
    FlatExec (.v128Or :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, List.append_assoc, List.singleton_append, popN_2]) h

theorem fe_v128Xor {is l s l' s'} {a b : BitVec 128}
    (h : FlatExec is l (s ++ [.v128 (a ^^^ b)]) l' s') :
    FlatExec (.v128Xor :: is) l (s ++ [.v128 a] ++ [.v128 b]) l' s' :=
  fe_step (fun mod st hpc hl hs => by
    unfold wasmStep; simp only [hpc, hl, hs, List.append_assoc, List.singleton_append, popN_2]) h

/-! ## 2. Certified `stepN` lemmas for 64-bit sat `add` / `sub` / `mul` -/

private theorem s64_zero : WVal.s64 0 = 0 := by
  unfold WVal.s64; decide

private theorem bv32_and_ite (p q : Prop) [Decidable p] [Decidable q] :
    ((if p then (1 : BitVec 32) else 0) &&& (if q then 1 else 0)) =
      if (decide p && decide q) then 1 else 0 := by
  by_cases hp : p <;> by_cases hq : q <;> simp [hp, hq]

private theorem bv32_xor_ite (p q : Prop) [Decidable p] [Decidable q] :
    ((if p then (1 : BitVec 32) else 0) ^^^ (if q then 1 else 0)) =
      if (decide p != decide q) then 1 else 0 := by
  by_cases hp : p <;> by_cases hq : q <;> simp [hp, hq]

private theorem bv32_or_bool (b : Bool) (q : Prop) [Decidable q] :
    ((if b then (1 : BitVec 32) else 0) ||| (if q then 1 else 0)) =
      if (b || decide q) then 1 else 0 := by
  cases b <;> by_cases hq : q <;> simp [hq]

private theorem bv32_and_bool (b : Bool) (q : Prop) [Decidable q] :
    ((if b then (1 : BitVec 32) else 0) &&& (if q then 1 else 0)) =
      if (b && decide q) then 1 else 0 := by
  cases b <;> by_cases hq : q <;> simp [hq]

private theorem sel_not_bool (b : Bool) (v1 v2 : BitVec 64) :
    (if (if (if b then (1 : BitVec 32) else 0) = 0 then (1 : BitVec 32) else 0) ≠ 0
     then v1 else v2) = (if !b then v1 else v2) := by
  cases b <;> simp

private theorem sel_bool (b : Bool) (v1 v2 : BitVec 64) :
    (if (if b then (1 : BitVec 32) else 0) ≠ 0 then v1 else v2) = (if b then v1 else v2) := by
  cases b <;> simp

private theorem sel_prop (p : Prop) [Decidable p] (v1 v2 : BitVec 64) :
    (if (if p then (1 : BitVec 32) else 0) ≠ 0 then v1 else v2) = (if decide p then v1 else v2) := by
  by_cases hp : p <;> simp [hp]

/-- Exact `stepN` execution of `i64` saturating `add` tail in `compileBinopCode`
    matching `satAdd_i64_branchless`. -/
theorem stepN_satAdd64 (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (base : Nat) (a b : BitVec 64) (s0 : List WVal)
    (hbody : mod.funcBodies.getD st.func [] =
      pre ++ [ .localSet ((base + 3) % 4294967296), .localSet (base % 4294967296),
        .localGet (base % 4294967296), .localGet ((base + 3) % 4294967296), .i64Add,
        .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet ((base + 3) % 4294967296), .i64Const 0, .i64GtS,
        .localGet (base % 4294967296), .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet ((base + 3) % 4294967296), .i64Sub, .i64GtS,
        .i32And, .i32Eqz, .select,
        .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet ((base + 3) % 4294967296), .i64Const 0, .i64LtS,
        .localGet (base % 4294967296), .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet ((base + 3) % 4294967296), .i64Sub, .i64LtS,
        .i32And, .i32Eqz, .select ] ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i64 a, .i64 b])
    (hblen : base + 10 ≤ st.locals.length)
    (hb32 : base + 10 < 4294967296) :
    ∃ locs',
      locs'.length = st.locals.length ∧
      (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod 29 st =
        some { st with
          pc := pre.length + 29,
          locals := locs',
          stack := s0 ++ [.i64 (clampPack 64 true (WVal.s64 a + WVal.s64 b))] } := by
  have hm0 : base % 4294967296 = base := Nat.mod_eq_of_lt (by omega)
  have hm3 : (base + 3) % 4294967296 = base + 3 := Nat.mod_eq_of_lt (by omega)
  have hlt0 : base < st.locals.length := by omega
  have hlt3 : base + 3 < st.locals.length := by omega
  let l1 := (st.locals.set (base + 3) (.i64 b)).set base (.i64 a)
  have hl1_0 : l1[base]? = some (.i64 a) := by simp [l1, hlt0]
  have hl1_3 : l1[base + 3]? = some (.i64 b) := by
    simp [l1, List.getElem?_set_ne (show base ≠ base + 3 by omega), hlt3]
  have hfe : FlatExec
      [ .localSet (base + 3), .localSet base,
        .localGet base, .localGet (base + 3), .i64Add,
        .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet (base + 3), .i64Const 0, .i64GtS,
        .localGet base, .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet (base + 3), .i64Sub, .i64GtS,
        .i32And, .i32Eqz, .select,
        .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet (base + 3), .i64Const 0, .i64LtS,
        .localGet base, .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet (base + 3), .i64Sub, .i64LtS,
        .i32And, .i32Eqz, .select ]
      st.locals ((s0 ++ [.i64 a]) ++ [.i64 b])
      l1 (s0 ++ [.i64 (clampPack 64 true (WVal.s64 a + WVal.s64 b))]) := by
    apply fe_localSet hlt3
    apply fe_localSet (by simp [hlt0])
    change FlatExec _ l1 s0 _ _
    apply fe_localGet hl1_0; apply fe_localGet hl1_3; apply fe_i64Add
    apply fe_i64Const
    apply fe_localGet hl1_3; apply fe_i64Const; apply fe_i64GtS
    apply fe_localGet hl1_0; apply fe_i64Const; apply fe_localGet hl1_3; apply fe_i64Sub; apply fe_i64GtS
    apply fe_i32And; apply fe_i32Eqz; apply fe_select_i64
    apply fe_i64Const
    apply fe_localGet hl1_3; apply fe_i64Const; apply fe_i64LtS
    apply fe_localGet hl1_0; apply fe_i64Const; apply fe_localGet hl1_3; apply fe_i64Sub; apply fe_i64LtS
    apply fe_i32And; apply fe_i32Eqz; apply fe_select_i64
    rw [bv32_and_ite, bv32_and_ite, sel_not_bool, sel_not_bool, s64_zero]
    have hsat : (if !(decide (WVal.s64 b < 0) && decide (WVal.s64 a < WVal.s64 (BitVec.ofInt 64 (-(2 ^ 63 : Int)) - b))) then
        if !(decide (WVal.s64 b > 0) && decide (WVal.s64 a > WVal.s64 (BitVec.ofInt 64 (2 ^ 63 - 1) - b))) then
          a + b else BitVec.ofInt 64 (2 ^ 63 - 1)
        else BitVec.ofInt 64 (-(2 ^ 63 : Int))) =
        clampPack 64 true (WVal.s64 a + WVal.s64 b) := satAdd_i64_branchless a b
    rw [hsat]
    exact fe_nil
  rw [hm0, hm3] at hbody
  refine ⟨l1, by simp [l1], fun j hj => by
    simp [l1, List.getElem?_set_ne (show base ≠ j by omega),
      List.getElem?_set_ne (show base + 3 ≠ j by omega)], ?_⟩
  exact hfe mod pre post st hbody hpc rfl (by simpa [List.append_assoc] using hstack)

/-- Exact `stepN` execution of `i64` saturating `sub` tail in `compileBinopCode`
    matching `satSub_i64_branchless`. -/
theorem stepN_satSub64 (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (base : Nat) (a b : BitVec 64) (s0 : List WVal)
    (hbody : mod.funcBodies.getD st.func [] =
      pre ++ [ .localSet ((base + 3) % 4294967296), .localSet (base % 4294967296),
        .localGet (base % 4294967296), .localGet ((base + 3) % 4294967296), .i64Sub,
        .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet ((base + 3) % 4294967296), .i64Const 0, .i64LtS,
        .localGet (base % 4294967296), .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet ((base + 3) % 4294967296), .i64Add, .i64GtS,
        .i32And, .i32Eqz, .select,
        .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet ((base + 3) % 4294967296), .i64Const 0, .i64GtS,
        .localGet (base % 4294967296), .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet ((base + 3) % 4294967296), .i64Add, .i64LtS,
        .i32And, .i32Eqz, .select ] ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i64 a, .i64 b])
    (hblen : base + 10 ≤ st.locals.length)
    (hb32 : base + 10 < 4294967296) :
    ∃ locs',
      locs'.length = st.locals.length ∧
      (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod 29 st =
        some { st with
          pc := pre.length + 29,
          locals := locs',
          stack := s0 ++ [.i64 (clampPack 64 true (WVal.s64 a - WVal.s64 b))] } := by
  have hm0 : base % 4294967296 = base := Nat.mod_eq_of_lt (by omega)
  have hm3 : (base + 3) % 4294967296 = base + 3 := Nat.mod_eq_of_lt (by omega)
  have hlt0 : base < st.locals.length := by omega
  have hlt3 : base + 3 < st.locals.length := by omega
  let l1 := (st.locals.set (base + 3) (.i64 b)).set base (.i64 a)
  have hl1_0 : l1[base]? = some (.i64 a) := by simp [l1, hlt0]
  have hl1_3 : l1[base + 3]? = some (.i64 b) := by
    simp [l1, List.getElem?_set_ne (show base ≠ base + 3 by omega), hlt3]
  have hfe : FlatExec
      [ .localSet (base + 3), .localSet base,
        .localGet base, .localGet (base + 3), .i64Sub,
        .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet (base + 3), .i64Const 0, .i64LtS,
        .localGet base, .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)),
        .localGet (base + 3), .i64Add, .i64GtS,
        .i32And, .i32Eqz, .select,
        .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet (base + 3), .i64Const 0, .i64GtS,
        .localGet base, .i64Const (BitVec.ofInt 64 (-(2 ^ 63 : Int))),
        .localGet (base + 3), .i64Add, .i64LtS,
        .i32And, .i32Eqz, .select ]
      st.locals ((s0 ++ [.i64 a]) ++ [.i64 b])
      l1 (s0 ++ [.i64 (clampPack 64 true (WVal.s64 a - WVal.s64 b))]) := by
    apply fe_localSet hlt3
    apply fe_localSet (by simp [hlt0])
    change FlatExec _ l1 s0 _ _
    apply fe_localGet hl1_0; apply fe_localGet hl1_3; apply fe_i64Sub
    apply fe_i64Const
    apply fe_localGet hl1_3; apply fe_i64Const; apply fe_i64LtS
    apply fe_localGet hl1_0; apply fe_i64Const; apply fe_localGet hl1_3; apply fe_i64Add; apply fe_i64GtS
    apply fe_i32And; apply fe_i32Eqz; apply fe_select_i64
    apply fe_i64Const
    apply fe_localGet hl1_3; apply fe_i64Const; apply fe_i64GtS
    apply fe_localGet hl1_0; apply fe_i64Const; apply fe_localGet hl1_3; apply fe_i64Add; apply fe_i64LtS
    apply fe_i32And; apply fe_i32Eqz; apply fe_select_i64
    rw [bv32_and_ite, bv32_and_ite, sel_not_bool, sel_not_bool, s64_zero]
    have hsat : (if !(decide (WVal.s64 b > 0) && decide (WVal.s64 a < WVal.s64 (BitVec.ofInt 64 (-(2 ^ 63 : Int)) + b))) then
        if !(decide (WVal.s64 b < 0) && decide (WVal.s64 a > WVal.s64 (BitVec.ofInt 64 (2 ^ 63 - 1) + b))) then
          a - b else BitVec.ofInt 64 (2 ^ 63 - 1)
        else BitVec.ofInt 64 (-(2 ^ 63 : Int))) =
        clampPack 64 true (WVal.s64 a - WVal.s64 b) := satSub_i64_branchless a b
    rw [hsat]
    exact fe_nil
  rw [hm0, hm3] at hbody
  refine ⟨l1, by simp [l1], fun j hj => by
    simp [l1, List.getElem?_set_ne (show base ≠ j by omega),
      List.getElem?_set_ne (show base + 3 ≠ j by omega)], ?_⟩
  exact hfe mod pre post st hbody hpc rfl (by simpa [List.append_assoc] using hstack)

/-- Exact `stepN` execution of `compileSatMul64Instrs base` matching
    `satMul_i64_split32` and `fixMul .i64`. -/
theorem stepN_satMul64 (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (base : Nat) (a b : BitVec 64) (s0 : List WVal)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ compileSatMul64Instrs base ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i64 a, .i64 b])
    (hblen : base + 10 ≤ st.locals.length)
    (hb32 : base + 10 < 4294967296) :
    ∃ locs',
      locs'.length = st.locals.length ∧
      (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod (compileSatMul64Instrs base).length st =
        some { st with
          pc := pre.length + (compileSatMul64Instrs base).length,
          locals := locs',
          stack := s0 ++ [.i64 (clampPack 64 true (WVal.s64 a * WVal.s64 b))] } := by
  have hm0 : base % 4294967296 = base := Nat.mod_eq_of_lt (by omega)
  have hm1 : (base + 1) % 4294967296 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm2 : (base + 2) % 4294967296 = base + 2 := Nat.mod_eq_of_lt (by omega)
  have hm3 : (base + 3) % 4294967296 = base + 3 := Nat.mod_eq_of_lt (by omega)
  have hm5 : (base + 5) % 4294967296 = base + 5 := Nat.mod_eq_of_lt (by omega)
  have hm6 : (base + 6) % 4294967296 = base + 6 := Nat.mod_eq_of_lt (by omega)
  have hm7 : (base + 7) % 4294967296 = base + 7 := Nat.mod_eq_of_lt (by omega)
  have hm8 : (base + 8) % 4294967296 = base + 8 := Nat.mod_eq_of_lt (by omega)
  have hm9 : (base + 9) % 4294967296 = base + 9 := Nat.mod_eq_of_lt (by omega)
  have hsh32 : (32 : BitVec 64).toNat % 64 = 32 := by decide
  have h263 : (BitVec.ofNat 64 (2 ^ 63)).toNat = 2 ^ 63 := by decide
  let negA : Bool := decide (WVal.s64 a < 0)
  let negB : Bool := decide (WVal.s64 b < 0)
  let ua : BitVec 64 := if negA then 0 - a else a
  let ub : BitVec 64 := if negB then 0 - b else b
  let ahi : BitVec 64 := ua >>> 32
  let alo : BitVec 64 := ua &&& BitVec.ofNat 64 (2 ^ 32 - 1)
  let bhi : BitVec 64 := ub >>> 32
  let blo : BitVec 64 := ub &&& BitVec.ofNat 64 (2 ^ 32 - 1)
  let bothHi : Bool := decide (ahi ≠ 0) && decide (bhi ≠ 0)
  let mid : BitVec 64 := ahi * blo + alo * bhi
  let midOv : Bool := decide (mid >>> 32 ≠ 0)
  let plo : BitVec 64 := alo * blo
  let p : BitVec 64 := plo + (mid <<< 32)
  let carry : Bool := decide (p.toNat < plo.toNat)
  let ov64 : Bool := bothHi || midOv || carry
  let negRes : Bool := negA != negB
  let max64 : BitVec 64 := BitVec.ofInt 64 (2 ^ 63 - 1)
  let min64 : BitVec 64 := BitVec.ofInt 64 (-(2 ^ 63 : Int))
  let posRes : BitVec 64 := if (ov64 || decide (p.toNat ≥ 2 ^ 63)) then max64 else p
  let negResV : BitVec 64 := if (ov64 || decide (p.toNat > 2 ^ 63)) then min64 else 0 - p
  let c1 : List AuditInstr := [
    .localSet (base + 3), .localSet base,
    .localGet base, .i64Const 0, .i64LtS, .localSet (base + 1),
    .localGet (base + 3), .i64Const 0, .i64LtS, .localSet (base + 2),
    .localGet (base + 1), .localGet (base + 2), .i32Xor, .localSet (base + 9),
    .i64Const 0, .localGet base, .i64Sub, .localGet base, .localGet (base + 1), .select, .localSet base,
    .i64Const 0, .localGet (base + 3), .i64Sub, .localGet (base + 3), .localGet (base + 2), .select, .localSet (base + 3) ]
  let c2 : List AuditInstr := [
    .localGet base, .i64Const 32, .i64ShrU, .localSet (base + 5),
    .localGet base, .i64Const (BitVec.ofNat 64 (2 ^ 32 - 1)), .i64And, .localSet (base + 6),
    .localGet (base + 3), .i64Const 32, .i64ShrU, .localSet (base + 7),
    .localGet (base + 3), .i64Const (BitVec.ofNat 64 (2 ^ 32 - 1)), .i64And, .localSet (base + 8) ]
  let c3 : List AuditInstr := [
    .localGet (base + 5), .localGet (base + 8), .i64Mul,
    .localGet (base + 6), .localGet (base + 7), .i64Mul, .i64Add, .localSet base,
    .localGet (base + 6), .localGet (base + 8), .i64Mul, .localSet (base + 3),
    .localGet (base + 3), .localGet base, .i64Const 32, .i64Shl, .i64Add, .localSet (base + 6),
    .localGet (base + 5), .i64Const 0, .i64Ne,
    .localGet (base + 7), .i64Const 0, .i64Ne, .i32And,
    .localGet base, .i64Const 32, .i64ShrU, .i64Const 0, .i64Ne, .i32Or,
    .localGet (base + 6), .localGet (base + 3), .i64LtU, .i32Or, .localSet (base + 1) ]
  let c4 : List AuditInstr := [
    .i64Const min64,
    .i64Const 0, .localGet (base + 6), .i64Sub,
    .localGet (base + 1), .localGet (base + 6), .i64Const (BitVec.ofNat 64 (2 ^ 63)), .i64GtU, .i32Or,
    .select,
    .i64Const max64,
    .localGet (base + 6),
    .localGet (base + 1), .localGet (base + 6), .i64Const (BitVec.ofNat 64 (2 ^ 63)), .i64GeU, .i32Or,
    .select,
    .localGet (base + 9), .select ]
  have hcode : compileSatMul64Instrs base = c1 ++ c2 ++ c3 ++ c4 := by
    simp only [compileSatMul64Instrs, c1, c2, c3, c4, min64, max64,
      hm0, hm1, hm2, hm3, hm5, hm6, hm7, hm8, hm9, List.cons_append, List.nil_append]
  -- Stage 1
  let l1 := ((((((st.locals.set (base + 3) (.i64 b)).set base (.i64 a)).set
    (base + 1) (.i32 (if WVal.s64 a < 0 then 1 else 0))).set
    (base + 2) (.i32 (if WVal.s64 b < 0 then 1 else 0))).set
    (base + 9) (.i32 (if negRes then 1 else 0))).set base (.i64 ua)).set (base + 3) (.i64 ub)
  have hl1_len : l1.length = st.locals.length := by simp [l1]
  have hl1_0 : l1[base]? = some (.i64 ua) := by
    simp [l1, List.getElem?_set_ne (show base + 3 ≠ base by omega), show base < st.locals.length by omega]
  have hl1_3 : l1[base + 3]? = some (.i64 ub) := by
    simp [l1, show base + 3 < st.locals.length by omega]
  have hl1_9 : l1[base + 9]? = some (.i32 (if negRes then 1 else 0)) := by
    simp [l1, List.getElem?_set_ne (show base + 3 ≠ base + 9 by omega),
      List.getElem?_set_ne (show base ≠ base + 9 by omega), show base + 9 < st.locals.length by omega]
  have hl1_pres : ∀ j < base, l1[j]? = st.locals[j]? := by
    intro j hj
    simp [l1, List.getElem?_set_ne (show base + 3 ≠ j by omega),
      List.getElem?_set_ne (show base ≠ j by omega),
      List.getElem?_set_ne (show base + 9 ≠ j by omega),
      List.getElem?_set_ne (show base + 2 ≠ j by omega),
      List.getElem?_set_ne (show base + 1 ≠ j by omega)]
  have hfe1 : FlatExec c1 st.locals ((s0 ++ [.i64 a]) ++ [.i64 b]) l1 s0 := by
    dsimp only [c1]
    apply fe_localSet (by omega)
    apply fe_localSet (by simp; omega)
    apply fe_localGet (List.getElem?_set_self (by simp; omega)); apply fe_i64Const; apply fe_i64LtS; rw [s64_zero]; apply fe_localSet (by simp; omega)
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
    apply fe_i64Const; apply fe_i64LtS; rw [s64_zero]; apply fe_localSet (by simp; omega)
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp; omega))
    apply fe_localGet (List.getElem?_set_self (by simp; omega))
    apply fe_i32Xor
    rw [bv32_xor_ite]
    apply fe_localSet (by simp; omega)
    apply fe_i64Const
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
      List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp; omega))
    apply fe_i64Sub
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
      List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp; omega))
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp; omega))
    apply fe_select_i64
    rw [sel_prop]
    apply fe_localSet (by simp; omega)
    apply fe_i64Const
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
      List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
    apply fe_i64Sub
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
      List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp; omega))
    apply fe_select_i64
    rw [sel_prop]
    apply fe_localSet (by simp; omega)
    exact fe_nil
  -- Stage 2
  let l2 := (((l1.set (base + 5) (.i64 ahi)).set (base + 6) (.i64 alo)).set
    (base + 7) (.i64 bhi)).set (base + 8) (.i64 blo)
  have hl2_len : l2.length = st.locals.length := by simp [l2, hl1_len]
  have hl2_5 : l2[base + 5]? = some (.i64 ahi) := by
    simp [l2, hl1_len, List.getElem?_set_ne (show base + 8 ≠ base + 5 by omega),
      List.getElem?_set_ne (show base + 7 ≠ base + 5 by omega),
      List.getElem?_set_ne (show base + 6 ≠ base + 5 by omega), show base + 5 < st.locals.length by omega]
  have hl2_6 : l2[base + 6]? = some (.i64 alo) := by
    simp [l2, hl1_len, List.getElem?_set_ne (show base + 8 ≠ base + 6 by omega),
      List.getElem?_set_ne (show base + 7 ≠ base + 6 by omega), show base + 6 < st.locals.length by omega]
  have hl2_7 : l2[base + 7]? = some (.i64 bhi) := by
    simp [l2, hl1_len, List.getElem?_set_ne (show base + 8 ≠ base + 7 by omega),
      show base + 7 < st.locals.length by omega]
  have hl2_8 : l2[base + 8]? = some (.i64 blo) := by
    simp [l2, hl1_len, show base + 8 < st.locals.length by omega]
  have hl2_9 : l2[base + 9]? = some (.i32 (if negRes then 1 else 0)) := by
    simp [l2, hl1_9, List.getElem?_set_ne (show base + 8 ≠ base + 9 by omega),
      List.getElem?_set_ne (show base + 7 ≠ base + 9 by omega),
      List.getElem?_set_ne (show base + 6 ≠ base + 9 by omega),
      List.getElem?_set_ne (show base + 5 ≠ base + 9 by omega)]
  have hl2_pres : ∀ j < base, l2[j]? = st.locals[j]? := by
    intro j hj
    rw [← hl1_pres j hj]
    simp [l2, List.getElem?_set_ne (show base + 8 ≠ j by omega),
      List.getElem?_set_ne (show base + 7 ≠ j by omega),
      List.getElem?_set_ne (show base + 6 ≠ j by omega),
      List.getElem?_set_ne (show base + 5 ≠ j by omega)]
  have hfe2 : FlatExec c2 l1 s0 l2 s0 := by
    dsimp only [c2]
    apply fe_localGet hl1_0; apply fe_i64Const; apply fe_i64ShrU; rw [hsh32]; apply fe_localSet (by simp [hl1_len]; omega)
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact hl1_0)
    apply fe_i64Const; apply fe_i64And; apply fe_localSet (by simp [hl1_len]; omega)
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact hl1_3)
    apply fe_i64Const; apply fe_i64ShrU; rw [hsh32]; apply fe_localSet (by simp [hl1_len]; omega)
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
      List.getElem?_set_ne (by omega)]; exact hl1_3)
    apply fe_i64Const; apply fe_i64And; apply fe_localSet (by simp [hl1_len]; omega)
    exact fe_nil
  -- Stage 3
  let l3 := (((l2.set base (.i64 mid)).set (base + 3) (.i64 plo)).set
    (base + 6) (.i64 p)).set (base + 1) (.i32 (if ov64 then 1 else 0))
  have hl3_len : l3.length = st.locals.length := by simp [l3, hl2_len]
  have hl3_1 : l3[base + 1]? = some (.i32 (if ov64 then 1 else 0)) := by
    simp [l3, hl2_len, show base + 1 < st.locals.length by omega]
  have hl3_6 : l3[base + 6]? = some (.i64 p) := by
    simp [l3, hl2_len, List.getElem?_set_ne (show base + 1 ≠ base + 6 by omega),
      show base + 6 < st.locals.length by omega]
  have hl3_9 : l3[base + 9]? = some (.i32 (if negRes then 1 else 0)) := by
    simp [l3, hl2_9, List.getElem?_set_ne (show base + 1 ≠ base + 9 by omega),
      List.getElem?_set_ne (show base + 6 ≠ base + 9 by omega),
      List.getElem?_set_ne (show base + 3 ≠ base + 9 by omega),
      List.getElem?_set_ne (show base ≠ base + 9 by omega)]
  have hl3_pres : ∀ j < base, l3[j]? = st.locals[j]? := by
    intro j hj
    rw [← hl2_pres j hj]
    simp [l3, List.getElem?_set_ne (show base + 1 ≠ j by omega),
      List.getElem?_set_ne (show base + 6 ≠ j by omega),
      List.getElem?_set_ne (show base + 3 ≠ j by omega),
      List.getElem?_set_ne (show base ≠ j by omega)]
  have hfe3 : FlatExec c3 l2 s0 l3 s0 := by
    dsimp only [c3]
    apply fe_localGet hl2_5; apply fe_localGet hl2_8; apply fe_i64Mul
    apply fe_localGet hl2_6; apply fe_localGet hl2_7; apply fe_i64Mul
    apply fe_i64Add; apply fe_localSet (by simp [hl2_len]; omega)
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact hl2_6)
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact hl2_8)
    apply fe_i64Mul; apply fe_localSet (by simp [hl2_len]; omega)
    apply fe_localGet (List.getElem?_set_self (by simp [hl2_len]; omega))
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp [hl2_len]; omega))
    apply fe_i64Const; apply fe_i64Shl; rw [hsh32]; apply fe_i64Add; apply fe_localSet (by simp [hl2_len]; omega)
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
      List.getElem?_set_ne (by omega)]; exact hl2_5)
    apply fe_i64Const; apply fe_i64Ne
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
      List.getElem?_set_ne (by omega)]; exact hl2_7)
    apply fe_i64Const; apply fe_i64Ne; apply fe_i32And; rw [bv32_and_ite]
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp [hl2_len]; omega))
    apply fe_i64Const; apply fe_i64ShrU; rw [hsh32]; apply fe_i64Const; apply fe_i64Ne; apply fe_i32Or; rw [bv32_or_bool]
    apply fe_localGet (List.getElem?_set_self (by simp [hl2_len]; omega))
    apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp [hl2_len]; omega))
    apply fe_i64LtU; apply fe_i32Or; rw [bv32_or_bool]
    apply fe_localSet (by simp [hl2_len]; omega)
    exact fe_nil
  -- Stage 4
  have hfe4 : FlatExec c4 l3 s0 l3 (s0 ++ [.i64 (clampPack 64 true (WVal.s64 a * WVal.s64 b))]) := by
    dsimp only [c4]
    apply fe_i64Const
    apply fe_i64Const; apply fe_localGet hl3_6; apply fe_i64Sub
    apply fe_localGet hl3_1; apply fe_localGet hl3_6; apply fe_i64Const; apply fe_i64GtU
    rw [h263]; apply fe_i32Or; rw [bv32_or_bool]; apply fe_select_i64; rw [sel_bool]
    apply fe_i64Const
    apply fe_localGet hl3_6
    apply fe_localGet hl3_1; apply fe_localGet hl3_6; apply fe_i64Const; apply fe_i64GeU
    rw [h263]; apply fe_i32Or; rw [bv32_or_bool]; apply fe_select_i64; rw [sel_bool]
    apply fe_localGet hl3_9; apply fe_select_i64; rw [sel_bool]
    have hres_eq := satMul_i64_split32 a b
    rw [← hres_eq]
    exact fe_nil
  have hfe : FlatExec (compileSatMul64Instrs base) st.locals ((s0 ++ [.i64 a]) ++ [.i64 b])
      l3 (s0 ++ [.i64 (clampPack 64 true (WVal.s64 a * WVal.s64 b))]) := by
    rw [hcode]
    exact fe_append (fe_append (fe_append hfe1 hfe2) hfe3) hfe4
  exact ⟨l3, hl3_len, hl3_pres,
    hfe mod pre post st hbody hpc rfl (by simpa [List.append_assoc] using hstack)⟩

/-! ## 3. `matchTables_loop` and certified `stepN_divRem64` -/

/-- Exact `end` lookup for an embedded `loop ... end_` at `pre.length`. -/
theorem matchTables_loop (pre inner post : List AuditInstr)
    (hinner : IsBalanced inner) (hpre : PreOk pre) :
    let body := pre ++ ([.loop [] []] ++ inner ++ [.end_]) ++ post
    tableLookup (matchTables body).1 pre.length =
      some (pre.length + 1 + inner.length) := by
  obtain ⟨stack, ends, elses, hstack, hrun⟩ := hpre
  intro body
  have hlen : pre.length ≤ body.length + 1 := by
    simp only [body, List.length_append]; omega
  have h1 : matchTables body =
      matchTablesAux (body.length + 1 - pre.length) pre.length
        (([.loop [] []] ++ inner ++ [.end_]) ++ post) stack ends elses := by
    unfold matchTables
    have h0 := hrun (body.length + 1)
      (([.loop [] []] ++ inner ++ [.end_]) ++ post) hlen
    have hba : pre ++ ([.loop [] []] ++ inner ++ [.end_]) ++ post =
        pre ++ (([.loop [] []] ++ inner ++ [.end_]) ++ post) := by
      simp [List.append_assoc]
    simpa only [body, hba] using h0
  have hrem : body.length + 1 - pre.length =
      (1 + inner.length + 1 + post.length) + 1 := by
    simp only [body, List.length_append, List.length_singleton]; omega
  rw [h1, hrem]
  have hcons : ([AuditInstr.loop [] []] ++ inner ++ [.end_]) ++ post =
      .loop [] [] :: (inner ++ (.end_ :: post)) := by
    simp [List.append_assoc]
  rw [hcons, matchTablesAux]
  obtain ⟨ei, li, hei, hli, hmi⟩ := matchTablesAux_balanced hinner (pre.length + 1)
  rw [hmi (1 + inner.length + 1 + post.length) (.end_ :: post)
    (pre.length :: stack) ends elses (by omega)]
  have hrem1 : 1 + inner.length + 1 + post.length - inner.length =
      (1 + post.length) + 1 := by omega
  rw [hrem1, matchTablesAux]
  have htail := matchTablesAux_keys_ge (1 + post.length)
    (pre.length + 1 + inner.length + 1) post stack
    ((pre.length, pre.length + 1 + inner.length) :: (ei ++ ends))
    (li ++ elses)
    (by intro s hs; have := hstack s hs; omega)
    pre.length
    (by intro s hs; have := hstack s hs; omega)
    (by omega)
  rw [htail.1, tableLookup_cons_eq]

/-- BitVec 64 conversion of Euclidean `div`/`rem` result from `(q, r)` of `(|a|, |b|)`
    for `b ≠ 0`, matching `adjust` in `compileDivRem64Instrs`. -/
theorem bv64_divRem_adjust (a b q r : BitVec 64) (hb : b ≠ 0)
    (hq : q.toNat = (WVal.s64 a).natAbs / (WVal.s64 b).natAbs)
    (hr : r.toNat = (WVal.s64 a).natAbs % (WVal.s64 b).natAbs) :
    let negA : Bool := decide (WVal.s64 a < 0)
    let negB : Bool := decide (WVal.s64 b < 0)
    let den : BitVec 64 := if negB then 0 - b else b
    let remAdj : BitVec 64 := if (negA && decide (r ≠ 0)) then den - r else r
    let q' : BitVec 64 := if (negA && decide (r ≠ 0)) then q + 1 else q
    let posQ : BitVec 64 :=
      if q' = BitVec.ofNat 64 (2 ^ 63) then BitVec.ofInt 64 (2 ^ 63 - 1) else q'
    let divAdj : BitVec 64 := if (negA != negB) then 0 - q' else posQ
    divAdj = clampPack 64 true (WVal.s64 a / WVal.s64 b) ∧
    remAdj = clampPack 64 true (WVal.s64 a % WVal.s64 b) := by
  intro negA negB den remAdj q' posQ divAdj
  have ha := s64_range a
  have hbr := s64_range b
  have hbZ : WVal.s64 b ≠ 0 := by
    intro hz
    apply hb
    apply s64_injective
    rw [hz, s64_zero]
  have hden : den.toNat = (WVal.s64 b).natAbs := by
    simpa [den, negB] using abs_bv64_toNat b
  have hden_pos : 0 < (WVal.s64 b).natAbs := Int.natAbs_pos.mpr hbZ
  have hden_le : (WVal.s64 b).natAbs ≤ 2 ^ 63 := by omega
  have hnum_le : (WVal.s64 a).natAbs ≤ 2 ^ 63 := by omega
  have hq_le : q.toNat ≤ 2 ^ 63 := by
    rw [hq]; exact Nat.le_trans (Nat.div_le_self _ _) hnum_le
  have hr_lt : r.toNat < (WVal.s64 b).natAbs := by
    rw [hr]; exact Nat.mod_lt _ hden_pos
  have hr_nz : decide (r ≠ 0) = true ↔ (WVal.s64 a).natAbs % (WVal.s64 b).natAbs ≠ 0 := by
    simp only [decide_eq_true_eq, ne_eq]
    constructor
    · intro hne h0; apply hne; apply BitVec.eq_of_toNat_eq; simp [hr, h0]
    · intro hne h0; apply hne; rw [← hr, h0]; rfl
  have hed := ediv_emod_from_unsigned (WVal.s64 a) (WVal.s64 b) hbZ
  dsimp only at hed
  have hdiv_to_s64 : ∀ (z : Int), -(2 ^ 63 : Int) ≤ z → z ≤ 2 ^ 63 - 1 →
      clampPack 64 true z = BitVec.ofInt 64 z := by
    intro z hlo hhi
    simp only [clampPack, show (64 : Nat) ≠ 0 by decide, ↓reduceIte, show (64 - 1 : Nat) = 63 by decide]
    congr 1; omega
  have hofNat_ofInt : ∀ (n : Nat), n < 2 ^ 63 → BitVec.ofNat 64 n = BitVec.ofInt 64 (n : Int) := by
    intro n hn
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_ofNat, BitVec.toNat_ofInt]
    have hmod : ((n : Int) % ((2 ^ 64 : Nat) : Int)).toNat = n := by omega
    rw [hmod, Nat.mod_eq_of_lt (by omega)]
  have hneg_ofInt : ∀ (v : BitVec 64), v.toNat ≤ 2 ^ 63 →
      0 - v = BitVec.ofInt 64 (-(v.toNat : Int)) := by
    intro v hv
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_sub, BitVec.toNat_ofInt]
    have h0 : (0 : BitVec 64).toNat = 0 := rfl
    rw [h0]
    by_cases hv0 : v.toNat = 0
    · simp [hv0]
    · have hmod : ((-(v.toNat : Int)) % ((2 ^ 64 : Nat) : Int)).toNat = 2 ^ 64 - v.toNat := by omega
      rw [hmod]
      omega
  constructor
  · -- divAdj
    rw [hed.1]
    have hq'_nat : q'.toNat =
        if negA && decide (r ≠ 0) then (WVal.s64 a).natAbs / (WVal.s64 b).natAbs + 1
        else (WVal.s64 a).natAbs / (WVal.s64 b).natAbs := by
      dsimp only [q']
      split
      · rename_i hcond
        have hlt263 : q.toNat < 2 ^ 63 := by
          have hr1 : 0 < (WVal.s64 a).natAbs % (WVal.s64 b).natAbs := by
            have := hr_nz.mp (Bool.and_eq_true _ _ |>.mp hcond).2; omega
          have hd2 : 2 ≤ (WVal.s64 b).natAbs := by omega
          rw [hq]
          have := Nat.div_le_div_left (a := (WVal.s64 a).natAbs) hd2 (by decide : 0 < 2)
          omega
        rw [BitVec.toNat_add, show (1 : BitVec 64).toNat = 1 from rfl, hq]
        exact Nat.mod_eq_of_lt (by omega)
      · exact hq
    have hq'_le : q'.toNat ≤ 2 ^ 63 := by
      rw [hq'_nat]; split
      · rename_i hcond
        have hr1 : 0 < (WVal.s64 a).natAbs % (WVal.s64 b).natAbs := by
          have := hr_nz.mp (Bool.and_eq_true _ _ |>.mp hcond).2; omega
        have hd2 : 2 ≤ (WVal.s64 b).natAbs := by omega
        have := Nat.div_le_div_left (a := (WVal.s64 a).natAbs) hd2 (by decide : 0 < 2)
        omega
      · exact Nat.le_trans (Nat.div_le_self _ _) hnum_le
    have hq_eq_263 : q' = BitVec.ofNat 64 (2 ^ 63) ↔ q'.toNat = 2 ^ 63 := by
      constructor
      · intro h; rw [h]; decide
      · intro h; apply BitVec.eq_of_toNat_eq; rw [h]; decide
    by_cases ha0 : 0 ≤ WVal.s64 a
    · have hna : negA = false := by simp [negA]; omega
      have hq'v : q'.toNat = (WVal.s64 a).natAbs / (WVal.s64 b).natAbs := by
        rw [hq'_nat, hna]; simp
      have hq'lt : q'.toNat < 2 ^ 63 := by
        rw [hq'v]; have : (WVal.s64 a).natAbs < 2 ^ 63 := by omega
        exact Nat.lt_of_le_of_lt (Nat.div_le_self _ _) this
      by_cases hbp : 0 < WVal.s64 b
      · have hnb : negB = false := by simp [negB]; omega
        simp only [divAdj, posQ, hna, hnb, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, ha0, hbp]
        have hne263 : q' ≠ BitVec.ofNat 64 (2 ^ 63) := fun heq => by
          have := hq_eq_263.mp heq; omega
        simp only [hne263, ↓reduceIte]
        rw [hdiv_to_s64 _ (by omega) (by omega), ← hq'v, ← hofNat_ofInt q'.toNat hq'lt]
        apply BitVec.eq_of_toNat_eq; simp [Nat.mod_eq_of_lt q'.isLt]
      · have hnb : negB = true := by simp [negB]; omega
        simp only [divAdj, hna, hnb, show (false != true) = true by decide, ↓reduceIte, ha0, hbp]
        rw [hdiv_to_s64 _ (by omega) (by omega), hneg_ofInt q' (by omega), hq'v]
    · have hna : negA = true := by simp [negA]; omega
      by_cases hr0 : (WVal.s64 a).natAbs % (WVal.s64 b).natAbs = 0
      · have hrnz : decide (r ≠ 0) = false := by
          cases h : decide (r ≠ 0)
          · rfl
          · exact absurd hr0 (hr_nz.mp h)
        have hq'v : q'.toNat = (WVal.s64 a).natAbs / (WVal.s64 b).natAbs := by
          rw [hq'_nat, hna, hrnz]; simp
        by_cases hbp : 0 < WVal.s64 b
        · have hnb : negB = false := by simp [negB]; omega
          simp only [divAdj, hna, hnb, show (true != false) = true by decide, ↓reduceIte, ha0, hbp, hr0, Int.natCast_eq_zero]
          rw [hdiv_to_s64 _ (by omega) (by omega), hneg_ofInt q' hq'_le, hq'v]
        · have hnb : negB = true := by simp [negB]; omega
          simp only [divAdj, posQ, hna, hnb, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, ha0, hbp, hr0, Int.natCast_eq_zero]
          by_cases h263 : q' = BitVec.ofNat 64 (2 ^ 63)
          · simp only [h263, ↓reduceIte]
            have hqv263 : (WVal.s64 a).natAbs / (WVal.s64 b).natAbs = 2 ^ 63 := by
              rw [← hq'v]; exact hq_eq_263.mp h263
            rw [hqv263]; unfold clampPack; decide
          · simp only [h263, ↓reduceIte]
            have hq'lt : q'.toNat < 2 ^ 63 := by
              have hne : q'.toNat ≠ 2 ^ 63 := fun h => h263 (hq_eq_263.mpr h)
              omega
            rw [hdiv_to_s64 _ (by omega) (by omega), ← hq'v, ← hofNat_ofInt q'.toNat hq'lt]
            apply BitVec.eq_of_toNat_eq; simp [Nat.mod_eq_of_lt q'.isLt]
      · have hrnz : decide (r ≠ 0) = true := hr_nz.mpr hr0
        have hneZ : ¬(((WVal.s64 a).natAbs % (WVal.s64 b).natAbs : Nat) : Int) = 0 := by omega
        have hq'v : q'.toNat = (WVal.s64 a).natAbs / (WVal.s64 b).natAbs + 1 := by
          rw [hq'_nat, hna, hrnz]; simp
        have hq'lt : q'.toNat ≤ 2 ^ 63 - 1 := by
          have hd2 : 2 ≤ (WVal.s64 b).natAbs := by omega
          have := Nat.div_le_div_left (a := (WVal.s64 a).natAbs) hd2 (by decide : 0 < 2)
          omega
        by_cases hbp : 0 < WVal.s64 b
        · have hnb : negB = false := by simp [negB]; omega
          simp only [divAdj, hna, hnb, show (true != false) = true by decide, ↓reduceIte, ha0, hbp, hneZ]
          rw [hdiv_to_s64 _ (by omega) (by omega), hneg_ofInt q' (by omega), hq'v]
          simp [Int.natCast_add]
        · have hnb : negB = true := by simp [negB]; omega
          simp only [divAdj, posQ, hna, hnb, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, ha0, hbp, hneZ]
          have hne263 : q' ≠ BitVec.ofNat 64 (2 ^ 63) := fun heq => by
            have := hq_eq_263.mp heq; omega
          simp only [hne263, ↓reduceIte]
          rw [hdiv_to_s64 _ (by omega) (by omega), ← Int.natCast_one, ← Int.natCast_add, ← hq'v,
            ← hofNat_ofInt q'.toNat (by omega)]
          apply BitVec.eq_of_toNat_eq; simp [Nat.mod_eq_of_lt q'.isLt]
  · -- remAdj
    rw [hed.2]
    have hrem_to_bv : ∀ (n : Nat), n < 2 ^ 63 →
        BitVec.ofNat 64 n = clampPack 64 true (n : Int) := by
      intro n hn
      rw [hdiv_to_s64 (n : Int) (by omega) (by omega), hofNat_ofInt n hn]
    by_cases ha0 : 0 ≤ WVal.s64 a
    · have hna : negA = false := by simp [negA]; omega
      simp only [remAdj, hna, Bool.false_and, Bool.false_eq_true, ↓reduceIte, ha0]
      rw [← hr, ← hrem_to_bv r.toNat (by omega)]
      apply BitVec.eq_of_toNat_eq; simp [Nat.mod_eq_of_lt r.isLt]
    · have hna : negA = true := by simp [negA]; omega
      by_cases hr0 : (WVal.s64 a).natAbs % (WVal.s64 b).natAbs = 0
      · have hrnz : decide (r ≠ 0) = false := by
          cases h : decide (r ≠ 0)
          · rfl
          · exact absurd hr0 (hr_nz.mp h)
        simp only [remAdj, hna, hrnz, Bool.and_false, Bool.false_eq_true, ↓reduceIte, ha0, hr0, Int.natCast_eq_zero]
        have hr_eq0 : r = 0 := BitVec.eq_of_toNat_eq (by simp [hr, hr0])
        rw [hr_eq0]; unfold clampPack; decide
      · have hrnz : decide (r ≠ 0) = true := hr_nz.mpr hr0
        have hneZ : ¬(((WVal.s64 a).natAbs % (WVal.s64 b).natAbs : Nat) : Int) = 0 := by omega
        simp only [remAdj, hna, hrnz, Bool.and_self, ↓reduceIte, ha0, hneZ]
        have hsub_nat : (den - r).toNat = (WVal.s64 b).natAbs - (WVal.s64 a).natAbs % (WVal.s64 b).natAbs := by
          rw [BitVec.toNat_sub, hden, hr]; omega
        have hsub_lt : (den - r).toNat < 2 ^ 63 := by omega
        have hsub_Z : (((WVal.s64 b).natAbs : Int) - (((WVal.s64 a).natAbs % (WVal.s64 b).natAbs : Nat) : Int)) =
            ((den - r).toNat : Int) := by omega
        rw [hsub_Z, ← hrem_to_bv (den - r).toNat hsub_lt]
        apply BitVec.eq_of_toNat_eq; simp [Nat.mod_eq_of_lt (den - r).isLt]

/-- Exact `stepN` execution of `compileDivRem64Instrs base isRem` for ALL
    `a b : BitVec 64` (including `b = 0`, `INT64_MIN / -1`, and negative operands). -/
theorem stepN_divRem64 (mod : AuditModule) (st : WState)
    (pre post : List AuditInstr) (base : Nat) (isRem : Bool)
    (a b : BitVec 64) (s0 : List WVal)
    (hpre : PreOk pre)
    (hbody : mod.funcBodies.getD st.func [] = pre ++ compileDivRem64Instrs base isRem ++ post)
    (hpc : st.pc = pre.length)
    (hstack : st.stack = s0 ++ [.i64 a, .i64 b])
    (hblen : base + 10 ≤ st.locals.length)
    (hb32 : base + 10 < 4294967296) :
    ∃ k locs',
      locs'.length = st.locals.length ∧
      (∀ j < base, locs'[j]? = st.locals[j]?) ∧
      stepN mod k st =
        some { st with
          pc := pre.length + (compileDivRem64Instrs base isRem).length,
          locals := locs',
          stack := s0 ++ [.i64 (if isRem then
            (if WVal.s64 b = 0 then 0 else clampPack 64 true (WVal.s64 a % WVal.s64 b))
          else
            (if WVal.s64 b = 0 then 0 else clampPack 64 true (WVal.s64 a / WVal.s64 b)))] } := by
  have hm0 : base % 4294967296 = base := Nat.mod_eq_of_lt (by omega)
  have hm1 : (base + 1) % 4294967296 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm2 : (base + 2) % 4294967296 = base + 2 := Nat.mod_eq_of_lt (by omega)
  have hm3 : (base + 3) % 4294967296 = base + 3 := Nat.mod_eq_of_lt (by omega)
  have hm5 : (base + 5) % 4294967296 = base + 5 := Nat.mod_eq_of_lt (by omega)
  have hm6 : (base + 6) % 4294967296 = base + 6 := Nat.mod_eq_of_lt (by omega)
  have hm7 : (base + 7) % 4294967296 = base + 7 := Nat.mod_eq_of_lt (by omega)
  have hm8 : (base + 8) % 4294967296 = base + 8 := Nat.mod_eq_of_lt (by omega)
  have hm9 : (base + 9) % 4294967296 = base + 9 := Nat.mod_eq_of_lt (by omega)
  -- Expose exact structural pieces of `compileDivRem64Instrs`
  let adjust : List AuditInstr :=
    if isRem then
      [.localGet (base + 3), .localGet (base + 6), .i64Sub,
       .localGet (base + 6),
       .localGet (base + 1), .localGet (base + 6), .i64Const 0, .i64Ne, .i32And,
       .select, .localSet (base + 5)]
    else
      [.localGet (base + 5), .i64Const 1, .i64Add,
       .localGet (base + 5),
       .localGet (base + 1), .localGet (base + 6), .i64Const 0, .i64Ne, .i32And,
       .select, .localSet (base + 5),
       .i64Const 0, .localGet (base + 5), .i64Sub,
       .i64Const (BitVec.ofInt 64 (2 ^ 63 - 1)), .localGet (base + 5),
       .localGet (base + 5), .i64Const (BitVec.ofNat 64 (2 ^ 63)), .i64Eq, .select,
       .localGet (base + 1), .localGet (base + 2), .i32Xor, .select, .localSet (base + 5)]
  let ifBody : List AuditInstr :=
    [.localGet (base + 6), .localGet (base + 3), .i64Sub, .localSet (base + 6),
     .localGet (base + 5), .i64Const 1, .localGet (base + 9), .i64ExtendI32S, .i64Shl,
     .i64Or, .localSet (base + 5)]
  let loopPre : List AuditInstr :=
    [.localGet (base + 9), .i32Eqz, .brIf 1,
     .localGet (base + 9), .i32Const 1, .i32Sub, .localSet (base + 9),
     .localGet (base + 6), .i64Const 1, .i64Shl,
     .localGet base, .localGet (base + 9), .i64ExtendI32S, .i64ShrU, .i64Const 1, .i64And,
     .i64Or, .localSet (base + 6),
     .localGet (base + 6), .localGet (base + 3), .i64GeU]
  let loopBody : List AuditInstr :=
    loopPre ++ [.if_ [] []] ++ ifBody ++ [.else_] ++ [] ++ [.end_] ++ [.br 0]
  let setupNZ : List AuditInstr :=
    [.localGet (base + 7), .i64Const 0, .i64LtS, .localSet (base + 1),
     .localGet (base + 8), .i64Const 0, .i64LtS, .localSet (base + 2),
     .i64Const 0, .localGet (base + 7), .i64Sub, .localGet (base + 7), .localGet (base + 1), .select, .localSet base,
     .i64Const 0, .localGet (base + 8), .i64Sub, .localGet (base + 8), .localGet (base + 2), .select, .localSet (base + 3),
     .i64Const 0, .localSet (base + 5),
     .i64Const 0, .localSet (base + 6),
     .i32Const 64, .localSet (base + 9)]
  let nonZeroBranch : List AuditInstr :=
    setupNZ ++ ([.block [] []] ++ ([.loop [] []] ++ loopBody ++ [.end_]) ++ [.end_]) ++ adjust
  let zeroBranch : List AuditInstr := [.i64Const 0, .localSet (base + 5)]
  let headCode : List AuditInstr := [.localSet (base + 8), .localSet (base + 7), .localGet (base + 8), .i64Eqz]
  have hcode : compileDivRem64Instrs base isRem =
      headCode ++ ([.if_ [] []] ++ zeroBranch ++ [.else_] ++ nonZeroBranch ++ [.end_]) ++ [.localGet (base + 5)] := by
    unfold compileDivRem64Instrs
    simp only [hm0, hm1, hm2, hm3, hm5, hm6, hm7, hm8, hm9,
      headCode, zeroBranch, nonZeroBranch, setupNZ, loopBody, loopPre, ifBody, adjust,
      List.append_assoc]
  -- Balancedness facts for `matchTables`
  have hbal_flat : ∀ L : List AuditInstr, (∀ i ∈ L, isFlatInstr i) → IsBalanced L := by
    intro L h
    induction L with
    | nil => exact .nil
    | cons x xs ih =>
        simpa using IsBalanced.append (.flat x (h x (by simp))) (ih (fun y hy => h y (by simp [hy])))
  have hbal_head : IsBalanced headCode := hbal_flat _ (by intro i hi; simp [headCode] at hi; rcases hi with rfl | rfl | rfl | rfl <;> trivial)
  have hbal_zero : IsBalanced zeroBranch := hbal_flat _ (by intro i hi; simp [zeroBranch] at hi; rcases hi with rfl | rfl <;> trivial)
  have hbal_setup : IsBalanced setupNZ := hbal_flat _ (by
    intro i hi; simp only [setupNZ, List.mem_cons, List.not_mem_nil, or_false] at hi
    repeat (first | (rcases hi with rfl | hi; trivial) | (subst hi; trivial)))
  have hbal_ifBody : IsBalanced ifBody := hbal_flat _ (by
    intro i hi; simp only [ifBody, List.mem_cons, List.not_mem_nil, or_false] at hi
    repeat (first | (rcases hi with rfl | hi; trivial) | (subst hi; trivial)))
  have hbal_loopPre : IsBalanced loopPre := hbal_flat _ (by
    intro i hi; simp only [loopPre, List.mem_cons, List.not_mem_nil, or_false] at hi
    repeat (first | (rcases hi with rfl | hi; trivial) | (subst hi; trivial)))
  have hbal_loopBody : IsBalanced loopBody := by
    have hif : IsBalanced ([.if_ [] []] ++ ifBody ++ [.else_] ++ [] ++ [.end_]) :=
      IsBalanced.ifElse hbal_ifBody .nil
    have hbr : IsBalanced [.br 0] := .flat (.br 0) trivial
    have h1 := IsBalanced.append (IsBalanced.append hbal_loopPre hif) hbr
    simpa [loopBody, List.append_assoc] using h1
  have hbal_adj : IsBalanced adjust := by
    cases isRem <;> exact hbal_flat _ (by
      intro i hi; simp only [adjust, ↓reduceIte, Bool.false_eq_true, List.mem_cons, List.not_mem_nil, or_false] at hi
      repeat (first | (rcases hi with rfl | hi; trivial) | (subst hi; trivial)))
  have hbal_nz : IsBalanced nonZeroBranch := by
    have hblk : IsBalanced ([.block [] []] ++ ([.loop [] []] ++ loopBody ++ [.end_]) ++ [.end_]) :=
      .block (.loop hbal_loopBody)
    exact IsBalanced.append (IsBalanced.append hbal_setup hblk) hbal_adj
  -- Step 1: execute `headCode`
  let l0 := (st.locals.set (base + 8) (.i64 b)).set (base + 7) (.i64 a)
  have hl0_len : l0.length = st.locals.length := by simp [l0]
  have hl0_7 : l0[base + 7]? = some (.i64 a) := by simp [l0, show base + 7 < st.locals.length by omega]
  have hl0_8 : l0[base + 8]? = some (.i64 b) := by
    simp [l0, List.getElem?_set_ne (show base + 7 ≠ base + 8 by omega),
      show base + 8 < st.locals.length by omega]
  have hl0_pres : ∀ j < base, l0[j]? = st.locals[j]? := by
    intro j hj
    simp [l0, List.getElem?_set_ne (show base + 7 ≠ j by omega),
      List.getElem?_set_ne (show base + 8 ≠ j by omega)]
  have hfe_head : FlatExec headCode st.locals ((s0 ++ [.i64 a]) ++ [.i64 b])
      l0 (s0 ++ [.i32 (if b = 0 then 1 else 0)]) := by
    dsimp only [headCode]
    apply fe_localSet (by omega)
    apply fe_localSet (by simp; omega)
    change FlatExec _ l0 s0 _ _
    apply fe_localGet hl0_8
    apply fe_i64Eqz
    exact fe_nil
  have hbody1 : mod.funcBodies.getD st.func [] =
      pre ++ headCode ++ (([.if_ [] []] ++ zeroBranch ++ [.else_] ++ nonZeroBranch ++ [.end_]) ++
        [.localGet (base + 5)] ++ post) := by
    rw [hcode] at hbody; simpa [List.append_assoc] using hbody
  have hs_head := hfe_head mod pre _ st hbody1 hpc rfl (by simpa [List.append_assoc] using hstack)
  -- `matchTables` for the outer `if_ [] []`
  have hpre_if : PreOk (pre ++ headCode) := preOk_append_balanced hpre hbal_head
  have hmt_outer := matchTables_ifElse (pre ++ headCode) zeroBranch nonZeroBranch
    ([.localGet (base + 5)] ++ post) hbal_zero hbal_nz hpre_if
  have hbody_outer : mod.funcBodies.getD st.func [] =
      (pre ++ headCode) ++ ([.if_ [] []] ++ zeroBranch ++ [.else_] ++ nonZeroBranch ++ [.end_]) ++
        ([.localGet (base + 5)] ++ post) := by
    rw [hcode] at hbody; simpa [List.append_assoc] using hbody
  have hmt_end : tableLookup (matchTables (mod.funcBodies.getD st.func [])).1 (pre ++ headCode).length =
      some ((pre ++ headCode).length + 1 + zeroBranch.length + 1 + nonZeroBranch.length) := by
    rw [hbody_outer]; exact hmt_outer.1
  have hmt_else : tableLookup (matchTables (mod.funcBodies.getD st.func [])).2 (pre ++ headCode).length =
      some ((pre ++ headCode).length + 1 + zeroBranch.length) := by
    rw [hbody_outer]; exact hmt_outer.2
  -- Case split on `b = 0`
  by_cases hb0 : b = 0
  · -- Branch: b = 0 -> zeroBranch -> result 0
    have hsb0 : WVal.s64 b = 0 := by rw [hb0]; exact s64_zero
    let st1 : WState := { st with pc := pre.length + headCode.length, locals := l0, stack := s0 ++ [.i32 (if b = 0 then 1 else 0)] }
    have hpc_if : (mod.funcBodies.getD st1.func [])[st1.pc]? = some (.if_ [] []) := by
      have h : st1.pc = (pre ++ headCode).length := by simp [st1]
      rw [h]; change (mod.funcBodies.getD st.func [])[(pre ++ headCode).length]? = _
      rw [hbody_outer]
      simpa [List.append_assoc] using getElem?_pre_single (pre ++ headCode) (.if_ [] [])
        (zeroBranch ++ [.else_] ++ nonZeroBranch ++ [.end_] ++ [.localGet (base + 5)] ++ post)
    let endPc := (pre ++ headCode).length + 1 + zeroBranch.length + 1 + nonZeroBranch.length
    let lblIf : WLabel := ⟨endPc + 1, 0, s0.length, false⟩
    have hstep_if : wasmStep mod st1 = .cont { st1 with
        pc := (pre ++ headCode).length + 1,
        stack := s0,
        labels := lblIf :: st.labels } := by
      unfold wasmStep
      simp only [hpc_if, st1, hb0, ↓reduceIte, popN_1, show (1 : BitVec 32) ≠ 0 by decide,
        List.length_nil, Nat.zero_le, Nat.sub_zero]
      have hlen_eq : pre.length + headCode.length = (pre ++ headCode).length := by simp
      rw [hlen_eq, hmt_end]
      rfl
    -- Execute `zeroBranch`
    let l_z := l0.set (base + 5) (.i64 0)
    have hfe_z : FlatExec zeroBranch l0 s0 l_z s0 := by
      dsimp only [zeroBranch]
      apply fe_i64Const
      apply fe_localSet (by simp [hl0_len]; omega)
      exact fe_nil
    let st2 : WState := { st1 with pc := (pre ++ headCode).length + 1, stack := s0, labels := lblIf :: st.labels }
    have hbody_z : mod.funcBodies.getD st2.func [] =
        (pre ++ headCode ++ [AuditInstr.if_ [] []]) ++ zeroBranch ++
          ([AuditInstr.else_] ++ nonZeroBranch ++ [AuditInstr.end_] ++ [AuditInstr.localGet (base + 5)] ++ post) := by
      change mod.funcBodies.getD st.func [] = _
      rw [hbody_outer]; simp [List.append_assoc]
    have hs_z := hfe_z mod (pre ++ headCode ++ [AuditInstr.if_ [] []]) _ st2 hbody_z
      (by simp [st2, List.length_append]; omega) rfl rfl
    -- Step `.else_` -> jump to `endPc + 1` and pop `lblIf`
    let st3 : WState := { st2 with pc := (pre ++ headCode ++ [AuditInstr.if_ [] []]).length + zeroBranch.length, locals := l_z, stack := s0 }
    have hpc_else : (mod.funcBodies.getD st3.func [])[st3.pc]? = some .else_ := by
      have hpc3 : st3.pc = (pre ++ headCode ++ [AuditInstr.if_ [] []] ++ zeroBranch).length := by
        simp [st3, List.length_append]; omega
      rw [hpc3]; change (mod.funcBodies.getD st.func [])[_]? = _
      rw [show mod.funcBodies.getD st.func [] =
        (pre ++ headCode ++ [AuditInstr.if_ [] []] ++ zeroBranch) ++ [AuditInstr.else_] ++
          (nonZeroBranch ++ [AuditInstr.end_] ++ [AuditInstr.localGet (base + 5)] ++ post) by
        rw [hbody_outer]; simp [List.append_assoc]]
      simpa using getElem?_pre_single (pre ++ headCode ++ [AuditInstr.if_ [] []] ++ zeroBranch) .else_ _
    have hstep_else : wasmStep mod st3 = .cont { st3 with
        pc := endPc + 1, labels := st.labels } := by
      unfold wasmStep
      simp only [hpc_else, st3, st2, lblIf]
    -- Final `.localGet (base + 5)`
    let st4 : WState := { st3 with pc := endPc + 1, labels := st.labels }
    have hfe_get : FlatExec [.localGet (base + 5)] l_z s0 l_z (s0 ++ [.i64 0]) := by
      apply fe_localGet (List.getElem?_set_self (by simp [hl0_len]; omega))
      exact fe_nil
    have hbody_get : mod.funcBodies.getD st4.func [] =
        (pre ++ headCode ++ ([AuditInstr.if_ [] []] ++ zeroBranch ++ [AuditInstr.else_] ++ nonZeroBranch ++ [AuditInstr.end_])) ++
          [AuditInstr.localGet (base + 5)] ++ post := by
      change mod.funcBodies.getD st.func [] = _
      rw [hbody_outer]; simp [List.append_assoc]
    have hpc4 : st4.pc = (pre ++ headCode ++ ([AuditInstr.if_ [] []] ++ zeroBranch ++ [AuditInstr.else_] ++ nonZeroBranch ++ [AuditInstr.end_])).length := by
      simp [st4, endPc]; omega
    have hs_get := hfe_get mod _ post st4 hbody_get hpc4 rfl rfl
    -- Combine all steps
    have htot := stepN_trans (stepN_trans (stepN_trans (stepN_trans hs_head
      (stepN_one mod _ _ hstep_if)) hs_z) (stepN_one mod _ _ hstep_else)) hs_get
    refine ⟨headCode.length + 1 + zeroBranch.length + 1 + 1, l_z, by simp [l_z, hl0_len], fun j hj => by
      rw [← hl0_pres j hj]; exact List.getElem?_set_ne (by omega), ?_⟩
    have hpc_fin : (pre ++ headCode ++ ([AuditInstr.if_ [] []] ++ zeroBranch ++ [AuditInstr.else_] ++ nonZeroBranch ++ [AuditInstr.end_])).length +
        [AuditInstr.localGet (base + 5)].length = pre.length + (compileDivRem64Instrs base isRem).length := by
      rw [hcode]; simp [List.length_append]; omega
    have hval_fin : (if isRem = true then
        if WVal.s64 b = 0 then (0 : BitVec 64) else clampPack 64 true (WVal.s64 a % WVal.s64 b)
      else
        if WVal.s64 b = 0 then 0 else clampPack 64 true (WVal.s64 a / WVal.s64 b)) = 0 := by
      cases isRem <;> simp [hsb0]
    rw [hval_fin, ← hpc_fin]
    simpa [st4, st3, st2, st1] using htot
  · -- Branch: b ≠ 0 -> nonZeroBranch (setup + 64-iteration restoring div loop + adjust)
    have hsb_nz : WVal.s64 b ≠ 0 := by
      intro hz; apply hb0; apply s64_injective; rw [hz, s64_zero]
    let st1 : WState := { st with pc := pre.length + headCode.length, locals := l0, stack := s0 ++ [.i32 (if b = 0 then 1 else 0)] }
    have hpc_if : (mod.funcBodies.getD st1.func [])[st1.pc]? = some (.if_ [] []) := by
      have h : st1.pc = (pre ++ headCode).length := by simp [st1]
      rw [h]; change (mod.funcBodies.getD st.func [])[(pre ++ headCode).length]? = _
      rw [hbody_outer]
      simpa [List.append_assoc] using getElem?_pre_single (pre ++ headCode) (.if_ [] []) _
    let elsePc := (pre ++ headCode).length + 1 + zeroBranch.length
    let endPc := elsePc + 1 + nonZeroBranch.length
    let lblIf : WLabel := ⟨endPc + 1, 0, s0.length, false⟩
    have hstep_if : wasmStep mod st1 = .cont { st1 with
        pc := elsePc + 1,
        stack := s0,
        labels := lblIf :: st.labels } := by
      unfold wasmStep
      simp only [hpc_if, st1, hb0, ↓reduceIte, popN_1, show ¬((0 : BitVec 32) ≠ 0) by decide,
        List.length_nil, Nat.zero_le, Nat.sub_zero]
      have hlen_eq : pre.length + headCode.length = (pre ++ headCode).length := by simp
      rw [hlen_eq, hmt_end, hmt_else]
    -- Execute `setupNZ`
    let negA : Bool := decide (WVal.s64 a < 0)
    let negB : Bool := decide (WVal.s64 b < 0)
    let num : BitVec 64 := if negA then 0 - a else a
    let den : BitVec 64 := if negB then 0 - b else b
    let l1 := ((((((l0.set (base + 1) (.i32 (if WVal.s64 a < 0 then 1 else 0))).set
      (base + 2) (.i32 (if WVal.s64 b < 0 then 1 else 0))).set base (.i64 num)).set
      (base + 3) (.i64 den)).set (base + 5) (.i64 0)).set (base + 6) (.i64 0)).set
      (base + 9) (.i32 64)
    have hl1_len : l1.length = st.locals.length := by simp [l1, hl0_len]
    have hl1_pres : ∀ j < base, l1[j]? = st.locals[j]? := by
      intro j hj; rw [← hl0_pres j hj]
      simp [l1, List.getElem?_set_ne (show base + 9 ≠ j by omega),
        List.getElem?_set_ne (show base + 6 ≠ j by omega),
        List.getElem?_set_ne (show base + 5 ≠ j by omega),
        List.getElem?_set_ne (show base + 3 ≠ j by omega),
        List.getElem?_set_ne (show base ≠ j by omega),
        List.getElem?_set_ne (show base + 2 ≠ j by omega),
        List.getElem?_set_ne (show base + 1 ≠ j by omega)]
    have hfe_setup : FlatExec setupNZ l0 s0 l1 s0 := by
      dsimp only [setupNZ]
      apply fe_localGet hl0_7; apply fe_i64Const; apply fe_i64LtS; rw [s64_zero]; apply fe_localSet (by simp [hl0_len]; omega)
      apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact hl0_8)
      apply fe_i64Const; apply fe_i64LtS; rw [s64_zero]; apply fe_localSet (by simp [hl0_len]; omega)
      apply fe_i64Const
      apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact hl0_7)
      apply fe_i64Sub
      apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact hl0_7)
      apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp [hl0_len]; omega))
      apply fe_select_i64; rw [sel_prop]; apply fe_localSet (by simp [hl0_len]; omega)
      apply fe_i64Const
      apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
        List.getElem?_set_ne (by omega)]; exact hl0_8)
      apply fe_i64Sub
      apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
        List.getElem?_set_ne (by omega)]; exact hl0_8)
      apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by simp [hl0_len]; omega))
      apply fe_select_i64; rw [sel_prop]; apply fe_localSet (by simp [hl0_len]; omega)
      apply fe_i64Const; apply fe_localSet (by simp [hl0_len]; omega)
      apply fe_i64Const; apply fe_localSet (by simp [hl0_len]; omega)
      apply fe_i32Const; apply fe_localSet (by simp [hl0_len]; omega)
      exact fe_nil
    let preNZ := pre ++ headCode ++ [.if_ [] []] ++ zeroBranch ++ [.else_]
    let st2 := { st1 with pc := elsePc + 1, stack := s0, labels := lblIf :: st.labels }
    have hbody_setup : mod.funcBodies.getD st2.func [] =
        preNZ ++ setupNZ ++
          ((([.block [] []] ++ ([.loop [] []] ++ loopBody ++ [.end_]) ++ [.end_]) ++ adjust) ++
            [.end_, .localGet (base + 5)] ++ post) := by
      change mod.funcBodies.getD st.func [] = _
      rw [hbody_outer]; simp [preNZ, nonZeroBranch, List.append_assoc]
    have hpc2 : st2.pc = preNZ.length := by simp [st2, elsePc, preNZ]; omega
    have hs_setup := hfe_setup mod preNZ _ st2 hbody_setup hpc2 rfl rfl
    -- Enter `.block [] []` and `.loop [] []`
    let preBlk := preNZ ++ setupNZ
    have hpre_nz : PreOk preNZ := by
      have h1 := preOk_append_if hpre_if [] []
      have h2 := preOk_append_balanced h1 hbal_zero
      have h3 := preOk_append_else h2
      simpa [preNZ, List.append_assoc] using h3
    have hpre_blk : PreOk preBlk := preOk_append_balanced hpre_nz hbal_setup
    have hbody_blk : mod.funcBodies.getD st.func [] =
        preBlk ++ ([.block [] []] ++ ([.loop [] []] ++ loopBody ++ [.end_]) ++ [.end_]) ++
          (adjust ++ [.end_, .localGet (base + 5)] ++ post) := by
      rw [hbody_outer]; simp [preBlk, preNZ, nonZeroBranch, List.append_assoc]
    have hmt_blk := matchTables_block preBlk ([.loop [] []] ++ loopBody ++ [.end_])
      (adjust ++ [.end_, .localGet (base + 5)] ++ post) (.loop hbal_loopBody) hpre_blk
    rw [← hbody_blk] at hmt_blk
    let blkEnd := preBlk.length + 1 + ([AuditInstr.loop [] []] ++ loopBody ++ [AuditInstr.end_]).length
    let preLoop := preBlk ++ [AuditInstr.block [] []]
    have hpre_loop : PreOk preLoop := preOk_append_block hpre_blk [] []
    have hbody_loop : mod.funcBodies.getD st.func [] =
        preLoop ++ ([AuditInstr.loop [] []] ++ loopBody ++ [AuditInstr.end_]) ++
          ([AuditInstr.end_] ++ adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) := by
      rw [hbody_blk]; simp [preLoop, List.append_assoc]
    let loopStart := preLoop.length + 1
    let lblBlk : WLabel := ⟨blkEnd + 1, 0, s0.length, false⟩
    let lblLoop : WLabel := ⟨loopStart, 0, s0.length, true⟩
    let st3 := { st2 with pc := preBlk.length, locals := l1, stack := s0 }
    have hpc_blk : (mod.funcBodies.getD st3.func [])[st3.pc]? = some (.block [] []) := by
      change (mod.funcBodies.getD st.func [])[preBlk.length]? = _
      rw [hbody_blk]
      simpa [List.append_assoc] using getElem?_pre_single preBlk (.block [] []) _
    have hstep_blk : wasmStep mod st3 = .cont { st3 with
        pc := preLoop.length, labels := lblBlk :: lblIf :: st.labels } := by
      unfold wasmStep
      simp only [hpc_blk, st3, st2, List.length_nil, Nat.zero_le, ↓reduceIte, Nat.sub_zero]
      rw [hmt_blk]
      simp [preLoop, lblBlk, blkEnd]
    let st4 := { st3 with pc := preLoop.length, labels := lblBlk :: lblIf :: st.labels }
    have hpc_loop : (mod.funcBodies.getD st4.func [])[st4.pc]? = some (.loop [] []) := by
      change (mod.funcBodies.getD st.func [])[preLoop.length]? = _
      rw [hbody_loop]
      simpa [List.append_assoc] using getElem?_pre_single preLoop (.loop [] []) _
    have hstep_loop : wasmStep mod st4 = .cont { st4 with
        pc := loopStart, labels := lblLoop :: lblBlk :: lblIf :: st.labels } := by
      unfold wasmStep
      simp only [hpc_loop, st4, st3, st2, List.length_nil, Nat.zero_le, ↓reduceIte, Nat.sub_zero]
      rfl
    -- `matchTables` for the inner `if_ [] []` inside `loopBody`
    let preInnerIf := preLoop ++ [AuditInstr.loop [] []] ++ loopPre
    have hpre_innerIf : PreOk preInnerIf :=
      preOk_append_balanced (preOk_append_loop hpre_loop [] []) hbal_loopPre
    have hbody_innerIf : mod.funcBodies.getD st.func [] =
        preInnerIf ++ ([AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_] ++ [] ++ [AuditInstr.end_]) ++
          ([AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++ adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) := by
      rw [hbody_loop]; simp [preInnerIf, loopBody, List.append_assoc]
    have hmt_inner := matchTables_ifElse preInnerIf ifBody []
      ([AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++ adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post)
      hbal_ifBody .nil hpre_innerIf
    rw [← hbody_innerIf] at hmt_inner
    -- **Main restoring-division loop induction** over `k ≤ 64`!
    have hloop_ind : ∀ (k : Nat) (hk : k ≤ 64) (locs : List WVal) (q r : BitVec 64),
        locs.length = st.locals.length →
        (∀ j < base, locs[j]? = st.locals[j]?) →
        locs[base]? = some (.i64 num) →
        locs[base + 1]? = some (.i32 (if negA then 1 else 0)) →
        locs[base + 2]? = some (.i32 (if negB then 1 else 0)) →
        locs[base + 3]? = some (.i64 den) →
        locs[base + 5]? = some (.i64 q) →
        locs[base + 6]? = some (.i64 r) →
        locs[base + 9]? = some (.i32 (BitVec.ofNat 32 k)) →
        ∃ steps locs',
          locs'.length = st.locals.length ∧
          (∀ j < base, locs'[j]? = st.locals[j]?) ∧
          locs'[base + 1]? = some (.i32 (if negA then 1 else 0)) ∧
          locs'[base + 2]? = some (.i32 (if negB then 1 else 0)) ∧
          locs'[base + 3]? = some (.i64 den) ∧
          locs'[base + 5]? = some (.i64 (udivLoop num den k q r).1) ∧
          locs'[base + 6]? = some (.i64 (udivLoop num den k q r).2) ∧
          stepN mod steps { st4 with pc := loopStart, locals := locs, stack := s0, labels := lblLoop :: lblBlk :: lblIf :: st.labels } =
            some { st4 with pc := blkEnd + 1, locals := locs', stack := s0, labels := lblIf :: st.labels } := by
      intro k
      induction k with
      | zero =>
          intro _ locs q r hllen hpres h0 h1 h2 h3 h5 h6 h9
          -- `.localGet (base+9)`, `.i32Eqz` -> pushes `1`, `.brIf 1` -> jumps to `blkEnd + 1`
          have hfe_chk : FlatExec [.localGet (base + 9), .i32Eqz] locs s0 locs (s0 ++ [.i32 1]) := by
            apply fe_localGet h9
            apply fe_i32Eqz
            simp only [show (BitVec.ofNat 32 0) = 0 by decide, ↓reduceIte]
            exact fe_nil
          let stL0 : WState := { st4 with pc := loopStart, locals := locs, stack := s0, labels := lblLoop :: lblBlk :: lblIf :: st.labels }
          have hbody_chk : mod.funcBodies.getD stL0.func [] =
              (preLoop ++ [AuditInstr.loop [] []]) ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz] ++
                ([AuditInstr.brIf 1, AuditInstr.localGet (base + 9), AuditInstr.i32Const 1, AuditInstr.i32Sub, AuditInstr.localSet (base + 9),
                  AuditInstr.localGet (base + 6), AuditInstr.i64Const 1, AuditInstr.i64Shl,
                  AuditInstr.localGet base, AuditInstr.localGet (base + 9), AuditInstr.i64ExtendI32S, AuditInstr.i64ShrU, AuditInstr.i64Const 1, AuditInstr.i64And,
                  AuditInstr.i64Or, AuditInstr.localSet (base + 6),
                  AuditInstr.localGet (base + 6), AuditInstr.localGet (base + 3), AuditInstr.i64GeU] ++
                  [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_] ++ [] ++ [AuditInstr.end_] ++ [AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++
                  adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) := by
            change mod.funcBodies.getD st.func [] = _
            rw [hbody_loop]; simp [loopBody, loopPre, List.append_assoc]
          have hs_chk := hfe_chk mod (preLoop ++ [AuditInstr.loop [] []]) _ stL0 hbody_chk (by simp [stL0, loopStart]) rfl rfl
          let stBr : WState := { stL0 with pc := (preLoop ++ [AuditInstr.loop [] []]).length + 2, stack := s0 ++ [WVal.i32 1] }
          have hpc_br : (mod.funcBodies.getD stBr.func [])[stBr.pc]? = some (.brIf 1) := by
            have hpc : stBr.pc = (preLoop ++ [AuditInstr.loop [] []] ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz]).length := by
              simp [stBr, List.length_append]
            rw [hpc]; change (mod.funcBodies.getD st.func [])[_]? = _
            rw [show mod.funcBodies.getD st.func [] =
              (preLoop ++ [AuditInstr.loop [] []] ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz]) ++ [AuditInstr.brIf 1] ++
                ([AuditInstr.localGet (base + 9), AuditInstr.i32Const 1, AuditInstr.i32Sub, AuditInstr.localSet (base + 9),
                  AuditInstr.localGet (base + 6), AuditInstr.i64Const 1, AuditInstr.i64Shl,
                  AuditInstr.localGet base, AuditInstr.localGet (base + 9), AuditInstr.i64ExtendI32S, AuditInstr.i64ShrU, AuditInstr.i64Const 1, AuditInstr.i64And,
                  AuditInstr.i64Or, AuditInstr.localSet (base + 6),
                  AuditInstr.localGet (base + 6), AuditInstr.localGet (base + 3), AuditInstr.i64GeU] ++
                  [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_] ++ [] ++ [AuditInstr.end_] ++ [AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++
                  adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) by
              rw [hbody_loop]; simp [loopBody, loopPre, List.append_assoc]]
            simpa using getElem?_pre_single (preLoop ++ [AuditInstr.loop [] []] ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz]) (.brIf 1) _
          have hstep_br : wasmStep mod stBr = .cont { st4 with
              pc := blkEnd + 1, locals := locs, stack := s0, labels := lblIf :: st.labels } := by
            unfold wasmStep
            simp only [hpc_br, stBr, stL0, popN_1, doBr, List.getElem?_cons_succ,
              List.getElem?_cons_zero, lblBlk, popN_0, Bool.false_eq_true, ↓reduceIte,
              List.drop_succ_cons, List.drop_zero, List.take_length, List.append_nil]
            rw [if_pos (by decide : (1 : BitVec 32) ≠ 0)]
          exact ⟨_, locs, hllen, hpres, h1, h2, h3, h5, h6,
            stepN_trans hs_chk (stepN_one mod _ _ hstep_br)⟩
      | succ i ih =>
          intro hk locs q r hllen hpres h0 h1 h2 h3 h5 h6 h9
          -- Step A: `.localGet (base+9)`, `.i32Eqz` -> pushes `0`, `.brIf 1` falls through!
          have hne0 : BitVec.ofNat 32 (i + 1) ≠ 0 := by
            intro h; have h2 := congrArg BitVec.toNat h
            simp [Nat.mod_eq_of_lt (show i + 1 < 2 ^ 32 by omega)] at h2
          have hfe_chk : FlatExec [.localGet (base + 9), .i32Eqz] locs s0 locs (s0 ++ [.i32 0]) := by
            apply fe_localGet h9; apply fe_i32Eqz
            simp only [hne0, ↓reduceIte]; exact fe_nil
          let stL0 : WState := { st4 with pc := loopStart, locals := locs, stack := s0, labels := lblLoop :: lblBlk :: lblIf :: st.labels }
          have hbody_chk : mod.funcBodies.getD stL0.func [] =
              (preLoop ++ [AuditInstr.loop [] []]) ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz] ++
                ([AuditInstr.brIf 1, AuditInstr.localGet (base + 9), AuditInstr.i32Const 1, AuditInstr.i32Sub, AuditInstr.localSet (base + 9),
                  AuditInstr.localGet (base + 6), AuditInstr.i64Const 1, AuditInstr.i64Shl,
                  AuditInstr.localGet base, AuditInstr.localGet (base + 9), AuditInstr.i64ExtendI32S, AuditInstr.i64ShrU, AuditInstr.i64Const 1, AuditInstr.i64And,
                  AuditInstr.i64Or, AuditInstr.localSet (base + 6),
                  AuditInstr.localGet (base + 6), AuditInstr.localGet (base + 3), AuditInstr.i64GeU] ++
                  [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_] ++ [] ++ [AuditInstr.end_] ++ [AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++
                  adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) := by
            change mod.funcBodies.getD st.func [] = _
            rw [hbody_loop]; simp [loopBody, loopPre, List.append_assoc]
          have hs_chk := hfe_chk mod (preLoop ++ [AuditInstr.loop [] []]) _ stL0 hbody_chk (by simp [stL0, loopStart]) rfl rfl
          let stBr : WState := { stL0 with pc := (preLoop ++ [AuditInstr.loop [] []]).length + 2, stack := s0 ++ [WVal.i32 0] }
          have hpc_br : (mod.funcBodies.getD stBr.func [])[stBr.pc]? = some (.brIf 1) := by
            have hpc : stBr.pc = (preLoop ++ [AuditInstr.loop [] []] ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz]).length := by
              simp [stBr, List.length_append]
            rw [hpc]; change (mod.funcBodies.getD st.func [])[_]? = _
            rw [show mod.funcBodies.getD st.func [] =
              (preLoop ++ [AuditInstr.loop [] []] ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz]) ++ [AuditInstr.brIf 1] ++
                ([AuditInstr.localGet (base + 9), AuditInstr.i32Const 1, AuditInstr.i32Sub, AuditInstr.localSet (base + 9),
                  AuditInstr.localGet (base + 6), AuditInstr.i64Const 1, AuditInstr.i64Shl,
                  AuditInstr.localGet base, AuditInstr.localGet (base + 9), AuditInstr.i64ExtendI32S, AuditInstr.i64ShrU, AuditInstr.i64Const 1, AuditInstr.i64And,
                  AuditInstr.i64Or, AuditInstr.localSet (base + 6),
                  AuditInstr.localGet (base + 6), AuditInstr.localGet (base + 3), AuditInstr.i64GeU] ++
                  [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_] ++ [] ++ [AuditInstr.end_] ++ [AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++
                  adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) by
              rw [hbody_loop]; simp [loopBody, loopPre, List.append_assoc]]
            simpa using getElem?_pre_single (preLoop ++ [AuditInstr.loop [] []] ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz]) (.brIf 1) _
          have hstep_br : wasmStep mod stBr = .cont { stL0 with
              pc := (preLoop ++ [AuditInstr.loop [] []]).length + 3, stack := s0 } := by
            unfold wasmStep
            simp only [hpc_br, stBr, stL0, popN_1, show ¬((0 : BitVec 32) ≠ 0) by decide, ↓reduceIte]
          -- Step B: decrement `i+1 -> i`, compute `r1 = (r <<< 1) ||| ((num >>> i) &&& 1)`, test `r1 ≥u den`
          have hsub_i : BitVec.ofNat 32 (i + 1) - 1 = BitVec.ofNat 32 i := by
            apply BitVec.eq_of_toNat_eq; simp [BitVec.toNat_sub]; omega
          have hext_i : (BitVec.ofInt 64 (WVal.s32 (BitVec.ofNat 32 i))).toNat % 64 = i := by
            have hs32 : WVal.s32 (BitVec.ofNat 32 i) = (i : Int) := by
              unfold WVal.s32; simp [Nat.mod_eq_of_lt (show i < 2 ^ 32 by omega),
                show i < 2 ^ 31 by omega]
            rw [hs32, BitVec.toNat_ofInt]
            have : ((i : Int) % ((2 ^ 64 : Nat) : Int)).toNat = i := by omega
            rw [this]; exact Nat.mod_eq_of_lt (by omega)
          have hsh1 : (1 : BitVec 64).toNat % 64 = 1 := by decide
          let r1 : BitVec 64 := (r <<< 1) ||| ((num >>> i) &&& 1)
          let locs1 := (locs.set (base + 9) (.i32 (BitVec.ofNat 32 i))).set (base + 6) (.i64 r1)
          have hlocs1_len : locs1.length = st.locals.length := by simp [locs1, hllen]
          have hfe_mid : FlatExec
              [.localGet (base + 9), .i32Const 1, .i32Sub, .localSet (base + 9),
               .localGet (base + 6), .i64Const 1, .i64Shl,
               .localGet base, .localGet (base + 9), .i64ExtendI32S, .i64ShrU, .i64Const 1, .i64And,
               .i64Or, .localSet (base + 6),
               .localGet (base + 6), .localGet (base + 3), .i64GeU]
              locs s0 locs1 (s0 ++ [.i32 (if r1.toNat ≥ den.toNat then 1 else 0)]) := by
            apply fe_localGet h9; apply fe_i32Const; apply fe_i32Sub; rw [hsub_i]
            apply fe_localSet (by omega)
            apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact h6)
            apply fe_i64Const; apply fe_i64Shl; rw [hsh1]
            apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact h0)
            apply fe_localGet (List.getElem?_set_self (by omega))
            apply fe_i64ExtendI32S; apply fe_i64ShrU; rw [hext_i]
            apply fe_i64Const; apply fe_i64And; apply fe_i64Or
            apply fe_localSet (by simp [hllen]; omega)
            apply fe_localGet (List.getElem?_set_self (by simp [hllen]; omega))
            apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact h3)
            apply fe_i64GeU
            exact fe_nil
          let stMid : WState := { stL0 with pc := (preLoop ++ [AuditInstr.loop [] []]).length + 3, stack := s0 }
          have hbody_mid : mod.funcBodies.getD stMid.func [] =
              (preLoop ++ [AuditInstr.loop [] []] ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz, AuditInstr.brIf 1]) ++
                [AuditInstr.localGet (base + 9), AuditInstr.i32Const 1, AuditInstr.i32Sub, AuditInstr.localSet (base + 9),
                 AuditInstr.localGet (base + 6), AuditInstr.i64Const 1, AuditInstr.i64Shl,
                 AuditInstr.localGet base, AuditInstr.localGet (base + 9), AuditInstr.i64ExtendI32S, AuditInstr.i64ShrU, AuditInstr.i64Const 1, AuditInstr.i64And,
                 AuditInstr.i64Or, AuditInstr.localSet (base + 6),
                 AuditInstr.localGet (base + 6), AuditInstr.localGet (base + 3), AuditInstr.i64GeU] ++
                ([AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_] ++ [] ++ [AuditInstr.end_] ++ [AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++
                  adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) := by
            change mod.funcBodies.getD st.func [] = _
            rw [hbody_loop]; simp [loopBody, loopPre, List.append_assoc]
          have hs_mid := hfe_mid mod _ _ stMid hbody_mid (by simp [stMid]) rfl rfl
          -- Step C: inner `.if_ [] []` on `r1.toNat ≥ den.toNat` -> reach `.br 0` at `innerEnd + 1`!
          let innerElse := preInnerIf.length + 1 + ifBody.length
          let innerEnd := innerElse + 1
          let lblInner : WLabel := ⟨innerEnd + 1, 0, s0.length, false⟩
          let stIf : WState := { stMid with pc := preInnerIf.length, locals := locs1, stack := s0 ++ [WVal.i32 (if r1.toNat ≥ den.toNat then 1 else 0)] }
          have hpc_inner : (mod.funcBodies.getD stIf.func [])[stIf.pc]? = some (.if_ [] []) := by
            change (mod.funcBodies.getD st.func [])[preInnerIf.length]? = _
            rw [hbody_innerIf]
            simpa [List.append_assoc] using getElem?_pre_single preInnerIf (.if_ [] []) _
          have hpc_mid_eq : (preLoop ++ [AuditInstr.loop [] []] ++ [AuditInstr.localGet (base + 9), AuditInstr.i32Eqz, AuditInstr.brIf 1]).length + 18 =
              preInnerIf.length := by simp [preInnerIf, loopPre]
          have hs_to_if : stepN mod (2 + 1 + 18) stL0 = some stIf := by
            have h1 := stepN_trans hs_chk (stepN_one mod _ _ hstep_br)
            have h2 := stepN_trans h1 hs_mid
            simpa [stIf, stMid, preInnerIf, loopPre, Nat.add_assoc] using h2
          -- Case split on `den.toNat ≤ r1.toNat`
          have hstep_branch : ∃ steps2 locs2,
              locs2.length = st.locals.length ∧
              (∀ j < base, locs2[j]? = st.locals[j]?) ∧
              locs2[base]? = some (.i64 num) ∧
              locs2[base + 1]? = some (.i32 (if negA then 1 else 0)) ∧
              locs2[base + 2]? = some (.i32 (if negB then 1 else 0)) ∧
              locs2[base + 3]? = some (.i64 den) ∧
              locs2[base + 5]? = some (.i64 (udivStep num den q r i).1) ∧
              locs2[base + 6]? = some (.i64 (udivStep num den q r i).2) ∧
              locs2[base + 9]? = some (.i32 (BitVec.ofNat 32 i)) ∧
              stepN mod steps2 stIf = some { stL0 with pc := innerEnd + 1, locals := locs2, stack := s0 } := by
            by_cases hge : den.toNat ≤ r1.toNat
            · -- True branch: execute `ifBody`, then `.else_` jumps to `innerEnd + 1`
              have hstep_t : wasmStep mod stIf = .cont { stIf with
                  pc := preInnerIf.length + 1, stack := s0,
                  labels := lblInner :: lblLoop :: lblBlk :: lblIf :: st.labels } := by
                unfold wasmStep
                simp only [hpc_inner, stIf, stMid, stL0, ge_iff_le, hge, ↓reduceIte, popN_1,
                  show (1 : BitVec 32) ≠ 0 by decide, List.length_nil, Nat.zero_le, Nat.sub_zero]
                rw [hmt_inner.1]
                simp [lblInner, innerEnd, innerElse]
              let locs2 := (locs1.set (base + 6) (.i64 (r1 - den))).set (base + 5) (.i64 (q ||| (1 <<< i)))
              have hfe_tb : FlatExec ifBody locs1 s0 locs2 s0 := by
                dsimp only [ifBody]
                apply fe_localGet (List.getElem?_set_self (by simp [hllen]; omega))
                apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact h3)
                apply fe_i64Sub; apply fe_localSet (by simp [hlocs1_len]; omega)
                apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega),
                  List.getElem?_set_ne (by omega)]; exact h5)
                apply fe_i64Const
                apply fe_localGet (by rw [List.getElem?_set_ne (by omega), List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega))
                apply fe_i64ExtendI32S; apply fe_i64Shl; rw [hext_i]; apply fe_i64Or
                apply fe_localSet (by simp [hlocs1_len]; omega)
                exact fe_nil
              let stT1 := { stIf with pc := preInnerIf.length + 1, stack := s0, labels := lblInner :: lblLoop :: lblBlk :: lblIf :: st.labels }
              have hbody_tb : mod.funcBodies.getD stT1.func [] =
                  (preInnerIf ++ [AuditInstr.if_ [] []]) ++ ifBody ++
                    ([AuditInstr.else_, AuditInstr.end_, AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++ adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) := by
                change mod.funcBodies.getD st.func [] = _
                rw [hbody_innerIf]; simp [List.append_assoc]
              have hs_tb := hfe_tb mod (preInnerIf ++ [AuditInstr.if_ [] []]) _ stT1 hbody_tb (by simp [stT1]) rfl rfl
              have hs_tb' : stepN mod ifBody.length stT1 = some { stT1 with pc := innerElse, locals := locs2, stack := s0 } := by
                have heq : (preInnerIf ++ [AuditInstr.if_ [] []]).length + ifBody.length = innerElse := by
                  simp [innerElse]
                simpa [heq] using hs_tb
              let stT2 := { stT1 with pc := innerElse, locals := locs2, stack := s0 }
              have hpc_ielse : (mod.funcBodies.getD stT2.func [])[stT2.pc]? = some .else_ := by
                have hpc : stT2.pc = (preInnerIf ++ [AuditInstr.if_ [] []] ++ ifBody).length := by
                  simp [stT2, innerElse, List.length_append]; omega
                rw [hpc]; change (mod.funcBodies.getD st.func [])[_]? = _
                rw [show mod.funcBodies.getD st.func [] =
                  (preInnerIf ++ [AuditInstr.if_ [] []] ++ ifBody) ++ [AuditInstr.else_] ++
                    ([AuditInstr.end_, AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++ adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) by
                  rw [hbody_innerIf]; simp [List.append_assoc]]
                simpa using getElem?_pre_single (preInnerIf ++ [AuditInstr.if_ [] []] ++ ifBody) .else_ _
              have hstep_ielse : wasmStep mod stT2 = .cont { stL0 with
                  pc := innerEnd + 1, locals := locs2, stack := s0 } := by
                unfold wasmStep; simp only [hpc_ielse, stT2, stT1, stIf, stMid, stL0, lblInner]
              have hstep_ok := stepN_trans (stepN_trans (stepN_one mod _ _ hstep_t) hs_tb')
                (stepN_one mod _ _ hstep_ielse)
              have hudiv : udivStep num den q r i = (q ||| (1 <<< i), r1 - den) := by
                unfold udivStep; dsimp only; exact if_pos hge
              refine ⟨1 + ifBody.length + 1, locs2, by simp [locs2, hlocs1_len], ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
              · intro j hj; rw [← hpres j hj]
                simp [locs2, locs1, List.getElem?_set_ne (show base + 5 ≠ j by omega),
                  List.getElem?_set_ne (show base + 6 ≠ j by omega),
                  List.getElem?_set_ne (show base + 9 ≠ j by omega)]
              · simp [locs2, locs1, h0, List.getElem?_set_ne (show base + 5 ≠ base by omega),
                  List.getElem?_set_ne (show base + 6 ≠ base by omega),
                  List.getElem?_set_ne (show base + 9 ≠ base by omega)]
              · simp [locs2, locs1, h1, List.getElem?_set_ne (show base + 5 ≠ base + 1 by omega),
                  List.getElem?_set_ne (show base + 6 ≠ base + 1 by omega),
                  List.getElem?_set_ne (show base + 9 ≠ base + 1 by omega)]
              · simp [locs2, locs1, h2, List.getElem?_set_ne (show base + 5 ≠ base + 2 by omega),
                  List.getElem?_set_ne (show base + 6 ≠ base + 2 by omega),
                  List.getElem?_set_ne (show base + 9 ≠ base + 2 by omega)]
              · simp [locs2, locs1, h3, List.getElem?_set_ne (show base + 5 ≠ base + 3 by omega),
                  List.getElem?_set_ne (show base + 6 ≠ base + 3 by omega),
                  List.getElem?_set_ne (show base + 9 ≠ base + 3 by omega)]
              · rw [hudiv]; simp [locs2, hlocs1_len, show base + 5 < st.locals.length by omega]
              · rw [hudiv]; simp [locs2, hlocs1_len,
                  List.getElem?_set_ne (show base + 5 ≠ base + 6 by omega),
                  show base + 6 < st.locals.length by omega]
              · simp [locs2, locs1, hllen,
                  List.getElem?_set_ne (show base + 5 ≠ base + 9 by omega),
                  List.getElem?_set_ne (show base + 6 ≠ base + 9 by omega),
                  show base + 9 < st.locals.length by omega]
              · simpa [stT2, stT1, innerElse, List.length_append] using hstep_ok
            · -- False branch: jump to `innerElse + 1 = innerEnd`, then `.end_` steps to `innerEnd + 1`
              have hstep_f : wasmStep mod stIf = .cont { stIf with
                  pc := innerEnd, stack := s0,
                  labels := lblInner :: lblLoop :: lblBlk :: lblIf :: st.labels } := by
                unfold wasmStep
                simp only [hpc_inner, stIf, stMid, stL0, ge_iff_le, hge, ↓reduceIte, popN_1,
                  show ¬((0 : BitVec 32) ≠ 0) by decide, List.length_nil, Nat.zero_le, Nat.sub_zero]
                rw [hmt_inner.1, hmt_inner.2]
                simp [lblInner, innerEnd, innerElse]
              let stF1 := { stIf with pc := innerEnd, stack := s0, labels := lblInner :: lblLoop :: lblBlk :: lblIf :: st.labels }
              have hpc_iend : (mod.funcBodies.getD stF1.func [])[stF1.pc]? = some .end_ := by
                have hpc : stF1.pc = (preInnerIf ++ [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_]).length := by
                  simp [stF1, innerEnd, innerElse, List.length_append]; omega
                rw [hpc]; change (mod.funcBodies.getD st.func [])[_]? = _
                rw [show mod.funcBodies.getD st.func [] =
                  (preInnerIf ++ [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_]) ++ [AuditInstr.end_] ++
                    ([AuditInstr.br 0, AuditInstr.end_, AuditInstr.end_] ++ adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) by
                  rw [hbody_innerIf]; simp [List.append_assoc]]
                simpa using getElem?_pre_single (preInnerIf ++ [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_]) .end_ _
              have hstep_iend : wasmStep mod stF1 = .cont { stL0 with
                  pc := innerEnd + 1, locals := locs1, stack := s0 } := by
                unfold wasmStep; simp only [hpc_iend, stF1, stIf, stMid, stL0]
              have hudiv : udivStep num den q r i = (q, r1) := by
                unfold udivStep; dsimp only; exact if_neg hge
              refine ⟨2, locs1, hlocs1_len, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
                stepN_trans (stepN_one mod _ _ hstep_f) (stepN_one mod _ _ hstep_iend)⟩
              · intro j hj; rw [← hpres j hj]
                simp [locs1, List.getElem?_set_ne (show base + 6 ≠ j by omega),
                  List.getElem?_set_ne (show base + 9 ≠ j by omega)]
              · simp [locs1, h0, List.getElem?_set_ne (show base + 6 ≠ base by omega),
                  List.getElem?_set_ne (show base + 9 ≠ base by omega)]
              · simp [locs1, h1, List.getElem?_set_ne (show base + 6 ≠ base + 1 by omega),
                  List.getElem?_set_ne (show base + 9 ≠ base + 1 by omega)]
              · simp [locs1, h2, List.getElem?_set_ne (show base + 6 ≠ base + 2 by omega),
                  List.getElem?_set_ne (show base + 9 ≠ base + 2 by omega)]
              · simp [locs1, h3, List.getElem?_set_ne (show base + 6 ≠ base + 3 by omega),
                  List.getElem?_set_ne (show base + 9 ≠ base + 3 by omega)]
              · rw [hudiv]; simp [locs1, h5, List.getElem?_set_ne (show base + 6 ≠ base + 5 by omega),
                  List.getElem?_set_ne (show base + 9 ≠ base + 5 by omega)]
              · rw [hudiv]; simp [locs1, hllen, show base + 6 < st.locals.length by omega]
              · simp [locs1, hllen, List.getElem?_set_ne (show base + 6 ≠ base + 9 by omega),
                  show base + 9 < st.locals.length by omega]
          obtain ⟨steps2, locs2, h2len, h2pres, h2_0, h2_1, h2_2, h2_3, h2_5, h2_6, h2_9, hs_br⟩ := hstep_branch
          -- Step D: `.br 0` jumps back to `loopStart`!
          let stBr0 := { stL0 with pc := innerEnd + 1, locals := locs2, stack := s0 }
          have hpc_br0 : (mod.funcBodies.getD stBr0.func [])[stBr0.pc]? = some (.br 0) := by
            have hpc : stBr0.pc = (preInnerIf ++ [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_, AuditInstr.end_]).length := by
              simp [stBr0, innerEnd, innerElse, List.length_append]; omega
            rw [hpc]; change (mod.funcBodies.getD st.func [])[_]? = _
            rw [show mod.funcBodies.getD st.func [] =
              (preInnerIf ++ [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_, AuditInstr.end_]) ++ [AuditInstr.br 0] ++
                ([AuditInstr.end_, AuditInstr.end_] ++ adjust ++ [AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) by
              rw [hbody_innerIf]; simp [List.append_assoc]]
            simpa using getElem?_pre_single (preInnerIf ++ [AuditInstr.if_ [] []] ++ ifBody ++ [AuditInstr.else_, AuditInstr.end_]) (.br 0) _
          have hstep_br0 : wasmStep mod stBr0 = .cont { st4 with
              pc := loopStart, locals := locs2, stack := s0,
              labels := lblLoop :: lblBlk :: lblIf :: st.labels } := by
            unfold wasmStep
            simp only [hpc_br0, stBr0, stL0, doBr, List.getElem?_cons_zero, lblLoop, popN_0,
              ↓reduceIte, List.drop_zero, List.take_length, List.append_nil]
          -- Apply IH for `i`!
          obtain ⟨stepsRest, locs', hflen, hfpres, hf1, hf2, hf3, hf5, hf6, hs_rest⟩ :=
            ih (by omega) locs2 (udivStep num den q r i).1 (udivStep num den q r i).2
              h2len h2pres h2_0 h2_1 h2_2 h2_3 h2_5 h2_6 h2_9
          have htot := stepN_trans (stepN_trans (stepN_trans hs_to_if hs_br)
            (stepN_one mod _ _ hstep_br0)) hs_rest
          exact ⟨_, locs', hflen, hfpres, hf1, hf2, hf3,
            by simpa [udivLoop] using hf5, by simpa [udivLoop] using hf6, htot⟩
    -- Instantiate `hloop_ind` at `k = 64, q = 0, r = 0`!
    obtain ⟨stepsLoop, l2, hl2_len, hl2_pres, hl2_1, hl2_2, hl2_3, hl2_5, hl2_6, hs_loop⟩ :=
      hloop_ind 64 (Nat.le_refl 64) l1 0 0 hl1_len hl1_pres
        (by simp [l1, hl0_len, List.getElem?_set_ne (show base + 9 ≠ base by omega),
          List.getElem?_set_ne (show base + 6 ≠ base by omega),
          List.getElem?_set_ne (show base + 5 ≠ base by omega),
          List.getElem?_set_ne (show base + 3 ≠ base by omega),
          show base < st.locals.length by omega])
        (by simp [l1, hl0_len, List.getElem?_set_ne (show base + 9 ≠ base + 1 by omega),
          List.getElem?_set_ne (show base + 6 ≠ base + 1 by omega),
          List.getElem?_set_ne (show base + 5 ≠ base + 1 by omega),
          List.getElem?_set_ne (show base + 3 ≠ base + 1 by omega),
          List.getElem?_set_ne (show base ≠ base + 1 by omega),
          List.getElem?_set_ne (show base + 2 ≠ base + 1 by omega),
          show base + 1 < st.locals.length by omega, negA])
        (by simp [l1, hl0_len, List.getElem?_set_ne (show base + 9 ≠ base + 2 by omega),
          List.getElem?_set_ne (show base + 6 ≠ base + 2 by omega),
          List.getElem?_set_ne (show base + 5 ≠ base + 2 by omega),
          List.getElem?_set_ne (show base + 3 ≠ base + 2 by omega),
          List.getElem?_set_ne (show base ≠ base + 2 by omega),
          show base + 2 < st.locals.length by omega, negB])
        (by simp [l1, hl0_len, List.getElem?_set_ne (show base + 9 ≠ base + 3 by omega),
          List.getElem?_set_ne (show base + 6 ≠ base + 3 by omega),
          List.getElem?_set_ne (show base + 5 ≠ base + 3 by omega),
          show base + 3 < st.locals.length by omega])
        (by simp [l1, hl0_len, List.getElem?_set_ne (show base + 9 ≠ base + 5 by omega),
          List.getElem?_set_ne (show base + 6 ≠ base + 5 by omega),
          show base + 5 < st.locals.length by omega])
        (by simp [l1, hl0_len, List.getElem?_set_ne (show base + 9 ≠ base + 6 by omega),
          show base + 6 < st.locals.length by omega])
        (by simp [l1, hl0_len, show base + 9 < st.locals.length by omega])
    -- Invoke `udivLoop_64_spec` + `bv64_divRem_adjust`!
    have hnum_nat : num.toNat = (WVal.s64 a).natAbs := by simpa [num, negA] using abs_bv64_toNat a
    have hden_nat : den.toNat = (WVal.s64 b).natAbs := by simpa [den, negB] using abs_bv64_toNat b
    have hbr := s64_range b
    have hspec := udivLoop_64_spec num den (by rw [hden_nat]; exact Int.natAbs_pos.mpr hsb_nz)
      (by rw [hden_nat]; omega)
    dsimp only at hspec
    let qRes := (udivLoop num den 64 0 0).1
    let rRes := (udivLoop num den 64 0 0).2
    have hadj := bv64_divRem_adjust a b qRes rRes hb0
      (by rw [← hnum_nat, ← hden_nat]; exact hspec.1)
      (by rw [← hnum_nat, ← hden_nat]; exact hspec.2)
    dsimp only at hadj
    -- Execute `adjust`, then outer `.end_`, then `.localGet (base + 5)`!
    let preAdj := preBlk ++ ([AuditInstr.block [] []] ++ ([AuditInstr.loop [] []] ++ loopBody ++ [AuditInstr.end_]) ++ [AuditInstr.end_])
    let stAdj : WState := { st4 with pc := blkEnd + 1, locals := l2, stack := s0, labels := lblIf :: st.labels }
    have hpc_adj : stAdj.pc = preAdj.length := by simp [stAdj, blkEnd, preAdj]; omega
    have hbody_adj : mod.funcBodies.getD stAdj.func [] =
        preAdj ++ adjust ++ ([AuditInstr.end_, AuditInstr.localGet (base + 5)] ++ post) := by
      change mod.funcBodies.getD st.func [] = _
      rw [hbody_blk]; simp [preAdj, List.append_assoc]
    have hres_adj : ∃ l3,
        l3.length = st.locals.length ∧
        (∀ j < base, l3[j]? = st.locals[j]?) ∧
        l3[base + 5]? = some (.i64 (if isRem then clampPack 64 true (WVal.s64 a % WVal.s64 b)
          else clampPack 64 true (WVal.s64 a / WVal.s64 b))) ∧
        FlatExec adjust l2 s0 l3 s0 := by
      cases isRem
      · -- div (`isRem = false`)
        let q' : BitVec 64 := if (negA && decide (rRes ≠ 0)) then qRes + 1 else qRes
        let posQ : BitVec 64 := if q' = BitVec.ofNat 64 (2 ^ 63) then BitVec.ofInt 64 (2 ^ 63 - 1) else q'
        let divAdj : BitVec 64 := if (negA != negB) then 0 - q' else posQ
        let l3 := (l2.set (base + 5) (.i64 q')).set (base + 5) (.i64 divAdj)
        refine ⟨l3, by simp [l3, hl2_len], fun j hj => by
            rw [← hl2_pres j hj]; simp [l3, List.getElem?_set_ne (show base + 5 ≠ j by omega)],
          by simp only [Bool.false_eq_true, ↓reduceIte, l3]
             rw [List.getElem?_set_self (by simp [hl2_len]; omega)]
             exact congrArg (some ∘ WVal.i64) hadj.1, ?_⟩
        dsimp only [adjust, Bool.false_eq_true, ↓reduceIte]
        apply fe_localGet hl2_5; apply fe_i64Const; apply fe_i64Add
        apply fe_localGet hl2_5
        apply fe_localGet hl2_1; apply fe_localGet hl2_6; apply fe_i64Const; apply fe_i64Ne
        apply fe_i32And; rw [bv32_and_bool]; apply fe_select_i64; rw [sel_bool]
        apply fe_localSet (by simp [hl2_len]; omega)
        apply fe_i64Const; apply fe_localGet (List.getElem?_set_self (by simp [hl2_len]; omega)); apply fe_i64Sub
        apply fe_i64Const; apply fe_localGet (List.getElem?_set_self (by simp [hl2_len]; omega))
        apply fe_localGet (List.getElem?_set_self (by simp [hl2_len]; omega))
        apply fe_i64Const; apply fe_i64Eq; apply fe_select_i64
        rw [show ∀ (x y : BitVec 64) (p : Prop) [Decidable p],
          (if (if p then (1 : BitVec 32) else 0) ≠ 0 then x else y) = (if p then x else y) by
          intro x y p _; by_cases hp : p <;> simp [hp]]
        apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact hl2_1)
        apply fe_localGet (by rw [List.getElem?_set_ne (by omega)]; exact hl2_2)
        apply fe_i32Xor
        rw [show ((if negA then (1 : BitVec 32) else 0) ^^^ (if negB then 1 else 0)) =
          if (negA != negB) then 1 else 0 by cases negA <;> cases negB <;> decide]
        apply fe_select_i64; rw [sel_bool]
        apply fe_localSet (by simp [hl2_len]; omega)
        exact fe_nil
      · -- rem (`isRem = true`)
        let remAdj : BitVec 64 := if (negA && decide (rRes ≠ 0)) then den - rRes else rRes
        let l3 := l2.set (base + 5) (.i64 remAdj)
        refine ⟨l3, by simp [l3, hl2_len], fun j hj => by
            rw [← hl2_pres j hj]; exact List.getElem?_set_ne (by omega),
          by simp only [↓reduceIte, l3]
             rw [List.getElem?_set_self (by simp [hl2_len]; omega)]
             exact congrArg (some ∘ WVal.i64) hadj.2, ?_⟩
        dsimp only [adjust, ↓reduceIte]
        apply fe_localGet hl2_3; apply fe_localGet hl2_6; apply fe_i64Sub
        apply fe_localGet hl2_6
        apply fe_localGet hl2_1; apply fe_localGet hl2_6; apply fe_i64Const; apply fe_i64Ne
        apply fe_i32And; rw [bv32_and_bool]; apply fe_select_i64; rw [sel_bool]
        apply fe_localSet (by simp [hl2_len]; omega)
        exact fe_nil
    obtain ⟨l3, hl3_len, hl3_pres, hl3_5, hfe_adj⟩ := hres_adj
    have hs_adj := hfe_adj mod preAdj _ stAdj hbody_adj hpc_adj rfl rfl
    -- Step outer `.end_` -> pops `lblIf`
    let stEnd : WState := { stAdj with pc := preAdj.length + adjust.length, locals := l3, stack := s0 }
    have hpc_oend : (mod.funcBodies.getD stEnd.func [])[stEnd.pc]? = some .end_ := by
      have hpc : stEnd.pc = (preAdj ++ adjust).length := by simp [stEnd, List.length_append]
      rw [hpc]; change (mod.funcBodies.getD st.func [])[_]? = _
      rw [show mod.funcBodies.getD st.func [] =
        (preAdj ++ adjust) ++ [AuditInstr.end_] ++ ([AuditInstr.localGet (base + 5)] ++ post) by
        rw [hbody_adj]; simp [List.append_assoc]]
      simpa using getElem?_pre_single (preAdj ++ adjust) .end_ _
    have hstep_oend : wasmStep mod stEnd = .cont { stEnd with
        pc := preAdj.length + adjust.length + 1, labels := st.labels } := by
      unfold wasmStep; simp only [hpc_oend, stEnd, stAdj]
    -- Final `.localGet (base + 5)`
    let resVal : BitVec 64 := if isRem then clampPack 64 true (WVal.s64 a % WVal.s64 b)
      else clampPack 64 true (WVal.s64 a / WVal.s64 b)
    let stFin : WState := { stEnd with pc := preAdj.length + adjust.length + 1, labels := st.labels }
    have hfe_get : FlatExec [.localGet (base + 5)] l3 s0 l3 (s0 ++ [.i64 resVal]) := by
      apply fe_localGet hl3_5; exact fe_nil
    have hbody_get : mod.funcBodies.getD stFin.func [] =
        (preAdj ++ adjust ++ [AuditInstr.end_]) ++ [AuditInstr.localGet (base + 5)] ++ post := by
      change mod.funcBodies.getD st.func [] = _
      rw [hbody_adj]; simp [List.append_assoc]
    have hs_get := hfe_get mod (preAdj ++ adjust ++ [AuditInstr.end_]) post stFin hbody_get
      (by simp [stFin]; omega) rfl rfl
    have hs_setup' : stepN mod setupNZ.length st2 = some st3 := by
      have heq : preNZ.length + setupNZ.length = preBlk.length := by simp [preBlk]
      simpa [st3, heq] using hs_setup
    have htot := stepN_trans (stepN_trans (stepN_trans (stepN_trans (stepN_trans
      (stepN_trans (stepN_trans (stepN_trans hs_head (stepN_one mod _ _ hstep_if)) hs_setup')
        (stepN_one mod _ _ hstep_blk)) (stepN_one mod _ _ hstep_loop)) hs_loop) hs_adj)
        (stepN_one mod _ _ hstep_oend)) hs_get
    have hpc_fin : (preAdj ++ adjust ++ [AuditInstr.end_]).length + [AuditInstr.localGet (base + 5)].length =
        pre.length + (compileDivRem64Instrs base isRem).length := by
      rw [hcode]; simp [preAdj, preBlk, preNZ, nonZeroBranch, List.length_append]; omega
    have hres_eq : resVal = (if isRem = true then
        if WVal.s64 b = 0 then 0 else clampPack 64 true (WVal.s64 a % WVal.s64 b)
      else
        if WVal.s64 b = 0 then 0 else clampPack 64 true (WVal.s64 a / WVal.s64 b)) := by
      cases isRem <;> simp [resVal, hsb_nz]
    refine ⟨headCode.length + 1 + setupNZ.length + 1 + 1 + stepsLoop + adjust.length + 1 + 1,
      l3, hl3_len, hl3_pres, ?_⟩
    rw [← hres_eq, ← hpc_fin]
    simpa [stFin, stEnd, stAdj, st4, st3, st2, st1] using htot

/-! ## 4. Certified `stepN` lemmas for unrolled `v128` lane loops -/

private theorem s32_ofInt_in_range (z : Int) (hlo : -(2 ^ 31 : Int) ≤ z) (hhi : z < 2 ^ 31) :
    WVal.s32 (BitVec.ofInt 32 z) = z := by
  unfold WVal.s32
  rw [BitVec.toNat_ofInt]
  split <;> omega

private theorem int_shiftRight_eq_ediv (x : Int) (s : Nat) :
    x >>> s = x / (2 ^ s : Int) := by
  rw [Int.shiftRight_eq_div_pow]; simp

private theorem decodeLE_range_foldl (f : Nat → Nat) : ∀ (n : Nat),
    decodeLE ((List.range n).map f) =
      (List.range n).foldl (fun acc i => acc + f i * 2 ^ (8 * i)) 0
  | 0 => rfl
  | n + 1 => by
      rw [List.range_succ, List.map_append, List.map_singleton, List.foldl_append,
        List.foldl_cons, List.foldl_nil, ← decodeLE_range_foldl f n]
      have hdec : ∀ (xs : List Nat) (y : Nat),
          decodeLE (xs ++ [y]) = decodeLE xs + y * 2 ^ (8 * xs.length) := by
        intro xs y
        induction xs with
        | nil => simp [decodeLE]
        | cons x xs' ih =>
            simp only [List.cons_append, decodeLE, ih, List.length_cons]
            have hpow : 2 ^ (8 * (xs'.length + 1)) = 256 * 2 ^ (8 * xs'.length) := by
              rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (8 * xs'.length))]
            rw [hpow, Nat.mul_add, Nat.mul_left_comm]
            omega
      simpa using hdec ((List.range n).map f) (f n)

private theorem flatMap_range_succ {α : Type} (f : Nat → List α) (n : Nat) :
    (List.range (n + 1)).flatMap f = (List.range n).flatMap f ++ f n := by
  rw [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]

/-- Prefix accumulator `acc_n` after setting bytes `0 .. n-1` to `valFn i % 256`
    starting from `0` has `acc_n.toNat = ∑_{i < n} (valFn i % 256) * 2^(8*i) < 2^(8*n)`. -/
private theorem foldl_bytes_lt (f : Nat → Nat) : ∀ (n : Nat),
    (List.range n).foldl (fun acc i => acc + (f i % 256) * 2 ^ (8 * i)) 0 < 2 ^ (8 * n)
  | 0 => by simp
  | n + 1 => by
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      have ih := foldl_bytes_lt f n
      have hlt : f n % 256 < 256 := Nat.mod_lt _ (by decide)
      have hpow : 2 ^ (8 * (n + 1)) = 256 * 2 ^ (8 * n) := by
        rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (8 * n))]
      have hmul : (f n % 256) * 2 ^ (8 * n) ≤ 255 * 2 ^ (8 * n) :=
        Nat.mul_le_mul_right _ (by omega)
      omega

private theorem foldl_lanes16_lt (f : Nat → Nat) : ∀ (n : Nat),
    (List.range n).foldl (fun acc i => acc + (f i % 65536) * 2 ^ (16 * i)) 0 < 2 ^ (16 * n)
  | 0 => by simp
  | n + 1 => by
      rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]
      have ih := foldl_lanes16_lt f n
      have hlt : f n % 65536 < 65536 := Nat.mod_lt _ (by decide)
      have hpow : 2 ^ (16 * (n + 1)) = 65536 * 2 ^ (16 * n) := by
        rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (16 * n))]
      have hmul : (f n % 65536) * 2 ^ (16 * n) ≤ 65535 * 2 ^ (16 * n) :=
        Nat.mul_le_mul_right _ (by omega)
      omega

/-- Master 16-byte loop lemma: any per-lane `FlatExec` updating byte `i`
    via `v128Replace8 i` computes `packBytes128 ((List.range 16).map valFn)`. -/
theorem flatExec_range16_replace8 (locs s0 : List WVal)
    (laneFn : Nat → List AuditInstr) (valFn : Nat → Nat)
    (hval_lt : ∀ i < 16, valFn i < 256)
    (hlane : ∀ i < 16, ∀ acc : BitVec 128,
      FlatExec (laneFn i) locs (s0 ++ [.v128 acc]) locs
        (s0 ++ [.v128 (BitVec.ofNat 128
          (acc.toNat % 2 ^ (8 * i) + acc.toNat / 2 ^ (8 * i + 8) * 2 ^ (8 * i + 8) +
            (valFn i % 256) * 2 ^ (8 * i)))])) :
    FlatExec ((List.range 16).flatMap laneFn) locs (s0 ++ [.v128 0]) locs
      (s0 ++ [.v128 (packBytes128 ((List.range 16).map valFn))]) := by
  have hind : ∀ n ≤ 16,
      FlatExec ((List.range n).flatMap laneFn) locs (s0 ++ [.v128 0]) locs
        (s0 ++ [.v128 (BitVec.ofNat 128
          ((List.range n).foldl (fun acc i => acc + (valFn i % 256) * 2 ^ (8 * i)) 0))]) := by
    intro n
    induction n with
    | zero => intro _; exact fe_nil
    | succ k ih =>
        intro hk
        rw [flatMap_range_succ]
        apply fe_append (ih (by omega))
        have hstep := hlane k (by omega)
          (BitVec.ofNat 128 ((List.range k).foldl (fun acc i => acc + (valFn i % 256) * 2 ^ (8 * i)) 0))
        have hacc_lt : (List.range k).foldl (fun acc i => acc + (valFn i % 256) * 2 ^ (8 * i)) 0 < 2 ^ (8 * k) :=
          foldl_bytes_lt valFn k
        have hpow_le : 2 ^ (8 * k) ≤ 2 ^ 128 := Nat.pow_le_pow_right (by decide) (by omega)
        have htoNat : (BitVec.ofNat 128
            ((List.range k).foldl (fun acc i => acc + (valFn i % 256) * 2 ^ (8 * i)) 0)).toNat =
            (List.range k).foldl (fun acc i => acc + (valFn i % 256) * 2 ^ (8 * i)) 0 := by
          rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
        have hpow_lt : 2 ^ (8 * k) < 2 ^ (8 * k + 8) := Nat.pow_lt_pow_right (by decide) (by omega)
        have hmod : (BitVec.ofNat 128
            ((List.range k).foldl (fun acc i => acc + (valFn i % 256) * 2 ^ (8 * i)) 0)).toNat % 2 ^ (8 * k) =
            (List.range k).foldl (fun acc i => acc + (valFn i % 256) * 2 ^ (8 * i)) 0 := by
          rw [htoNat, Nat.mod_eq_of_lt hacc_lt]
        have hdiv : (BitVec.ofNat 128
            ((List.range k).foldl (fun acc i => acc + (valFn i % 256) * 2 ^ (8 * i)) 0)).toNat / 2 ^ (8 * k + 8) = 0 := by
          rw [htoNat, Nat.div_eq_of_lt (by omega)]
        rw [hmod, hdiv, Nat.zero_mul, Nat.add_zero] at hstep
        simpa [List.range_succ, List.foldl_append] using hstep
  have h16 := hind 16 (Nat.le_refl 16)
  have heq : packBytes128 ((List.range 16).map valFn) =
      BitVec.ofNat 128 ((List.range 16).foldl (fun acc i => acc + (valFn i % 256) * 2 ^ (8 * i)) 0) := by
    unfold packBytes128
    have hmap : (List.range 16).map valFn = (List.range 16).map (fun i => valFn i % 256) := by
      apply List.map_congr_left
      intro i hi
      simp only [List.mem_range] at hi
      exact (Nat.mod_eq_of_lt (hval_lt i hi)).symm
    rw [hmap, decodeLE_range_foldl]
  rw [heq]
  exact h16

private theorem decodeLE_flatMap_encodeLE2 (f : Nat → Nat) : ∀ (n : Nat),
    decodeLE (((List.range n).map f).flatMap (fun x => encodeLE 2 x)) =
      (List.range n).foldl (fun acc i => acc + (f i % 65536) * 2 ^ (16 * i)) 0
  | 0 => rfl
  | n + 1 => by
      rw [List.range_succ, List.map_append, List.map_singleton, List.flatMap_append,
        List.flatMap_cons, List.flatMap_nil, List.append_nil,
        List.foldl_append, List.foldl_cons, List.foldl_nil, ← decodeLE_flatMap_encodeLE2 f n]
      have hdec_app : ∀ (xs ys : List Nat),
          decodeLE (xs ++ ys) = decodeLE xs + decodeLE ys * 2 ^ (8 * xs.length) := by
        intro xs ys
        induction xs with
        | nil => simp [decodeLE]
        | cons x xs' ih =>
            simp only [List.cons_append, decodeLE, ih, List.length_cons]
            have hpow : 2 ^ (8 * (xs'.length + 1)) = 256 * 2 ^ (8 * xs'.length) := by
              rw [Nat.mul_add, Nat.pow_add, Nat.mul_comm (2 ^ (8 * xs'.length))]
            rw [hpow, Nat.mul_add, Nat.mul_left_comm]
            omega
      have hlen : (((List.range n).map f).flatMap (fun x => encodeLE 2 x)).length = 2 * n := by
        induction n with
        | zero => rfl
        | succ k ihk =>
            rw [List.range_succ, List.map_append, List.map_singleton, List.flatMap_append,
              List.flatMap_cons, List.flatMap_nil, List.append_nil, List.length_append, ihk]
            simp [encodeLE]; omega
      have hdec2 : decodeLE (encodeLE 2 (f n)) = f n % 65536 := by
        simp [encodeLE, decodeLE]
        have := Nat.div_add_mod (f n % 65536) 256
        have h1 : (f n / 256) % 256 = (f n % 65536) / 256 := by omega
        have h2 : f n % 256 = (f n % 65536) % 256 := by omega
        omega
      rw [hdec_app, hlen, hdec2, show 8 * (2 * n) = 16 * n by omega]

/-- Master 8-lane 16-bit loop lemma: any per-lane `FlatExec` updating lane `i`
    via `v128Replace16 i` computes `packLanes16 ((List.range 8).map valFn)`. -/
theorem flatExec_range8_replace16 (locs s0 : List WVal)
    (laneFn : Nat → List AuditInstr) (valFn : Nat → Nat)
    (hval_lt : ∀ i < 8, valFn i < 65536)
    (hlane : ∀ i < 8, ∀ acc : BitVec 128,
      FlatExec (laneFn i) locs (s0 ++ [.v128 acc]) locs
        (s0 ++ [.v128 (BitVec.ofNat 128
          (acc.toNat % 2 ^ (16 * i) + acc.toNat / 2 ^ (16 * i + 16) * 2 ^ (16 * i + 16) +
            (valFn i % 65536) * 2 ^ (16 * i)))])) :
    FlatExec ((List.range 8).flatMap laneFn) locs (s0 ++ [.v128 0]) locs
      (s0 ++ [.v128 (packLanes16 ((List.range 8).map valFn))]) := by
  have hind : ∀ n ≤ 8,
      FlatExec ((List.range n).flatMap laneFn) locs (s0 ++ [.v128 0]) locs
        (s0 ++ [.v128 (BitVec.ofNat 128
          ((List.range n).foldl (fun acc i => acc + (valFn i % 65536) * 2 ^ (16 * i)) 0))]) := by
    intro n
    induction n with
    | zero => intro _; exact fe_nil
    | succ k ih =>
        intro hk
        rw [flatMap_range_succ]
        apply fe_append (ih (by omega))
        have hstep := hlane k (by omega)
          (BitVec.ofNat 128 ((List.range k).foldl (fun acc i => acc + (valFn i % 65536) * 2 ^ (16 * i)) 0))
        have hacc_lt : (List.range k).foldl (fun acc i => acc + (valFn i % 65536) * 2 ^ (16 * i)) 0 < 2 ^ (16 * k) :=
          foldl_lanes16_lt valFn k
        have hpow_le : 2 ^ (16 * k) ≤ 2 ^ 128 := Nat.pow_le_pow_right (by decide) (by omega)
        have htoNat : (BitVec.ofNat 128
            ((List.range k).foldl (fun acc i => acc + (valFn i % 65536) * 2 ^ (16 * i)) 0)).toNat =
            (List.range k).foldl (fun acc i => acc + (valFn i % 65536) * 2 ^ (16 * i)) 0 := by
          rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
        have hpow_lt : 2 ^ (16 * k) < 2 ^ (16 * k + 16) := Nat.pow_lt_pow_right (by decide) (by omega)
        have hmod : (BitVec.ofNat 128
            ((List.range k).foldl (fun acc i => acc + (valFn i % 65536) * 2 ^ (16 * i)) 0)).toNat % 2 ^ (16 * k) =
            (List.range k).foldl (fun acc i => acc + (valFn i % 65536) * 2 ^ (16 * i)) 0 := by
          rw [htoNat, Nat.mod_eq_of_lt hacc_lt]
        have hdiv : (BitVec.ofNat 128
            ((List.range k).foldl (fun acc i => acc + (valFn i % 65536) * 2 ^ (16 * i)) 0)).toNat / 2 ^ (16 * k + 16) = 0 := by
          rw [htoNat, Nat.div_eq_of_lt (by omega)]
        rw [hmod, hdiv, Nat.zero_mul, Nat.add_zero] at hstep
        simpa [List.range_succ, List.foldl_append] using hstep
  have h8 := hind 8 (Nat.le_refl 8)
  have heq : packLanes16 ((List.range 8).map valFn) =
      BitVec.ofNat 128 ((List.range 8).foldl (fun acc i => acc + (valFn i % 65536) * 2 ^ (16 * i)) 0) := by
    unfold packLanes16 packBytes128
    rw [decodeLE_flatMap_encodeLE2]
  rw [heq]
  exact h8

/-- Certified `FlatExec` for `popcnt8` tail matching `lanePopcnt8`. -/
theorem flatExec_lane_popcnt8 (locs s0 : List WVal) (base : Nat) (a : BitVec 128)
    (hblen : base + 10 ≤ locs.length) (hb32 : base + 10 < 4294967296) :
    let tV := (base + 4) % 4294967296
    let l1 := locs.set (base + 4) (.v128 a)
    FlatExec ([.localSet tV, .v128Const 0] ++
        (List.range 16).flatMap (fun i =>
          [.localGet tV, .v128Extract8u i, .i32Popcnt, .v128Replace8 i]))
      locs (s0 ++ [.v128 a]) l1 (s0 ++ [.v128 (lanePopcnt8 a)]) := by
  intro tV l1
  have hm4 : tV = base + 4 := Nat.mod_eq_of_lt (by omega)
  have hl1_4 : l1[base + 4]? = some (.v128 a) := List.getElem?_set_self (by omega)
  apply fe_append
  · rw [hm4]
    apply fe_localSet (by omega)
    apply fe_v128Const
    exact fe_nil
  · rw [hm4]
    have hpop : lanePopcnt8 a =
        packBytes128 ((List.range 16).map (fun i =>
          ((List.range 8).filter (fun j => Nat.testBit ((a.toNat / 2 ^ (8 * i)) % 256) j)).length)) := by
      unfold lanePopcnt8 bytesOf128
      rw [encodeLE_eq_map_range, List.map_map]
      rfl
    rw [hpop]
    apply flatExec_range16_replace8 l1 s0 _ _
    · intro i _
      have := List.length_filter_le (fun j => Nat.testBit ((a.toNat / 2 ^ (8 * i)) % 256) j) (List.range 8)
      simp at this; omega
    · intro i _ acc
      apply fe_localGet hl1_4
      apply fe_v128Extract8u
      apply fe_i32Popcnt
      apply fe_v128Replace8
      have hb_lt : (a.toNat / 2 ^ (8 * i)) % 256 < 256 := Nat.mod_lt _ (by decide)
      have hpc := popcnt32_eq_popcnt8 ((a.toNat / 2 ^ (8 * i)) % 256) hb_lt
      have hbv : (BitVec.ofNat 32 ((a.toNat / 2 ^ (8 * i)) % 256)).toNat =
          (a.toNat / 2 ^ (8 * i)) % 256 := by
        rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega)]
      have hpc_lt : ((List.range 8).filter (fun j => Nat.testBit ((a.toNat / 2 ^ (8 * i)) % 256) j)).length < 256 := by
        have := List.length_filter_le (fun j => Nat.testBit ((a.toNat / 2 ^ (8 * i)) % 256) j) (List.range 8)
        rw [List.length_range] at this; omega
      have hpc_nat : (BitVec.ofNat 32 (WVal.popcnt 32 (BitVec.ofNat 32 ((a.toNat / 2 ^ (8 * i)) % 256)).toNat)).toNat % 256 =
          ((List.range 8).filter (fun j => Nat.testBit ((a.toNat / 2 ^ (8 * i)) % 256) j)).length % 256 := by
        rw [hbv, hpc, BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show ((List.range 8).filter _).length < 2 ^ 32 by omega)]
      rw [hpc_nat]
      exact fe_nil

/-- Certified `FlatExec` for `shl8` tail matching `laneShift 8 true`. -/
theorem flatExec_lane_shl8 (locs s0 : List WVal) (base : Nat) (a : BitVec 128) (k : BitVec 32)
    (hblen : base + 10 ≤ locs.length) (hb32 : base + 10 < 4294967296) :
    let t32 := (base + 1) % 4294967296
    let tV := (base + 4) % 4294967296
    let l1 := (locs.set (base + 1) (.i32 (k &&& 7))).set (base + 4) (.v128 a)
    FlatExec ([.i32Const 7, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 16).flatMap (fun i =>
          [.localGet tV, .v128Extract8u i, .localGet t32, .i32Shl,
           .i32Const 255, .i32And, .v128Replace8 i]))
      locs ((s0 ++ [.v128 a]) ++ [.i32 k]) l1 (s0 ++ [.v128 (laneShift 8 true a k.toNat)]) := by
  intro t32 tV l1
  have hm1 : t32 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm4 : tV = base + 4 := Nat.mod_eq_of_lt (by omega)
  have hl1_4 : l1[base + 4]? = some (.v128 a) := List.getElem?_set_self (by simp; omega)
  have hl1_1 : l1[base + 1]? = some (.i32 (k &&& 7)) := by
    rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega)
  have hk7 : (k &&& (7 : BitVec 32)).toNat = k.toNat % 8 := by
    rw [BitVec.toNat_and, show (7 : BitVec 32).toNat = 2 ^ 3 - 1 by decide]
    exact Nat.and_two_pow_sub_one_eq_mod k.toNat 3
  apply fe_append
  · rw [hm1, hm4]
    apply fe_i32Const; apply fe_i32And; apply fe_localSet (by omega)
    apply fe_localSet (by simp; omega); apply fe_v128Const; exact fe_nil
  · rw [hm1, hm4]
    have hls : laneShift 8 true a k.toNat =
        packBytes128 ((List.range 16).map (fun i =>
          (((a.toNat / 2 ^ (8 * i)) % 256) * 2 ^ (k.toNat % 8)) % 256)) := by
      unfold laneShift bytesOf128
      simp only [↓reduceIte]
      rw [encodeLE_eq_map_range, List.map_map]; rfl
    rw [hls]
    apply flatExec_range16_replace8 l1 s0 _ _
    · intro i _; exact Nat.mod_lt _ (by decide)
    · intro i _ acc
      apply fe_localGet hl1_4; apply fe_v128Extract8u; apply fe_localGet hl1_1
      apply fe_i32Shl; apply fe_i32Const; apply fe_i32And; apply fe_v128Replace8
      have hsh : ((BitVec.ofNat 32 ((a.toNat / 2 ^ (8 * i)) % 256) <<< ((k &&& 7).toNat % 32)) &&& 255).toNat % 256 =
          (((a.toNat / 2 ^ (8 * i)) % 256) * 2 ^ (k.toNat % 8)) % 256 % 256 := by
        rw [hk7, Nat.mod_eq_of_lt (show k.toNat % 8 < 32 by omega),
          BitVec.toNat_and, show (255 : BitVec 32).toNat = 2 ^ 8 - 1 by decide,
          Nat.and_two_pow_sub_one_eq_mod, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq,
          BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show (a.toNat / 2 ^ (8 * i)) % 256 < 2 ^ 32 by omega)]
        have hlt32 : ((a.toNat / 2 ^ (8 * i)) % 256) * 2 ^ (k.toNat % 8) < 2 ^ 32 := by
          have h1 : (a.toNat / 2 ^ (8 * i)) % 256 < 256 := Nat.mod_lt _ (by decide)
          have h2 : 2 ^ (k.toNat % 8) ≤ 2 ^ 7 := Nat.pow_le_pow_right (by decide) (by omega)
          have := Nat.mul_le_mul (Nat.le_of_lt h1) h2; omega
        rw [Nat.mod_eq_of_lt hlt32, Nat.mod_mod]
      rw [hsh]; exact fe_nil

/-- Certified `FlatExec` for `shr8` tail matching `laneShift 8 false`. -/
theorem flatExec_lane_shr8 (locs s0 : List WVal) (base : Nat) (a : BitVec 128) (k : BitVec 32)
    (hblen : base + 10 ≤ locs.length) (hb32 : base + 10 < 4294967296) :
    let t32 := (base + 1) % 4294967296
    let tV := (base + 4) % 4294967296
    let l1 := (locs.set (base + 1) (.i32 (k &&& 7))).set (base + 4) (.v128 a)
    FlatExec ([.i32Const 7, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 16).flatMap (fun i =>
          [.localGet tV, .v128Extract8u i, .localGet t32, .i32ShrU, .v128Replace8 i]))
      locs ((s0 ++ [.v128 a]) ++ [.i32 k]) l1 (s0 ++ [.v128 (laneShift 8 false a k.toNat)]) := by
  intro t32 tV l1
  have hm1 : t32 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm4 : tV = base + 4 := Nat.mod_eq_of_lt (by omega)
  have hl1_4 : l1[base + 4]? = some (.v128 a) := List.getElem?_set_self (by simp; omega)
  have hl1_1 : l1[base + 1]? = some (.i32 (k &&& 7)) := by
    rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega)
  have hk7 : (k &&& (7 : BitVec 32)).toNat = k.toNat % 8 := by
    rw [BitVec.toNat_and, show (7 : BitVec 32).toNat = 2 ^ 3 - 1 by decide]
    exact Nat.and_two_pow_sub_one_eq_mod k.toNat 3
  apply fe_append
  · rw [hm1, hm4]
    apply fe_i32Const; apply fe_i32And; apply fe_localSet (by omega)
    apply fe_localSet (by simp; omega); apply fe_v128Const; exact fe_nil
  · rw [hm1, hm4]
    have hls : laneShift 8 false a k.toNat =
        packBytes128 ((List.range 16).map (fun i =>
          ((a.toNat / 2 ^ (8 * i)) % 256) / 2 ^ (k.toNat % 8))) := by
      unfold laneShift bytesOf128
      simp only [↓reduceIte, Bool.false_eq_true]
      rw [encodeLE_eq_map_range, List.map_map]; rfl
    rw [hls]
    apply flatExec_range16_replace8 l1 s0 _ _
    · intro i _; exact Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (Nat.mod_lt _ (by decide))
    · intro i _ acc
      apply fe_localGet hl1_4; apply fe_v128Extract8u; apply fe_localGet hl1_1
      apply fe_i32ShrU; apply fe_v128Replace8
      have hsh : (BitVec.ofNat 32 ((a.toNat / 2 ^ (8 * i)) % 256) >>> ((k &&& 7).toNat % 32)).toNat % 256 =
          (((a.toNat / 2 ^ (8 * i)) % 256) / 2 ^ (k.toNat % 8)) % 256 := by
        rw [hk7, Nat.mod_eq_of_lt (show k.toNat % 8 < 32 by omega),
          BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow,
          BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show (a.toNat / 2 ^ (8 * i)) % 256 < 2 ^ 32 by omega)]
      rw [hsh]; exact fe_nil

/-- Certified `FlatExec` for `shrS8` tail matching `laneShiftArith 8`. -/
theorem flatExec_lane_shrS8 (locs s0 : List WVal) (base : Nat) (a : BitVec 128) (k : BitVec 32)
    (hblen : base + 10 ≤ locs.length) (hb32 : base + 10 < 4294967296) :
    let t32 := (base + 1) % 4294967296
    let tV := (base + 4) % 4294967296
    let l1 := (locs.set (base + 1) (.i32 (k &&& 7))).set (base + 4) (.v128 a)
    FlatExec ([.i32Const 7, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 16).flatMap (fun i =>
          [.localGet tV, .v128Extract8s i, .localGet t32, .i32ShrS,
           .i32Const 255, .i32And, .v128Replace8 i]))
      locs ((s0 ++ [.v128 a]) ++ [.i32 k]) l1 (s0 ++ [.v128 (laneShiftArith 8 a k.toNat)]) := by
  intro t32 tV l1
  have hm1 : t32 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm4 : tV = base + 4 := Nat.mod_eq_of_lt (by omega)
  have hl1_4 : l1[base + 4]? = some (.v128 a) := List.getElem?_set_self (by simp; omega)
  have hl1_1 : l1[base + 1]? = some (.i32 (k &&& 7)) := by
    rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega)
  have hk7 : (k &&& (7 : BitVec 32)).toNat = k.toNat % 8 := by
    rw [BitVec.toNat_and, show (7 : BitVec 32).toNat = 2 ^ 3 - 1 by decide]
    exact Nat.and_two_pow_sub_one_eq_mod k.toNat 3
  apply fe_append
  · rw [hm1, hm4]
    apply fe_i32Const; apply fe_i32And; apply fe_localSet (by omega)
    apply fe_localSet (by simp; omega); apply fe_v128Const; exact fe_nil
  · rw [hm1, hm4]
    have hls : laneShiftArith 8 a k.toNat =
        packBytes128 ((List.range 16).map (fun i =>
          ((sNat 8 ((a.toNat / 2 ^ (8 * i)) % 256) >>> (k.toNat % 8)) % (2 ^ 8 : Int)).toNat)) := by
      unfold laneShiftArith bytesOf128
      simp only [↓reduceIte]
      rw [encodeLE_eq_map_range, List.map_map]; rfl
    rw [hls]
    apply flatExec_range16_replace8 l1 s0 _ _
    · intro i _; omega
    · intro i _ acc
      apply fe_localGet hl1_4; apply fe_v128Extract8s; apply fe_localGet hl1_1
      apply fe_i32ShrS; apply fe_i32Const; apply fe_i32And; apply fe_v128Replace8
      have hb_lt : (a.toNat / 2 ^ (8 * i)) % 256 < 256 := Nat.mod_lt _ (by decide)
      generalize (a.toNat / 2 ^ (8 * i)) % 256 = b at hb_lt ⊢
      have hs_eq : WVal.s32 (BitVec.ofInt 32 (if b < 128 then (b : Int) else (b : Int) - 256)) = sNat 8 b := by
        unfold sNat
        have hr : -(2 ^ 31 : Int) ≤ (if b < 128 then (b : Int) else (b : Int) - 256) ∧
            (if b < 128 then (b : Int) else (b : Int) - 256) < 2 ^ 31 := by split <;> omega
        rw [s32_ofInt_in_range _ hr.1 hr.2]
        simp [show (2 ^ (8 - 1) : Nat) = 128 by decide, show (2 ^ 8 : Int) = 256 by decide]
      dsimp only
      rw [hs_eq, hk7, Nat.mod_eq_of_lt (show k.toNat % 8 < 32 by omega),
        int_shiftRight_eq_ediv, BitVec.toNat_and, show (255 : BitVec 32).toNat = 2 ^ 8 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod, BitVec.toNat_ofInt]
      generalize sNat 8 b / (2 ^ (k.toNat % 8) : Int) = q
      have hmod_eq : (q % ((2 ^ 32 : Nat) : Int)).toNat % 256 % 256 = (q % (2 ^ 8 : Int)).toNat % 256 := by
        have h1 : (q % ((2 ^ 32 : Nat) : Int)).toNat % 256 = (q % 256).toNat := by omega
        rw [h1, show (2 ^ 8 : Int) = 256 by decide]
      rw [hmod_eq]; exact fe_nil

/-- Certified `FlatExec` for `shl16` tail matching `laneShift 16 true`. -/
theorem flatExec_lane_shl16 (locs s0 : List WVal) (base : Nat) (a : BitVec 128) (k : BitVec 32)
    (hblen : base + 10 ≤ locs.length) (hb32 : base + 10 < 4294967296) :
    let t32 := (base + 1) % 4294967296
    let tV := (base + 4) % 4294967296
    let l1 := (locs.set (base + 1) (.i32 (k &&& 15))).set (base + 4) (.v128 a)
    FlatExec ([.i32Const 15, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 8).flatMap (fun i =>
          [.localGet tV, .v128Extract16u i, .localGet t32, .i32Shl,
           .i32Const 65535, .i32And, .v128Replace16 i]))
      locs ((s0 ++ [.v128 a]) ++ [.i32 k]) l1 (s0 ++ [.v128 (laneShift 16 true a k.toNat)]) := by
  intro t32 tV l1
  have hm1 : t32 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm4 : tV = base + 4 := Nat.mod_eq_of_lt (by omega)
  have hl1_4 : l1[base + 4]? = some (.v128 a) := List.getElem?_set_self (by simp; omega)
  have hl1_1 : l1[base + 1]? = some (.i32 (k &&& 15)) := by
    rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega)
  have hk15 : (k &&& (15 : BitVec 32)).toNat = k.toNat % 16 := by
    rw [BitVec.toNat_and, show (15 : BitVec 32).toNat = 2 ^ 4 - 1 by decide]
    exact Nat.and_two_pow_sub_one_eq_mod k.toNat 4
  apply fe_append
  · rw [hm1, hm4]
    apply fe_i32Const; apply fe_i32And; apply fe_localSet (by omega)
    apply fe_localSet (by simp; omega); apply fe_v128Const; exact fe_nil
  · rw [hm1, hm4]
    have hpow16 : ∀ i : Nat, 65536 ^ i = 2 ^ (16 * i) := fun i => by
      rw [show (65536 : Nat) = 2 ^ 16 by decide, ← Nat.pow_mul]
    have hls : laneShift 16 true a k.toNat =
        packLanes16 ((List.range 8).map (fun i =>
          (((a.toNat / 2 ^ (16 * i)) % 65536) * 2 ^ (k.toNat % 16)) % 65536)) := by
      unfold laneShift lanes16Of128
      simp only [show ¬(16 = 8) by decide, ↓reduceIte, List.map_map, Function.comp_def, hpow16]
    rw [hls]
    apply flatExec_range8_replace16 l1 s0 _ _
    · intro i _; exact Nat.mod_lt _ (by decide)
    · intro i _ acc
      apply fe_localGet hl1_4; apply fe_v128Extract16u; apply fe_localGet hl1_1
      apply fe_i32Shl; apply fe_i32Const; apply fe_i32And; apply fe_v128Replace16
      have hsh : ((BitVec.ofNat 32 ((a.toNat / 2 ^ (16 * i)) % 65536) <<< ((k &&& 15).toNat % 32)) &&& 65535).toNat % 65536 =
          (((a.toNat / 2 ^ (16 * i)) % 65536) * 2 ^ (k.toNat % 16)) % 65536 % 65536 := by
        rw [hk15, Nat.mod_eq_of_lt (show k.toNat % 16 < 32 by omega),
          BitVec.toNat_and, show (65535 : BitVec 32).toNat = 2 ^ 16 - 1 by decide,
          Nat.and_two_pow_sub_one_eq_mod, BitVec.toNat_shiftLeft, Nat.shiftLeft_eq,
          BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show (a.toNat / 2 ^ (16 * i)) % 65536 < 2 ^ 32 by omega)]
        have hlt32 : ((a.toNat / 2 ^ (16 * i)) % 65536) * 2 ^ (k.toNat % 16) < 2 ^ 32 := by
          have h1 : (a.toNat / 2 ^ (16 * i)) % 65536 < 65536 := Nat.mod_lt _ (by decide)
          have h2 : 2 ^ (k.toNat % 16) ≤ 2 ^ 15 := Nat.pow_le_pow_right (by decide) (by omega)
          have := Nat.mul_le_mul (Nat.le_of_lt h1) h2; omega
        rw [Nat.mod_eq_of_lt hlt32, Nat.mod_mod]
      rw [hsh]; exact fe_nil

/-- Certified `FlatExec` for `shr16` tail matching `laneShift 16 false`. -/
theorem flatExec_lane_shr16 (locs s0 : List WVal) (base : Nat) (a : BitVec 128) (k : BitVec 32)
    (hblen : base + 10 ≤ locs.length) (hb32 : base + 10 < 4294967296) :
    let t32 := (base + 1) % 4294967296
    let tV := (base + 4) % 4294967296
    let l1 := (locs.set (base + 1) (.i32 (k &&& 15))).set (base + 4) (.v128 a)
    FlatExec ([.i32Const 15, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 8).flatMap (fun i =>
          [.localGet tV, .v128Extract16u i, .localGet t32, .i32ShrU, .v128Replace16 i]))
      locs ((s0 ++ [.v128 a]) ++ [.i32 k]) l1 (s0 ++ [.v128 (laneShift 16 false a k.toNat)]) := by
  intro t32 tV l1
  have hm1 : t32 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm4 : tV = base + 4 := Nat.mod_eq_of_lt (by omega)
  have hl1_4 : l1[base + 4]? = some (.v128 a) := List.getElem?_set_self (by simp; omega)
  have hl1_1 : l1[base + 1]? = some (.i32 (k &&& 15)) := by
    rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega)
  have hk15 : (k &&& (15 : BitVec 32)).toNat = k.toNat % 16 := by
    rw [BitVec.toNat_and, show (15 : BitVec 32).toNat = 2 ^ 4 - 1 by decide]
    exact Nat.and_two_pow_sub_one_eq_mod k.toNat 4
  apply fe_append
  · rw [hm1, hm4]
    apply fe_i32Const; apply fe_i32And; apply fe_localSet (by omega)
    apply fe_localSet (by simp; omega); apply fe_v128Const; exact fe_nil
  · rw [hm1, hm4]
    have hpow16 : ∀ i : Nat, 65536 ^ i = 2 ^ (16 * i) := fun i => by
      rw [show (65536 : Nat) = 2 ^ 16 by decide, ← Nat.pow_mul]
    have hls : laneShift 16 false a k.toNat =
        packLanes16 ((List.range 8).map (fun i =>
          ((a.toNat / 2 ^ (16 * i)) % 65536) / 2 ^ (k.toNat % 16))) := by
      unfold laneShift lanes16Of128
      simp only [show ¬(16 = 8) by decide, ↓reduceIte, Bool.false_eq_true, List.map_map, Function.comp_def, hpow16]
    rw [hls]
    apply flatExec_range8_replace16 l1 s0 _ _
    · intro i _; exact Nat.lt_of_le_of_lt (Nat.div_le_self _ _) (Nat.mod_lt _ (by decide))
    · intro i _ acc
      apply fe_localGet hl1_4; apply fe_v128Extract16u; apply fe_localGet hl1_1
      apply fe_i32ShrU; apply fe_v128Replace16
      have hsh : (BitVec.ofNat 32 ((a.toNat / 2 ^ (16 * i)) % 65536) >>> ((k &&& 15).toNat % 32)).toNat % 65536 =
          (((a.toNat / 2 ^ (16 * i)) % 65536) / 2 ^ (k.toNat % 16)) % 65536 := by
        rw [hk15, Nat.mod_eq_of_lt (show k.toNat % 16 < 32 by omega),
          BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow,
          BitVec.toNat_ofNat, Nat.mod_eq_of_lt (show (a.toNat / 2 ^ (16 * i)) % 65536 < 2 ^ 32 by omega)]
      rw [hsh]; exact fe_nil

/-- Certified `FlatExec` for `shrS16` tail matching `laneShiftArith 16`. -/
theorem flatExec_lane_shrS16 (locs s0 : List WVal) (base : Nat) (a : BitVec 128) (k : BitVec 32)
    (hblen : base + 10 ≤ locs.length) (hb32 : base + 10 < 4294967296) :
    let t32 := (base + 1) % 4294967296
    let tV := (base + 4) % 4294967296
    let l1 := (locs.set (base + 1) (.i32 (k &&& 15))).set (base + 4) (.v128 a)
    FlatExec ([.i32Const 15, .i32And, .localSet t32, .localSet tV, .v128Const 0] ++
        (List.range 8).flatMap (fun i =>
          [.localGet tV, .v128Extract16s i, .localGet t32, .i32ShrS,
           .i32Const 65535, .i32And, .v128Replace16 i]))
      locs ((s0 ++ [.v128 a]) ++ [.i32 k]) l1 (s0 ++ [.v128 (laneShiftArith 16 a k.toNat)]) := by
  intro t32 tV l1
  have hm1 : t32 = base + 1 := Nat.mod_eq_of_lt (by omega)
  have hm4 : tV = base + 4 := Nat.mod_eq_of_lt (by omega)
  have hl1_4 : l1[base + 4]? = some (.v128 a) := List.getElem?_set_self (by simp; omega)
  have hl1_1 : l1[base + 1]? = some (.i32 (k &&& 15)) := by
    rw [List.getElem?_set_ne (by omega)]; exact List.getElem?_set_self (by omega)
  have hk15 : (k &&& (15 : BitVec 32)).toNat = k.toNat % 16 := by
    rw [BitVec.toNat_and, show (15 : BitVec 32).toNat = 2 ^ 4 - 1 by decide]
    exact Nat.and_two_pow_sub_one_eq_mod k.toNat 4
  apply fe_append
  · rw [hm1, hm4]
    apply fe_i32Const; apply fe_i32And; apply fe_localSet (by omega)
    apply fe_localSet (by simp; omega); apply fe_v128Const; exact fe_nil
  · rw [hm1, hm4]
    have hpow16 : ∀ i : Nat, 65536 ^ i = 2 ^ (16 * i) := fun i => by
      rw [show (65536 : Nat) = 2 ^ 16 by decide, ← Nat.pow_mul]
    have hls : laneShiftArith 16 a k.toNat =
        packLanes16 ((List.range 8).map (fun i =>
          ((sNat 16 ((a.toNat / 2 ^ (16 * i)) % 65536) >>> (k.toNat % 16)) % (2 ^ 16 : Int)).toNat)) := by
      unfold laneShiftArith lanes16Of128
      simp only [show ¬(16 = 8) by decide, ↓reduceIte, List.map_map, Function.comp_def, hpow16]
    rw [hls]
    apply flatExec_range8_replace16 l1 s0 _ _
    · intro i _; omega
    · intro i _ acc
      apply fe_localGet hl1_4; apply fe_v128Extract16s; apply fe_localGet hl1_1
      apply fe_i32ShrS; apply fe_i32Const; apply fe_i32And; apply fe_v128Replace16
      have hb_lt : (a.toNat / 2 ^ (16 * i)) % 65536 < 65536 := Nat.mod_lt _ (by decide)
      generalize (a.toNat / 2 ^ (16 * i)) % 65536 = b at hb_lt ⊢
      have hs_eq : WVal.s32 (BitVec.ofInt 32 (if b < 32768 then (b : Int) else (b : Int) - 65536)) = sNat 16 b := by
        unfold sNat
        have hr : -(2 ^ 31 : Int) ≤ (if b < 32768 then (b : Int) else (b : Int) - 65536) ∧
            (if b < 32768 then (b : Int) else (b : Int) - 65536) < 2 ^ 31 := by split <;> omega
        rw [s32_ofInt_in_range _ hr.1 hr.2]
        simp [show (2 ^ (16 - 1) : Nat) = 32768 by decide, show (2 ^ 16 : Int) = 65536 by decide]
      dsimp only
      rw [hs_eq, hk15, Nat.mod_eq_of_lt (show k.toNat % 16 < 32 by omega),
        int_shiftRight_eq_ediv, BitVec.toNat_and, show (65535 : BitVec 32).toNat = 2 ^ 16 - 1 by decide,
        Nat.and_two_pow_sub_one_eq_mod, BitVec.toNat_ofInt]
      generalize sNat 16 b / (2 ^ (k.toNat % 16) : Int) = q
      have hmod_eq : (q % ((2 ^ 32 : Nat) : Int)).toNat % 65536 % 65536 = (q % (2 ^ 16 : Int)).toNat % 65536 := by
        have h1 : (q % ((2 ^ 32 : Nat) : Int)).toNat % 65536 = (q % 65536).toNat := by omega
        rw [h1, show (2 ^ 16 : Int) = 65536 by decide]
      rw [hmod_eq]; exact fe_nil

end WrelaSpec
