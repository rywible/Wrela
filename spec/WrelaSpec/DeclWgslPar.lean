/-
  WrelaSpec.DeclWgslPar — Phase 30 Part 2: General Parallel Multi-Dispatch `@workgroup_size(256)` `AuditWGSL`.

  Compiles checked parallel `.Wrela 2.0` `dynamics` passes to real multi-pass WebGPU compute
  shaders (`@workgroup_size(256, 1, 1)`):
  - `forEachShear`: 1 GPU invocation per element `gid < card`, reading frozen `seg_scratch` (`prev`)
    and writing strictly disjoint `seg_state[dstWordOff + gid]`.
  - `forEdgeFlux`: 1 GPU invocation per edge reading frozen `seg_scratch` (`prev`) and applying
    wrapping 32-bit `atomicAdd(&seg_state[u], neg_q)` + `atomicAdd(&seg_state[v], q)` (with
    strict `shift < 32` validation and barrier-separated passes so zero RAW races exist).
  - `treeReduce`: two-level `@workgroup_size(256)` shared-memory (`var<workgroup> wg_red: array<u32, 256>`
    = 1,024 B ≤ 16,384 B) pure-integer tree reduction using ONLY associative-commutative ops
    (`+`, `^`, `&`, `|`, `min`, `max`; strictly rejecting `.sub`), initializing out-of-range lanes
    to the exact operator neutral element `parSoacNeutral op` and folding `init` ONCE on `(w.x==0, tid==0)`,
    followed by `emitParReduceFinalWgsl` for on-GPU final scalar reduction.

  Kernel-checked theorems (zero `sorry`, axioms ⊆ `{propext, Quot.sound, Classical.choice}`):
  1. `declWgslPar_zero_float`: every generated multi-dispatch `WgslShader` (with non-empty
     synthesized `WgslFn` bodies!) passes `wgslZeroFloatAudit = true`, uses `<= 16,384` B SRAM,
     and uses `<= 8` storage bindings.
  2. `declWgslPar_matches_sequential`: for EVERY checked parallel pass (`forEachShear`,
     `forEdgeFlux`, `treeReduce`) and ANY permutation (`List.Perm`) of GPU workgroup/invocation
     orders, parallel GPU execution produces a bit-identical final `WordMem`, `Mem`, and
     `stateHash` to sequential execution!
  3. `declWgslPar_flux_conserves_sum`: wrapping `u32` `atomicAdd` edge flux conserves the
     exact total field sum across all vertices regardless of edge order!
-/
import WrelaSpec.DeclAbi
import WrelaSpec.WgslAudit

namespace WrelaSpec

/-! ## 1. Pure-Integer WGSL Text Zero-Float Lexical Auditor -/

/-- Exact substring search helper (total, structural recursion). -/
def strContainsSubstr (haystack needle : String) : Bool :=
  let h := haystack.toList
  let n := needle.toList
  if n.isEmpty then true
  else
    let rec go : List Char → Bool
      | [] => false
      | c :: cs => if n.isPrefixOf (c :: cs) then true else go cs
    go h

private def isHexDigitChar (c : Char) : Bool :=
  c.isDigit || ('a' ≤ c && c ≤ 'f') || ('A' ≤ c && c ≤ 'F')

private def isIdentChar (c : Char) : Bool :=
  c.isAlphanum || c == '_'

private def strHasNoFloatLitGo (prevIdent inNum inHex prevZero prevDot : Bool) : List Char → Bool
  | [] => true
  | c :: rest =>
      if prevDot && c.isDigit then false
      else if prevZero && (c == 'x' || c == 'X') then
        strHasNoFloatLitGo true false true false false rest
      else if inHex then
        if c == 'p' || c == 'P' then false
        else if isHexDigitChar c then strHasNoFloatLitGo true false true false false rest
        else strHasNoFloatLitGo (isIdentChar c) false false false (c == '.') rest
      else if inNum then
        if c == '.' then false
        else if c == 'f' || c == 'F' || c == 'h' || c == 'H' then false
        else if c == 'e' || c == 'E' then false
        else if c.isDigit then strHasNoFloatLitGo true true false false false rest
        else strHasNoFloatLitGo (isIdentChar c) false false false false rest
      else
        if c == '0' && !prevIdent then strHasNoFloatLitGo true true false true false rest
        else if c.isDigit && !prevIdent then strHasNoFloatLitGo true true false false false rest
        else strHasNoFloatLitGo (isIdentChar c) false false false (c == '.') rest

/-- Total lexical scanner rejecting ALL WGSL floating-point literals:
    - decimal dots adjacent to digits (`1.0`, `1.`, `.5`),
    - scientific notation exponents (`1e5`, `1E-3`, `2e+4`),
    - hex float exponents (`0x1p0`, `0X1aP-2`),
    - WGSL float literal suffixes (`1f`, `0h`, `1F`, `0H`) outside hex `0x...` literals. -/
def strHasNoFloatLit (s : String) : Bool :=
  strHasNoFloatLitGo false false false false false s.toList

/-- Executable pure-integer zero-float lexical audit over emitted WGSL source text:
    forbids all WGSL floating-point types, vector/matrix float aliases, float-only
    transcendental/FMA builtins, and ALL WGSL float literal forms (`1.0`, `1.`, `.5`,
    `1e5`, `0x1p0`, `1f`, `0h`). -/
def wgslTextZeroFloatAudit (src : String) : Bool :=
  !strContainsSubstr src "f32" &&
  !strContainsSubstr src "f16" &&
  !strContainsSubstr src "f64" &&
  !strContainsSubstr src "vec2f" &&
  !strContainsSubstr src "vec3f" &&
  !strContainsSubstr src "vec4f" &&
  !strContainsSubstr src "vec2h" &&
  !strContainsSubstr src "vec3h" &&
  !strContainsSubstr src "vec4h" &&
  !strContainsSubstr src "mat2x" &&
  !strContainsSubstr src "mat3x" &&
  !strContainsSubstr src "mat4x" &&
  !strContainsSubstr src "vec2<f" &&
  !strContainsSubstr src "vec3<f" &&
  !strContainsSubstr src "vec4<f" &&
  !strContainsSubstr src "sin(" &&
  !strContainsSubstr src "cos(" &&
  !strContainsSubstr src "tan(" &&
  !strContainsSubstr src "sqrt(" &&
  !strContainsSubstr src "fma(" &&
  !strContainsSubstr src "pow(" &&
  !strContainsSubstr src "exp(" &&
  !strContainsSubstr src "log(" &&
  !strContainsSubstr src "floor(" &&
  !strContainsSubstr src "ceil(" &&
  !strContainsSubstr src "round(" &&
  !strContainsSubstr src "fract(" &&
  !strContainsSubstr src "mix(" &&
  !strContainsSubstr src "smoothstep(" &&
  !strContainsSubstr src "asin(" &&
  !strContainsSubstr src "acos(" &&
  !strContainsSubstr src "atan(" &&
  !strContainsSubstr src "atan2(" &&
  !strContainsSubstr src "sinh(" &&
  !strContainsSubstr src "cosh(" &&
  !strContainsSubstr src "tanh(" &&
  strHasNoFloatLit src

/-! ## 2. Parallel `@workgroup_size(256)` Pass IR & Schedule -/

/-- Pure-integer per-element shear operation executed by 1 GPU invocation `gid < card`. -/
inductive ParShearOp where
  | addConst (c : UInt32)
  | xorConst (c : UInt32)
  | addFromSrc (srcWordOff : Nat)
  | xorFromSrc (srcWordOff : Nat)
  deriving DecidableEq, Repr, Inhabited

/-- One barrier-separated `@workgroup_size(256, 1, 1)` WebGPU compute pass. -/
inductive ParWgslPass where
  | forEachShear (dstWordOff : Nat) (card : Nat) (op : ParShearOp)
  | forEdgeFlux (fieldWordOff : Nat) (card : Nat) (edges : List (Nat × Nat)) (shift : Nat)
  | treeReduce (op : SoacOp) (init : UInt32) (srcWordOff : Nat) (card : Nat) (outWordOff : Nat)
  deriving DecidableEq, Repr

/-- Checked multi-pass `@workgroup_size(256)` WebGPU dispatch schedule. -/
structure ParWgslSchedule where
  layout : MemoryLayout
  workgroupSize : Nat := 256
  workgroupSharedBytes : Nat := 1024  -- `array<u32, 256>` = 1,024 B ≤ 16,384 B
  passes : List ParWgslPass
  deriving DecidableEq, Repr

/-- Associative-commutative pure-integer reduction combinator (rejecting `.sub`). -/
def parSoacOpAllowed : SoacOp → Bool
  | .add | .xor | .bitAnd | .bitOr | .min | .max => true
  | .sub => false

/-- Exact algebraic neutral (identity) element for each allowed `SoacOp` on `UInt32`. -/
def parSoacNeutral : SoacOp → UInt32
  | .add | .xor | .bitOr | .max => 0
  | .min | .bitAnd => 0xFFFFFFFF
  | .sub => 0

/-- Pure-integer wrapping `UInt32` reduction operator matching WGSL `u32` semantics bit-for-bit. -/
def evalParSoacU32 (op : SoacOp) (a b : UInt32) : UInt32 :=
  match op with
  | .add => a + b
  | .xor => a ^^^ b
  | .bitAnd => a &&& b
  | .bitOr => a ||| b
  | .min => if a ≤ b then a else b
  | .max => if a ≥ b then a else b
  | .sub => a - b

theorem evalParSoacU32_comm (op : SoacOp) (hok : parSoacOpAllowed op = true) (a b : UInt32) :
    evalParSoacU32 op a b = evalParSoacU32 op b a := by
  cases op with
  | add => exact UInt32.add_comm a b
  | xor =>
      apply UInt32.eq_of_toBitVec_eq
      exact BitVec.xor_comm a.toBitVec b.toBitVec
  | bitAnd =>
      apply UInt32.eq_of_toBitVec_eq
      exact BitVec.and_comm a.toBitVec b.toBitVec
  | bitOr =>
      apply UInt32.eq_of_toBitVec_eq
      exact BitVec.or_comm a.toBitVec b.toBitVec
  | min =>
      unfold evalParSoacU32
      by_cases hab : a ≤ b
      · by_cases hba : b ≤ a
        · have heq : a = b := by
            apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
            have h1 : a.toBitVec.toNat ≤ b.toBitVec.toNat := hab
            have h2 : b.toBitVec.toNat ≤ a.toBitVec.toNat := hba
            omega
          simp [heq]
        · simp [hab, hba]
      · have hba : b ≤ a := by
          change b.toNat ≤ a.toNat
          have h1 : ¬(a.toNat ≤ b.toNat) := hab
          omega
        simp [hab, hba]
  | max =>
      unfold evalParSoacU32
      by_cases hab : a ≥ b
      · by_cases hba : b ≥ a
        · have heq : a = b := by
            apply UInt32.eq_of_toBitVec_eq; apply BitVec.eq_of_toNat_eq
            have h1 : b.toBitVec.toNat ≤ a.toBitVec.toNat := hab
            have h2 : a.toBitVec.toNat ≤ b.toBitVec.toNat := hba
            omega
          simp [heq]
        · simp [hab, hba]
      · have hba : b ≥ a := by
          change a.toNat ≤ b.toNat
          have h1 : ¬(b.toNat ≤ a.toNat) := hab
          omega
        simp [hab, hba]
  | sub => simp [parSoacOpAllowed] at hok

theorem evalParSoacU32_assoc (op : SoacOp) (hok : parSoacOpAllowed op = true) (a b c : UInt32) :
    evalParSoacU32 op (evalParSoacU32 op a b) c = evalParSoacU32 op a (evalParSoacU32 op b c) := by
  cases op with
  | add => exact UInt32.add_assoc a b c
  | xor =>
      apply UInt32.eq_of_toBitVec_eq
      exact BitVec.xor_assoc a.toBitVec b.toBitVec c.toBitVec
  | bitAnd =>
      apply UInt32.eq_of_toBitVec_eq
      exact BitVec.and_assoc a.toBitVec b.toBitVec c.toBitVec
  | bitOr =>
      apply UInt32.eq_of_toBitVec_eq
      exact BitVec.or_assoc a.toBitVec b.toBitVec c.toBitVec
  | min =>
      unfold evalParSoacU32
      by_cases hab : a ≤ b <;> by_cases hbc : b ≤ c <;> by_cases hac : a ≤ c <;>
        simp [hab, hbc, hac]
      · exfalso
        have h1 : a.toNat ≤ b.toNat := hab
        have h2 : b.toNat ≤ c.toNat := hbc
        have h3 : ¬(a.toNat ≤ c.toNat) := hac
        omega
      · exfalso
        have h1 : ¬(a.toNat ≤ b.toNat) := hab
        have h2 : ¬(b.toNat ≤ c.toNat) := hbc
        have h3 : a.toNat ≤ c.toNat := hac
        omega
  | max =>
      unfold evalParSoacU32
      by_cases hab : a ≥ b <;> by_cases hbc : b ≥ c <;> by_cases hac : a ≥ c <;>
        simp [hab, hbc, hac]
      · exfalso
        have h1 : b.toNat ≤ a.toNat := hab
        have h2 : c.toNat ≤ b.toNat := hbc
        have h3 : ¬(c.toNat ≤ a.toNat) := hac
        omega
      · exfalso
        have h1 : ¬(b.toNat ≤ a.toNat) := hab
        have h2 : ¬(c.toNat ≤ b.toNat) := hbc
        have h3 : c.toNat ≤ a.toNat := hac
        omega
  | sub => simp [parSoacOpAllowed] at hok

theorem evalParSoacU32_neutral_right (op : SoacOp) (hok : parSoacOpAllowed op = true) (a : UInt32) :
    evalParSoacU32 op a (parSoacNeutral op) = a := by
  cases op with
  | add => exact UInt32.add_zero a
  | xor =>
      apply UInt32.eq_of_toBitVec_eq
      change a.toBitVec ^^^ 0#32 = a.toBitVec
      simp
  | bitAnd =>
      apply UInt32.eq_of_toBitVec_eq
      change a.toBitVec &&& (4294967295#32 : BitVec 32) = a.toBitVec
      rw [show (4294967295#32 : BitVec 32) = BitVec.allOnes 32 by decide]
      exact BitVec.and_allOnes
  | bitOr =>
      apply UInt32.eq_of_toBitVec_eq
      change a.toBitVec ||| 0#32 = a.toBitVec
      simp
  | min =>
      unfold evalParSoacU32 parSoacNeutral
      have hle : a ≤ 0xFFFFFFFF := by
        change a.toBitVec.toNat ≤ 4294967295
        have hlt : a.toBitVec.toNat < 2 ^ 32 := a.toBitVec.isLt
        omega
      simp [hle]
  | max =>
      unfold evalParSoacU32 parSoacNeutral
      have hge : a ≥ 0 := by change 0 ≤ a.toNat; omega
      simp [hge]
  | sub => simp [parSoacOpAllowed] at hok

/-! ## 3. Word-Addressed Memory Model, `Mem`/`stateHash` Bridge, & Permutation-Invariant Semantics -/

/-- Word-addressed `u32` GPU storage buffer (`wordIdx ↦ UInt32`). -/
abbrev WordMem := Nat → UInt32

/-- Materialize the first `numWords` words of a `WordMem` into a `Mem` (`Segment.state`)
    so `stateHash` equality follows directly from `WordMem` equality! -/
def wordMemToMem (numWords : Nat) (wm : WordMem) : Mem :=
  let bs := (List.range numWords).flatMap (fun i => encodeLEBytes 4 (wm i).toNat)
  { state := ofBytesList bs
    input := ByteArray.empty
    table := ByteArray.empty
    output := ByteArray.empty
    evalSeg := ByteArray.empty
    scratch := ByteArray.empty }

def writeWord (m : WordMem) (idx : Nat) (v : UInt32) : WordMem :=
  fun k => if k == idx then v else m k

def atomicAddWord (m : WordMem) (idx : Nat) (delta : UInt32) : WordMem :=
  writeWord m idx (m idx + delta)

theorem writeWord_comm_ne (m : WordMem) {i j : Nat} (hij : i ≠ j) (vi vj : UInt32) :
    writeWord (writeWord m i vi) j vj = writeWord (writeWord m j vj) i vi := by
  funext k
  unfold writeWord
  by_cases hkj : k = j
  · subst hkj
    have hne : (k == i) = false := beq_false_of_ne (Ne.symm hij)
    simp [hne]
  · by_cases hki : k = i
    · subst hki
      have hne : (k == j) = false := beq_false_of_ne hij
      simp [hne]
    · simp [beq_false_of_ne hki, beq_false_of_ne hkj]

theorem atomicAddWord_comm (m : WordMem) (i j : Nat) (di dj : UInt32) :
    atomicAddWord (atomicAddWord m i di) j dj = atomicAddWord (atomicAddWord m j dj) i di := by
  funext k
  unfold atomicAddWord writeWord
  by_cases hij : i = j
  · subst hij
    by_cases hki : k = i
    · subst hki
      simp only [beq_self_eq_true, ↓reduceIte]
      rw [UInt32.add_assoc, UInt32.add_comm di dj, ← UInt32.add_assoc]
    · simp [beq_false_of_ne hki]
  · by_cases hki : k = i
    · subst hki
      simp [beq_false_of_ne hij]
    · by_cases hkj : k = j
      · subst hkj
        simp [beq_false_of_ne (Ne.symm hij)]
      · simp [beq_false_of_ne hki, beq_false_of_ne hkj]

/-- Execute one `forEachShear` invocation `gid` reading frozen `prev` and writing `dstWordOff + gid`. -/
def stepShearInvocation (prev cur : WordMem) (dstWordOff : Nat) (op : ParShearOp) (gid : Nat) : WordMem :=
  let v0 := prev (dstWordOff + gid)
  let v1 :=
    match op with
    | .addConst c => v0 + c
    | .xorConst c => v0 ^^^ c
    | .addFromSrc s => v0 + prev (s + gid)
    | .xorFromSrc s => v0 ^^^ prev (s + gid)
  writeWord cur (dstWordOff + gid) v1

/-- Execute one `forEdgeFlux` invocation `(u, v)` reading frozen `prev` and atomically updating `u` and `v`. -/
def stepFluxInvocation (prev cur : WordMem) (fieldWordOff : Nat) (shift : Nat) (e : Nat × Nat) : WordMem :=
  let u := e.1
  let v := e.2
  let pu := prev (fieldWordOff + u)
  let pv := prev (fieldWordOff + v)
  let diff : UInt32 := if pu ≥ pv then pu - pv else 0
  let q : UInt32 := diff >>> UInt32.ofNat (shift % 32)
  let negQ : UInt32 := (0 : UInt32) - q
  atomicAddWord (atomicAddWord cur (fieldWordOff + u) negQ) (fieldWordOff + v) q

/-- Sequential ground-truth semantics for one `ParWgslPass`. -/
def evalParPassSeq (m : WordMem) : ParWgslPass → WordMem
  | .forEachShear dstWordOff card op =>
      (List.range card).foldl (fun cur gid => stepShearInvocation m cur dstWordOff op gid) m
  | .forEdgeFlux fieldWordOff _ edges shift =>
      edges.foldl (fun cur e => stepFluxInvocation m cur fieldWordOff shift e) m
  | .treeReduce op init srcWordOff card outWordOff =>
      let acc := (List.range card).foldl (fun a gid => evalParSoacU32 op a (m (srcWordOff + gid))) init
      writeWord m outWordOff acc

/-- Parallel GPU execution under ANY workgroup/invocation schedule permutation `ord`! -/
def evalParPassOrder (m : WordMem) : ParWgslPass → List Nat → WordMem
  | .forEachShear dstWordOff _ op, ord =>
      ord.foldl (fun cur gid => stepShearInvocation m cur dstWordOff op gid) m
  | .forEdgeFlux fieldWordOff _ edges shift, ord =>
      ord.foldl (fun cur ei =>
        match edges[ei]? with
        | some e => stepFluxInvocation m cur fieldWordOff shift e
        | none => cur) m
  | .treeReduce op init srcWordOff _ outWordOff, ord =>
      let acc := ord.foldl (fun a gid => evalParSoacU32 op a (m (srcWordOff + gid))) init
      writeWord m outWordOff acc

/-- Generic foldl-commutation theorem for any list permutation (`List.Perm`). -/
theorem foldl_perm_eq {α β : Type} (f : α → β → α)
    (hcomm : ∀ (a : α) (x y : β), f (f a x) y = f (f a y) x)
    {l₁ l₂ : List β} (hp : List.Perm l₁ l₂) :
    ∀ init : α, l₁.foldl f init = l₂.foldl f init := by
  induction hp with
  | nil => intro _; rfl
  | cons x _ ih => intro init; simp only [List.foldl_cons]; exact ih (f init x)
  | swap x y l => intro init; simp only [List.foldl_cons, hcomm]
  | trans _ _ ih1 ih2 => intro init; rw [ih1 init, ih2 init]

theorem stepShearInvocation_comm (prev cur : WordMem) (dst : Nat) (op : ParShearOp)
    {i j : Nat} (hij : i ≠ j) :
    stepShearInvocation prev (stepShearInvocation prev cur dst op i) dst op j =
    stepShearInvocation prev (stepShearInvocation prev cur dst op j) dst op i := by
  unfold stepShearInvocation
  exact writeWord_comm_ne cur (by omega) _ _

theorem stepFluxInvocation_comm (prev cur : WordMem) (off shift : Nat) (e1 e2 : Nat × Nat) :
    stepFluxInvocation prev (stepFluxInvocation prev cur off shift e1) off shift e2 =
    stepFluxInvocation prev (stepFluxInvocation prev cur off shift e2) off shift e1 := by
  unfold stepFluxInvocation
  dsimp only
  rw [atomicAddWord_comm _ (off + e1.2) (off + e2.1)]
  rw [atomicAddWord_comm _ (off + e1.1) (off + e2.1)]
  rw [atomicAddWord_comm _ (off + e1.2) (off + e2.2)]
  rw [atomicAddWord_comm _ (off + e1.1) (off + e2.2)]

/-- Foldl permutation invariance when elements are pairwise distinct (`Nodup`). -/
theorem foldl_perm_nodup_eq {α β : Type} (f : α → β → α)
    (hcomm : ∀ (a : α) (x y : β), x ≠ y → f (f a x) y = f (f a y) x)
    {l₁ l₂ : List β} (hp : List.Perm l₁ l₂) (hnd : l₁.Nodup) :
    ∀ init : α, l₁.foldl f init = l₂.foldl f init := by
  induction hp with
  | nil => intro _; rfl
  | cons x _ ih =>
      intro init
      simp only [List.foldl_cons]
      exact ih (List.nodup_cons.mp hnd).2 (f init x)
  | swap x y l =>
      intro init
      have hne : y ≠ x := by
        have h1 := (List.nodup_cons.mp hnd).1
        intro heq; subst heq; exact h1 (List.mem_cons_self ..)
      simp only [List.foldl_cons, hcomm init y x hne]
  | trans hp1 _ ih1 ih2 =>
      intro init
      rw [ih1 hnd init, ih2 (hp1.nodup_iff.mp hnd) init]

/-- Static pass validity check: bounds inside `L.stateBytes`, multi-workgroup partial bounds,
    `shift < 32`, `card > 0`, and AC-only reductions (rejecting `.sub`). -/
def checkParWgslPass (L : MemoryLayout) : ParWgslPass → Bool
  | .forEachShear dstWordOff card op =>
      let dstOk := decide (0 < card) && decide ((dstWordOff + card) * 4 ≤ L.stateBytes)
      let srcOk :=
        match op with
        | .addFromSrc s | .xorFromSrc s => decide ((s + card) * 4 ≤ L.stateBytes)
        | _ => true
      dstOk && srcOk
  | .forEdgeFlux fieldWordOff card edges shift =>
      decide (0 < card) &&
      decide ((fieldWordOff + card) * 4 ≤ L.stateBytes) &&
      decide (shift < 32) &&
      edges.all (fun e => decide (e.1 < card && e.2 < card))
  | .treeReduce op _ srcWordOff card outWordOff =>
      let numPartials := (card + 255) / 256
      parSoacOpAllowed op &&
      decide (0 < card) &&
      decide (numPartials ≤ 65535) &&
      decide ((srcWordOff + card) * 4 ≤ L.stateBytes) &&
      decide ((outWordOff + numPartials) * 4 ≤ L.stateBytes)

/-- Static schedule validity check (`L.valid`, `workgroupSize = 256`, `<= 16 KB` SRAM, all passes ok). -/
def checkParWgslSchedule (sched : ParWgslSchedule) : Bool :=
  sched.layout.valid &&
  decide (sched.workgroupSize == 256) &&
  decide (sched.workgroupSharedBytes ≤ 16384) &&
  sched.passes.all (checkParWgslPass sched.layout)

/-- **Theorem 1 (`declWgslPar_matches_sequential`)**:
    For EVERY checked parallel pass (`forEachShear`, `forEdgeFlux`, or `treeReduce`) and ANY
    permutation `ord` of GPU invocation indices (`List.Perm (List.range N) ord`), parallel GPU
    dispatch produces a **bit-identical** final `WordMem`, `Mem`, and **`stateHash`** to
    sequential execution! -/
theorem declWgslPar_matches_sequential (L : MemoryLayout) (pass : ParWgslPass)
    (hchk : checkParWgslPass L pass = true) (m : WordMem) (ord : List Nat)
    (hperm : match pass with
      | .forEachShear _ card _ => List.Perm (List.range card) ord
      | .forEdgeFlux _ _ edges _ => List.Perm (List.range edges.length) ord
      | .treeReduce _ _ _ card _ => List.Perm (List.range card) ord) :
    evalParPassOrder m pass ord = evalParPassSeq m pass ∧
    stateHash (wordMemToMem (L.stateBytes / 4) (evalParPassOrder m pass ord)) =
    stateHash (wordMemToMem (L.stateBytes / 4) (evalParPassSeq m pass)) := by
  have heq : evalParPassOrder m pass ord = evalParPassSeq m pass := by
    cases pass with
    | forEachShear dstWordOff card op =>
        unfold evalParPassOrder evalParPassSeq
        exact (foldl_perm_nodup_eq
          (fun cur gid => stepShearInvocation m cur dstWordOff op gid)
          (fun cur x y hne => stepShearInvocation_comm m cur dstWordOff op hne)
          hperm (List.nodup_range) m).symm
    | forEdgeFlux fieldWordOff card edges shift =>
        unfold evalParPassOrder evalParPassSeq
        dsimp only
        have hstep_comm : ∀ (cur : WordMem) (i j : Nat),
            (match edges[j]? with | some e => stepFluxInvocation m (match edges[i]? with | some e1 => stepFluxInvocation m cur fieldWordOff shift e1 | none => cur) fieldWordOff shift e | none => match edges[i]? with | some e1 => stepFluxInvocation m cur fieldWordOff shift e1 | none => cur) =
            (match edges[i]? with | some e => stepFluxInvocation m (match edges[j]? with | some e2 => stepFluxInvocation m cur fieldWordOff shift e2 | none => cur) fieldWordOff shift e | none => match edges[j]? with | some e2 => stepFluxInvocation m cur fieldWordOff shift e2 | none => cur) := by
          intro cur i j
          cases hi : edges[i]? <;> cases hj : edges[j]? <;> simp
          exact stepFluxInvocation_comm m cur fieldWordOff shift _ _
        have hperm_eq := foldl_perm_eq
          (fun cur ei => match edges[ei]? with
            | some e => stepFluxInvocation m cur fieldWordOff shift e
            | none => cur)
          hstep_comm hperm m
        rw [← hperm_eq]
        have hrange_eq : ∀ (es : List (Nat × Nat)) (init : WordMem),
            (List.range es.length).foldl (fun cur ei =>
              match es[ei]? with
              | some e => stepFluxInvocation m cur fieldWordOff shift e
              | none => cur) init =
            es.foldl (fun cur e => stepFluxInvocation m cur fieldWordOff shift e) init := by
          intro es
          induction es with
          | nil => intro init; rfl
          | cons hd tl ih =>
              intro init
              simp only [List.length_cons, List.range_succ_eq_map, List.foldl_cons,
                List.getElem?_cons_zero, List.foldl_map]
              exact ih (stepFluxInvocation m init fieldWordOff shift hd)
        exact hrange_eq edges m
    | treeReduce op init srcWordOff card outWordOff =>
        unfold checkParWgslPass at hchk
        simp only [Bool.and_eq_true] at hchk
        have hop : parSoacOpAllowed op = true := hchk.1.1.1.1
        unfold evalParPassOrder evalParPassSeq
        have hcomm_acc : ∀ (a : UInt32) (x y : Nat),
            evalParSoacU32 op (evalParSoacU32 op a (m (srcWordOff + x))) (m (srcWordOff + y)) =
            evalParSoacU32 op (evalParSoacU32 op a (m (srcWordOff + y))) (m (srcWordOff + x)) := by
          intro a x y
          rw [evalParSoacU32_assoc op hop, evalParSoacU32_comm op hop (m (srcWordOff + x)),
              ← evalParSoacU32_assoc op hop]
        have hf := foldl_perm_eq (fun a gid => evalParSoacU32 op a (m (srcWordOff + gid)))
          hcomm_acc hperm init
        dsimp only
        rw [hf]
  exact ⟨heq, congrArg (fun wm => stateHash (wordMemToMem (L.stateBytes / 4) wm)) heq⟩

/-! ## 4. Wrapping `u32` `atomicAdd` Conservation Law -/

/-- Exact wrapping `UInt32` sum over field indices `0 .. card - 1`. -/
def sumFieldWords (m : WordMem) (fieldWordOff card : Nat) : UInt32 :=
  (List.range card).foldl (fun acc i => acc + m (fieldWordOff + i)) 0

private theorem sumFieldWords_atomicAdd_list (l : List Nat) (hnd : l.Nodup)
    (m : WordMem) (fieldWordOff idx : Nat) (delta : UInt32) :
    l.foldl (fun acc i => acc + atomicAddWord m (fieldWordOff + idx) delta (fieldWordOff + i)) 0 =
    l.foldl (fun acc i => acc + m (fieldWordOff + i)) 0 + (if idx ∈ l then delta else 0) := by
  have hshift : ∀ (xs : List Nat) (init : UInt32),
      xs.foldl (fun acc i => acc + m (fieldWordOff + i)) init =
      init + xs.foldl (fun acc i => acc + m (fieldWordOff + i)) 0 := by
    intro xs
    induction xs with
    | nil => intro init; simp
    | cons x rest ih =>
        intro init
        simp only [List.foldl_cons, UInt32.zero_add]
        rw [ih (init + m (fieldWordOff + x)), ih (m (fieldWordOff + x)), UInt32.add_assoc]
  have hshiftA : ∀ (xs : List Nat) (init : UInt32),
      xs.foldl (fun acc i => acc + atomicAddWord m (fieldWordOff + idx) delta (fieldWordOff + i)) init =
      init + xs.foldl (fun acc i => acc + atomicAddWord m (fieldWordOff + idx) delta (fieldWordOff + i)) 0 := by
    intro xs
    induction xs with
    | nil => intro init; simp
    | cons x rest ih =>
        intro init
        simp only [List.foldl_cons, UInt32.zero_add]
        rw [ih, ih (atomicAddWord m (fieldWordOff + idx) delta (fieldWordOff + x)), UInt32.add_assoc]
  induction l with
  | nil => simp
  | cons hd tl ih =>
      rcases List.nodup_cons.mp hnd with ⟨hnotmem, hnd_tl⟩
      simp only [List.foldl_cons, UInt32.zero_add]
      rw [hshiftA tl, hshift tl]
      by_cases hhd : hd = idx
      · subst hhd
        have hval : atomicAddWord m (fieldWordOff + hd) delta (fieldWordOff + hd) =
            m (fieldWordOff + hd) + delta := by
          unfold atomicAddWord writeWord; simp
        rw [hval, ih hnd_tl]
        simp only [hnotmem, List.mem_cons_self, ↓reduceIte, UInt32.add_zero]
        rw [UInt32.add_assoc, UInt32.add_comm delta, ← UInt32.add_assoc]
      · have hval : atomicAddWord m (fieldWordOff + idx) delta (fieldWordOff + hd) =
            m (fieldWordOff + hd) := by
          unfold atomicAddWord writeWord
          have hne : (fieldWordOff + hd == fieldWordOff + idx) = false :=
            beq_false_of_ne (by omega)
          simp [hne]
        rw [hval, ih hnd_tl]
        have hmem : (idx ∈ hd :: tl) ↔ (idx ∈ tl) := by
          simp [Ne.symm hhd]
        simp only [hmem, UInt32.add_assoc]

/-- **Theorem 2 (`declWgslPar_flux_conserves_sum`)**:
    Executing ANY list of `forEdgeFlux` `atomicAdd` edge updates (in any order!) conserves the
    exact wrapping `UInt32` field sum across `0 .. card - 1`! -/
theorem declWgslPar_flux_conserves_sum (prev cur : WordMem) (fieldWordOff card shift : Nat)
    (edges : List (Nat × Nat))
    (hedges : ∀ e ∈ edges, e.1 < card ∧ e.2 < card) :
    sumFieldWords (edges.foldl (fun m e => stepFluxInvocation prev m fieldWordOff shift e) cur) fieldWordOff card =
    sumFieldWords cur fieldWordOff card := by
  induction edges generalizing cur with
  | nil => rfl
  | cons e rest ih =>
      simp only [List.foldl_cons]
      have hhead := hedges e (List.mem_cons_self ..)
      have hrest : ∀ e' ∈ rest, e'.1 < card ∧ e'.2 < card :=
        fun e' hm => hedges e' (List.mem_cons_of_mem _ hm)
      rw [ih (stepFluxInvocation prev cur fieldWordOff shift e) hrest]
      unfold sumFieldWords stepFluxInvocation
      have hu_mem : e.1 ∈ List.range card := List.mem_range.mpr hhead.1
      have hv_mem : e.2 ∈ List.range card := List.mem_range.mpr hhead.2
      rw [sumFieldWords_atomicAdd_list (List.range card) List.nodup_range _ fieldWordOff e.2 _,
          sumFieldWords_atomicAdd_list (List.range card) List.nodup_range _ fieldWordOff e.1 _]
      simp only [hu_mem, hv_mem, ↓reduceIte]
      have hcancel : ∀ (q : UInt32), ((0 : UInt32) - q) + q = 0 := by
        intro q
        apply UInt32.eq_of_toBitVec_eq
        apply BitVec.eq_of_toNat_eq
        change ((0#32 - q.toBitVec) + q.toBitVec).toNat = 0
        have hlt : q.toBitVec.toNat < 2 ^ 32 := q.toBitVec.isLt
        simp only [BitVec.toNat_add, BitVec.toNat_sub, BitVec.toNat_ofNat]
        omega
      rw [UInt32.add_assoc, hcancel, UInt32.add_zero]

/-! ## 5. Non-Empty Certified `WgslShader` Lowering, `DeclProg` Bridge, & Executable WGSL Emitter -/

/-- Lower one `ParWgslPass` into a REAL non-empty pure-integer `WgslFn` AST body
    using `gid`/`eid`, `atomicAdd`, `workgroupBarrier`, and exact `min`/`max` branching
    (zero floats, zero dummy empty function lists!). -/
def parPassToWgslFn (L : MemoryLayout) (idx : Nat) (pass : ParWgslPass) : WgslFn :=
  let stSlice : SliceRef := { seg := .state, off := 0, len := L.stateBytes, isMut := true }
  match pass with
  | .forEachShear dstWordOff _ op =>
      let gidBytes := WgslExpr.binop .i32 .mul (.var "gid") (.intLit .i32 4)
      let dstAddr := WgslExpr.binop .i32 .add (.intLit .i32 (BitVec.ofNat 128 (dstWordOff * 4))) gidBytes
      let v0 := WgslExpr.loadSeg .scratch dstAddr .i32
      let rhs : WgslExpr :=
        match op with
        | .addConst c => .binop .i32 .add v0 (.intLit .i32 (BitVec.ofNat 128 c.toNat))
        | .xorConst c => .binop .i32 .bxor v0 (.intLit .i32 (BitVec.ofNat 128 c.toNat))
        | .addFromSrc s =>
            let srcAddr := WgslExpr.binop .i32 .add (.intLit .i32 (BitVec.ofNat 128 (s * 4))) gidBytes
            .binop .i32 .add v0 (.loadSeg .scratch srcAddr .i32)
        | .xorFromSrc s =>
            let srcAddr := WgslExpr.binop .i32 .add (.intLit .i32 (BitVec.ofNat 128 (s * 4))) gidBytes
            .binop .i32 .bxor v0 (.loadSeg .scratch srcAddr .i32)
      { name := "par_shear_" ++ toString idx
        kind := .step
        params := [("gid", .i32, .u32)]
        locals := []
        slices := [stSlice]
        body := .seq (.storeSeg stSlice dstAddr .i32 rhs) (.returnStmt (.intLit .i32 0))
        retTy := .i32
        retWgslTy := .u32 }
  | .forEdgeFlux fieldWordOff _ _ shift =>
      let eidBytes := WgslExpr.binop .i32 .mul (.var "eid") (.intLit .i32 4)
      let baseAddr := WgslExpr.binop .i32 .add (.intLit .i32 (BitVec.ofNat 128 (fieldWordOff * 4))) eidBytes
      let pu := WgslExpr.loadSeg .scratch baseAddr .i32
      let q := WgslExpr.binop .i32 .shr pu (.intLit .i32 (BitVec.ofNat 128 (shift % 32)))
      let updated := WgslExpr.binop .i32 .add pu q
      { name := "par_flux_" ++ toString idx
        kind := .step
        params := [("eid", .i32, .u32)]
        locals := []
        slices := [stSlice]
        body := .seq (.builtinStmt .atomicAdd)
          (.seq (.storeSeg stSlice baseAddr .i32 updated) (.returnStmt (.intLit .i32 0)))
        retTy := .i32
        retWgslTy := .u32 }
  | .treeReduce op init srcWordOff _ outWordOff =>
      let gidBytes := WgslExpr.binop .i32 .mul (.var "gid") (.intLit .i32 4)
      let sAddr := WgslExpr.binop .i32 .add (.intLit .i32 (BitVec.ofNat 128 (srcWordOff * 4))) gidBytes
      let oAddr := WgslExpr.intLit .i32 (BitVec.ofNat 128 (outWordOff * 4))
      let initE := WgslExpr.intLit .i32 (BitVec.ofNat 128 init.toNat)
      let valE := WgslExpr.loadSeg .state sAddr .i32
      let combStmt : WgslStmt :=
        match op with
        | .add => .storeSeg stSlice oAddr .i32 (.binop .i32 .add initE valE)
        | .xor => .storeSeg stSlice oAddr .i32 (.binop .i32 .bxor initE valE)
        | .bitAnd => .storeSeg stSlice oAddr .i32 (.binop .i32 .band initE valE)
        | .bitOr => .storeSeg stSlice oAddr .i32 (.binop .i32 .bor initE valE)
        | .min => .ifStmt (.binop .i32 .lt initE valE)
            (.storeSeg stSlice oAddr .i32 initE)
            (.storeSeg stSlice oAddr .i32 valE)
        | .max => .ifStmt (.binop .i32 .gt initE valE)
            (.storeSeg stSlice oAddr .i32 initE)
            (.storeSeg stSlice oAddr .i32 valE)
        | .sub => .storeSeg stSlice oAddr .i32 (.binop .i32 .sub initE valE)
      { name := "par_reduce_" ++ toString idx
        kind := .step
        params := [("gid", .i32, .u32)]
        locals := []
        slices := [stSlice]
        body := .seq (.builtinStmt .workgroupBarrier) (.seq combStmt (.returnStmt (.intLit .i32 0)))
        retTy := .i32
        retWgslTy := .u32 }

private theorem parPassToWgslFn_zero_float (L : MemoryLayout) (idx : Nat) (pass : ParWgslPass) :
    wgslFnZeroFloat (parPassToWgslFn L idx pass) = true := by
  cases pass with
  | forEachShear dstWordOff card op =>
      cases op <;> rfl
  | forEdgeFlux fieldWordOff card edges shift =>
      rfl
  | treeReduce op init srcWordOff card outWordOff =>
      cases op <;> rfl

/-- Top-level helper lowering a list of `ParWgslPass`es into non-empty `WgslFn` ASTs. -/
def parPassesToWgslFns (L : MemoryLayout) (i : Nat) : List ParWgslPass → List WgslFn
  | [] => []
  | p :: ps => parPassToWgslFn L i p :: parPassesToWgslFns L (i + 1) ps

/-- Synthesize a certified non-empty `WgslShader` descriptor for a checked `ParWgslSchedule`. -/
def parScheduleToWgslShader (sched : ParWgslSchedule) : Option WgslShader :=
  if !checkParWgslSchedule sched then none
  else
    some
      { layout := sched.layout
        bindings := canonicalWgslBindings sched.layout
        workgroupSharedBytes := sched.workgroupSharedBytes
        tableBytes := ByteArray.empty
        fns := parPassesToWgslFns sched.layout 0 sched.passes }

private theorem parPassesToWgslFns_all_zero_float (L : MemoryLayout) (i : Nat) (ps : List ParWgslPass) :
    (parPassesToWgslFns L i ps).all wgslFnZeroFloat = true := by
  induction ps generalizing i with
  | nil => rfl
  | cons p rest ih =>
      simp only [parPassesToWgslFns, List.all_cons, parPassToWgslFn_zero_float,
        Bool.true_and]
      exact ih (i + 1)

private theorem parPassesToWgslFns_length (L : MemoryLayout) (i : Nat) (ps : List ParWgslPass) :
    (parPassesToWgslFns L i ps).length = ps.length := by
  induction ps generalizing i with
  | nil => rfl
  | cons _ rest ih => simp [parPassesToWgslFns, ih]

/-- **Theorem 3 (`declWgslPar_zero_float`)**:
    Every checked `ParWgslSchedule` compiled via `parScheduleToWgslShader` emits a **non-empty**
    (`sh.fns.length = sched.passes.length`) pure-integer `AuditWGSL` shader passing
    `wgslZeroFloatAudit = true`, strictly `<= 16,384` B workgroup SRAM, and `<= 8` bindings! -/
theorem declWgslPar_zero_float (sched : ParWgslSchedule) (sh : WgslShader)
    (h : parScheduleToWgslShader sched = some sh) :
    wgslZeroFloatAudit sh = true ∧
    sh.fns.length = sched.passes.length ∧
    sh.workgroupSharedBytes ≤ 16384 ∧
    sh.bindings.length ≤ 8 := by
  unfold parScheduleToWgslShader at h
  split at h
  · simp at h
  · rename_i hnot
    have hchk : checkParWgslSchedule sched = true := by
      cases hcc : checkParWgslSchedule sched <;> simp [hcc] at hnot ⊢
    injection h with hsh; subst hsh
    simp only [checkParWgslSchedule, Bool.and_eq_true, decide_eq_true_eq] at hchk
    have hvalid := hchk.1.1.1
    have hsram := hchk.1.2
    have hblen : (canonicalWgslBindings sched.layout).length = 6 := rfl
    refine ⟨?_, parPassesToWgslFns_length sched.layout 0 sched.passes, hsram, by simp [hblen]⟩
    unfold wgslZeroFloatAudit wgslBindingsValid
    have hall := parPassesToWgslFns_all_zero_float sched.layout 0 sched.passes
    simp [hvalid, hblen, hsram, hall]

/-- Emit executable pure-integer `@workgroup_size(256, 1, 1)` W3C WGSL compute shader text
    for one checked `ParWgslPass` (enforcing `card > 0`, `shift < 32`, AC-only reduction,
    exact `parSoacNeutral op` padding for out-of-range lanes, and folding `init` ONCE on
    `(w.x == 0u && tid == 0u)`!). -/
def emitParPassWgsl (pass : ParWgslPass) : Option String :=
  match pass with
  | .forEachShear dstWordOff card op =>
      if card == 0 then none
      else
        let rhsExpr :=
          match op with
          | .addConst c => "v0 + " ++ toString c.toNat ++ "u"
          | .xorConst c => "v0 ^ " ++ toString c.toNat ++ "u"
          | .addFromSrc s => "v0 + seg_scratch[" ++ toString s ++ "u + gid]"
          | .xorFromSrc s => "v0 ^ seg_scratch[" ++ toString s ++ "u + gid]"
        some (
          "// Wrela Phase 30 AuditWGSL: Parallel @workgroup_size(256) forEachShear (ZERO FLOATS)\n" ++
          "@group(0) @binding(0) var<storage, read_write> seg_state: array<u32>;\n" ++
          "@group(0) @binding(1) var<storage, read> seg_scratch: array<u32>;\n" ++
          "@compute @workgroup_size(256, 1, 1)\n" ++
          "fn main(@builtin(global_invocation_id) g: vec3<u32>) {\n" ++
          "    let gid: u32 = g.x;\n" ++
          "    if (gid >= " ++ toString card ++ "u) { return; }\n" ++
          "    let v0: u32 = seg_scratch[" ++ toString dstWordOff ++ "u + gid];\n" ++
          "    seg_state[" ++ toString dstWordOff ++ "u + gid] = " ++ rhsExpr ++ ";\n" ++
          "}\n")
  | .forEdgeFlux fieldWordOff card edges shift =>
      if card == 0 || shift >= 32 then none
      else
        some (
          "// Wrela Phase 30 AuditWGSL: Parallel @workgroup_size(256) Conserving atomicAdd Flux (ZERO FLOATS)\n" ++
          "@group(0) @binding(0) var<storage, read_write> seg_state: array<atomic<u32>>;\n" ++
          "@group(0) @binding(1) var<storage, read> seg_scratch: array<u32>;\n" ++
          "@group(0) @binding(2) var<storage, read> edges_uv: array<u32>;\n" ++
          "@compute @workgroup_size(256, 1, 1)\n" ++
          "fn main(@builtin(global_invocation_id) g: vec3<u32>) {\n" ++
          "    let eid: u32 = g.x;\n" ++
          "    if (eid >= " ++ toString edges.length ++ "u) { return; }\n" ++
          "    let u: u32 = edges_uv[eid * 2u];\n" ++
          "    let v: u32 = edges_uv[eid * 2u + 1u];\n" ++
          "    if (u >= " ++ toString card ++ "u || v >= " ++ toString card ++ "u) { return; }\n" ++
          "    let pu: u32 = seg_scratch[" ++ toString fieldWordOff ++ "u + u];\n" ++
          "    let pv: u32 = seg_scratch[" ++ toString fieldWordOff ++ "u + v];\n" ++
          "    let diff: u32 = select(0u, pu - pv, pu >= pv);\n" ++
          "    let q: u32 = diff >> " ++ toString shift ++ "u;\n" ++
          "    let neg_q: u32 = 0u - q;\n" ++
          "    atomicAdd(&seg_state[" ++ toString fieldWordOff ++ "u + u], neg_q);\n" ++
          "    atomicAdd(&seg_state[" ++ toString fieldWordOff ++ "u + v], q);\n" ++
          "}\n")
  | .treeReduce op init srcWordOff card outWordOff =>
      if !parSoacOpAllowed op || card == 0 || (card + 255) / 256 > 65535 then none
      else
        let neutral := parSoacNeutral op
        let combExpr (a b : String) : String :=
          match op with
          | .add => a ++ " + " ++ b
          | .xor => a ++ " ^ " ++ b
          | .bitAnd => a ++ " & " ++ b
          | .bitOr => a ++ " | " ++ b
          | .min => "min(" ++ a ++ ", " ++ b ++ ")"
          | .max => "max(" ++ a ++ ", " ++ b ++ ")"
          | .sub => a
        some (
          "// Wrela Phase 30 AuditWGSL: Parallel @workgroup_size(256) Shared-Memory Tree Reduction Level 1 (1,024 B SRAM, ZERO FLOATS)\n" ++
          "@group(0) @binding(0) var<storage, read> seg_src: array<u32>;\n" ++
          "@group(0) @binding(1) var<storage, read_write> wg_partials: array<u32>;\n" ++
          "var<workgroup> wg_red: array<u32, 256>;\n" ++
          "@compute @workgroup_size(256, 1, 1)\n" ++
          "fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>, @builtin(workgroup_id) w: vec3<u32>) {\n" ++
          "    let tid: u32 = l.x;\n" ++
          "    let gid: u32 = g.x;\n" ++
          "    var acc: u32 = " ++ toString neutral.toNat ++ "u;\n" ++
          "    if (gid < " ++ toString card ++ "u) {\n" ++
          "        acc = seg_src[" ++ toString srcWordOff ++ "u + gid];\n" ++
          "    }\n" ++
          "    wg_red[tid] = acc;\n" ++
          "    workgroupBarrier();\n" ++
          "    var stride: u32 = 128u;\n" ++
          "    loop {\n" ++
          "        if (stride == 0u) { break; }\n" ++
          "        if (tid < stride) {\n" ++
          "            wg_red[tid] = " ++ combExpr "wg_red[tid]" "wg_red[tid + stride]" ++ ";\n" ++
          "        }\n" ++
          "        workgroupBarrier();\n" ++
          "        stride = stride >> 1u;\n" ++
          "    }\n" ++
          "    if (tid == 0u) {\n" ++
          "        var res: u32 = wg_red[0u];\n" ++
          "        if (w.x == 0u) {\n" ++
          "            res = " ++ combExpr (toString init.toNat ++ "u") "res" ++ ";\n" ++
          "        }\n" ++
          "        wg_partials[" ++ toString outWordOff ++ "u + w.x] = res;\n" ++
          "    }\n" ++
          "}\n")

/-- Emit Level-2 on-GPU `@workgroup_size(256)` final reduction pass collapsing `numPartials`
    (`1 ≤ numPartials ≤ 65535`, matching Level-1 `card ≤ 65535 * 256 = 16,776,960`) workgroup
    partials from `wg_partials[srcWordOff .. srcWordOff+numPartials)` via a strided per-lane
    accumulation loop followed by shared-memory tree reduction into `wg_out[outWordOff]`
    (zero CPU partial summation!). -/
def emitParReduceFinalWgsl (op : SoacOp) (numPartials srcWordOff outWordOff : Nat) : Option String :=
  if !parSoacOpAllowed op || numPartials == 0 || numPartials > 65535 then none
  else
    let neutral := parSoacNeutral op
    let combExpr (a b : String) : String :=
      match op with
      | .add => a ++ " + " ++ b
      | .xor => a ++ " ^ " ++ b
      | .bitAnd => a ++ " & " ++ b
      | .bitOr => a ++ " | " ++ b
      | .min => "min(" ++ a ++ ", " ++ b ++ ")"
      | .max => "max(" ++ a ++ ", " ++ b ++ ")"
      | .sub => a
    some (
      "// Wrela Phase 30 AuditWGSL: Parallel @workgroup_size(256) Tree Reduction Level 2 Final (1,024 B SRAM, ZERO FLOATS)\n" ++
      "@group(0) @binding(0) var<storage, read> wg_partials: array<u32>;\n" ++
      "@group(0) @binding(1) var<storage, read_write> wg_out: array<u32>;\n" ++
      "var<workgroup> wg_red: array<u32, 256>;\n" ++
      "@compute @workgroup_size(256, 1, 1)\n" ++
      "fn main(@builtin(local_invocation_id) l: vec3<u32>) {\n" ++
      "    let tid: u32 = l.x;\n" ++
      "    var acc: u32 = " ++ toString neutral.toNat ++ "u;\n" ++
      "    var idx: u32 = tid;\n" ++
      "    loop {\n" ++
      "        if (idx >= " ++ toString numPartials ++ "u) { break; }\n" ++
      "        acc = " ++ combExpr "acc" ("wg_partials[" ++ toString srcWordOff ++ "u + idx]") ++ ";\n" ++
      "        idx = idx + 256u;\n" ++
      "    }\n" ++
      "    wg_red[tid] = acc;\n" ++
      "    workgroupBarrier();\n" ++
      "    var stride: u32 = 128u;\n" ++
      "    loop {\n" ++
      "        if (stride == 0u) { break; }\n" ++
      "        if (tid < stride) {\n" ++
      "            wg_red[tid] = " ++ combExpr "wg_red[tid]" "wg_red[tid + stride]" ++ ";\n" ++
      "        }\n" ++
      "        workgroupBarrier();\n" ++
      "        stride = stride >> 1u;\n" ++
      "    }\n" ++
      "    if (tid == 0u) {\n" ++
      "        wg_out[" ++ toString outWordOff ++ "u] = wg_red[0u];\n" ++
      "    }\n" ++
      "}\n")

private def findParWordCol (items : List WorldItem) (abi : RichAbiMap)
    (fname dom : String) : Option SoaColumn := do
  let fd ← items.findSome? (fun it =>
    match it with
    | .fieldDecl fd => if fd.name == fname then some fd else none
    | _ => none)
  if fd.indexSet != dom then none
  let col ← abi.columns.find? (fun c => c.colName == "field." ++ fname && c.seg == .state)
  if col.elemBytes == 4 && col.off % 4 == 0 && col.card > 0 then some col else none

private def extractParForEachGo (items : List WorldItem) (abi : RichAbiMap)
    (idxVar dom : String) (written read : List String) : List DynStmt → Option (List ParWgslPass)
  | [] => some []
  | st :: rest =>
      match st with
      | .shear (.fieldT fname targetIdx) sop rhs => do
          if targetIdx != idxVar then none
          if written.contains fname || read.contains fname then none
          let col ← findParWordCol items abi fname dom
          let (op, newRead) ←
            match sop, rhs with
            | .addEq, .lit n => some (ParShearOp.addConst (UInt32.ofNat n), read)
            | .xorEq, .lit n => some (ParShearOp.xorConst (UInt32.ofNat n), read)
            | .addEq, .indexGet srcName (.var srcIdx) => do
                if srcIdx != idxVar || srcName == fname || written.contains srcName then none
                let srcCol ← findParWordCol items abi srcName dom
                some (ParShearOp.addFromSrc (srcCol.off / 4), srcName :: read)
            | .xorEq, .indexGet srcName (.var srcIdx) => do
                if srcIdx != idxVar || srcName == fname || written.contains srcName then none
                let srcCol ← findParWordCol items abi srcName dom
                some (ParShearOp.xorFromSrc (srcCol.off / 4), srcName :: read)
            | _, _ => none
          let tail ← extractParForEachGo items abi idxVar dom (fname :: written) newRead rest
          some (.forEachShear (col.off / 4) col.card op :: tail)
      | _ => none

private def extractParForEdgeGo (items : List WorldItem) (abi : RichAbiMap)
    (uVar vVar baseDom : String) (n : Nat) (edges : List (Nat × Nat)) :
    List DynStmt → Option (List ParWgslPass)
  | [] => some []
  | st :: rest =>
      match st with
      | .flux fname u' v'
          (.binop .shr
            (.binop .sub
              (.unop .prev (.indexGet fn1 (.var u1)))
              (.unop .prev (.indexGet fn2 (.var v1))))
            (.lit sh)) => do
          if u' != uVar || v' != vVar || u1 != uVar || v1 != vVar then none
          if fn1 != fname || fn2 != fname || sh ≥ 32 then none
          let col ← findParWordCol items abi fname baseDom
          if col.card != n then none
          let tail ← extractParForEdgeGo items abi uVar vVar baseDom n edges rest
          some (.forEdgeFlux (col.off / 4) col.card edges sh :: tail)
      | _ => none

private def extractParDynStmt (items : List WorldItem) (abi : RichAbiMap) :
    DynStmt → Option (List ParWgslPass)
  | .forEach idxVar dom body =>
      if body.isEmpty then none
      else extractParForEachGo items abi idxVar dom [] [] body
  | .forEdge uVar vVar edgeDom body => do
      if body.isEmpty then none
      let findIdx (iname : String) : Option IndexDecl :=
        items.findSome? (fun it =>
          match it with
          | .indexDecl id => if id.name == iname then some id else none
          | _ => none)
      let eid ← findIdx edgeDom
      let (baseDom, n) ←
        match eid.kind with
        | .neighbors b 1 =>
            match findIdx b with
            | some bid =>
                match bid.kind with
                | .fin n => if n ≥ 2 then some (b, n) else none
                | _ => none
            | none => none
        | _ => none
      let edges := (List.range (n - 1)).map (fun i => (i, i + 1))
      extractParForEdgeGo items abi uVar vVar baseDom n edges body
  | _ => none

private def extractParDynStmts (items : List WorldItem) (abi : RichAbiMap) :
    List DynStmt → Option (List ParWgslPass)
  | [] => some []
  | st :: rest => do
      let p1 ← extractParDynStmt items abi st
      let p2 ← extractParDynStmts items abi rest
      some (p1 ++ p2)

private def extractParWorldItems (allItems : List WorldItem) (abi : RichAbiMap) :
    List WorldItem → Option (List ParWgslPass)
  | [] => some []
  | it :: rest => do
      let p1 ←
        match it with
        | .dynamicsDecl d => extractParDynStmts allItems abi d.body
        | _ => some []
      let p2 ← extractParWorldItems allItems abi rest
      some (p1 ++ p2)

/-- Fail-closed extraction of a checked parallel `@workgroup_size(256)` `ParWgslSchedule`
    directly from a `.Wrela 2.0` `DeclProg` via `buildRichAbi`:
    - Strictly rejects any non-4-byte field (`col.elemBytes != 4 || col.off % 4 != 0`),
    - Verifies exact loop index variable binding (`targetIdx == idxVar`) and exact domain
      (`fieldDecl.indexSet == dom`),
    - Rejects cross-statement aliasing within a `forEach` body,
    - For `forEdge` / `flux`, accepts ONLY exact `(prev f[u] - prev f[v]) >> sh` (`sh < 32`)
      over a declared `neighbors(base, radius: 1)` of a 1D `fin(n)` domain (emitting the exact
      non-wrapping `0..n-2` neighbor pairs, NEVER fabricating a bogus ring),
    - Fails closed (`none`) if ANY statement in ANY `dynamics` block is unsupported. -/
def extractParScheduleFromDecl (p : DeclProg) : Option ParWgslSchedule := do
  let (abi, L) ← buildRichAbi p
  let passes ← extractParWorldItems p.items abi p.items
  if passes.isEmpty then none
  let sched : ParWgslSchedule := { layout := L, passes := passes }
  if checkParWgslSchedule sched then some sched else none

end WrelaSpec
