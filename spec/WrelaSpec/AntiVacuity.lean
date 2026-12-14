/-
  WrelaSpec.AntiVacuity — Phase 2 anti-vacuity proof suite and raw-byte
  end-to-end compilation theorems.

  Concrete anti-vacuity coverage over the certified baseline (`Dev`) compiler:
  1. `compile_end_to_end`: end-to-end soundness theorem directly over raw source
     `ByteArray` inputs and raw linear-memory `ByteArray` outputs
     (`state`, `output`, `stateHashBytes`) without custom equivalence
     predicates.
  2. `compileSourceToWasm_valid_wire` & `av_totality_and_wire_format`:
     universal wire-format soundness for `compileSourceToWasm` plus a
     zero-hypothesis 9-program corpus witness compiling raw `.Wrela` source
     bytes to audited, structurally valid `.wasm` bytes.
  3. `av_termination_and_determinism`: fuel-independent determinism for any
     pair of successful `evalStep` runs (including `c1 = c2`) plus finite-fuel
     non-trapping Wasm execution agreement.
  4. `av_inhabitation_all_features` & `av_surface_lock_rejects_hints`:
     zero-hypothesis Core-evaluation inhabitation witnesses for concrete
     `.Wrela` source snippets covering `v128` saturation, `fix16` Q8.8
     multiply, `@morton` attribute acceptance, `@comptime`, `bake_lut4`,
     `match`, `while`, and Core `scratch` isolation, plus parse-time rejection
     of banned hints (`@unroll`, `@slice`, `@bitslice`, `@incremental`,
     `@fuse_ticks`).
  5. `av_discrimination_witnesses`: zero-hypothesis compiled-Wasm witness
     proving distinct raw inputs yield distinct return values, distinct raw
     `wasmOutputBytes`, and distinct `stateHashBytes`.
  6. `av_noninterference_raw` & `av_noninterference_observe_witness`:
     universal raw-`ByteArray` non-interference in compiled Wasm linear memory
     for `table`/`input` immutability and `@pure`/`@observe`/`@evalFn` state
     preservation, plus a zero-hypothesis Wasm witness for `@observe fn obs_out()`.
  7. `av_end_to_end_live_witness`: zero-hypothesis end-to-end witness
     connecting raw `.Wrela` source bytes through `compile_end_to_end`
     to non-zero compiled Wasm output, linear-memory bytes, and `stateHash`.
-/
import WrelaSpec.CompileDevSound
import WrelaSpec.CompileProd
import WrelaSpec.Gen
import WrelaSpec.Theorems
import WrelaSpec.Render
import WrelaSpec.LightCone
import WrelaSpec.ExactDistill
import WrelaSpec.VerifiedNet
import WrelaSpec.LeechClifford
import WrelaSpec.SheafMera
import WrelaSpec.LandauerGodel
import WrelaSpec.CompileWgsl
import WrelaSpec.FlashBundle
import WrelaSpec.LineageIvc
import WrelaSpec.FormulaBank
import WrelaSpec.DeclSimd
import WrelaSpec.DeclVerify
import WrelaSpec.DeclAD

namespace WrelaSpec

/-! ## 1. Raw-byte end-to-end pipeline definitions & fast symbolic lemmas -/

/-- Convert an ASCII string literal directly to raw UTF-8/ASCII bytes. -/
def srcBytes (s : String) : ByteArray :=
  ofBytesList (s.toList.map (fun c => UInt8.ofNat c.toNat))

/-- End-to-end certified `Dev` compiler from raw `.Wrela` source `ByteArray`
    to audited `.wasm` `ByteArray`:
    `lex → parse → desugar → elaborateComptime → checkProg + size/export check → compileDevBytes`. -/
def compileSourceToWasm (src : ByteArray) : Option ByteArray :=
  (oraclePipeline src).bind (fun (prog, tableBytes) =>
    let prog' := { prog with tableBytes := tableBytes }
    if checkProg prog' &&
        decide (progSize prog' ≤ MemoryLayout.defaultMicro.maxAstNodes) &&
        listNoDup (prog'.fns.map (fun f => sanitizeExportName f.name)) &&
        prog'.fns.all (fun f => !(sanitizeExportName f.name == "memory")) then
      some (compileDevBytes prog')
    else none)

/-- Build a well-formed `Mem` directly from raw `state` (1024 B),
    `input` (1024 B), and `table` (arbitrary, padded/truncated to 4096 B)
    byte arrays, with zeroed `output`, `evalSeg`, and `scratch`. -/
def memOfRawBytes (stateBs inputBs tableBs : ByteArray) : Mem :=
  { state := stateBs
    input := inputBs
    table := paddedTable tableBs
    output := zeroBytes (segSize .output)
    evalSeg := zeroBytes (segSize .evalSeg)
    scratch := zeroBytes (segSize .scratch) }

theorem memOfRawBytes_WF (stateBs inputBs tableBs : ByteArray)
    (hs : (byteList stateBs).length = 1024)
    (hi : (byteList inputBs).length = 1024) :
    (memOfRawBytes stateBs inputBs tableBs).WF := by
  intro s
  cases s with
  | state => simpa [memOfRawBytes, getSeg, segSize] using hs
  | input => simpa [memOfRawBytes, getSeg, segSize] using hi
  | table => simpa [memOfRawBytes, getSeg, segSize] using paddedTable_length tableBs
  | output => simp [memOfRawBytes, getSeg, zeroBytes, byteList_ofBytesList]
  | evalSeg => simp [memOfRawBytes, getSeg, zeroBytes, byteList_ofBytesList]
  | scratch => simp [memOfRawBytes, getSeg, zeroBytes, byteList_ofBytesList]

/-- Raw-byte extraction of the 1024-byte `state` segment from Wasm linear memory. -/
def wasmStateBytes (wmem : List UInt8) : ByteArray :=
  ofBytesList (wmem.take 1024)

/-- Raw-byte extraction of the 1024-byte `input` segment from Wasm linear memory. -/
def wasmInputBytes (wmem : List UInt8) : ByteArray :=
  ofBytesList ((wmem.drop 1024).take 1024)

/-- Raw-byte extraction of the 4096-byte `table` segment from Wasm linear memory. -/
def wasmTableBytes (wmem : List UInt8) : ByteArray :=
  ofBytesList ((wmem.drop 2048).take 4096)

/-- Raw-byte extraction of the 1024-byte `output` segment from Wasm linear memory. -/
def wasmOutputBytes (wmem : List UInt8) : ByteArray :=
  ofBytesList ((wmem.drop 6144).take 1024)

theorem wasmStateBytes_wasmMemOf (m : Mem) (hwf : m.WF) :
    wasmStateBytes (wasmMemOf m) = m.state := by
  unfold wasmStateBytes
  rw [wasmMemOf_state m hwf]
  exact ofBytesList_byteList m.state

theorem wasmInputBytes_wasmMemOf (m : Mem) (hwf : m.WF) :
    wasmInputBytes (wasmMemOf m) = m.input := by
  have hst := hwf .state
  have hin := hwf .input
  simp only [getSeg, segSize] at hst hin
  unfold wasmInputBytes wasmMemOf flatMem
  have hassoc : byteList m.state ++ byteList m.input ++ byteList m.table ++
      byteList m.output ++ byteList m.evalSeg ++ byteList m.scratch ++
      List.replicate (65536 - 7680) 0 =
      byteList m.state ++ (byteList m.input ++ (byteList m.table ++
        byteList m.output ++ byteList m.evalSeg ++ byteList m.scratch ++
        List.replicate (65536 - 7680) 0)) := by
    simp only [List.append_assoc]
  rw [hassoc, List.drop_append, hst, Nat.sub_self, List.drop_zero,
    List.drop_eq_nil_of_le (Nat.le_of_eq hst), List.nil_append, List.take_left' hin]
  exact ofBytesList_byteList m.input

theorem wasmTableBytes_wasmMemOf (m : Mem) (hwf : m.WF) :
    wasmTableBytes (wasmMemOf m) = m.table := by
  have hst := hwf .state
  have hin := hwf .input
  have htb := hwf .table
  simp only [getSeg, segSize] at hst hin htb
  unfold wasmTableBytes wasmMemOf flatMem
  have hpre : (byteList m.state ++ byteList m.input).length = 2048 := by
    simp only [List.length_append, hst, hin]
  have hassoc : byteList m.state ++ byteList m.input ++ byteList m.table ++
      byteList m.output ++ byteList m.evalSeg ++ byteList m.scratch ++
      List.replicate (65536 - 7680) 0 =
      (byteList m.state ++ byteList m.input) ++ (byteList m.table ++
        (byteList m.output ++ byteList m.evalSeg ++ byteList m.scratch ++
          List.replicate (65536 - 7680) 0)) := by
    simp only [List.append_assoc]
  rw [hassoc, List.drop_append, hpre, Nat.sub_self, List.drop_zero,
    List.drop_eq_nil_of_le (Nat.le_of_eq hpre), List.nil_append, List.take_left' htb]
  exact ofBytesList_byteList m.table

theorem wasmOutputBytes_wasmMemOf (m : Mem) (hwf : m.WF) :
    wasmOutputBytes (wasmMemOf m) = m.output := by
  have hst := hwf .state
  have hin := hwf .input
  have htb := hwf .table
  have hout := hwf .output
  simp only [getSeg, segSize] at hst hin htb hout
  unfold wasmOutputBytes wasmMemOf flatMem
  have hpre_len : (byteList m.state ++ byteList m.input ++ byteList m.table).length = 6144 := by
    simp only [List.length_append, hst, hin, htb]
  have hassoc : byteList m.state ++ byteList m.input ++ byteList m.table ++
      byteList m.output ++ byteList m.evalSeg ++ byteList m.scratch ++
      List.replicate (65536 - 7680) 0 =
      (byteList m.state ++ byteList m.input ++ byteList m.table) ++
      (byteList m.output ++ (byteList m.evalSeg ++ byteList m.scratch ++
        List.replicate (65536 - 7680) 0)) := by
    simp only [List.append_assoc]
  rw [hassoc, List.drop_append, hpre_len, Nat.sub_self, List.drop_zero,
    List.drop_eq_nil_of_le (Nat.le_of_eq hpre_len), List.nil_append, List.take_left' hout]
  exact ofBytesList_byteList m.output

/-- Single FNV-1a-64 round used in `stateHashBytes` (prime `1099511628211`,
    invertible mod `2^64` with inverse `14886173955864302971`). -/
private def fnvStep (h : BitVec 64) (b : UInt8) : BitVec 64 :=
  BitVec.ofNat 64 (((h ^^^ BitVec.ofNat 64 b.toNat).toNat * 1099511628211) % 2 ^ 64)

private theorem fnvStep_inj (b : UInt8) {h1 h2 : BitVec 64}
    (h : fnvStep h1 b = fnvStep h2 b) : h1 = h2 := by
  have htn := congrArg BitVec.toNat h
  simp only [fnvStep, BitVec.toNat_ofNat, Nat.mod_mod] at htn
  have hinv : (1099511628211 * 14886173955864302971) % 2 ^ 64 = 1 := by decide
  have hmul : ∀ x : BitVec 64,
      ((x.toNat * 1099511628211) % 2 ^ 64 * 14886173955864302971) % 2 ^ 64 = x.toNat := by
    intro x
    rw [Nat.mod_mul_mod, Nat.mul_assoc, Nat.mul_mod, hinv, Nat.mul_one, Nat.mod_mod,
      Nat.mod_eq_of_lt x.isLt]
  have hxor_nat : (h1 ^^^ BitVec.ofNat 64 b.toNat).toNat = (h2 ^^^ BitVec.ofNat 64 b.toNat).toNat := by
    rw [← hmul (h1 ^^^ BitVec.ofNat 64 b.toNat), htn, hmul (h2 ^^^ BitVec.ofNat 64 b.toNat)]
  have hxor : h1 ^^^ BitVec.ofNat 64 b.toNat = h2 ^^^ BitVec.ofNat 64 b.toNat :=
    BitVec.eq_of_toNat_eq hxor_nat
  have hcancel := congrArg (fun x => x ^^^ BitVec.ofNat 64 b.toNat) hxor
  simpa [BitVec.xor_assoc] using hcancel

private theorem fnvStep_foldl_inj : ∀ (bs : List UInt8) {h1 h2 : BitVec 64},
    bs.foldl fnvStep h1 = bs.foldl fnvStep h2 → h1 = h2
  | [], _, _, h => h
  | b :: rest, _, _, h => fnvStep_inj b (fnvStep_foldl_inj rest h)

/-- FNV-1a-64 hash discrimination: any two byte arrays differing in byte 0
    and sharing the same tail have provably distinct `stateHashBytes`
    (independent of tail length, zero kernel unrolling). -/
theorem stateHashBytes_head_ne (a b : UInt8) (tail : List UInt8) (hne : a ≠ b) :
    stateHashBytes (ofBytesList (a :: tail)) ≠ stateHashBytes (ofBytesList (b :: tail)) := by
  intro heq
  unfold stateHashBytes at heq
  rw [byteList_ofBytesList, byteList_ofBytesList] at heq
  have h1 : fnvStep (BitVec.ofNat 64 14695981039346656037) a =
      fnvStep (BitVec.ofNat 64 14695981039346656037) b :=
    fnvStep_foldl_inj tail heq
  have htn := congrArg BitVec.toNat h1
  simp only [fnvStep, BitVec.toNat_ofNat, Nat.mod_mod] at htn
  have hinv : (1099511628211 * 14886173955864302971) % 2 ^ 64 = 1 := by decide
  have hmul : ∀ x : BitVec 64,
      ((x.toNat * 1099511628211) % 2 ^ 64 * 14886173955864302971) % 2 ^ 64 = x.toNat := by
    intro x
    rw [Nat.mod_mul_mod, Nat.mul_assoc, Nat.mul_mod, hinv, Nat.mul_one, Nat.mod_mod,
      Nat.mod_eq_of_lt x.isLt]
  have hxor : BitVec.ofNat 64 14695981039346656037 ^^^ BitVec.ofNat 64 a.toNat =
      BitVec.ofNat 64 14695981039346656037 ^^^ BitVec.ofNat 64 b.toNat := by
    apply BitVec.eq_of_toNat_eq
    rw [← hmul _, htn, hmul _]
  have hcancel := congrArg (fun x => BitVec.ofNat 64 14695981039346656037 ^^^ x) hxor
  simp only [← BitVec.xor_assoc, BitVec.xor_self, BitVec.zero_xor] at hcancel
  have hnat := congrArg BitVec.toNat hcancel
  have ha2 : a.toNat < 2 ^ 64 := Nat.lt_trans a.toNat_lt (by decide)
  have hb2 : b.toNat < 2 ^ 64 := Nat.lt_trans b.toNat_lt (by decide)
  simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt ha2, Nat.mod_eq_of_lt hb2] at hnat
  exact hne (UInt8.eq_of_toBitVec_eq (BitVec.eq_of_toNat_eq hnat))

private theorem ofBytesList_map_toNat_ofNat (bs : ByteArray) :
    ofBytesList (((byteList bs).map UInt8.toNat).map UInt8.ofNat) = bs := by
  rw [List.map_map]
  have hid : (UInt8.ofNat ∘ UInt8.toNat) = id := by funext x; simp
  rw [hid, List.map_id, ofBytesList_byteList]

private theorem paddedTable_empty :
    paddedTable (ofBytesList []) = zeroBytes 4096 := by
  unfold paddedTable zeroBytes
  simp only [byteList_ofBytesList, List.length_nil, segSize, Nat.zero_le, ↓reduceIte,
    List.nil_append, Nat.sub_zero]

/-- Fast symbolic parser helpers avoiding Peano reduction of `3 * len + 1000`. -/
private theorem parse_of_sym (toks : List Token) (k : Nat) (hk : k ≤ 1000) (fns : List SurfFn)
    (h : ∀ f : Nat, parseFnListF (f + k) toks = some (fns, [])) :
    parse toks = some ⟨fns⟩ := by
  unfold parse
  rw [show 3 * toks.length + 1000 = (3 * toks.length + (1000 - k)) + k by omega, h]

private theorem parse_none_of_sym (toks : List Token) (k : Nat) (hk : k ≤ 1000)
    (h : ∀ f : Nat, parseFnListF (f + k) toks = none) :
    parse toks = none := by
  unfold parse
  rw [show 3 * toks.length + 1000 = (3 * toks.length + (1000 - k)) + k by omega, h]

-- Fast symbolic elaboration lemma for simple statements (no comptime/size/call).
mutual
def isSimpleExpr : CoreExpr → Bool
  | .lit _ _ | .var _ => true
  | .binop _ _ a b => isSimpleExpr a && isSimpleExpr b
  | .unop _ _ a => isSimpleExpr a
  | .loadE _ idx _ => isSimpleExpr idx
  | .laneE _ a b => isSimpleExpr a && isSimpleExpr b
  | .castE _ a => isSimpleExpr a
  | .enumMk _ _ p => isSimpleExpr p
  | .structMk _ fs => isSimpleExprList fs
  | .sizeOfE _ | .alignOfE _ | .offsetOfE _ _ => false

def isSimpleExprList : ExprList → Bool
  | .nil => true
  | .cons e rest => isSimpleExpr e && isSimpleExprList rest
end

mutual
def isSimpleStmt : CoreStmt → Bool
  | .skip | .breakStmt => true
  | .seq a b => isSimpleStmt a && isSimpleStmt b
  | .assign _ e => isSimpleExpr e
  | .store _ idx _ e => isSimpleExpr idx && isSimpleExpr e
  | .ifStmt c t e => isSimpleExpr c && isSimpleStmt t && isSimpleStmt e
  | .whileStmt c b => isSimpleExpr c && isSimpleStmt b
  | .matchStmt s arms d => isSimpleExpr s && isSimpleArms arms && isSimpleStmt d
  | .catchBreak b ob => isSimpleStmt b && isSimpleStmt ob
  | .returnStmt e => isSimpleExpr e
  | .callStmt _ _ _ | .assignComptime _ _ _ | .comptimeFor _ _ _ _ | .bakeLut _ _ => false

def isSimpleArms : ArmList → Bool
  | .nil => true
  | .cons _ b rest => isSimpleStmt b && isSimpleArms rest
end

mutual
theorem rewriteExpr_of_simple : ∀ e : CoreExpr, isSimpleExpr e = true → rewriteExpr e = some e
  | .lit _ _, _ => rfl
  | .var _, _ => rfl
  | .binop _ _ a b, h => by
      simp only [isSimpleExpr, Bool.and_eq_true] at h
      simp [rewriteExpr, rewriteExpr_of_simple a h.1, rewriteExpr_of_simple b h.2]
  | .unop _ _ a, h => by simp [rewriteExpr, rewriteExpr_of_simple a h]
  | .loadE _ idx _, h => by simp [rewriteExpr, rewriteExpr_of_simple idx h]
  | .laneE _ a b, h => by
      simp only [isSimpleExpr, Bool.and_eq_true] at h
      simp [rewriteExpr, rewriteExpr_of_simple a h.1, rewriteExpr_of_simple b h.2]
  | .castE _ a, h => by simp [rewriteExpr, rewriteExpr_of_simple a h]
  | .enumMk _ _ p, h => by simp [rewriteExpr, rewriteExpr_of_simple p h]
  | .structMk _ fs, h => by simp [rewriteExpr, rewriteExprList_of_simple fs h]
  | .sizeOfE _, h | .alignOfE _, h | .offsetOfE _ _, h => by cases h

theorem rewriteExprList_of_simple : ∀ es : ExprList, isSimpleExprList es = true → rewriteExprList es = some es
  | .nil, _ => rfl
  | .cons e rest, h => by
      simp only [isSimpleExprList, Bool.and_eq_true] at h
      simp [rewriteExprList, rewriteExpr_of_simple e h.1, rewriteExprList_of_simple rest h.2]
end

mutual
theorem elaborateStmt_of_simple (prog : CoreProg) (depth budget : Nat) (tbl : List Nat) :
    ∀ s : CoreStmt, isSimpleStmt s = true →
      elaborateStmt prog depth budget tbl s = some (s, tbl, 0)
  | .skip, _ => by simp [elaborateStmt]
  | .breakStmt, _ => by simp [elaborateStmt]
  | .seq a b, h => by
      simp only [isSimpleStmt, Bool.and_eq_true] at h
      simp [elaborateStmt, elaborateStmt_of_simple prog depth budget tbl a h.1,
        elaborateStmt_of_simple prog depth budget tbl b h.2]
  | .assign _ e, h => by simp [elaborateStmt, rewriteExpr_of_simple e h]
  | .store _ idx _ e, h => by
      simp only [isSimpleStmt, Bool.and_eq_true] at h
      simp [elaborateStmt, rewriteExpr_of_simple idx h.1, rewriteExpr_of_simple e h.2]
  | .ifStmt c t e, h => by
      simp only [isSimpleStmt, Bool.and_eq_true] at h
      simp [elaborateStmt, rewriteExpr_of_simple c h.1.1,
        elaborateStmt_of_simple prog depth budget tbl t h.1.2,
        elaborateStmt_of_simple prog depth budget tbl e h.2]
  | .whileStmt c b, h => by
      simp only [isSimpleStmt, Bool.and_eq_true] at h
      simp [elaborateStmt, rewriteExpr_of_simple c h.1,
        elaborateStmt_of_simple prog depth budget tbl b h.2]
  | .matchStmt s arms d, h => by
      simp only [isSimpleStmt, Bool.and_eq_true] at h
      simp [elaborateStmt, rewriteExpr_of_simple s h.1.1,
        elaborateArmList_of_simple prog depth budget tbl arms h.1.2,
        elaborateStmt_of_simple prog depth budget tbl d h.2]
  | .catchBreak b ob, h => by
      simp only [isSimpleStmt, Bool.and_eq_true] at h
      simp [elaborateStmt, elaborateStmt_of_simple prog depth budget tbl b h.1,
        elaborateStmt_of_simple prog depth budget tbl ob h.2]
  | .returnStmt e, h => by simp [elaborateStmt, rewriteExpr_of_simple e h]
  | .callStmt _ _ _, h | .assignComptime _ _ _, h
  | .comptimeFor _ _ _ _, h | .bakeLut _ _, h => by cases h

theorem elaborateArmList_of_simple (prog : CoreProg) (depth budget : Nat) (tbl : List Nat) :
    ∀ arms : ArmList, isSimpleArms arms = true →
      elaborateArmList prog depth budget tbl arms = some (arms, tbl, 0)
  | .nil, _ => by simp [elaborateArmList]
  | .cons _ b rest, h => by
      simp only [isSimpleArms, Bool.and_eq_true] at h
      simp [elaborateArmList, elaborateStmt_of_simple prog depth budget tbl b h.1,
        elaborateArmList_of_simple prog depth budget tbl rest h.2]
end

def addSimpleExtraLocals (f : CoreFn) : CoreFn :=
  let extraLocals :=
    ((comptimeForVars f.body).map (fun v => (v, Ty.i64)) ++
      (List.range (comptimeDepth f.body + 1)).map (fun d => (cfFlagFor d, Ty.i64))).filter
      (fun p => !f.locals.contains p && !f.params.contains p)
  { f with locals := f.locals ++ extraLocals }

theorem elaborateFns_of_simple (prog : CoreProg) (budget : Nat) (tbl : List Nat) :
    ∀ fns : List CoreFn, fns.all (fun f => isSimpleStmt f.body) = true →
      elaborateFns prog fns budget tbl = some (fns.map addSimpleExtraLocals, tbl, 0)
  | [], _ => rfl
  | f :: rest, h => by
      simp only [List.all_cons, Bool.and_eq_true] at h
      simp [elaborateFns, elaborateStmt_of_simple prog 0 budget tbl f.body h.1,
        elaborateFns_of_simple prog budget tbl rest h.2, addSimpleExtraLocals]

theorem elaborateComptime_of_simple (prog : CoreProg)
    (hsimple : prog.fns.all (fun f => isSimpleStmt f.body) = true) :
    elaborateComptime prog =
      some ({ fns := prog.fns.map addSimpleExtraLocals, tableBytes := paddedTable prog.tableBytes },
            paddedTable prog.tableBytes) := by
  unfold elaborateComptime
  rw [elaborateFns_of_simple prog comptimeFuel _ prog.fns hsimple]
  simp only [Option.map_some, ofBytesList_map_toNat_ofNat]

-- `loadsInCallGraph` only inspects `prog.fns`, never `prog.tableBytes`.
mutual
private theorem loadsInCallGraph_tb_irrel (fns : List CoreFn) (tb1 tb2 : ByteArray) :
    ∀ (fuel : Nat) (s : CoreStmt),
      loadsInCallGraph { fns := fns, tableBytes := tb1 } fuel s =
      loadsInCallGraph { fns := fns, tableBytes := tb2 } fuel s
  | fuel, .seq a b => by
      simp [loadsInCallGraph, loadsInCallGraph_tb_irrel fns tb1 tb2 fuel a,
        loadsInCallGraph_tb_irrel fns tb1 tb2 fuel b]
  | fuel, .ifStmt _ t e => by
      simp [loadsInCallGraph, loadsInCallGraph_tb_irrel fns tb1 tb2 fuel t,
        loadsInCallGraph_tb_irrel fns tb1 tb2 fuel e]
  | fuel, .whileStmt _ b => by
      simp [loadsInCallGraph, loadsInCallGraph_tb_irrel fns tb1 tb2 fuel b]
  | fuel, .matchStmt _ arms d => by
      simp [loadsInCallGraph, armLoadsInCallGraph_tb_irrel fns tb1 tb2 fuel arms,
        loadsInCallGraph_tb_irrel fns tb1 tb2 fuel d]
  | fuel, .comptimeFor _ _ _ b => by
      simp [loadsInCallGraph, loadsInCallGraph_tb_irrel fns tb1 tb2 fuel b]
  | fuel, .catchBreak b ob => by
      simp [loadsInCallGraph, loadsInCallGraph_tb_irrel fns tb1 tb2 fuel b,
        loadsInCallGraph_tb_irrel fns tb1 tb2 fuel ob]
  | 0, .callStmt _ _ _ => by simp [loadsInCallGraph]
  | fuel + 1, .callStmt fn _ _ => by
      simp only [loadsInCallGraph, lookupFn]
      cases List.find? (fun f => f.name == fn) fns with
      | none => rfl
      | some f => simp [loadsInCallGraph_tb_irrel fns tb1 tb2 fuel f.body]
  | 0, .assignComptime _ _ _ => by simp [loadsInCallGraph]
  | fuel + 1, .assignComptime _ fn _ => by
      simp only [loadsInCallGraph, lookupFn]
      cases List.find? (fun f => f.name == fn) fns with
      | none => rfl
      | some f => simp [loadsInCallGraph_tb_irrel fns tb1 tb2 fuel f.body]
  | _, .skip | _, .breakStmt | _, .assign _ _ | _, .store _ _ _ _
  | _, .bakeLut _ _ | _, .returnStmt _ => by simp [loadsInCallGraph]
termination_by fuel s => (fuel, sizeOf s)

private theorem armLoadsInCallGraph_tb_irrel (fns : List CoreFn) (tb1 tb2 : ByteArray) :
    ∀ (fuel : Nat) (arms : ArmList),
      armLoadsInCallGraph { fns := fns, tableBytes := tb1 } fuel arms =
      armLoadsInCallGraph { fns := fns, tableBytes := tb2 } fuel arms
  | _, .nil => by simp [armLoadsInCallGraph]
  | fuel, .cons _ b rest => by
      simp [armLoadsInCallGraph, loadsInCallGraph_tb_irrel fns tb1 tb2 fuel b,
        armLoadsInCallGraph_tb_irrel fns tb1 tb2 fuel rest]
termination_by fuel arms => (fuel, sizeOf arms)
end

mutual
private theorem checkStmt_tb_irrel (fns : List CoreFn) (tb1 tb2 : ByteArray) :
    ∀ (kind : FnKind) (sl : List SliceRef) (sc : Scope) (rt : Ty) (bk : Bool) (s : CoreStmt),
      checkStmt { fns := fns, tableBytes := tb1 } kind sl sc rt bk s =
      checkStmt { fns := fns, tableBytes := tb2 } kind sl sc rt bk s
  | kind, sl, sc, rt, bk, .seq a b => by
      simp [checkStmt, checkStmt_tb_irrel fns tb1 tb2 kind sl sc rt bk a,
        checkStmt_tb_irrel fns tb1 tb2 kind sl sc rt bk b]
  | kind, sl, sc, rt, bk, .ifStmt _ t e => by
      simp [checkStmt, checkStmt_tb_irrel fns tb1 tb2 kind sl sc rt false t,
        checkStmt_tb_irrel fns tb1 tb2 kind sl sc rt false e]
  | kind, sl, sc, rt, bk, .whileStmt _ b => by
      simp [checkStmt, checkStmt_tb_irrel fns tb1 tb2 kind sl sc rt false b]
  | kind, sl, sc, rt, bk, .matchStmt _ arms d => by
      simp [checkStmt, checkArmList_tb_irrel fns tb1 tb2 kind sl sc rt false arms,
        checkStmt_tb_irrel fns tb1 tb2 kind sl sc rt false d]
  | kind, sl, sc, rt, bk, .comptimeFor v _ _ b => by
      simp [checkStmt, checkStmt_tb_irrel fns tb1 tb2 kind sl ((v, .i64) :: sc) rt
        (bk && !containsOuterBreak b) b]
  | kind, sl, sc, rt, bk, .catchBreak b ob => by
      simp [checkStmt, checkStmt_tb_irrel fns tb1 tb2 kind sl sc rt false b,
        checkStmt_tb_irrel fns tb1 tb2 kind sl sc rt false ob]
  | _, _, _, _, _, .callStmt _ _ _ => by simp [checkStmt, lookupFn]
  | _, _, _, _, _, .assignComptime _ fn _ => by
      simp only [checkStmt, lookupFn]
      cases List.find? (fun f => f.name == fn) fns with
      | none => rfl
      | some f => simp [loadsInCallGraph_tb_irrel fns tb1 tb2 (fns.length + 1) f.body]
  | _, _, _, _, _, .skip | _, _, _, _, _, .breakStmt | _, _, _, _, _, .assign _ _
  | _, _, _, _, _, .store _ _ _ _ | _, _, _, _, _, .bakeLut _ _
  | _, _, _, _, _, .returnStmt _ => rfl

private theorem checkArmList_tb_irrel (fns : List CoreFn) (tb1 tb2 : ByteArray) :
    ∀ (kind : FnKind) (sl : List SliceRef) (sc : Scope) (rt : Ty) (bk : Bool) (arms : ArmList),
      checkArmList { fns := fns, tableBytes := tb1 } kind sl sc rt bk arms =
      checkArmList { fns := fns, tableBytes := tb2 } kind sl sc rt bk arms
  | _, _, _, _, _, .nil => rfl
  | kind, sl, sc, rt, bk, .cons _ b rest => by
      simp [checkArmList, checkStmt_tb_irrel fns tb1 tb2 kind sl sc rt bk b,
        checkArmList_tb_irrel fns tb1 tb2 kind sl sc rt bk rest]
end

private theorem checkProg_tableBytes_irrel (fns : List CoreFn) (tb1 tb2 : ByteArray) :
    checkProg { fns := fns, tableBytes := tb1 } = checkProg { fns := fns, tableBytes := tb2 } := by
  unfold checkProg
  congr 1
  funext f
  simp [checkStmt_tb_irrel fns tb1 tb2]

/-- Table bytes are irrelevant to `evalPure` (`evalStmt` only reads `prog.fns`). -/
private theorem evalStmt_tableBytes_irrel (fns : List CoreFn) (tb1 tb2 : ByteArray) :
    ∀ fuel : Nat,
      (∀ kind slices env mem s,
        evalStmt { fns := fns, tableBytes := tb1 } fuel kind slices env mem s =
        evalStmt { fns := fns, tableBytes := tb2 } fuel kind slices env mem s) ∧
      (∀ kind slices cnt env mem c b,
        evalWhile { fns := fns, tableBytes := tb1 } fuel kind slices cnt env mem c b =
        evalWhile { fns := fns, tableBytes := tb2 } fuel kind slices cnt env mem c b) := by
  intro fuel; induction fuel with
  | zero => exact ⟨fun _ _ _ _ _ => rfl, fun _ _ _ _ _ _ _ => rfl⟩
  | succ fuel ih =>
      obtain ⟨ihS, ihW⟩ := ih
      constructor
      · intro kind slices env mem s
        cases s <;> simp [evalStmt, lookupFn, ihS, ihW]
      · intro kind slices cnt env mem c b
        simp [evalWhile, ihS, ihW]

theorem evalPure_tableBytes_irrel (fns : List CoreFn) (tb1 tb2 : ByteArray)
    (name : String) (args : List Val) (mem : Mem) (fuel : Nat) :
    evalPure { fns := fns, tableBytes := tb1 } name args mem fuel =
      evalPure { fns := fns, tableBytes := tb2 } name args mem fuel := by
  unfold evalPure lookupFn
  simp [(evalStmt_tableBytes_irrel fns tb1 tb2 fuel).1]

/-- Fuel monotonicity of `evalStmt`/`evalWhile`: if a run terminates with `some r`
    at `fuel1`, any `fuel2 ≥ fuel1` yields the exact same `some r`. -/
theorem evalStmt_fuel_mono (prog : CoreProg) :
    ∀ fuel1 fuel2 : Nat, fuel1 ≤ fuel2 →
      (∀ kind slices env mem stmt r,
        evalStmt prog fuel1 kind slices env mem stmt = some r →
        evalStmt prog fuel2 kind slices env mem stmt = some r) ∧
      (∀ kind slices cnt env mem cond body r,
        evalWhile prog fuel1 kind slices cnt env mem cond body = some r →
        evalWhile prog fuel2 kind slices cnt env mem cond body = some r) := by
  intro fuel1
  induction fuel1 with
  | zero =>
      intro fuel2 _
      constructor
      · intro _ _ _ _ _ _ h; simp [evalStmt] at h
      · intro _ _ _ _ _ _ _ _ h; simp [evalWhile] at h
  | succ f1 ih =>
      intro fuel2 hle
      cases fuel2 with
      | zero => omega
      | succ f2 =>
          have ⟨ihS, ihW⟩ := ih f2 (Nat.le_of_succ_le_succ hle)
          constructor
          · intro kind slices env mem stmt r h
            cases stmt with
            | skip | breakStmt | assign _ _ | store _ _ _ _ | returnStmt _ | bakeLut _ _ =>
                simpa [evalStmt] using h
            | comptimeFor var lo hi body =>
                simp only [evalStmt] at h ⊢
                exact ihW _ _ _ _ _ _ _ _ h
            | seq a b =>
                simp only [evalStmt] at h ⊢
                cases ha : evalStmt prog f1 kind slices env mem a with
                | none => simp [ha] at h
                | some ra =>
                    obtain ⟨e1, m1, c1, fl1⟩ := ra
                    rw [ihS _ _ _ _ _ _ ha]
                    simp only [ha] at h
                    cases fl1 with
                    | normal =>
                        simp only at h ⊢
                        cases hb : evalStmt prog f1 kind slices e1 m1 b with
                        | none => simp [hb] at h
                        | some rb =>
                            rw [ihS _ _ _ _ _ _ hb]
                            simpa [hb] using h
                    | breakF | returnF _ => exact h
            | ifStmt c t e =>
                simp only [evalStmt] at h ⊢
                cases hc : evalExpr kind slices env mem c with
                | none => simp [hc] at h
                | some vc =>
                    simp only [hc] at h ⊢
                    cases hs : scalarOf vc.1 with
                    | none => simp [hs] at h
                    | some b =>
                        simp only [hs] at h ⊢
                        by_cases hb0 : b = 0
                        · simp only [hb0, ↓reduceIte] at h ⊢
                          cases he' : evalStmt prog f1 kind slices env mem e with
                          | none => simp [he'] at h
                          | some re =>
                              rw [ihS _ _ _ _ _ _ he']
                              simpa [he'] using h
                        · simp only [hb0, ↓reduceIte] at h ⊢
                          cases ht' : evalStmt prog f1 kind slices env mem t with
                          | none => simp [ht'] at h
                          | some rt =>
                              rw [ihS _ _ _ _ _ _ ht']
                              simpa [ht'] using h
            | whileStmt c b =>
                simp only [evalStmt] at h ⊢
                exact ihW _ _ _ _ _ _ _ _ h
            | matchStmt sc arms d =>
                simp only [evalStmt] at h ⊢
                cases hs : evalExpr kind slices env mem sc with
                | none => simp [hs] at h
                | some vs =>
                    simp only [hs] at h ⊢
                    cases hv : vs.1 with
                    | enumVal tg _ =>
                        simp only [hv] at h ⊢
                        cases hfa : findArm arms tg with
                        | some arm =>
                            simp only [hfa] at h ⊢
                            cases ha : evalStmt prog f1 kind slices env mem arm with
                            | none => simp [ha] at h
                            | some ra =>
                                rw [ihS _ _ _ _ _ _ ha]
                                simpa [ha] using h
                        | none =>
                            simp only [hfa] at h ⊢
                            cases hd : evalStmt prog f1 kind slices env mem d with
                            | none => simp [hd] at h
                            | some rd =>
                                rw [ihS _ _ _ _ _ _ hd]
                                simpa [hd] using h
                    | scalar b =>
                        simp only [hv] at h ⊢
                        cases hfa : findArm arms b.toNat with
                        | some arm =>
                            simp only [hfa] at h ⊢
                            cases ha : evalStmt prog f1 kind slices env mem arm with
                            | none => simp [ha] at h
                            | some ra =>
                                rw [ihS _ _ _ _ _ _ ha]
                                simpa [ha] using h
                        | none =>
                            simp only [hfa] at h ⊢
                            cases hd : evalStmt prog f1 kind slices env mem d with
                            | none => simp [hd] at h
                            | some rd =>
                                rw [ihS _ _ _ _ _ _ hd]
                                simpa [hd] using h
                    | _ => simp [hv] at h
            | catchBreak b ob =>
                simp only [evalStmt] at h ⊢
                cases hb : evalStmt prog f1 kind slices env mem b with
                | none => simp [hb] at h
                | some rb =>
                    obtain ⟨e1, m1, c1, fl1⟩ := rb
                    rw [ihS _ _ _ _ _ _ hb]
                    simp only [hb] at h
                    cases fl1 with
                    | breakF =>
                        simp only at h ⊢
                        cases ho : evalStmt prog f1 kind slices e1 m1 ob with
                        | none => simp [ho] at h
                        | some ro =>
                            rw [ihS _ _ _ _ _ _ ho]
                            simpa [ho] using h
                    | normal | returnF _ => exact h
            | callStmt fn args res =>
                simp only [evalStmt] at h ⊢
                cases hlu : lookupFn prog fn with
                | none => simp [hlu] at h
                | some callee =>
                    simp only [hlu] at h ⊢
                    cases hargs : evalExprList kind slices env mem args with
                    | none => simp [hargs] at h
                    | some va =>
                        simp only [hargs] at h ⊢
                        cases hb : evalStmt prog f1 callee.kind (callee.slices ++ slices)
                            (envInit callee va.1) mem callee.body with
                        | none => simp [hb] at h
                        | some rb =>
                            rw [ihS _ _ _ _ _ _ hb]
                            simpa [hb] using h
            | assignComptime name fn args =>
                simp only [evalStmt] at h ⊢
                cases hlu : lookupFn prog fn with
                | none => simp [hlu] at h
                | some callee =>
                    simp only [hlu] at h ⊢
                    cases hct : callee.isComptime with
                    | false => simp [hct] at h
                    | true =>
                        simp only [hct, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at h ⊢
                        cases hargs : evalExprList kind slices env mem args with
                        | none => simp [hargs] at h
                        | some va =>
                            simp only [hargs] at h ⊢
                            cases hb : evalStmt prog f1 callee.kind (callee.slices ++ slices)
                                (envInit callee va.1) mem callee.body with
                            | none => simp [hb] at h
                            | some rb =>
                                rw [ihS _ _ _ _ _ _ hb]
                                simpa [hb] using h
          · intro kind slices cnt env mem cond body r h
            simp only [evalWhile] at h ⊢
            cases hc : evalExpr kind slices env mem cond with
            | none => simp [hc] at h
            | some vc =>
                simp only [hc] at h ⊢
                cases hs : scalarOf vc.1 with
                | none => simp [hs] at h
                | some b =>
                    simp only [hs] at h ⊢
                    by_cases hb0 : b = 0
                    · simp only [hb0, ↓reduceIte] at h ⊢; exact h
                    · simp only [hb0, ↓reduceIte] at h ⊢
                      cases hb : evalStmt prog f1 kind slices env mem body with
                      | none => simp [hb] at h
                      | some rb =>
                          obtain ⟨e1, m1, c1, fl1⟩ := rb
                          rw [ihS _ _ _ _ _ _ hb]
                          simp only [hb] at h
                          cases fl1 with
                          | normal =>
                              simp only at h ⊢
                              cases hw : evalWhile prog f1 kind slices (cnt + 1) e1 m1 cond body with
                              | none => simp [hw] at h
                              | some rw' =>
                                  rw [ihW _ _ _ _ _ _ _ _ hw]
                                  simpa [hw] using h
                          | breakF | returnF _ => exact h

/-- Segment write-permission noninterference: if `checkProg prog = true`,
    a statement checked at `kind` never mutates any segment `seg` for which
    `canWrite kind seg = false` (in particular `.state` for `.pure`, `.observe`,
    and `.evalFn`, since `kindLe` propagates write restrictions across calls). -/
theorem evalStmt_preserves_unwritable (prog : CoreProg) (hProg : checkProg prog = true) :
    ∀ fuel : Nat,
      (∀ kind s1 s2 scope retTy bakeOk env mem stmt r,
        checkStmt prog kind s1 scope retTy bakeOk stmt = true →
        evalStmt prog fuel kind s2 env mem stmt = some r →
        ∀ seg : Segment, canWrite kind seg = false → getSeg r.2.1 seg = getSeg mem seg) ∧
      (∀ kind s1 s2 scope retTy bakeOk cnt env mem cond body r,
        checkStmt prog kind s1 scope retTy bakeOk body = true →
        evalWhile prog fuel kind s2 cnt env mem cond body = some r →
        ∀ seg : Segment, canWrite kind seg = false → getSeg r.2.1 seg = getSeg mem seg) := by
  intro fuel
  induction fuel with
  | zero =>
      exact ⟨fun _ _ _ _ _ _ _ _ _ _ _ h => by simp [evalStmt] at h,
             fun _ _ _ _ _ _ _ _ _ _ _ _ _ h => by simp [evalWhile] at h⟩
  | succ f ih =>
      obtain ⟨ihS, ihW⟩ := ih
      constructor
      · intro kind s1 s2 scope retTy bakeOk env mem stmt r hchk heval seg hnw
        cases stmt with
        | skip | breakStmt | bakeLut _ _ =>
            simp [evalStmt] at heval; obtain ⟨rfl, rfl, rfl, rfl⟩ := heval; rfl
        | assign name e =>
            simp only [evalStmt] at heval
            cases he : evalExpr kind s2 env mem e with
            | none => simp [he] at heval
            | some ve => simp [he] at heval; obtain ⟨rfl, rfl, rfl, rfl⟩ := heval; rfl
        | returnStmt e =>
            simp only [evalStmt] at heval
            cases he : evalExpr kind s2 env mem e with
            | none => simp [he] at heval
            | some ve => simp [he] at heval; obtain ⟨rfl, rfl, rfl, rfl⟩ := heval; rfl
        | comptimeFor var lo hi body =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            have hinc : checkStmt prog kind s1 ((var, .i64) :: scope) retTy
                (bakeOk && !containsOuterBreak body)
                (.seq body (.assign var (.binop .i64 .add (.var var) (.lit .i64 1)))) = true := by
              have hvar : scopeHas ((var, .i64) :: scope) var = true := by
                simp [scopeHas]
              have hsty : scopeTy ((var, .i64) :: scope) var = some .i64 := by
                simp [scopeTy]
              have hty : typeOfExpr ((var, .i64) :: scope) (.var var) = some .i64 := by
                simp [typeOfExpr, hsty]
              have hexpr : checkExpr kind s1 ((var, .i64) :: scope)
                  (.binop .i64 .add (.var var) (.lit .i64 1)) = true := by
                simp [checkExpr, hvar, hsty, typeOfExpr, Ty.isScalar]
              unfold checkStmt
              rw [hchk.2]
              simp only [Bool.true_and]
              unfold checkStmt
              simp only [hvar, hexpr, typeOfExpr, hsty, Bool.and_true, decide_true]
            exact ihW _ _ _ _ _ _ _ _ _ _ _ _ hinc heval seg hnw
        | store sl idx ty e =>
            simp only [evalStmt] at heval
            cases hi : evalExpr kind s2 env mem idx with
            | none => simp [hi] at heval
            | some vi =>
                cases hv : evalExpr kind s2 env mem e with
                | none => simp [hi, hv] at heval
                | some vv =>
                    simp only [hi, hv] at heval
                    cases hsi : scalarOf vi.1 with
                    | none => simp [hsi] at heval
                    | some bi =>
                        cases hsv : scalarOf vv.1 with
                        | none => simp [hsi, hsv] at heval
                        | some be =>
                            simp only [hsi, hsv] at heval
                            by_cases hle : bi.toNat + ty.sizeOf ≤ sl.len
                            · simp only [hle, ↓reduceIte] at heval
                              cases hst : storeBytes kind mem ⟨sl.seg, sl.off + bi.toNat, ty.sizeOf, sl.isMut⟩
                                  (encodeScalar ty be) (s2.filter (fun o => !(o == sl))) with
                              | none => simp [hst] at heval
                              | some m' =>
                                  simp only [hst, Option.some.injEq] at heval
                                  obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                                  have hperm := storeBytes_some_perm hst
                                  have hne : sl.seg ≠ seg := by
                                    intro heq; rw [heq, hnw] at hperm; cases hperm
                                  unfold storeBytes storeBytesDisjoint at hst
                                  split at hst
                                  · simp only [Option.some.injEq] at hst
                                    subst hst
                                    unfold writeSegBytes
                                    cases seg <;> cases hss : sl.seg <;>
                                      simp only [getSeg, setSeg] <;>
                                      first | rfl | exact absurd hss hne
                                  · simp at hst
                            · simp [hle] at heval
        | seq a b =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at heval
            cases ha : evalStmt prog f kind s2 env mem a with
            | none => simp [ha] at heval
            | some ra =>
                simp only [ha] at heval
                have h1 := ihS _ _ _ _ _ _ _ _ _ _ hchk.1 ha seg hnw
                obtain ⟨e1, m1, c1, fl1⟩ := ra
                cases fl1 with
                | normal =>
                    cases hb : evalStmt prog f kind s2 e1 m1 b with
                    | none => simp [hb] at heval
                    | some rb =>
                        simp only [hb] at heval
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                        exact (ihS _ _ _ _ _ _ _ _ _ _ hchk.2 hb seg hnw).trans h1
                | breakF | returnF _ =>
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval; exact h1
        | ifStmt c t e =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at heval
            cases hc : evalExpr kind s2 env mem c with
            | none => simp [hc] at heval
            | some vc =>
                simp only [hc] at heval
                cases hs : scalarOf vc.1 with
                | none => simp [hs] at heval
                | some b =>
                    simp only [hs] at heval
                    split at heval
                    · cases he' : evalStmt prog f kind s2 env mem e with
                      | none => simp [he'] at heval
                      | some re =>
                          simp only [he'] at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          exact ihS _ _ _ _ _ _ _ _ _ _ hchk.2 he' seg hnw
                    · cases ht' : evalStmt prog f kind s2 env mem t with
                      | none => simp [ht'] at heval
                      | some rt =>
                          simp only [ht'] at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                          exact ihS _ _ _ _ _ _ _ _ _ _ hchk.1.2 ht' seg hnw
        | whileStmt c b =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            exact ihW _ _ _ _ _ _ _ _ _ _ _ _ hchk.2 heval seg hnw
        | matchStmt sc arms d =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at heval
            cases hs : evalExpr kind s2 env mem sc with
            | none => simp [hs] at heval
            | some vs =>
                simp only [hs] at heval
                cases hv : vs.1 with
                | enumVal tg _ =>
                    simp only [hv] at heval
                    cases hfa : findArm arms tg with
                    | some arm =>
                        simp only [hfa] at heval
                        have harm := checkArmList_findArm prog kind s1 scope retTy false arms tg arm hfa hchk.1.2
                        cases ha : evalStmt prog f kind s2 env mem arm with
                        | none => simp [ha] at heval
                        | some ra =>
                            simp only [ha, Option.some.injEq] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            exact ihS _ _ _ _ _ _ _ _ _ _ harm ha seg hnw
                    | none =>
                        simp only [hfa] at heval
                        cases hd : evalStmt prog f kind s2 env mem d with
                        | none => simp [hd] at heval
                        | some rd =>
                            simp only [hd, Option.some.injEq] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            exact ihS _ _ _ _ _ _ _ _ _ _ hchk.2 hd seg hnw
                | scalar b =>
                    simp only [hv] at heval
                    cases hfa : findArm arms b.toNat with
                    | some arm =>
                        simp only [hfa] at heval
                        have harm := checkArmList_findArm prog kind s1 scope retTy false arms b.toNat arm hfa hchk.1.2
                        cases ha : evalStmt prog f kind s2 env mem arm with
                        | none => simp [ha] at heval
                        | some ra =>
                            simp only [ha, Option.some.injEq] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            exact ihS _ _ _ _ _ _ _ _ _ _ harm ha seg hnw
                    | none =>
                        simp only [hfa] at heval
                        cases hd : evalStmt prog f kind s2 env mem d with
                        | none => simp [hd] at heval
                        | some rd =>
                            simp only [hd, Option.some.injEq] at heval
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            exact ihS _ _ _ _ _ _ _ _ _ _ hchk.2 hd seg hnw
                | _ => simp [hv] at heval
        | catchBreak b ob =>
            simp only [checkStmt, Bool.and_eq_true] at hchk
            simp only [evalStmt] at heval
            cases hb : evalStmt prog f kind s2 env mem b with
            | none => simp [hb] at heval
            | some rb =>
                simp only [hb] at heval
                have h1 := ihS _ _ _ _ _ _ _ _ _ _ hchk.1 hb seg hnw
                obtain ⟨e1, m1, c1, fl1⟩ := rb
                cases fl1 with
                | breakF =>
                    cases ho : evalStmt prog f kind s2 e1 m1 ob with
                    | none => simp [ho] at heval
                    | some ro =>
                        simp only [ho] at heval
                        obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                        exact (ihS _ _ _ _ _ _ _ _ _ _ hchk.2 ho seg hnw).trans h1
                | normal | returnF _ =>
                    obtain ⟨rfl, rfl, rfl, rfl⟩ := heval; exact h1
        | callStmt fn args res =>
            simp only [checkStmt] at hchk
            simp only [evalStmt] at heval
            cases hlu : lookupFn prog fn with
            | none => simp [hlu] at heval
            | some callee =>
                simp only [hlu, Bool.and_eq_true] at hchk heval
                have hle : kindLe kind callee.kind = true := hchk.1.1.2
                have hnw' : canWrite callee.kind seg = false := by
                  unfold kindLe at hle
                  have hseg_mem : seg ∈ allSegments := by cases seg <;> decide
                  have hall := List.all_eq_true.mp hle seg hseg_mem
                  simp [hnw] at hall; exact hall
                have hmem : callee ∈ prog.fns := List.mem_of_find?_eq_some hlu
                have hcc := (checkProg_body hProg hmem).2
                cases hargs : evalExprList kind s2 env mem args with
                | none => simp [hargs] at heval
                | some va =>
                    simp only [hargs] at heval
                    cases hb : evalStmt prog f callee.kind (callee.slices ++ s2)
                        (envInit callee va.1) mem callee.body with
                    | none => simp [hb] at heval
                    | some rb =>
                        simp only [hb] at heval
                        obtain ⟨e2, m2, c2, fl2⟩ := rb
                        cases fl2 with
                        | breakF => simp at heval
                        | normal | returnF _ =>
                            obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                            exact ihS _ _ _ _ _ _ _ _ _ _ hcc hb seg hnw'
        | assignComptime name fn args =>
            simp only [checkStmt] at hchk
            simp only [evalStmt] at heval
            cases hlu : lookupFn prog fn with
            | none => simp [hlu] at heval
            | some callee =>
                simp only [hlu, Bool.and_eq_true] at hchk heval
                have hle : kindLe kind callee.kind = true := hchk.2.1.1.2
                have hnw' : canWrite callee.kind seg = false := by
                  unfold kindLe at hle
                  have hseg_mem : seg ∈ allSegments := by cases seg <;> decide
                  have hall := List.all_eq_true.mp hle seg hseg_mem
                  simp [hnw] at hall; exact hall
                have hmem : callee ∈ prog.fns := List.mem_of_find?_eq_some hlu
                have hcc := (checkProg_body hProg hmem).2
                cases hct : callee.isComptime with
                | false => simp [hct] at heval
                | true =>
                    simp only [hct, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at heval
                    cases hargs : evalExprList kind s2 env mem args with
                    | none => simp [hargs] at heval
                    | some va =>
                        simp only [hargs] at heval
                        cases hb : evalStmt prog f callee.kind (callee.slices ++ s2)
                            (envInit callee va.1) mem callee.body with
                        | none => simp [hb] at heval
                        | some rb =>
                            simp only [hb] at heval
                            obtain ⟨e2, m2, c2, fl2⟩ := rb
                            cases fl2 with
                            | breakF => simp at heval
                            | normal | returnF _ =>
                                simp only [Option.some.injEq] at heval
                                obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                                exact ihS _ _ _ _ _ _ _ _ _ _ hcc hb seg hnw'
      · intro kind s1 s2 scope retTy bakeOk cnt env mem cond body r hchk heval seg hnw
        simp only [evalWhile] at heval
        cases hc : evalExpr kind s2 env mem cond with
        | none => simp [hc] at heval
        | some vc =>
            simp only [hc] at heval
            cases hs : scalarOf vc.1 with
            | none => simp [hs] at heval
            | some b =>
                simp only [hs] at heval
                by_cases hb0 : b = 0
                · simp only [hb0, ↓reduceIte, Option.some.injEq] at heval
                  obtain ⟨rfl, rfl, rfl, rfl⟩ := heval; rfl
                · simp only [hb0, ↓reduceIte] at heval
                  cases hb : evalStmt prog f kind s2 env mem body with
                  | none => simp [hb] at heval
                  | some rb =>
                      simp only [hb] at heval
                      have h1 := ihS _ _ _ _ _ _ _ _ _ _ hchk hb seg hnw
                      obtain ⟨e1, m1, c1, fl1⟩ := rb
                      cases fl1 with
                      | breakF | returnF _ =>
                          simp only [Option.some.injEq] at heval
                          obtain ⟨rfl, rfl, rfl, rfl⟩ := heval; exact h1
                      | normal =>
                          cases hw : evalWhile prog f kind s2 (cnt + 1) e1 m1 cond body with
                          | none => simp [hw] at heval
                          | some rw' =>
                              simp only [hw, Option.some.injEq] at heval
                              obtain ⟨rfl, rfl, rfl, rfl⟩ := heval
                              exact (ihW _ _ _ _ _ _ _ _ _ _ _ _ hchk hw seg hnw).trans h1

/-! ## 2. Top-level anti-vacuity theorem 1: `compile_end_to_end` -/

/-- **Anti-Vacuity Theorem 1 (`compile_end_to_end`)**:
    Stated directly over raw source `ByteArray` inputs (`src`), raw initial
    `state`/`input` `ByteArray`s (1024 B each), and raw linear-memory `ByteArray`
    outputs (`m2.state`, `m2.output`, `stateHashBytes`), with NO custom
    equivalence predicates. -/
theorem compile_end_to_end (src stateBs inputBs : ByteArray)
    (name : String) (fuel : Nat)
    (prog : CoreProg) (tableBytes : ByteArray)
    (m2 : Mem) (cov : CovMask) (v : Val)
    (hsLen : (byteList stateBs).length = 1024)
    (hiLen : (byteList inputBs).length = 1024)
    (hpipe : oraclePipeline src = some (prog, tableBytes))
    (hok : RuntimeProgOk { prog with tableBytes := tableBytes })
    (heval : evalStep { prog with tableBytes := tableBytes } name
      (memOfRawBytes stateBs inputBs tableBytes) fuel = some (m2, cov, v)) :
    ∃ (wasmBytes : ByteArray) (mod : AuditModule) (f : CoreFn)
      (wfuel : Nat) (wmem : List UInt8),
      compileSourceToWasm src = some wasmBytes ∧
      passesBinaryAudit wasmBytes = true ∧
      wellFormedAudit mod = true ∧
      decodeAuditWasm wasmBytes = some mod ∧
      lookupFn { prog with tableBytes := tableBytes } name = some f ∧
      evalWasmCallMem mod (sanitizeExportName name)
        (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
        (wasmMemOf (memOfRawBytes stateBs inputBs tableBytes)) wfuel =
        some ([wasmValOfTy f.retTy v], wmem) ∧
      wasmStateBytes wmem = m2.state ∧
      wasmOutputBytes wmem = m2.output ∧
      stateHashBytes (wasmStateBytes wmem) = stateHash m2 := by
  let prog' : CoreProg := { prog with tableBytes := tableBytes }
  have hcomp : compileSourceToWasm src = some (compileDevBytes prog') := by
    unfold compileSourceToWasm
    rw [hpipe]
    simp only [Option.bind_some]
    have h0 : checkProg prog' = true := hok.1
    have h1 : decide (progSize prog' ≤ MemoryLayout.defaultMicro.maxAstNodes) = true := decide_eq_true hok.2.1
    have h2 : listNoDup (prog'.fns.map (fun f => sanitizeExportName f.name)) = true :=
      (listNoDup_iff_nodup _).mpr hok.2.2.2.1.1
    have h3 : prog'.fns.all (fun f => !(sanitizeExportName f.name == "memory")) = true := by
      rw [List.all_eq_true]
      intro f hf
      simp [beq_eq_false_iff_ne, hok.2.2.2.1.2 f hf]
    simp [prog', h0, h1, h2, h3]
  have hwf0 : (memOfRawBytes stateBs inputBs tableBytes).WF :=
    memOfRawBytes_WF stateBs inputBs tableBytes hsLen hiLen
  obtain ⟨mod, f, wfuel, hlu, hwfMod, hdec, hcall, hwf2, hhash⟩ :=
    compileDev_sound_step_mem prog' name (memOfRawBytes stateBs inputBs tableBytes)
      fuel m2 cov v hok hwf0 heval
  have hpa : passesBinaryAudit (compileDevBytes prog') = true := by
    rw [passesBinaryAudit, hdec]; rfl
  exact ⟨compileDevBytes prog', mod, f, wfuel, wasmMemOf m2,
    hcomp, hpa, hwfMod, hdec, hlu, hcall,
    wasmStateBytes_wasmMemOf m2 hwf2,
    wasmOutputBytes_wasmMemOf m2 hwf2,
    hhash⟩

/-! ## 3. Concrete `.Wrela` raw-source snippets & fast symbolic pipelines -/

/-- Lightweight empty `Mem` used for pure-function witnesses. -/
def avEmptyMem : Mem :=
  { state := ByteArray.empty, input := ByteArray.empty, table := ByteArray.empty,
    output := ByteArray.empty, evalSeg := ByteArray.empty, scratch := ByteArray.empty }

def srcV128Sat : ByteArray :=
  srcBytes "@pure fn sat8_demo(a : i32, b : i32) -> i8 { return extract8(sadd8(splat8(a), splat8(b)), 0); }\n"

def srcFix16Mul : ByteArray :=
  srcBytes "@pure fn fix16_mul_demo(a : fix16, b : fix16) -> fix16 { return a * b; }\n"

def srcMortonAttr : ByteArray :=
  srcBytes "@morton @pure fn morton_demo(x : i32) -> i32 { return (x & 255) | ((x & 255) << 8); }\n"

def srcComptime : ByteArray :=
  srcBytes "@comptime @pure fn ct_magic() -> i32 { return 17 + 25; }\n@pure fn use_ct(x : i32) -> i32 { let k : i32 = 0; @comptime k = ct_magic(); return x + k; }\n"

def srcBakeLut4 : ByteArray :=
  srcBytes "@init fn bake_demo() { bake_lut4(0, 1, 2, 3, 4); }\n"

def srcMatch : ByteArray :=
  srcBytes "@pure fn match_demo(x : i32) -> i32 { match (x) { 0 -> return 10; 1 -> return 20; _ -> return 30; } return 0; }\n"

def srcWhile : ByteArray :=
  srcBytes "@pure fn while_demo(n : i32) -> i32 { let i : i32 = 0; let s : i32 = 0; while (i < n) { s = s + i; i = i + 1; } return s; }\n"

def srcScratchIso : ByteArray :=
  srcBytes "@step fn scratch_step() { scratch[0] = 99; }\n@observe fn obs_out() { output[0] = 77; }\n"

def srcLiveStep : ByteArray :=
  srcBytes "@step fn step() -> i32 { let x : i32 = input[0]; let y : i32 = x + 13; state[0] = y; output[0] = y; return y; }\n"

def srcBadUnroll : ByteArray := srcBytes "@unroll @pure fn f() -> i32 { return 1; }\n"
def srcBadSlice : ByteArray := srcBytes "@slice @pure fn f() -> i32 { return 1; }\n"
def srcBadBitslice : ByteArray := srcBytes "@bitslice @pure fn f() -> i32 { return 1; }\n"
def srcBadIncremental : ByteArray := srcBytes "@incremental @pure fn f() -> i32 { return 1; }\n"
def srcBadFuseTicks : ByteArray := srcBytes "@fuse_ticks @pure fn f() -> i32 { return 1; }\n"

-- Parsed `SurfProg` and desugared `CoreProg` definitions for the 9 snippets.

private def spV128Sat : SurfProg :=
  ⟨[⟨"sat8_demo", ["pure"], [("a", .i32), ("b", .i32)], some .i8,
    .block (.cons (.returnStmt (some (.call "extract8" (.cons
      (.call "sadd8" (.cons (.call "splat8" (.cons (.var "a") .nil))
        (.cons (.call "splat8" (.cons (.var "b") .nil)) .nil)))
      (.cons (.lit .i32 0) .nil))))) .nil)⟩]⟩

private def cpV128Sat : CoreProg :=
  { fns := [{ name := "sat8_demo", kind := .pure, isComptime := false,
              params := [("a", .i32), ("b", .i32)],
              locals := [("__call_void", .void)], slices := [], retTy := .i8,
              body := .returnStmt (.laneE (.extract8 0)
                (.laneE .satAdd8 (.laneE .splat8 (.var "a") (.lit .i32 0))
                                 (.laneE .splat8 (.var "b") (.lit .i32 0)))
                (.lit .i32 0)) }],
    tableBytes := ofBytesList [] }

private def spFix16Mul : SurfProg :=
  ⟨[⟨"fix16_mul_demo", ["pure"], [("a", .fix16), ("b", .fix16)], some .fix16,
    .block (.cons (.returnStmt (some (.binop .mul (.var "a") (.var "b")))) .nil)⟩]⟩

private def cpFix16Mul : CoreProg :=
  { fns := [{ name := "fix16_mul_demo", kind := .pure, isComptime := false,
              params := [("a", .fix16), ("b", .fix16)],
              locals := [("__call_void", .void)], slices := [], retTy := .fix16,
              body := .returnStmt (.binop .fix16 .mul (.var "a") (.var "b")) }],
    tableBytes := ofBytesList [] }

private def spMortonAttr : SurfProg :=
  ⟨[⟨"morton_demo", ["morton", "pure"], [("x", .i32)], some .i32,
    .block (.cons (.returnStmt (some (.binop .bor
      (.binop .band (.var "x") (.lit .i32 255))
      (.binop .shl (.binop .band (.var "x") (.lit .i32 255)) (.lit .i32 8))))) .nil)⟩]⟩

private def cpMortonAttr : CoreProg :=
  { fns := [{ name := "morton_demo", kind := .pure, isComptime := false,
              params := [("x", .i32)],
              locals := [("__call_void", .void)], slices := [], retTy := .i32,
              body := .returnStmt (.binop .i32 .bor
                (.binop .i32 .band (.var "x") (.lit .i32 255))
                (.binop .i32 .shl (.binop .i32 .band (.var "x") (.lit .i32 255)) (.lit .i32 8))) }],
    tableBytes := ofBytesList [] }

private def spComptime : SurfProg :=
  ⟨[⟨"ct_magic", ["comptime", "pure"], [], some .i32,
      .block (.cons (.returnStmt (some (.binop .add (.lit .i32 17) (.lit .i32 25)))) .nil)⟩,
    ⟨"use_ct", ["pure"], [("x", .i32)], some .i32,
      .block (.cons (.decl "k" .i32 (some (.lit .i32 0)))
        (.cons (.assignComptime "k" "ct_magic" .nil)
          (.cons (.returnStmt (some (.binop .add (.var "x") (.var "k")))) .nil)))⟩]⟩

private def cpComptime : CoreProg :=
  { fns := [{ name := "ct_magic", kind := .pure, isComptime := true,
              params := [], locals := [("__call_void", .void)], slices := [], retTy := .i32,
              body := .returnStmt (.binop .i32 .add (.lit .i32 17) (.lit .i32 25)) },
            { name := "use_ct", kind := .pure, isComptime := false,
              params := [("x", .i32)],
              locals := [("k", .i32), ("__call_void", .void)], slices := [], retTy := .i32,
              body := .seq (.assign "k" (.lit .i32 0))
                (.seq (.assignComptime "k" "ct_magic" .nil)
                      (.returnStmt (.binop .i32 .add (.var "x") (.var "k")))) }],
    tableBytes := ofBytesList [] }

private def spBakeLut4 : SurfProg :=
  ⟨[⟨"bake_demo", ["init"], [], none,
    .block (.cons (.bakeLut (.lit .i32 0) (.cons (.lit .i32 1) (.cons (.lit .i32 2)
      (.cons (.lit .i32 3) (.cons (.lit .i32 4) .nil))))) .nil)⟩]⟩

private def cpBakeLut4 : CoreProg :=
  { fns := [{ name := "bake_demo", kind := .init, isComptime := false,
              params := [], locals := [("__call_void", .void)], slices := [], retTy := .void,
              body := .bakeLut 0 (.cons (.lit .i32 1) (.cons (.lit .i32 2)
                (.cons (.lit .i32 3) (.cons (.lit .i32 4) .nil)))) }],
    tableBytes := ofBytesList [] }

private def spMatch : SurfProg :=
  ⟨[⟨"match_demo", ["pure"], [("x", .i32)], some .i32,
    .block (.cons (.matchStmt (.var "x")
      (.cons 0 (.returnStmt (some (.lit .i32 10)))
        (.cons 1 (.returnStmt (some (.lit .i32 20))) .nil))
      (some (.returnStmt (some (.lit .i32 30)))))
      (.cons (.returnStmt (some (.lit .i32 0))) .nil))⟩]⟩

private def cpMatch : CoreProg :=
  { fns := [{ name := "match_demo", kind := .pure, isComptime := false,
              params := [("x", .i32)],
              locals := [("__call_void", .void)], slices := [], retTy := .i32,
              body := .seq (.matchStmt (.var "x")
                (.cons 0 (.returnStmt (.lit .i32 10))
                  (.cons 1 (.returnStmt (.lit .i32 20)) .nil))
                (.returnStmt (.lit .i32 30)))
                (.returnStmt (.lit .i32 0)) }],
    tableBytes := ofBytesList [] }

private def spWhile : SurfProg :=
  ⟨[⟨"while_demo", ["pure"], [("n", .i32)], some .i32,
    .block (.cons (.decl "i" .i32 (some (.lit .i32 0)))
      (.cons (.decl "s" .i32 (some (.lit .i32 0)))
        (.cons (.whileStmt (.binop .lt (.var "i") (.var "n"))
          (.block (.cons (.assign "s" (.binop .add (.var "s") (.var "i")))
            (.cons (.assign "i" (.binop .add (.var "i") (.lit .i32 1))) .nil))))
          (.cons (.returnStmt (some (.var "s"))) .nil))))⟩]⟩

private def cpWhile : CoreProg :=
  { fns := [{ name := "while_demo", kind := .pure, isComptime := false,
              params := [("n", .i32)],
              locals := [("i", .i32), ("s", .i32), ("__call_void", .void)],
              slices := [], retTy := .i32,
              body := .seq (.assign "i" (.lit .i32 0))
                (.seq (.assign "s" (.lit .i32 0))
                  (.seq (.whileStmt (.binop .i32 .lt (.var "i") (.var "n"))
                    (.seq (.assign "s" (.binop .i32 .add (.var "s") (.var "i")))
                          (.assign "i" (.binop .i32 .add (.var "i") (.lit .i32 1)))))
                    (.returnStmt (.var "s")))) }],
    tableBytes := ofBytesList [] }

private def spScratchIso : SurfProg :=
  ⟨[⟨"scratch_step", ["step"], [], none,
      .block (.cons (.store "scratch" (.lit .i32 0) (.lit .i32 99)) .nil)⟩,
    ⟨"obs_out", ["observe"], [], none,
      .block (.cons (.store "output" (.lit .i32 0) (.lit .i32 77)) .nil)⟩]⟩

private def cpScratchIso : CoreProg :=
  { fns := [{ name := "scratch_step", kind := .step, isComptime := false,
              params := [], locals := [("__call_void", .void)],
              slices := [⟨.scratch, 0, 256, true⟩], retTy := .void,
              body := .store ⟨.scratch, 0, 256, true⟩ (.lit .i32 0) .i32 (.lit .i32 99) },
            { name := "obs_out", kind := .observe, isComptime := false,
              params := [], locals := [("__call_void", .void)],
              slices := [⟨.output, 0, 1024, true⟩], retTy := .void,
              body := .store ⟨.output, 0, 1024, true⟩ (.lit .i32 0) .i32 (.lit .i32 77) }],
    tableBytes := ofBytesList [] }

private def spLiveStep : SurfProg :=
  ⟨[⟨"step", ["step"], [], some .i32,
    .block (.cons (.decl "x" .i32 (some (.load "input" (.lit .i32 0))))
      (.cons (.decl "y" .i32 (some (.binop .add (.var "x") (.lit .i32 13))))
        (.cons (.store "state" (.lit .i32 0) (.var "y"))
          (.cons (.store "output" (.lit .i32 0) (.var "y"))
            (.cons (.returnStmt (some (.var "y"))) .nil)))))⟩]⟩

private def cpLiveStep : CoreProg :=
  { fns := [{ name := "step", kind := .step, isComptime := false,
              params := [],
              locals := [("x", .i32), ("y", .i32), ("__call_void", .void)],
              slices := [⟨.input, 0, 1024, false⟩, ⟨.state, 0, 1024, true⟩, ⟨.output, 0, 1024, true⟩],
              retTy := .i32,
              body := .seq (.assign "x" (.loadE .input (.lit .i32 0) .i32))
                (.seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13)))
                  (.seq (.store ⟨.state, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
                    (.seq (.store ⟨.output, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
                          (.returnStmt (.var "y"))))) }],
    tableBytes := ofBytesList [] }

private theorem oraclePipeline_of_simple (src : ByteArray) (toks : List Token)
    (sp : SurfProg) (cp : CoreProg)
    (hl : lex src = some toks) (hp : parse toks = some sp)
    (hd : desugar sp = some cp)
    (hsimple : cp.fns.all (fun f => isSimpleStmt f.body) = true)
    (htb : cp.tableBytes = ofBytesList []) :
    oraclePipeline src =
      some ({ fns := cp.fns.map addSimpleExtraLocals, tableBytes := zeroBytes 4096 },
            zeroBytes 4096) := by
  unfold oraclePipeline
  rw [hl, Option.bind_some, hp, Option.bind_some, hd, Option.bind_some,
    elaborateComptime_of_simple cp hsimple, htb, paddedTable_empty]

private theorem desugar_spV128Sat : desugar spV128Sat = some cpV128Sat := by
  simp [spV128Sat, cpV128Sat, desugar, desugarFnList, desugarFn, fnKindOfAttrs, surfaceAbiAttrs,
    segWindows, collectSegs, collectSegsList', collectSegsExpr, collectSegsList, collectDecls,
    collectDeclsList, collectAssigns, collectAssignsList, collectForVars, collectForVarsList,
    dedupByName, desugarStmt, desugarStmtList, desugarExpr, desugarExprList,
    typeOfExpr, scopeTy, seqOfList, laneOfName, litNatOf, Ty.scalarWidth]

private theorem desugar_spFix16Mul : desugar spFix16Mul = some cpFix16Mul := by
  simp [spFix16Mul, cpFix16Mul, desugar, desugarFnList, desugarFn, fnKindOfAttrs, surfaceAbiAttrs,
    segWindows, collectSegs, collectSegsList', collectSegsExpr, collectDecls, collectDeclsList,
    collectAssigns, collectAssignsList, collectForVars, collectForVarsList, dedupByName,
    desugarStmt, desugarStmtList, desugarExpr, typeOfSurf, typeOfExpr, scopeTy, seqOfList,
    Ty.scalarWidth]

private theorem desugar_spMortonAttr : desugar spMortonAttr = some cpMortonAttr := by
  simp [spMortonAttr, cpMortonAttr, desugar, desugarFnList, desugarFn, fnKindOfAttrs, surfaceAbiAttrs,
    segWindows, collectSegs, collectSegsList', collectSegsExpr, collectDecls, collectDeclsList,
    collectAssigns, collectAssignsList, collectForVars, collectForVarsList, dedupByName,
    desugarStmt, desugarStmtList, desugarExpr, typeOfSurf, typeOfExpr, scopeTy, seqOfList,
    Ty.scalarWidth]

private theorem desugar_spComptime : desugar spComptime = some cpComptime := by
  simp [spComptime, cpComptime, desugar, desugarFnList, desugarFn, fnKindOfAttrs, surfaceAbiAttrs,
    segWindows, collectSegs, collectSegsList', collectSegsExpr, collectSegsList, collectDecls,
    collectDeclsList, collectAssigns, collectAssignsList, collectForVars, collectForVarsList,
    dedupByName, desugarStmt, desugarStmtList, desugarExpr, desugarExprList, typeOfSurf,
    typeOfExpr, scopeTy, seqOfList, Ty.scalarWidth]

private theorem desugar_spBakeLut4 : desugar spBakeLut4 = some cpBakeLut4 := by
  simp [spBakeLut4, cpBakeLut4, desugar, desugarFnList, desugarFn, fnKindOfAttrs, surfaceAbiAttrs,
    segWindows, collectSegs, collectSegsList', collectSegsExpr, collectSegsList, collectDecls,
    collectDeclsList, collectAssigns, collectAssignsList, collectForVars, collectForVarsList,
    dedupByName, desugarStmt, desugarStmtList, desugarExpr, desugarExprList,
    seqOfList, litNatOf, Ty.scalarWidth]

private theorem desugar_spMatch : desugar spMatch = some cpMatch := by
  simp [spMatch, cpMatch, desugar, desugarFnList, desugarFn, fnKindOfAttrs, surfaceAbiAttrs,
    segWindows, collectSegs, collectSegsList', collectSegsArmList, collectSegsExpr, collectDecls,
    collectDeclsList, collectDeclsArmList, collectAssigns, collectAssignsList,
    collectAssignsArmList, collectForVars, collectForVarsList, collectForVarsArmList, dedupByName,
    desugarStmt, desugarStmtList, desugarArmList, desugarExpr, typeOfExpr, scopeTy,
    seqOfList, Ty.scalarWidth]

private theorem desugar_spWhile : desugar spWhile = some cpWhile := by
  simp [spWhile, cpWhile, desugar, desugarFnList, desugarFn, fnKindOfAttrs, surfaceAbiAttrs,
    segWindows, collectSegs, collectSegsList', collectSegsExpr, collectDecls, collectDeclsList,
    collectAssigns, collectAssignsList, collectForVars, collectForVarsList, dedupByName,
    desugarStmt, desugarStmtList, desugarExpr, typeOfSurf, typeOfExpr, scopeTy, seqOfList,
    Ty.scalarWidth]

private theorem desugar_spScratchIso : desugar spScratchIso = some cpScratchIso := by
  simp [spScratchIso, cpScratchIso, desugar, desugarFnList, desugarFn, fnKindOfAttrs, surfaceAbiAttrs,
    segWindows, collectSegs, collectSegsList', collectSegsExpr, collectDecls, collectDeclsList,
    collectAssigns, collectAssignsList, collectForVars, collectForVarsList, dedupByName,
    desugarStmt, desugarStmtList, desugarExpr, typeOfSurf, seqOfList,
    segmentOfName, segSize, Ty.scalarWidth]

private theorem desugar_spLiveStep : desugar spLiveStep = some cpLiveStep := by
  simp [spLiveStep, cpLiveStep, desugar, desugarFnList, desugarFn, fnKindOfAttrs, surfaceAbiAttrs,
    segWindows, collectSegs, collectSegsList', collectSegsExpr, collectDecls, collectDeclsList,
    collectAssigns, collectAssignsList, collectForVars, collectForVarsList, dedupByName,
    desugarStmt, desugarStmtList, desugarExpr, typeOfSurf, typeOfExpr, scopeTy, seqOfList,
    segmentOfName, segSize, Ty.scalarWidth]

set_option maxRecDepth 2048 in
private theorem parse_srcV128Sat :
    oraclePipeline srcV128Sat =
      some ({ fns := cpV128Sat.fns.map addSimpleExtraLocals, tableBytes := zeroBytes 4096 },
            zeroBytes 4096) := by
  let toks : List Token := [.at, .ident "pure", .ident "fn", .ident "sat8_demo", .lparen,
    .ident "a", .colon, .ident "i32", .comma, .ident "b", .colon, .ident "i32", .rparen,
    .arrow, .ident "i8", .lbrace, .ident "return", .ident "extract8", .lparen, .ident "sadd8",
    .lparen, .ident "splat8", .lparen, .ident "a", .rparen, .comma, .ident "splat8", .lparen,
    .ident "b", .rparen, .rparen, .comma, .num 0, .rparen, .semi, .rbrace]
  have hl : lex srcV128Sat = some toks := by decide
  have hp : parse toks = some spV128Sat := parse_of_sym toks 30 (by decide) spV128Sat.fns (fun f => by
    simp [toks, spV128Sat, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr,
      parseParamListF, parseTyF, parseStmtF, parseStmtListF, parseExprF, parseLoopF,
      parsePrimaryF, parseAtomF, parseCastF, parseExprListF, binopOfTok, binopTokPrec, typeName])
  exact oraclePipeline_of_simple srcV128Sat toks spV128Sat cpV128Sat
    hl hp desugar_spV128Sat (by decide) rfl

set_option maxRecDepth 2048 in
private theorem parse_srcFix16Mul :
    oraclePipeline srcFix16Mul =
      some ({ fns := cpFix16Mul.fns.map addSimpleExtraLocals, tableBytes := zeroBytes 4096 },
            zeroBytes 4096) := by
  let toks : List Token := [.at, .ident "pure", .ident "fn", .ident "fix16_mul_demo", .lparen,
    .ident "a", .colon, .ident "fix16", .comma, .ident "b", .colon, .ident "fix16", .rparen,
    .arrow, .ident "fix16", .lbrace, .ident "return", .ident "a", .star, .ident "b", .semi, .rbrace]
  have hl : lex srcFix16Mul = some toks := by decide
  have hp : parse toks = some spFix16Mul := parse_of_sym toks 20 (by decide) spFix16Mul.fns (fun f => by
    simp [toks, spFix16Mul, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr,
      parseParamListF, parseTyF, parseStmtF, parseStmtListF, parseExprF, parseLoopF,
      parsePrimaryF, parseAtomF, parseCastF, binopOfTok, binopTokPrec, typeName])
  exact oraclePipeline_of_simple srcFix16Mul toks spFix16Mul cpFix16Mul
    hl hp desugar_spFix16Mul (by decide) rfl

set_option maxRecDepth 2048 in
private theorem parse_srcMortonAttr :
    oraclePipeline srcMortonAttr =
      some ({ fns := cpMortonAttr.fns.map addSimpleExtraLocals, tableBytes := zeroBytes 4096 },
            zeroBytes 4096) := by
  let toks : List Token := [.at, .ident "morton", .at, .ident "pure", .ident "fn",
    .ident "morton_demo", .lparen, .ident "x", .colon, .ident "i32", .rparen, .arrow, .ident "i32",
    .lbrace, .ident "return", .lparen, .ident "x", .amp, .num 255, .rparen, .pipe, .lparen,
    .lparen, .ident "x", .amp, .num 255, .rparen, .lt, .lt, .num 8, .rparen, .semi, .rbrace]
  have hl : lex srcMortonAttr = some toks := by decide
  have hp : parse toks = some spMortonAttr := parse_of_sym toks 30 (by decide) spMortonAttr.fns (fun f => by
    simp [toks, spMortonAttr, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr,
      parseParamListF, parseTyF, parseStmtF, parseStmtListF, parseExprF, parseLoopF,
      parsePrimaryF, parseAtomF, parseCastF, binopOfTok, binopTokPrec, typeName])
  exact oraclePipeline_of_simple srcMortonAttr toks spMortonAttr cpMortonAttr
    hl hp desugar_spMortonAttr (by decide) rfl

set_option maxRecDepth 2048 in
private theorem parse_srcMatch :
    oraclePipeline srcMatch =
      some ({ fns := cpMatch.fns.map addSimpleExtraLocals, tableBytes := zeroBytes 4096 },
            zeroBytes 4096) := by
  let toks : List Token := [.at, .ident "pure", .ident "fn", .ident "match_demo", .lparen,
    .ident "x", .colon, .ident "i32", .rparen, .arrow, .ident "i32", .lbrace,
    .ident "match", .lparen, .ident "x", .rparen, .lbrace,
    .num 0, .arrow, .ident "return", .num 10, .semi,
    .num 1, .arrow, .ident "return", .num 20, .semi,
    .ident "_", .arrow, .ident "return", .num 30, .semi, .rbrace,
    .ident "return", .num 0, .semi, .rbrace]
  have hl : lex srcMatch = some toks := by decide
  have hp : parse toks = some spMatch := parse_of_sym toks 40 (by decide) spMatch.fns (fun f => by
    simp [toks, spMatch, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr,
      parseParamListF, parseTyF, parseStmtF, parseStmtListF, parseExprF, parseLoopF,
      parsePrimaryF, parseAtomF, parseCastF, parseMatchArmsF, reverseArms, armAppend,
      binopOfTok, binopTokPrec, typeName])
  exact oraclePipeline_of_simple srcMatch toks spMatch cpMatch
    hl hp desugar_spMatch (by decide) rfl

set_option maxRecDepth 2048 in
private theorem parse_srcWhile :
    oraclePipeline srcWhile =
      some ({ fns := cpWhile.fns.map addSimpleExtraLocals, tableBytes := zeroBytes 4096 },
            zeroBytes 4096) := by
  let toks : List Token := [.at, .ident "pure", .ident "fn", .ident "while_demo", .lparen,
    .ident "n", .colon, .ident "i32", .rparen, .arrow, .ident "i32", .lbrace,
    .ident "let", .ident "i", .colon, .ident "i32", .assign, .num 0, .semi,
    .ident "let", .ident "s", .colon, .ident "i32", .assign, .num 0, .semi,
    .ident "while", .lparen, .ident "i", .lt, .ident "n", .rparen, .lbrace,
    .ident "s", .assign, .ident "s", .plus, .ident "i", .semi,
    .ident "i", .assign, .ident "i", .plus, .num 1, .semi, .rbrace,
    .ident "return", .ident "s", .semi, .rbrace]
  have hl : lex srcWhile = some toks := by decide
  have hp : parse toks = some spWhile := parse_of_sym toks 40 (by decide) spWhile.fns (fun f => by
    simp [toks, spWhile, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr,
      parseParamListF, parseTyF, parseStmtF, parseStmtListF, parseExprF, parseLoopF,
      parsePrimaryF, parseAtomF, parseCastF, binopOfTok, binopTokPrec, typeName])
  exact oraclePipeline_of_simple srcWhile toks spWhile cpWhile
    hl hp desugar_spWhile (by decide) rfl

set_option maxRecDepth 2048 in
private theorem parse_srcScratchIso :
    oraclePipeline srcScratchIso =
      some ({ fns := cpScratchIso.fns.map addSimpleExtraLocals, tableBytes := zeroBytes 4096 },
            zeroBytes 4096) := by
  let toks : List Token := [.at, .ident "step", .ident "fn", .ident "scratch_step", .lparen, .rparen,
    .lbrace, .ident "scratch", .lbracket, .num 0, .rbracket, .assign, .num 99, .semi, .rbrace,
    .at, .ident "observe", .ident "fn", .ident "obs_out", .lparen, .rparen,
    .lbrace, .ident "output", .lbracket, .num 0, .rbracket, .assign, .num 77, .semi, .rbrace]
  have hl : lex srcScratchIso = some toks := by decide
  have hp : parse toks = some spScratchIso := parse_of_sym toks 30 (by decide) spScratchIso.fns (fun f => by
    simp [toks, spScratchIso, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr,
      parseParamListF, parseStmtF, parseStmtListF, parseExprF, parseLoopF,
      parsePrimaryF, parseAtomF, parseCastF, binopOfTok, binopTokPrec])
  exact oraclePipeline_of_simple srcScratchIso toks spScratchIso cpScratchIso
    hl hp desugar_spScratchIso (by decide) rfl

set_option maxRecDepth 2048 in
private theorem parse_srcLiveStep :
    oraclePipeline srcLiveStep =
      some ({ fns := cpLiveStep.fns.map addSimpleExtraLocals, tableBytes := zeroBytes 4096 },
            zeroBytes 4096) := by
  let toks : List Token := [.at, .ident "step", .ident "fn", .ident "step", .lparen, .rparen,
    .arrow, .ident "i32", .lbrace,
    .ident "let", .ident "x", .colon, .ident "i32", .assign, .ident "input", .lbracket, .num 0, .rbracket, .semi,
    .ident "let", .ident "y", .colon, .ident "i32", .assign, .ident "x", .plus, .num 13, .semi,
    .ident "state", .lbracket, .num 0, .rbracket, .assign, .ident "y", .semi,
    .ident "output", .lbracket, .num 0, .rbracket, .assign, .ident "y", .semi,
    .ident "return", .ident "y", .semi, .rbrace]
  have hl : lex srcLiveStep = some toks := by decide
  have hp : parse toks = some spLiveStep := parse_of_sym toks 40 (by decide) spLiveStep.fns (fun f => by
    simp [toks, spLiveStep, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr,
      parseParamListF, parseTyF, parseStmtF, parseStmtListF, parseExprF, parseLoopF,
      parsePrimaryF, parseAtomF, parseCastF, binopOfTok, binopTokPrec, typeName])
  exact oraclePipeline_of_simple srcLiveStep toks spLiveStep cpLiveStep
    hl hp desugar_spLiveStep (by decide) rfl

private def comptimeElabFns : List CoreFn :=
  [{ name := "ct_magic", kind := .pure, isComptime := true,
     params := [], locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
     slices := [], retTy := .i32,
     body := .returnStmt (.binop .i32 .add (.lit .i32 17) (.lit .i32 25)) },
   { name := "use_ct", kind := .pure, isComptime := false,
     params := [("x", .i32)],
     locals := [("k", .i32), ("__call_void", .void), ("__comptime_flag0", .i64)],
     slices := [], retTy := .i32,
     body := .seq (.assign "k" (.lit .i32 0))
       (.seq (.assign "k" (.lit .i32 42))
             (.returnStmt (.binop .i32 .add (.var "x") (.var "k")))) }]

set_option maxRecDepth 2048 in
private theorem parse_srcComptime :
    oraclePipeline srcComptime =
      some ({ fns := comptimeElabFns, tableBytes := zeroBytes 4096 }, zeroBytes 4096) := by
  let toks : List Token := [.at, .ident "comptime", .at, .ident "pure", .ident "fn", .ident "ct_magic",
    .lparen, .rparen, .arrow, .ident "i32", .lbrace, .ident "return", .num 17, .plus, .num 25, .semi, .rbrace,
    .at, .ident "pure", .ident "fn", .ident "use_ct", .lparen, .ident "x", .colon, .ident "i32", .rparen,
    .arrow, .ident "i32", .lbrace, .ident "let", .ident "k", .colon, .ident "i32", .assign, .num 0, .semi,
    .at, .ident "comptime", .ident "k", .assign, .ident "ct_magic", .lparen, .rparen, .semi,
    .ident "return", .ident "x", .plus, .ident "k", .semi, .rbrace]
  have hl : lex srcComptime = some toks := by decide
  have hp : parse toks = some spComptime := parse_of_sym toks 60 (by decide) spComptime.fns (fun f => by
    simp [toks, spComptime, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr,
      parseParamListF, parseTyF, parseStmtF, parseStmtListF, parseExprF, parseLoopF,
      parsePrimaryF, parseAtomF, parseCastF, parseExprListF, binopOfTok, binopTokPrec, typeName])
  unfold oraclePipeline
  rw [hl, Option.bind_some, hp, Option.bind_some, desugar_spComptime, Option.bind_some]
  unfold elaborateComptime
  have h1 : lookupFn cpComptime "ct_magic" =
      some { name := "ct_magic", kind := .pure, isComptime := true, params := [],
             locals := [("__call_void", .void)], slices := [], retTy := .i32,
             body := .returnStmt (.binop .i32 .add (.lit .i32 17) (.lit .i32 25)) } := by
    simp [cpComptime, lookupFn]
  have h2 : evalPure cpComptime "ct_magic" [] defaultMem comptimeFuel = some (.scalar 42) := by
    unfold evalPure
    rw [h1]
    rw [show comptimeFuel = 99999 + 1 from rfl]
    simp only [envInit, envOfParams, List.map_cons, List.map_nil, List.nil_append,
      evalStmt, evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth, scalarOf]
    rfl
  have hno : loadsInCallGraph cpComptime (cpComptime.fns.length + 1)
      (.returnStmt (.binop .i32 .add (.lit .i32 17) (.lit .i32 25))) = false := by
    simp [cpComptime, loadsInCallGraph, exprContainsLoad]
  have helab : ∀ tbl : List Nat,
      elaborateFns cpComptime cpComptime.fns comptimeFuel tbl = some (comptimeElabFns, tbl, 1) := by
    intro tbl
    have hcf : cfFlagFor 0 = "__comptime_flag0" := by decide
    have hac : elaborateStmt cpComptime 0 comptimeFuel tbl (.assignComptime "k" "ct_magic" .nil) =
        some (.assign "k" (.lit .i32 42), tbl, 1) := by
      have hsub : elaborateStmt cpComptime 0 (99999 + 1) tbl (.assignComptime "k" "ct_magic" .nil) =
          some (.assign "k" (.lit .i32 42), tbl, 1) := by
        simp only [elaborateStmt, h1, hno, evalClosedArgs, evalExprList, h2,
          Option.bind_some, Bool.not_true, Bool.false_or, Bool.false_eq_true,
          decide_true, show Ty.i32.isScalar = true from rfl,
          show (Val.maskToWidth Ty.i32.scalarWidth 42).toNat == (42 : BitVec 128).toNat by decide,
          ↓reduceIte]
      exact hsub
    have hct1 : elaborateStmt cpComptime 0 comptimeFuel tbl
        (.returnStmt (.binop .i32 .add (.lit .i32 17) (.lit .i32 25))) =
        some (.returnStmt (.binop .i32 .add (.lit .i32 17) (.lit .i32 25)), tbl, 0) :=
      elaborateStmt_of_simple _ _ _ _ _ (by decide)
    have hct2 : elaborateStmt cpComptime 0 comptimeFuel tbl
        (.seq (.assign "k" (.lit .i32 0))
          (.seq (.assignComptime "k" "ct_magic" .nil)
                (.returnStmt (.binop .i32 .add (.var "x") (.var "k"))))) =
        some (.seq (.assign "k" (.lit .i32 0))
          (.seq (.assign "k" (.lit .i32 42))
                (.returnStmt (.binop .i32 .add (.var "x") (.var "k")))), tbl, 1) := by
      have ha0 : elaborateStmt cpComptime 0 comptimeFuel tbl (.assign "k" (.lit .i32 0)) =
          some (.assign "k" (.lit .i32 0), tbl, 0) :=
        elaborateStmt_of_simple _ _ _ _ _ (by decide)
      have ha2 : elaborateStmt cpComptime 0 comptimeFuel tbl
          (.returnStmt (.binop .i32 .add (.var "x") (.var "k"))) =
          some (.returnStmt (.binop .i32 .add (.var "x") (.var "k")), tbl, 0) :=
        elaborateStmt_of_simple _ _ _ _ _ (by decide)
      have hsub : elaborateStmt cpComptime 0 comptimeFuel tbl
          (.seq (.assignComptime "k" "ct_magic" .nil)
                (.returnStmt (.binop .i32 .add (.var "x") (.var "k")))) =
          some (.seq (.assign "k" (.lit .i32 42))
                (.returnStmt (.binop .i32 .add (.var "x") (.var "k"))), tbl, 1) := by
        unfold elaborateStmt
        rw [hac]
        simp only [Option.bind_some, ha2, Nat.add_zero, show 1 ≤ comptimeFuel by decide, ↓reduceIte]
      unfold elaborateStmt
      rw [ha0]
      simp only [Option.bind_some, hsub, Nat.zero_add, show 1 ≤ comptimeFuel by decide, ↓reduceIte]
    have hfn_tail : elaborateFns cpComptime [] (comptimeFuel - 1) tbl = some ([], tbl, 0) := rfl
    have hfn2 : elaborateFns cpComptime [cpComptime.fns[1]] comptimeFuel tbl =
        some ([comptimeElabFns[1]], tbl, 1) := by
      have hf1 : cpComptime.fns[1] =
          { name := "use_ct", kind := .pure, isComptime := false,
            params := [("x", .i32)],
            locals := [("k", .i32), ("__call_void", .void)], slices := [], retTy := .i32,
            body := .seq (.assign "k" (.lit .i32 0))
              (.seq (.assignComptime "k" "ct_magic" .nil)
                    (.returnStmt (.binop .i32 .add (.var "x") (.var "k")))) } := rfl
      rw [hf1]
      unfold elaborateFns
      dsimp only
      rw [hct2]
      simp only [Option.bind_some, hfn_tail, Option.map_some, Nat.add_zero,
        comptimeElabFns, comptimeForVars, comptimeDepth,
        List.range_succ, List.map_nil, List.nil_append, List.append_nil, List.contains]
      rfl
    unfold elaborateFns
    change (elaborateStmt cpComptime 0 comptimeFuel tbl _).bind _ = _
    rw [hct1]
    simp only [Option.bind_some, Nat.sub_zero]
    change (elaborateFns cpComptime [cpComptime.fns[1]] comptimeFuel tbl).map _ = _
    rw [hfn2]
    simp only [Option.map_some, Nat.zero_add, comptimeElabFns, comptimeForVars, comptimeDepth, hcf,
      List.range_succ, List.range_zero, List.map_cons, List.map_nil, List.nil_append,
      List.filter_cons, List.filter_nil]
    rfl
  rw [helab]
  simp only [Option.map_some, ofBytesList_map_toNat_ofNat, cpComptime, paddedTable_empty]

private def bakeElabFns : List CoreFn :=
  [{ name := "bake_demo", kind := .init, isComptime := false,
     params := [], locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
     slices := [], retTy := .void, body := .skip }]

private def bakedTableBytes : ByteArray :=
  ofBytesList (33 :: 67 :: List.replicate 4094 0)

set_option maxRecDepth 2048 in
private theorem parse_srcBakeLut4 :
    oraclePipeline srcBakeLut4 =
      some ({ fns := bakeElabFns, tableBytes := bakedTableBytes }, bakedTableBytes) := by
  let toks : List Token := [.at, .ident "init", .ident "fn", .ident "bake_demo", .lparen, .rparen,
    .lbrace, .ident "bake_lut4", .lparen, .num 0, .comma, .num 1, .comma, .num 2, .comma,
    .num 3, .comma, .num 4, .rparen, .semi, .rbrace]
  have hl : lex srcBakeLut4 = some toks := by decide
  have hp : parse toks = some spBakeLut4 := parse_of_sym toks 30 (by decide) spBakeLut4.fns (fun f => by
    simp [toks, spBakeLut4, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr,
      parseParamListF, parseStmtF, parseStmtListF, parseExprF, parseLoopF,
      parsePrimaryF, parseAtomF, parseCastF, parseExprListF, binopOfTok, binopTokPrec])
  unfold oraclePipeline
  rw [hl, Option.bind_some, hp, Option.bind_some, desugar_spBakeLut4, Option.bind_some]
  unfold elaborateComptime
  have htbl0 : (byteList (paddedTable cpBakeLut4.tableBytes)).map UInt8.toNat =
      List.replicate 4096 0 := by
    simp only [cpBakeLut4, paddedTable_empty, zeroBytes, byteList_ofBytesList,
      List.map_replicate, UInt8.toNat_zero]
  have hpack : packLut4 [1, 2, 3, 4] = [33, 67] := by decide
  have hdrop : (List.replicate 4096 (0 : Nat)).drop 2 = List.replicate 4094 0 := by
    simp only [List.drop_replicate]
  have hmap : ([33, 67] ++ List.replicate 4094 0).map UInt8.ofNat =
      (33 : UInt8) :: 67 :: List.replicate 4094 0 := by
    simp only [List.map_append, List.map_cons, List.map_nil, List.map_replicate]; rfl
  have heval : evalClosedArgs (.cons (.lit .i32 1) (.cons (.lit .i32 2)
      (.cons (.lit .i32 3) (.cons (.lit .i32 4) .nil)))) =
      some ([.scalar 1, .scalar 2, .scalar 3, .scalar 4], 0) := by decide
  rw [htbl0]
  simp only [cpBakeLut4, elaborateFns, elaborateStmt, heval, Option.bind_some, Option.map_some,
    List.any_cons, List.any_nil, List.map_cons, List.map_nil,
    show BitVec.toNat (1 : BitVec 128) = 1 from rfl,
    show BitVec.toNat (2 : BitVec 128) = 2 from rfl,
    show BitVec.toNat (3 : BitVec 128) = 3 from rfl,
    show BitVec.toNat (4 : BitVec 128) = 4 from rfl,
    hpack, List.length_replicate, List.length_cons, List.length_nil, Nat.zero_add,
    List.take_zero, List.nil_append, hdrop, hmap,
    show ¬ (4096 < 0 + 2) by decide, ↓reduceIte,
    show ¬ (16 ≤ (1 : Nat)) by decide, show ¬ (16 ≤ (2 : Nat)) by decide,
    show ¬ (16 ≤ (3 : Nat)) by decide, show ¬ (16 ≤ (4 : Nat)) by decide,
    Bool.not_true, Bool.or_false, Bool.false_eq_true, decide_false]
  have hcf : cfFlagFor 0 = "__comptime_flag0" := by decide
  simp only [bakeElabFns, bakedTableBytes, comptimeForVars, comptimeDepth,
    List.range_succ, List.range_zero, List.map_cons, List.map_nil, List.nil_append,
    hcf, List.filter_cons, List.filter_nil]
  rfl

-- Surface-syntax lock: banned tuning hints fail parsing (`oraclePipeline = none`).
/-! ## 4. Individual concrete feature evaluation witnesses (zero hypotheses) -/

theorem witness_v128_sat :
    (oraclePipeline srcV128Sat).bind (fun (p, _) =>
      evalPure p "sat8_demo" [.scalar 100, .scalar 100] avEmptyMem 20) =
    some (.scalar 127) := by
  rw [parse_srcV128Sat, Option.bind_some]
  dsimp only
  rw [evalPure_tableBytes_irrel _ (zeroBytes 4096) ByteArray.empty]
  decide

theorem witness_fix16_mul :
    (oraclePipeline srcFix16Mul).bind (fun (p, _) =>
      evalPure p "fix16_mul_demo" [.scalar 384, .scalar 512] avEmptyMem 20) =
    some (.scalar 768) := by
  rw [parse_srcFix16Mul, Option.bind_some]
  dsimp only
  rw [evalPure_tableBytes_irrel _ (zeroBytes 4096) ByteArray.empty]
  decide

theorem witness_morton_attr :
    (oraclePipeline srcMortonAttr).bind (fun (p, _) =>
      evalPure p "morton_demo" [.scalar 5] avEmptyMem 20) =
    some (.scalar 1285) := by
  rw [parse_srcMortonAttr, Option.bind_some]
  dsimp only
  rw [evalPure_tableBytes_irrel _ (zeroBytes 4096) ByteArray.empty]
  decide

theorem witness_comptime :
    (oraclePipeline srcComptime).bind (fun (p, _) =>
      evalPure p "use_ct" [.scalar 8] avEmptyMem 20) =
    some (.scalar 50) := by
  rw [parse_srcComptime, Option.bind_some]
  dsimp only
  rw [evalPure_tableBytes_irrel _ (zeroBytes 4096) ByteArray.empty]
  decide

theorem witness_bake_lut4 :
    (oraclePipeline srcBakeLut4).map (fun (_, tb) =>
      (byteList tb).take 2) =
    some [33, 67] := by
  rw [parse_srcBakeLut4]
  simp only [Option.map_some, bakedTableBytes, byteList_ofBytesList, List.take_succ_cons, List.take_zero]

theorem witness_match :
    (oraclePipeline srcMatch).bind (fun (p, _) =>
      evalPure p "match_demo" [.scalar 0] avEmptyMem 20) = some (.scalar 10) ∧
    (oraclePipeline srcMatch).bind (fun (p, _) =>
      evalPure p "match_demo" [.scalar 1] avEmptyMem 20) = some (.scalar 20) ∧
    (oraclePipeline srcMatch).bind (fun (p, _) =>
      evalPure p "match_demo" [.scalar 9] avEmptyMem 20) = some (.scalar 30) := by
  rw [parse_srcMatch, Option.bind_some]
  dsimp only
  rw [evalPure_tableBytes_irrel _ (zeroBytes 4096) ByteArray.empty]
  exact ⟨by decide, by decide, by decide⟩

theorem witness_while :
    (oraclePipeline srcWhile).bind (fun (p, _) =>
      evalPure p "while_demo" [.scalar 5] avEmptyMem 40) =
    some (.scalar 10) := by
  rw [parse_srcWhile, Option.bind_some]
  dsimp only
  rw [evalPure_tableBytes_irrel _ (zeroBytes 4096) ByteArray.empty]
  decide

private def scratchIsoElab : CoreProg :=
  { fns := cpScratchIso.fns.map addSimpleExtraLocals, tableBytes := zeroBytes 4096 }

theorem witness_scratch_isolation (mem : Mem) (hwf : mem.WF) :
    ∃ m2 cov,
      evalStep scratchIsoElab "scratch_step" mem 20 = some (m2, cov, .voidVal) ∧
      m2.state = mem.state ∧
      stateHash m2 = stateHash mem ∧
      (byteList m2.scratch).take 4 = [99, 0, 0, 0] := by
  let slScr : SliceRef := ⟨.scratch, 0, 256, true⟩
  let slStore : SliceRef := ⟨.scratch, 0, 4, true⟩
  have hscr_len : (byteList mem.scratch).length = 256 := by
    simpa [getSeg, segSize] using hwf .scratch
  have hsc_inb : slStore.inBounds mem = true := by
    unfold SliceRef.inBounds; simp [slStore, getSeg, hscr_len]
  have hsb : storeBytes .step mem slStore (encodeScalar .i32 99)
      (List.filter (fun o => !(o == slScr)) [slScr]) =
      some (writeSegBytes mem slStore [99, 0, 0, 0]) := by
    unfold storeBytes storeBytesDisjoint
    have hdisj : (List.filter (fun o => !(o == slScr)) [slScr]) = [] := by decide
    have henc : byteList (encodeScalar .i32 99) = [99, 0, 0, 0] := by decide
    rw [henc]
    simp [slStore, hsc_inb, hdisj, canWrite, canAccess]
  have hfn_eq : lookupFn scratchIsoElab "scratch_step" =
      some { name := "scratch_step", kind := .step, isComptime := false, params := [],
             locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
             slices := [slScr], retTy := .void,
             body := .store slScr (.lit .i32 0) .i32 (.lit .i32 99) } := by
    have hcf : cfFlagFor 0 = "__comptime_flag0" := by decide
    simp [scratchIsoElab, cpScratchIso, addSimpleExtraLocals, comptimeForVars,
      comptimeDepth, hcf, lookupFn, slScr]
  refine ⟨writeSegBytes mem slStore [99, 0, 0, 0], covScratch, ?_, rfl, rfl, ?_⟩
  · unfold evalStep
    rw [hfn_eq]
    have h0 : evalExpr .step [slScr]
        (envInit { name := "scratch_step", kind := .step, isComptime := false, params := [],
                   locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
                   slices := [slScr], retTy := .void,
                   body := .store slScr (.lit .i32 0) .i32 (.lit .i32 99) } []) mem
        (.lit .i32 0) = some (.scalar 0, 0) := by
      simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
    have h99 : evalExpr .step [slScr]
        (envInit { name := "scratch_step", kind := .step, isComptime := false, params := [],
                   locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
                   slices := [slScr], retTy := .void,
                   body := .store slScr (.lit .i32 0) .i32 (.lit .i32 99) } []) mem
        (.lit .i32 99) = some (.scalar 99, 0) := by
      simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
    have hstmt : evalStmt scratchIsoElab 20 .step [slScr]
        (envInit { name := "scratch_step", kind := .step, isComptime := false, params := [],
                   locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
                   slices := [slScr], retTy := .void,
                   body := .store slScr (.lit .i32 0) .i32 (.lit .i32 99) } []) mem
        (.store slScr (.lit .i32 0) .i32 (.lit .i32 99)) =
        some (envInit { name := "scratch_step", kind := .step, isComptime := false, params := [],
                        locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
                        slices := [slScr], retTy := .void,
                        body := .store slScr (.lit .i32 0) .i32 (.lit .i32 99) } [],
              writeSegBytes mem slStore [99, 0, 0, 0], covScratch, .normal) := by
      rw [show (20 : Nat) = 19 + 1 from rfl]; unfold evalStmt; dsimp only
      rw [h0, h99]
      simp only [scalarOf, show BitVec.toNat (0 : BitVec 128) = 0 from rfl,
        show slScr.len = 256 from rfl, show slScr.off = 0 from rfl,
        Ty.sizeOf, Nat.zero_add, show 4 ≤ 256 by decide, ↓reduceIte,
        show { slScr with off := 0, len := 4 } = slStore from rfl, hsb]
      simp [slScr, slStore, BitVec.zero_or]
    dsimp only
    rw [hstmt]
  · simp [writeSegBytes, slStore, getSeg, setSeg, byteList_ofBytesList]

/-! ## 5. Top-level anti-vacuity theorems 2–7 -/

/-- Helper: compile any elaborated simple/concrete program whose metadata passes
    `checkProg`, `progSize ≤ 1000`, and `ExportNamesOk`. -/
private theorem compile_of_pipeline_ok (src : ByteArray) (p : CoreProg) (tb : ByteArray)
    (hp : oraclePipeline src = some (p, tb))
    (hchk : checkProg { fns := p.fns, tableBytes := ByteArray.empty } = true)
    (hsz : progSize { fns := p.fns, tableBytes := ByteArray.empty } ≤ 1000)
    (hnd : listNoDup (p.fns.map (fun f => sanitizeExportName f.name)) = true)
    (hnm : p.fns.all (fun f => !(sanitizeExportName f.name == "memory")) = true) :
    ∃ wasmBytes mod,
      compileSourceToWasm src = some wasmBytes ∧
      passesBinaryAudit wasmBytes = true ∧
      decodeAuditWasm wasmBytes = some mod ∧
      wellFormedAudit mod = true := by
  let p' : CoreProg := { p with tableBytes := tb }
  have hchk' : checkProg p' = true := by
    change checkProg { fns := p.fns, tableBytes := tb } = true
    rw [checkProg_tableBytes_irrel p.fns tb ByteArray.empty]
    exact hchk
  have hsz' : progSize p' ≤ MemoryLayout.defaultMicro.maxAstNodes := Nat.le_trans hsz (by decide)
  have hnd' : (p'.fns.map (fun f => sanitizeExportName f.name)).Nodup :=
    (listNoDup_iff_nodup _).mp hnd
  have hnm' : ∀ f ∈ p'.fns, sanitizeExportName f.name ≠ "memory" := fun f hf => by
    have h1 := List.all_eq_true.mp hnm f hf
    simp only [Bool.not_eq_true', beq_eq_false_iff_ne] at h1
    exact h1
  obtain ⟨hwf, hdec, hpa⟩ := compileDev_total_layout MemoryLayout.defaultMicro defaultMicro_valid false p' hsz' ⟨hnd', hnm'⟩
  have hcomp : compileSourceToWasm src = some (compileDevBytes p') := by
    unfold compileSourceToWasm
    rw [hp]
    simp only [Option.bind_some, p', hchk', decide_eq_true hsz', hnd, hnm, Bool.and_true, ↓reduceIte]
  exact ⟨compileDevBytes p', compileDev p', hcomp, hpa, hdec, hwf⟩

/-- Universal wire-format soundness for `compileSourceToWasm`: whenever
    `compileSourceToWasm src` succeeds with `some wasmBytes`, the emitted
    binary passes `passesBinaryAudit` and decodes via `decodeAuditWasm` to a
    `wellFormedAudit` module. -/
theorem compileSourceToWasm_valid_wire (src wasmBytes : ByteArray)
    (h : compileSourceToWasm src = some wasmBytes) :
    ∃ mod,
      passesBinaryAudit wasmBytes = true ∧
      decodeAuditWasm wasmBytes = some mod ∧
      wellFormedAudit mod = true := by
  unfold compileSourceToWasm at h
  cases hp : oraclePipeline src with
  | none => simp [hp] at h
  | some pair =>
      obtain ⟨prog, tableBytes⟩ := pair
      simp only [hp, Option.bind_some] at h
      let prog' : CoreProg := { prog with tableBytes := tableBytes }
      split at h
      · rename_i hcond
        simp only [Option.some.injEq] at h
        subst h
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcond
        have hsz : progSize prog' ≤ MemoryLayout.defaultMicro.maxAstNodes := hcond.1.1.2
        have hnd : (prog'.fns.map (fun f => sanitizeExportName f.name)).Nodup :=
          (listNoDup_iff_nodup _).mp hcond.1.2
        have hnm : ∀ f ∈ prog'.fns, sanitizeExportName f.name ≠ "memory" := fun f hf => by
          have h1 := List.all_eq_true.mp hcond.2 f hf
          simp only [Bool.not_eq_true', beq_eq_false_iff_ne] at h1
          exact h1
        obtain ⟨hwf, hdec, hpa⟩ := compileDev_total_layout MemoryLayout.defaultMicro defaultMicro_valid false prog' hsz ⟨hnd, hnm⟩
        exact ⟨compileDev prog', hpa, hdec, hwf⟩
      · simp at h

/-- **Anti-Vacuity Theorem 2 (`av_totality_and_wire_format`)**:
    Zero-hypothesis 9-program corpus totality + wire-format certificate:
    all 9 concrete `.Wrela` feature programs compile end-to-end from raw source
    `ByteArray`s to audited, structurally valid `.wasm` binaries that decode via
    `decodeAuditWasm` to `wellFormedAudit` modules. -/
theorem av_totality_and_wire_format :
    (∀ src ∈ [srcV128Sat, srcFix16Mul, srcMortonAttr, srcComptime,
              srcBakeLut4, srcMatch, srcWhile, srcScratchIso, srcLiveStep],
      ∃ wasmBytes mod,
        compileSourceToWasm src = some wasmBytes ∧
        passesBinaryAudit wasmBytes = true ∧
        decodeAuditWasm wasmBytes = some mod ∧
        wellFormedAudit mod = true) := by
  intro src hmem
  simp only [List.mem_cons, List.not_mem_nil, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact compile_of_pipeline_ok _ _ _ parse_srcV128Sat (by decide) (by decide) (by decide) (by decide)
  · exact compile_of_pipeline_ok _ _ _ parse_srcFix16Mul (by decide) (by decide) (by decide) (by decide)
  · exact compile_of_pipeline_ok _ _ _ parse_srcMortonAttr (by decide) (by decide) (by decide) (by decide)
  · exact compile_of_pipeline_ok _ _ _ parse_srcComptime (by decide) (by decide) (by decide) (by decide)
  · exact compile_of_pipeline_ok _ _ _ parse_srcBakeLut4 (by decide) (by decide) (by decide) (by decide)
  · exact compile_of_pipeline_ok _ _ _ parse_srcMatch (by decide) (by decide) (by decide) (by decide)
  · exact compile_of_pipeline_ok _ _ _ parse_srcWhile (by decide) (by decide) (by decide) (by decide)
  · exact compile_of_pipeline_ok _ _ _ parse_srcScratchIso (by decide) (by decide) (by decide) (by decide)
  · exact compile_of_pipeline_ok _ _ _ parse_srcLiveStep (by decide) (by decide) (by decide) (by decide)

/-- **Anti-Vacuity Theorem 3 (`av_termination_and_determinism`)**:
    For any `RuntimeProgOk` program and any pair of successful `evalStep` runs
    at arbitrary fuels `fuel1, fuel2`, the Core runs agree identically
    (`m1 = m2`, `c1 = c2`, `v1 = v2`, `stateHash m1 = stateHash m2`), AND the
    compiled Wasm module terminates on `wasmMemOf mem` within finite `wfuel`
    without trapping and matches both the return value and linear memory. -/
theorem av_termination_and_determinism (prog : CoreProg) (name : String)
    (mem : Mem) (fuel1 fuel2 : Nat)
    (m1 m2 : Mem) (c1 c2 : CovMask) (v1 v2 : Val)
    (hok : RuntimeProgOk prog) (hwf : mem.WF)
    (h1 : evalStep prog name mem fuel1 = some (m1, c1, v1))
    (h2 : evalStep prog name mem fuel2 = some (m2, c2, v2)) :
    m1 = m2 ∧ c1 = c2 ∧ v1 = v2 ∧ stateHash m1 = stateHash m2 ∧
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
      lookupFn prog name = some f ∧
      decodeAuditWasm (compileDevBytes prog) = some mod ∧
      evalWasmCallMem mod (sanitizeExportName name)
        (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
        (wasmMemOf mem) wfuel =
        some ([wasmValOfTy f.retTy v1], wasmMemOf m1) := by
  have hstep_mono : ∀ fa fb r, fa ≤ fb → evalStep prog name mem fa = some r →
      evalStep prog name mem fb = some r := by
    intro fa fb r hle ha
    unfold evalStep at ha ⊢
    cases hlu : lookupFn prog name with
    | none => simp [hlu] at ha
    | some f =>
        simp only [hlu] at ha ⊢
        cases hb : evalStmt prog fa f.kind f.slices (envInit f []) mem f.body with
        | none => simp [hb] at ha
        | some rb =>
            rw [(evalStmt_fuel_mono prog fa fb hle).1 _ _ _ _ _ _ hb]
            simpa [hb] using ha
  have heq : (m1, c1, v1) = (m2, c2, v2) := by
    rcases Nat.le_total fuel1 fuel2 with hle | hle
    · exact eval_deterministic (hstep_mono fuel1 fuel2 _ hle h1) h2
    · exact eval_deterministic h1 (hstep_mono fuel2 fuel1 _ hle h2)
  obtain ⟨rfl, rfl, rfl⟩ := heq
  obtain ⟨mod, f, wfuel, hlu, _, hdec, hcall, _, _⟩ :=
    compileDev_sound_step_mem prog name mem fuel1 m1 c1 v1 hok hwf h1
  exact ⟨rfl, rfl, rfl, rfl, mod, f, wfuel, hlu, hdec, hcall⟩

/-- **Anti-Vacuity Theorem 4a (`av_inhabitation_all_features`)**:
    Zero-hypothesis constructive Core-evaluation inhabitation witnesses across
    `.Wrela` features: `v128` saturation, `fix16` Q8.8 multiply, `@morton`
    attribute acceptance, `@comptime`, `bake_lut4`, `match`, `while`, and
    Core `scratch` isolation. (Each snippet is also wire-format compiled in
    `av_totality_and_wire_format`; formal `evalWasmCallMem` execution witnesses
    are proved in `av_discrimination_witnesses`, `av_noninterference_observe_witness`,
    and `av_end_to_end_live_witness`.) -/
theorem av_inhabitation_all_features :
    ((oraclePipeline srcV128Sat).bind (fun (p, _) =>
        evalPure p "sat8_demo" [.scalar 100, .scalar 100] avEmptyMem 20) = some (.scalar 127)) ∧
    ((oraclePipeline srcFix16Mul).bind (fun (p, _) =>
        evalPure p "fix16_mul_demo" [.scalar 384, .scalar 512] avEmptyMem 20) = some (.scalar 768)) ∧
    ((oraclePipeline srcMortonAttr).bind (fun (p, _) =>
        evalPure p "morton_demo" [.scalar 5] avEmptyMem 20) = some (.scalar 1285)) ∧
    ((oraclePipeline srcComptime).bind (fun (p, _) =>
        evalPure p "use_ct" [.scalar 8] avEmptyMem 20) = some (.scalar 50)) ∧
    ((oraclePipeline srcBakeLut4).map (fun (_, tb) => (byteList tb).take 2) = some [33, 67]) ∧
    ((oraclePipeline srcMatch).bind (fun (p, _) =>
        evalPure p "match_demo" [.scalar 1] avEmptyMem 20) = some (.scalar 20)) ∧
    ((oraclePipeline srcWhile).bind (fun (p, _) =>
        evalPure p "while_demo" [.scalar 5] avEmptyMem 40) = some (.scalar 10)) ∧
    (∀ mem : Mem, mem.WF → ∃ m2 cov,
        evalStep scratchIsoElab "scratch_step" mem 20 = some (m2, cov, .voidVal) ∧
        m2.state = mem.state ∧ stateHash m2 = stateHash mem ∧
        (byteList m2.scratch).take 4 = [99, 0, 0, 0]) :=
  ⟨witness_v128_sat, witness_fix16_mul, witness_morton_attr, witness_comptime,
   witness_bake_lut4, witness_match.2.1, witness_while, witness_scratch_isolation⟩

-- Surface-syntax lock: banned tuning hints fail parsing (`oraclePipeline = none`).
set_option maxRecDepth 2048 in
private theorem parse_bad_unroll : oraclePipeline srcBadUnroll = none := by
  let toks : List Token := [.at, .ident "unroll", .at, .ident "pure", .ident "fn", .ident "f",
    .lparen, .rparen, .arrow, .ident "i32", .lbrace, .ident "return", .num 1, .semi, .rbrace]
  have hl : lex srcBadUnroll = some toks := by decide
  have hp : parse toks = none := parse_none_of_sym toks 6 (by decide) (fun f => by
    simp [toks, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr])
  simp [oraclePipeline, hl, hp]

set_option maxRecDepth 2048 in
private theorem parse_bad_slice : oraclePipeline srcBadSlice = none := by
  let toks : List Token := [.at, .ident "slice", .at, .ident "pure", .ident "fn", .ident "f",
    .lparen, .rparen, .arrow, .ident "i32", .lbrace, .ident "return", .num 1, .semi, .rbrace]
  have hl : lex srcBadSlice = some toks := by decide
  have hp : parse toks = none := parse_none_of_sym toks 6 (by decide) (fun f => by
    simp [toks, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr])
  simp [oraclePipeline, hl, hp]

set_option maxRecDepth 2048 in
private theorem parse_bad_bitslice : oraclePipeline srcBadBitslice = none := by
  let toks : List Token := [.at, .ident "bitslice", .at, .ident "pure", .ident "fn", .ident "f",
    .lparen, .rparen, .arrow, .ident "i32", .lbrace, .ident "return", .num 1, .semi, .rbrace]
  have hl : lex srcBadBitslice = some toks := by decide
  have hp : parse toks = none := parse_none_of_sym toks 6 (by decide) (fun f => by
    simp [toks, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr])
  simp [oraclePipeline, hl, hp]

set_option maxRecDepth 2048 in
private theorem parse_bad_incremental : oraclePipeline srcBadIncremental = none := by
  let toks : List Token := [.at, .ident "incremental", .at, .ident "pure", .ident "fn", .ident "f",
    .lparen, .rparen, .arrow, .ident "i32", .lbrace, .ident "return", .num 1, .semi, .rbrace]
  have hl : lex srcBadIncremental = some toks := by decide
  have hp : parse toks = none := parse_none_of_sym toks 6 (by decide) (fun f => by
    simp [toks, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr])
  simp [oraclePipeline, hl, hp]

set_option maxRecDepth 2048 in
private theorem parse_bad_fuse_ticks : oraclePipeline srcBadFuseTicks = none := by
  let toks : List Token := [.at, .ident "fuse_ticks", .at, .ident "pure", .ident "fn", .ident "f",
    .lparen, .rparen, .arrow, .ident "i32", .lbrace, .ident "return", .num 1, .semi, .rbrace]
  have hl : lex srcBadFuseTicks = some toks := by decide
  have hp : parse toks = none := parse_none_of_sym toks 6 (by decide) (fun f => by
    simp [toks, parseFnListF, parseFnF, parseAttrsF, allowedSurfaceAttr])
  simp [oraclePipeline, hl, hp]

/-- **Anti-Vacuity Theorem 4b (`av_surface_lock_rejects_hints`)**:
    Zero-hypothesis proof that all 5 banned manual tuning hints (`@unroll`,
    `@slice`, `@bitslice`, `@incremental`, `@fuse_ticks`) are rejected at
    parse time (`compileSourceToWasm = none`). -/
theorem av_surface_lock_rejects_hints :
    compileSourceToWasm srcBadUnroll = none ∧
    compileSourceToWasm srcBadSlice = none ∧
    compileSourceToWasm srcBadBitslice = none ∧
    compileSourceToWasm srcBadIncremental = none ∧
    compileSourceToWasm srcBadFuseTicks = none := by
  simp [compileSourceToWasm, parse_bad_unroll, parse_bad_slice, parse_bad_bitslice,
    parse_bad_incremental, parse_bad_fuse_ticks]

-- Symbolic live-step program used by Theorems 5 and 7.
private def liveStepFns : List CoreFn :=
  cpLiveStep.fns.map addSimpleExtraLocals

private def liveStepProg : CoreProg :=
  { fns := liveStepFns, tableBytes := zeroBytes 4096 }

private def inputBufOfU8 (b : UInt8) : ByteArray :=
  ofBytesList (b :: List.replicate 1023 0)

theorem runtimeProgOk_liveStepProg : RuntimeProgOk liveStepProg := by
  have hchk : checkProg { fns := liveStepFns, tableBytes := ByteArray.empty } = true := by decide
  have hsz : progSize { fns := liveStepFns, tableBytes := ByteArray.empty } ≤ MemoryLayout.defaultMicro.maxAstNodes := by decide
  refine ⟨hchk, hsz, by decide, ⟨by decide, ?_⟩, ?_⟩
  · intro f hf
    have h1 : liveStepFns.all (fun f => !(sanitizeExportName f.name == "memory")) = true := by decide
    have h2 := List.all_eq_true.mp h1 f hf
    simp only [Bool.not_eq_true', beq_eq_false_iff_ne] at h2
    exact h2
  · intro f hf
    have hlen : liveStepProg.fns.length = 1 := by decide
    obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp hf
    rw [hlen] at hidx
    have hi0 : idx = 0 := by omega
    subst hi0
    have hf0 : liveStepProg.fns[0]'(by omega) =
        { name := "step", kind := .step, isComptime := false, params := [],
          locals := [("x", .i32), ("y", .i32), ("__call_void", .void), ("__comptime_flag0", .i64)],
          slices := [⟨.input, 0, 1024, false⟩, ⟨.state, 0, 1024, true⟩, ⟨.output, 0, 1024, true⟩],
          retTy := .i32,
          body :=
            .seq (.assign "x" (.loadE .input (.lit .i32 0) .i32))
            (.seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13)))
            (.seq (.store ⟨.state, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
            (.seq (.store ⟨.output, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
                  (.returnStmt (.var "y"))))) } := by
      have hcf : cfFlagFor 0 = "__comptime_flag0" := by decide
      simp [liveStepProg, liveStepFns, cpLiveStep, addSimpleExtraLocals, comptimeForVars, comptimeDepth, hcf]
    rw [hf0]
    refine ⟨by decide, ?_, by decide, by decide, ?_⟩
    · intro p hp
      simp only [List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hp
      rcases hp with rfl | rfl | rfl | rfl <;> decide
    · change runtimeStmtOk liveStepProg _ _ false _ = true
      have hrt : runtimeStmtOk { fns := liveStepFns, tableBytes := ByteArray.empty }
          [("x", .i32), ("y", .i32), ("__call_void", .void), ("__comptime_flag0", .i64)] .i32 false
          (.seq (.assign "x" (.loadE .input (.lit .i32 0) .i32))
            (.seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13)))
            (.seq (.store ⟨.state, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
            (.seq (.store ⟨.output, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
                  (.returnStmt (.var "y")))))) = true := by decide
      exact hrt

/-- Exact symbolic evaluation of `liveStepProg` on `inputBufOfU8 k` for any
    `k` with `k.toNat + 13 < 256` (zero kernel unrolling of 1024-byte arrays). -/
theorem evalStep_liveStep (k : UInt8) (hk : k.toNat + 13 < 256) :
    let initMem := memOfRawBytes (zeroBytes 1024) (inputBufOfU8 k) (zeroBytes 4096)
    let resByte := UInt8.ofNat (k.toNat + 13)
    ∃ m2 cov,
      evalStep liveStepProg "step" initMem 30 =
        some (m2, cov, .scalar (BitVec.ofNat 128 (k.toNat + 13))) ∧
      m2.state = ofBytesList (resByte :: List.replicate 1023 0) ∧
      m2.output = ofBytesList (resByte :: List.replicate 1023 0) := by
  intro initMem resByte
  let slIn : SliceRef := ⟨.input, 0, 1024, false⟩
  let slSt : SliceRef := ⟨.state, 0, 1024, true⟩
  let slOut : SliceRef := ⟨.output, 0, 1024, true⟩
  let slIn4 : SliceRef := ⟨.input, 0, 4, false⟩
  let slSt4 : SliceRef := ⟨.state, 0, 4, true⟩
  let slOut4 : SliceRef := ⟨.output, 0, 4, true⟩
  have hfn : lookupFn liveStepProg "step" =
      some { name := "step", kind := .step, isComptime := false, params := [],
             locals := [("x", .i32), ("y", .i32), ("__call_void", .void), ("__comptime_flag0", .i64)],
             slices := [slIn, slSt, slOut], retTy := .i32,
             body :=
               .seq (.assign "x" (.loadE .input (.lit .i32 0) .i32))
               (.seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13)))
               (.seq (.store slSt (.lit .i32 0) .i32 (.var "y"))
               (.seq (.store slOut (.lit .i32 0) .i32 (.var "y"))
                     (.returnStmt (.var "y"))))) } := by
    have hcf : cfFlagFor 0 = "__comptime_flag0" := by decide
    simp [liveStepProg, liveStepFns, cpLiveStep, addSimpleExtraLocals, comptimeForVars,
      comptimeDepth, hcf, lookupFn, slIn, slSt, slOut]
  have hload : loadBytes .step initMem slIn4 [slIn, slSt, slOut] =
      some (ofBytesList [k, 0, 0, 0]) := by
    unfold loadBytes
    have hc : canRead .step .input = true := rfl
    have hinb : SliceRef.inBounds initMem slIn4 = true := by
      unfold SliceRef.inBounds
      simp only [slIn4, initMem, memOfRawBytes, getSeg, inputBufOfU8, byteList_ofBytesList,
        List.length_cons, List.length_replicate]; decide
    have hcont : [slIn, slSt, slOut].any (fun a => a.containsSlice slIn4) = true := by decide
    simp only [hinb, Bool.and_true]
    have htake : (k :: List.replicate 1023 (0 : UInt8)).take 4 = [k, 0, 0, 0] := by
      rw [show (1023 : Nat) = 1020 + 3 from rfl,
        List.replicate_succ, List.replicate_succ, List.replicate_succ]; rfl
    change (if canRead .step .input && true && [slIn, slSt, slOut].any (fun a => a.containsSlice slIn4) then
      some (ofBytesList (((byteList (inputBufOfU8 k)).drop 0).take 4)) else none) = _
    rw [hc, hcont]
    simp only [Bool.and_true, ↓reduceIte]
    rw [show byteList (inputBufOfU8 k) = k :: List.replicate 1023 0 from byteList_ofBytesList _,
      List.drop_zero, htake]
  have hdec : decodeScalar .i32 (ofBytesList [k, 0, 0, 0]) = BitVec.ofNat 128 k.toNat := by
    unfold decodeScalar Val.maskToWidth decodeLE
    simp only [Ty.sizeOf, byteList_ofBytesList, List.take_succ_cons,
      List.take_zero, List.map_cons, List.map_nil, UInt8.toNat_zero]
    have h000 : decodeLE [0, 0, 0] = 0 := rfl
    rw [h000]
    have hklt : k.toNat < 256 := k.toNat_lt
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_ofNat, Nat.mul_zero, Nat.add_zero]
    rw [Nat.mod_eq_of_lt (by omega : k.toNat < 2 ^ 128),
      Nat.mod_eq_of_lt (by omega : k.toNat < 2 ^ (4 * 8)),
      Nat.mod_eq_of_lt (by omega : k.toNat < 2 ^ 128)]
  have hadd : evalBinop .i32 .add (BitVec.ofNat 128 k.toNat) (BitVec.ofNat 128 13) =
      (BitVec.ofNat 128 (k.toNat + 13), 0) := by
    have hklt : k.toNat < 256 := k.toNat_lt
    have hmask : (Val.maskToWidth 32 (BitVec.ofNat 128 k.toNat)).toNat = k.toNat := by
      unfold Val.maskToWidth
      simp only [BitVec.toNat_ofNat, Nat.mod_eq_of_lt (by omega : k.toNat < 2 ^ 128),
        Nat.mod_eq_of_lt (by omega : k.toNat < 2 ^ 32)]
    have hka : Val.toIntOf .i32 (BitVec.ofNat 128 k.toNat) = (k.toNat : Int) := by
      unfold Val.toIntOf Val.toSigned
      have hlt31 : k.toNat < 2 ^ (32 - 1) := by omega
      simp only [Ty.scalarWidth, Ty.isSigned, show (32 : Nat) ≠ 0 by decide, hmask, hlt31, ↓reduceIte]
    have hkb : Val.toIntOf .i32 (BitVec.ofNat 128 13) = (13 : Int) := by decide
    have hcp : clampPack 32 true ((k.toNat : Int) + 13) = BitVec.ofNat 32 (k.toNat + 13) := by
      unfold clampPack
      have hmin : min (2 ^ (32 - 1) - 1 : Int) ((k.toNat : Int) + 13) = (k.toNat : Int) + 13 := by omega
      have hmax : max (-(2 ^ (32 - 1) : Int)) ((k.toNat : Int) + 13) = (k.toNat : Int) + 13 := by omega
      simp only [show (32 : Nat) ≠ 0 by decide, ↓reduceIte]
      rw [hmin, hmax]
      apply BitVec.eq_of_toNat_eq
      simp only [BitVec.toNat_ofInt, BitVec.toNat_ofNat]
      have : (((k.toNat : Int) + 13) % (2 ^ 32 : Int)).toNat = (k.toNat + 13) % 2 ^ 32 := by omega
      exact this
    have hsat : satAdd .i32 (BitVec.ofNat 128 k.toNat) (BitVec.ofNat 128 13) =
        BitVec.ofNat 128 (k.toNat + 13) := by
      unfold satAdd
      simp only [Ty.scalarWidth, Ty.isScalar, Ty.isSigned, Bool.not_true, Bool.false_eq_true,
        show (32 : Nat) ≠ 0 by decide, ↓reduceIte, hka, hkb, hcp, BitVec.toNat_ofNat,
        Nat.mod_eq_of_lt (by omega : k.toNat + 13 < 2 ^ 32)]
    unfold evalBinop
    rw [hsat]
    simp [Ty.scalarWidth, Ty.fracBits]
  have henc : byteList (encodeScalar .i32 (BitVec.ofNat 128 (k.toNat + 13))) = [resByte, 0, 0, 0] := by
    unfold encodeScalar encodeLE
    simp only [Ty.sizeOf, byteList_ofBytesList, List.map_cons, BitVec.toNat_ofNat,
      Nat.mod_eq_of_lt (by omega : k.toNat + 13 < 2 ^ 128), Nat.div_eq_of_lt hk]
    have hmod : (k.toNat + 13) % 256 = k.toNat + 13 := Nat.mod_eq_of_lt hk
    simp only [resByte, hmod]
    rfl
  let m1 := writeSegBytes initMem slSt4 [resByte, 0, 0, 0]
  let m2 := writeSegBytes m1 slOut4 [resByte, 0, 0, 0]
  have hst1 : storeBytes .step initMem slSt4 (encodeScalar .i32 (BitVec.ofNat 128 (k.toNat + 13)))
      ([slIn, slSt, slOut].filter (fun o => !(o == slSt))) = some m1 := by
    unfold storeBytes storeBytesDisjoint
    have hinb : SliceRef.inBounds initMem slSt4 = true := by
      unfold SliceRef.inBounds
      simp only [slSt4, initMem, memOfRawBytes, getSeg, zeroBytes, byteList_ofBytesList,
        List.length_replicate]; decide
    have hdisj : ([slIn, slSt, slOut].filter (fun o => !(o == slSt))).all
        (SliceRef.slicesDisjoint slSt4) = true := by decide
    rw [henc]
    simp only [slSt4, canWrite, canAccess, hinb, hdisj, List.length_cons, List.length_nil,
      beq_self_eq_true, Bool.and_true, ↓reduceIte, m1]
  have hst2 : storeBytes .step m1 slOut4 (encodeScalar .i32 (BitVec.ofNat 128 (k.toNat + 13)))
      ([slIn, slSt, slOut].filter (fun o => !(o == slOut))) = some m2 := by
    unfold storeBytes storeBytesDisjoint
    have hinb : SliceRef.inBounds m1 slOut4 = true := by
      unfold SliceRef.inBounds
      change decide (0 + 4 ≤ (byteList (zeroBytes (segSize .output))).length) = true
      simp only [zeroBytes, segSize, byteList_ofBytesList, List.length_replicate]; decide
    have hdisj : ([slIn, slSt, slOut].filter (fun o => !(o == slOut))).all
        (SliceRef.slicesDisjoint slOut4) = true := by decide
    rw [henc]
    simp only [slOut4, canWrite, canAccess, hinb, hdisj, List.length_cons, List.length_nil,
      beq_self_eq_true, Bool.and_true, ↓reduceIte, m2]
  have hm2_st : m2.state = ofBytesList (resByte :: List.replicate 1023 0) := by
    have hdrop : (List.replicate 1024 (0 : UInt8)).drop 4 = List.replicate 1020 0 := by
      simp only [List.drop_replicate]
    have hrep : ([resByte, 0, 0, 0] ++ List.replicate 1020 (0 : UInt8)) =
        resByte :: List.replicate 1023 (0 : UInt8) := by
      rw [show (1023 : Nat) = 1020 + 3 from rfl,
        List.replicate_succ, List.replicate_succ, List.replicate_succ]; rfl
    change ofBytesList ((byteList (zeroBytes 1024)).take 0 ++ [resByte, 0, 0, 0] ++
      (byteList (zeroBytes 1024)).drop (0 + 4)) = _
    rw [show byteList (zeroBytes 1024) = List.replicate 1024 0 from byteList_ofBytesList _,
      List.take_zero, List.nil_append, Nat.zero_add, hdrop, hrep]
  have hm2_out : m2.output = ofBytesList (resByte :: List.replicate 1023 0) := by
    have hdrop : (List.replicate 1024 (0 : UInt8)).drop 4 = List.replicate 1020 0 := by
      simp only [List.drop_replicate]
    have hrep : ([resByte, 0, 0, 0] ++ List.replicate 1020 (0 : UInt8)) =
        resByte :: List.replicate 1023 (0 : UInt8) := by
      rw [show (1023 : Nat) = 1020 + 3 from rfl,
        List.replicate_succ, List.replicate_succ, List.replicate_succ]; rfl
    change ofBytesList ((byteList (zeroBytes (segSize .output))).take 0 ++ [resByte, 0, 0, 0] ++
      (byteList (zeroBytes (segSize .output))).drop (0 + 4)) = _
    rw [show byteList (zeroBytes (segSize .output)) = List.replicate 1024 0 from byteList_ofBytesList _,
      List.take_zero, List.nil_append, Nat.zero_add, hdrop, hrep]
  refine ⟨m2, 0, ?_, hm2_st, hm2_out⟩
  unfold evalStep
  rw [hfn]
  let env0 : Env := [("x", .scalar 0), ("y", .scalar 0), ("__call_void", .voidVal), ("__comptime_flag0", .scalar 0)]
  let env1 : Env := envSet env0 "x" (.scalar (BitVec.ofNat 128 k.toNat))
  let env2 : Env := envSet env1 "y" (.scalar (BitVec.ofNat 128 (k.toNat + 13)))
  have henv1x : envLookup env1 "x" = some (.scalar (BitVec.ofNat 128 k.toNat)) := by
    simp [env1, env0, envSet, envLookup]
  have henv2y : envLookup env2 "y" = some (.scalar (BitVec.ofNat 128 (k.toNat + 13))) := by
    simp [env2, env1, env0, envSet, envLookup]
  have h0 : Val.maskToWidth Ty.i32.scalarWidth 0 = BitVec.ofNat 128 0 := by decide
  have h13 : Val.maskToWidth Ty.i32.scalarWidth 13 = BitVec.ofNat 128 13 := by decide
  have he_lit0 : ∀ e m, evalExpr .step [slIn, slSt, slOut] e m (.lit .i32 0) =
      some (.scalar (BitVec.ofNat 128 0), 0) := fun _ _ => by
    simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
  have he_lit13 : evalExpr .step [slIn, slSt, slOut] env1 initMem (.lit .i32 13) =
      some (.scalar (BitVec.ofNat 128 13), 0) := by
    simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
  have he_varx : evalExpr .step [slIn, slSt, slOut] env1 initMem (.var "x") =
      some (.scalar (BitVec.ofNat 128 k.toNat), 0) := by simp [evalExpr, henv1x]
  have he_vary : ∀ m, evalExpr .step [slIn, slSt, slOut] env2 m (.var "y") =
      some (.scalar (BitVec.ofNat 128 (k.toNat + 13)), 0) := fun _ => by simp [evalExpr, henv2y]
  have he_load : evalExpr .step [slIn, slSt, slOut] env0 initMem (.loadE .input (.lit .i32 0) .i32) =
      some (.scalar (BitVec.ofNat 128 k.toNat), 0) := by
    unfold evalExpr
    rw [he_lit0]
    simp only [scalarOf, Option.bind_some, BitVec.toNat_ofNat, Nat.zero_mod,
      Ty.sizeOf, show (⟨Segment.input, 0, 4, false⟩ : SliceRef) = slIn4 from rfl,
      show ([slIn, slSt, slOut].any (fun s => s.containsSlice slIn4)) = true by decide,
      ↓reduceIte, hload, hdec]
  have hs1 : evalStmt liveStepProg 29 .step [slIn, slSt, slOut] env0 initMem
      (.assign "x" (.loadE .input (.lit .i32 0) .i32)) = some (env1, initMem, 0, .normal) := by
    rw [show (29 : Nat) = 28 + 1 from rfl]; unfold evalStmt; dsimp only; rw [he_load]
  have he_add : evalExpr .step [slIn, slSt, slOut] env1 initMem
      (.binop .i32 .add (.var "x") (.lit .i32 13)) =
      some (.scalar (BitVec.ofNat 128 (k.toNat + 13)), 0) := by
    unfold evalExpr
    rw [he_varx, he_lit13]
    simp only [scalarOf, hadd]; rfl
  have hs2 : evalStmt liveStepProg 28 .step [slIn, slSt, slOut] env1 initMem
      (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13))) = some (env2, initMem, 0, .normal) := by
    rw [show (28 : Nat) = 27 + 1 from rfl]; unfold evalStmt; dsimp only; rw [he_add]
  have hs3 : evalStmt liveStepProg 27 .step [slIn, slSt, slOut] env2 initMem
      (.store slSt (.lit .i32 0) .i32 (.var "y")) = some (env2, m1, 0, .normal) := by
    rw [show (27 : Nat) = 26 + 1 from rfl]; unfold evalStmt; dsimp only
    rw [he_lit0, he_vary]
    dsimp only [scalarOf]
    rw [ite_eq_left (show (BitVec.ofNat 128 0).toNat + Ty.i32.sizeOf ≤ slSt.len by decide)]
    have hst1' : storeBytes .step initMem
        { slSt with off := slSt.off + (BitVec.ofNat 128 0).toNat, len := Ty.i32.sizeOf }
        (encodeScalar .i32 (BitVec.ofNat 128 (k.toNat + 13)))
        ([slIn, slSt, slOut].filter (fun o => !(o == slSt))) = some m1 := hst1
    rw [hst1']
    simp [slSt]
  have hs4 : evalStmt liveStepProg 26 .step [slIn, slSt, slOut] env2 m1
      (.store slOut (.lit .i32 0) .i32 (.var "y")) = some (env2, m2, 0, .normal) := by
    rw [show (26 : Nat) = 25 + 1 from rfl]; unfold evalStmt; dsimp only
    rw [he_lit0, he_vary]
    dsimp only [scalarOf]
    rw [ite_eq_left (show (BitVec.ofNat 128 0).toNat + Ty.i32.sizeOf ≤ slOut.len by decide)]
    have hst2' : storeBytes .step m1
        { slOut with off := slOut.off + (BitVec.ofNat 128 0).toNat, len := Ty.i32.sizeOf }
        (encodeScalar .i32 (BitVec.ofNat 128 (k.toNat + 13)))
        ([slIn, slSt, slOut].filter (fun o => !(o == slOut))) = some m2 := hst2
    rw [hst2']
    simp [slOut]
  have hs5 : evalStmt liveStepProg 26 .step [slIn, slSt, slOut] env2 m2
      (.returnStmt (.var "y")) = some (env2, m2, 0, .returnF (.scalar (BitVec.ofNat 128 (k.toNat + 13)))) := by
    rw [show (26 : Nat) = 25 + 1 from rfl]; unfold evalStmt; dsimp only; rw [he_vary]
  have hinit : envInit
      { name := "step", kind := .step, isComptime := false, params := [],
        locals := [("x", .i32), ("y", .i32), ("__call_void", .void), ("__comptime_flag0", .i64)],
        slices := [slIn, slSt, slOut], retTy := .i32,
        body :=
          .seq (.assign "x" (.loadE .input (.lit .i32 0) .i32))
          (.seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13)))
          (.seq (.store slSt (.lit .i32 0) .i32 (.var "y"))
          (.seq (.store slOut (.lit .i32 0) .i32 (.var "y"))
                (.returnStmt (.var "y"))))) } [] = env0 := by
    simp [envInit, envOfParams, zeroValOfTy, Val.ofTy, Ty.scalarWidth, Val.maskToWidth, env0]
  dsimp only
  rw [hinit]
  have hseq4 : evalStmt liveStepProg 27 .step [slIn, slSt, slOut] env2 m1
      (.seq (.store slOut (.lit .i32 0) .i32 (.var "y")) (.returnStmt (.var "y"))) =
      some (env2, m2, 0, .returnF (.scalar (BitVec.ofNat 128 (k.toNat + 13)))) := by
    rw [show (27 : Nat) = 26 + 1 from rfl]; unfold evalStmt; dsimp only; rw [hs4]; dsimp only; rw [hs5]; rfl
  have hseq3 : evalStmt liveStepProg 28 .step [slIn, slSt, slOut] env2 initMem
      (.seq (.store slSt (.lit .i32 0) .i32 (.var "y"))
        (.seq (.store slOut (.lit .i32 0) .i32 (.var "y")) (.returnStmt (.var "y")))) =
      some (env2, m2, 0, .returnF (.scalar (BitVec.ofNat 128 (k.toNat + 13)))) := by
    rw [show (28 : Nat) = 27 + 1 from rfl]; unfold evalStmt; dsimp only; rw [hs3]; dsimp only; rw [hseq4]; rfl
  have hseq2 : evalStmt liveStepProg 29 .step [slIn, slSt, slOut] env1 initMem
      (.seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13)))
        (.seq (.store slSt (.lit .i32 0) .i32 (.var "y"))
          (.seq (.store slOut (.lit .i32 0) .i32 (.var "y")) (.returnStmt (.var "y"))))) =
      some (env2, m2, 0, .returnF (.scalar (BitVec.ofNat 128 (k.toNat + 13)))) := by
    rw [show (29 : Nat) = 28 + 1 from rfl]; unfold evalStmt; dsimp only; rw [hs2]; dsimp only; rw [hseq3]; rfl
  have hseq1 : evalStmt liveStepProg 30 .step [slIn, slSt, slOut] env0 initMem
      (.seq (.assign "x" (.loadE .input (.lit .i32 0) .i32))
        (.seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13)))
          (.seq (.store slSt (.lit .i32 0) .i32 (.var "y"))
            (.seq (.store slOut (.lit .i32 0) .i32 (.var "y")) (.returnStmt (.var "y")))))) =
      some (env2, m2, 0, .returnF (.scalar (BitVec.ofNat 128 (k.toNat + 13)))) := by
    rw [show (30 : Nat) = 29 + 1 from rfl]; unfold evalStmt; dsimp only; rw [hs1]; dsimp only; rw [hseq2]; rfl
  rw [hseq1]

/-- **Anti-Vacuity Theorem 5 (`av_discrimination_witnesses`)**:
    Zero-hypothesis discrimination witnesses proving distinct raw inputs produce
    distinct raw output `ByteArray`s, distinct `stateHashBytes` values, AND
    distinct compiled Wasm linear-memory outputs (ruling out any constant/trivial
    compiler or vacuous `stateHash`). -/
theorem av_discrimination_witnesses :
    ∃ (wasmBytes : ByteArray) (mod : AuditModule)
      (wfuel1 wfuel2 : Nat) (wmem1 wmem2 : List UInt8),
      compileSourceToWasm srcLiveStep = some wasmBytes ∧
      decodeAuditWasm wasmBytes = some mod ∧
      evalWasmCallMem mod "step" []
        (wasmMemOf (memOfRawBytes (zeroBytes 1024) (inputBufOfU8 1) (zeroBytes 4096))) wfuel1 =
        some ([WVal.i32 14], wmem1) ∧
      evalWasmCallMem mod "step" []
        (wasmMemOf (memOfRawBytes (zeroBytes 1024) (inputBufOfU8 2) (zeroBytes 4096))) wfuel2 =
        some ([WVal.i32 15], wmem2) ∧
      wasmOutputBytes wmem1 ≠ wasmOutputBytes wmem2 ∧
      stateHashBytes (wasmStateBytes wmem1) ≠ stateHashBytes (wasmStateBytes wmem2) := by
  have hsLen : (byteList (zeroBytes 1024)).length = 1024 := by
    simp only [zeroBytes, byteList_ofBytesList, List.length_replicate]
  have hiLen1 : (byteList (inputBufOfU8 1)).length = 1024 := by
    simp only [inputBufOfU8, byteList_ofBytesList, List.length_cons, List.length_replicate]
  have hiLen2 : (byteList (inputBufOfU8 2)).length = 1024 := by
    simp only [inputBufOfU8, byteList_ofBytesList, List.length_cons, List.length_replicate]
  obtain ⟨m1, c1, hev1, hst1, hout1⟩ := evalStep_liveStep 1 (by decide)
  obtain ⟨m2, c2, hev2, hst2, hout2⟩ := evalStep_liveStep 2 (by decide)
  obtain ⟨wb1, mod1, f1, wf1, wm1, hcomp1, _, _, hdec1, hlu1, hcall1, hws1, hwo1, hwh1⟩ :=
    compile_end_to_end srcLiveStep (zeroBytes 1024) (inputBufOfU8 1) "step" 30
      liveStepProg (zeroBytes 4096) m1 c1 (.scalar (BitVec.ofNat 128 14))
      hsLen hiLen1 parse_srcLiveStep runtimeProgOk_liveStepProg hev1
  obtain ⟨wb2, mod2, f2, wf2, wm2, hcomp2, _, _, hdec2, hlu2, hcall2, hws2, hwo2, hwh2⟩ :=
    compile_end_to_end srcLiveStep (zeroBytes 1024) (inputBufOfU8 2) "step" 30
      liveStepProg (zeroBytes 4096) m2 c2 (.scalar (BitVec.ofNat 128 15))
      hsLen hiLen2 parse_srcLiveStep runtimeProgOk_liveStepProg hev2
  have hwb : wb2 = wb1 := Option.some.inj (hcomp2.symm.trans hcomp1)
  rw [hwb] at hdec2
  have hmod : mod2 = mod1 := Option.some.inj (hdec2.symm.trans hdec1)
  rw [hmod] at hcall2
  let expectedStepFn : CoreFn :=
    { name := "step", kind := .step, isComptime := false, params := [],
      locals := [("x", .i32), ("y", .i32), ("__call_void", .void), ("__comptime_flag0", .i64)],
      slices := [⟨.input, 0, 1024, false⟩, ⟨.state, 0, 1024, true⟩, ⟨.output, 0, 1024, true⟩],
      retTy := .i32,
      body :=
        .seq (.assign "x" (.loadE .input (.lit .i32 0) .i32))
        (.seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13)))
        (.seq (.store ⟨.state, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
        (.seq (.store ⟨.output, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
              (.returnStmt (.var "y"))))) }
  have hf_eq : f1 = expectedStepFn := by
    have hl : lookupFn liveStepProg "step" = some expectedStepFn := by
      have hcf : cfFlagFor 0 = "__comptime_flag0" := by decide
      simp [expectedStepFn, liveStepProg, liveStepFns, cpLiveStep, addSimpleExtraLocals,
        comptimeForVars, comptimeDepth, hcf, lookupFn]
    exact Option.some.inj (hlu1.symm.trans hl)
  have hf2_eq : f2 = f1 := Option.some.inj (hlu2.symm.trans hlu1)
  subst hf2_eq
  rw [hf_eq] at hcall1 hcall2
  have hne_out : wasmOutputBytes wm1 ≠ wasmOutputBytes wm2 := by
    rw [hwo1, hwo2, hout1, hout2]
    intro h
    have hb := congrArg (fun bs => (byteList bs).head?) h
    simp only [byteList_ofBytesList, List.head?_cons, Option.some.injEq] at hb
    exact absurd hb (by decide)
  have hne_hash : stateHashBytes (wasmStateBytes wm1) ≠ stateHashBytes (wasmStateBytes wm2) := by
    rw [hws1, hws2, hst1, hst2]
    exact stateHashBytes_head_ne (UInt8.ofNat 14) (UInt8.ofNat 15)
      (List.replicate 1023 0) (by decide)
  have hv14 : wasmValOfTy .i32 (.scalar (BitVec.ofNat 128 14)) = WVal.i32 14 := by decide
  have hv15 : wasmValOfTy .i32 (.scalar (BitVec.ofNat 128 15)) = WVal.i32 15 := by decide
  have hsan : sanitizeExportName "step" = "step" := by decide
  dsimp only [expectedStepFn] at hcall1 hcall2
  simp only [List.map_nil, hv14, hv15, hsan] at hcall1 hcall2
  exact ⟨wb1, mod1, wf1, wf2, wm1, wm2, hcomp1, hdec1, hcall1, hcall2, hne_out, hne_hash⟩

/-- **Anti-Vacuity Theorem 6 (`av_noninterference_raw`)**:
    Raw-`ByteArray` non-interference in compiled Wasm linear memory:
    1. Any `RuntimeProgOk` function of ANY kind leaves `table` and `input`
       raw bytes completely unchanged in compiled Wasm linear memory.
    2. Any `@pure`, `@observe`, or `@evalFn` function (`canWrite f.kind .state = false`)
       leaves raw `state` bytes and `stateHashBytes` completely unchanged in
       compiled Wasm linear memory.
    (See `av_noninterference_observe_witness` for a zero-hypothesis Wasm witness
    on `@observe fn obs_out()`, and `witness_scratch_isolation` in
    `av_inhabitation_all_features` for a Core-semantics scratch-isolation witness.) -/
theorem av_noninterference_raw (prog : CoreProg) (name : String)
    (stateBs inputBs tableBs : ByteArray) (fuel : Nat)
    (m2 : Mem) (cov : CovMask) (v : Val)
    (hsLen : (byteList stateBs).length = 1024)
    (hiLen : (byteList inputBs).length = 1024)
    (hok : RuntimeProgOk prog)
    (heval : evalStep prog name (memOfRawBytes stateBs inputBs tableBs) fuel = some (m2, cov, v)) :
    ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat) (wmem : List UInt8),
      lookupFn prog name = some f ∧
      decodeAuditWasm (compileDevBytes prog) = some mod ∧
      evalWasmCallMem mod (sanitizeExportName name)
        (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
        (wasmMemOf (memOfRawBytes stateBs inputBs tableBs)) wfuel =
        some ([wasmValOfTy f.retTy v], wmem) ∧
      wasmTableBytes wmem = paddedTable tableBs ∧
      wasmInputBytes wmem = inputBs ∧
      (canWrite f.kind .state = false →
        wasmStateBytes wmem = stateBs ∧
        stateHashBytes (wasmStateBytes wmem) = stateHashBytes stateBs) := by
  have hwf0 := memOfRawBytes_WF stateBs inputBs tableBs hsLen hiLen
  obtain ⟨hwf2, htbl, hinp⟩ := evalStep_preserves hwf0 heval
  obtain ⟨mod, f, wfuel, hlu, _, hdec, hcall, _, _⟩ :=
    compileDev_sound_step_mem prog name (memOfRawBytes stateBs inputBs tableBs)
      fuel m2 cov v hok hwf0 heval
  refine ⟨mod, f, wfuel, wasmMemOf m2, hlu, hdec, hcall, ?_, ?_, ?_⟩
  · rw [wasmTableBytes_wasmMemOf m2 hwf2]
    simpa [getSeg, memOfRawBytes] using htbl
  · rw [wasmInputBytes_wasmMemOf m2 hwf2]
    simpa [getSeg, memOfRawBytes] using hinp
  · intro hnw
    unfold evalStep at heval
    rw [hlu] at heval
    cases hb : evalStmt prog fuel f.kind f.slices (envInit f [])
        (memOfRawBytes stateBs inputBs tableBs) f.body with
    | none => simp [hb] at heval
    | some rb =>
        obtain ⟨e', m', c', fl'⟩ := rb
        have hmem : f ∈ prog.fns := List.mem_of_find?_eq_some hlu
        have hcc := (checkProg_body hok.1 hmem).2
        have hst := (evalStmt_preserves_unwritable prog hok.1 fuel).1
          f.kind f.slices f.slices (f.params ++ f.locals) f.retTy
          (f.isComptime || decide (f.kind = .init))
          (envInit f []) (memOfRawBytes stateBs inputBs tableBs) f.body
          (e', m', c', fl') hcc hb .state hnw
        cases fl' with
        | breakF => simp [hb] at heval
        | normal | returnF _ =>
            simp only [hb, Option.some.injEq, Prod.mk.injEq] at heval
            obtain ⟨rfl, _, _⟩ := heval
            have hst' : m'.state = stateBs := by simpa [getSeg, memOfRawBytes] using hst
            rw [wasmStateBytes_wasmMemOf m' hwf2, hst']
            exact ⟨rfl, rfl⟩

/-- **Anti-Vacuity Theorem 7 (`av_end_to_end_live_witness`)**:
    Zero-hypothesis end-to-end live witness: raw `.Wrela` source `srcLiveStep`
    compiles via `compileSourceToWasm` to an audited, well-formed `.wasm` binary
    which, when executed via `evalWasmCallMem` on raw linear memory with
    `input[0] = 29`, terminates without trapping, returns `WVal.i32 42`,
    writes byte `42` into both `state[0]` and `output[0]` (non-zero, distinct
    from the zeroed initial state), and produces a `stateHashBytes` strictly
    distinct from the initial zero-state hash. -/
theorem av_end_to_end_live_witness :
    ∃ (wasmBytes : ByteArray) (mod : AuditModule) (wfuel : Nat) (wmem : List UInt8),
      compileSourceToWasm srcLiveStep = some wasmBytes ∧
      passesBinaryAudit wasmBytes = true ∧
      wellFormedAudit mod = true ∧
      decodeAuditWasm wasmBytes = some mod ∧
      evalWasmCallMem mod "step" []
        (wasmMemOf (memOfRawBytes (zeroBytes 1024) (inputBufOfU8 29) (zeroBytes 4096))) wfuel =
        some ([WVal.i32 42], wmem) ∧
      (byteList (wasmStateBytes wmem)).head? = some 42 ∧
      (byteList (wasmOutputBytes wmem)).head? = some 42 ∧
      stateHashBytes (wasmStateBytes wmem) ≠ stateHashBytes (zeroBytes 1024) := by
  have hsLen : (byteList (zeroBytes 1024)).length = 1024 := by
    simp only [zeroBytes, byteList_ofBytesList, List.length_replicate]
  have hiLen : (byteList (inputBufOfU8 29)).length = 1024 := by
    simp only [inputBufOfU8, byteList_ofBytesList, List.length_cons, List.length_replicate]
  obtain ⟨m2, cov, hev, hst, hout⟩ := evalStep_liveStep 29 (by decide)
  obtain ⟨wb, mod, f, wfuel, wmem, hcomp, hpa, hwfMod, hdec, hlu, hcall, hws, hwo, _⟩ :=
    compile_end_to_end srcLiveStep (zeroBytes 1024) (inputBufOfU8 29) "step" 30
      liveStepProg (zeroBytes 4096) m2 cov (.scalar (BitVec.ofNat 128 42))
      hsLen hiLen parse_srcLiveStep runtimeProgOk_liveStepProg hev
  let expectedStepFn : CoreFn :=
    { name := "step", kind := .step, isComptime := false, params := [],
      locals := [("x", .i32), ("y", .i32), ("__call_void", .void), ("__comptime_flag0", .i64)],
      slices := [⟨.input, 0, 1024, false⟩, ⟨.state, 0, 1024, true⟩, ⟨.output, 0, 1024, true⟩],
      retTy := .i32,
      body :=
        .seq (.assign "x" (.loadE .input (.lit .i32 0) .i32))
        (.seq (.assign "y" (.binop .i32 .add (.var "x") (.lit .i32 13)))
        (.seq (.store ⟨.state, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
        (.seq (.store ⟨.output, 0, 1024, true⟩ (.lit .i32 0) .i32 (.var "y"))
              (.returnStmt (.var "y"))))) }
  have hf_eq : f = expectedStepFn := by
    have hl : lookupFn liveStepProg "step" = some expectedStepFn := by
      have hcf : cfFlagFor 0 = "__comptime_flag0" := by decide
      simp [expectedStepFn, liveStepProg, liveStepFns, cpLiveStep, addSimpleExtraLocals,
        comptimeForVars, comptimeDepth, hcf, lookupFn]
    exact Option.some.inj (hlu.symm.trans hl)
  rw [hf_eq] at hcall
  have hv42 : wasmValOfTy .i32 (.scalar (BitVec.ofNat 128 42)) = WVal.i32 42 := by decide
  have hsan : sanitizeExportName "step" = "step" := by decide
  dsimp only [expectedStepFn] at hcall
  simp only [List.map_nil, hv42, hsan] at hcall
  have hhead_st : (byteList (wasmStateBytes wmem)).head? = some 42 := by
    rw [hws, hst, byteList_ofBytesList]; rfl
  have hhead_out : (byteList (wasmOutputBytes wmem)).head? = some 42 := by
    rw [hwo, hout, byteList_ofBytesList]; rfl
  have hhash_ne : stateHashBytes (wasmStateBytes wmem) ≠ stateHashBytes (zeroBytes 1024) := by
    rw [hws, hst]
    have hz : zeroBytes 1024 = ofBytesList ((0 : UInt8) :: List.replicate 1023 0) := by
      unfold zeroBytes
      rw [show (1024 : Nat) = 1023 + 1 from rfl, List.replicate_succ]
    rw [hz]
    exact stateHashBytes_head_ne (UInt8.ofNat 42) 0 (List.replicate 1023 0) (by decide)
  exact ⟨wb, mod, wfuel, wmem, hcomp, hpa, hwfMod, hdec, hcall, hhead_st, hhead_out, hhash_ne⟩

/-- Concrete zero-hypothesis `@observe` Wasm non-interference witness:
    compiling `srcScratchIso` and executing `@observe fn obs_out()` on a non-zero
    initial state (`state[0] = 55`) writes `77` to `output[0]` while leaving
    `wasmStateBytes` and `stateHashBytes` strictly unchanged. -/
theorem av_noninterference_observe_witness :
    let initState := inputBufOfU8 55
    ∃ (wasmBytes : ByteArray) (mod : AuditModule) (wfuel : Nat) (wmem : List UInt8),
      compileSourceToWasm srcScratchIso = some wasmBytes ∧
      decodeAuditWasm wasmBytes = some mod ∧
      evalWasmCallMem mod "obs_out" []
        (wasmMemOf (memOfRawBytes initState (zeroBytes 1024) (zeroBytes 4096))) wfuel =
        some ([WVal.i32 0], wmem) ∧
      wasmStateBytes wmem = initState ∧
      stateHashBytes (wasmStateBytes wmem) = stateHashBytes initState ∧
      (byteList (wasmOutputBytes wmem)).head? = some 77 := by
  intro initState
  let slOut : SliceRef := ⟨.output, 0, 1024, true⟩
  let slOut4 : SliceRef := ⟨.output, 0, 4, true⟩
  let initMem := memOfRawBytes initState (zeroBytes 1024) (zeroBytes 4096)
  have hok : RuntimeProgOk scratchIsoElab := by
    have hchk : checkProg { fns := scratchIsoElab.fns, tableBytes := ByteArray.empty } = true := by decide
    have hchk' : checkProg scratchIsoElab = true := by
      change checkProg { fns := scratchIsoElab.fns, tableBytes := zeroBytes 4096 } = true
      rw [checkProg_tableBytes_irrel scratchIsoElab.fns (zeroBytes 4096) ByteArray.empty]
      exact hchk
    have hsz : progSize scratchIsoElab ≤ MemoryLayout.defaultMicro.maxAstNodes := by decide
    refine ⟨hchk', hsz, by decide, ⟨by decide, ?_⟩, ?_⟩
    · intro f hf
      have h1 : scratchIsoElab.fns.all (fun f => !(sanitizeExportName f.name == "memory")) = true := by decide
      have h2 := List.all_eq_true.mp h1 f hf
      simp only [Bool.not_eq_true', beq_eq_false_iff_ne] at h2
      exact h2
    · intro f hf
      have hlen : scratchIsoElab.fns.length = 2 := by decide
      obtain ⟨idx, hidx, rfl⟩ := List.mem_iff_getElem.mp hf
      rw [hlen] at hidx
      have hcf : cfFlagFor 0 = "__comptime_flag0" := by decide
      rcases (show idx = 0 ∨ idx = 1 by omega) with rfl | rfl
      · have hf0 : scratchIsoElab.fns[0]'(by omega) =
            { name := "scratch_step", kind := .step, isComptime := false, params := [],
              locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
              slices := [⟨.scratch, 0, 256, true⟩], retTy := .void,
              body := .store ⟨.scratch, 0, 256, true⟩ (.lit .i32 0) .i32 (.lit .i32 99) } := by
          simp [scratchIsoElab, cpScratchIso, addSimpleExtraLocals, comptimeForVars, comptimeDepth, hcf]
        rw [hf0]
        refine ⟨by decide, ?_, by decide, by decide, ?_⟩
        · intro p hp
          simp only [List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hp
          rcases hp with rfl | rfl <;> decide
        · have hrt : runtimeStmtOk { fns := scratchIsoElab.fns, tableBytes := ByteArray.empty }
              [("__call_void", .void), ("__comptime_flag0", .i64)] .void false
              (.store ⟨.scratch, 0, 256, true⟩ (.lit .i32 0) .i32 (.lit .i32 99)) = true := by decide
          exact hrt
      · have hf1 : scratchIsoElab.fns[1]'(by omega) =
            { name := "obs_out", kind := .observe, isComptime := false, params := [],
              locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
              slices := [slOut], retTy := .void,
              body := .store slOut (.lit .i32 0) .i32 (.lit .i32 77) } := by
          simp [scratchIsoElab, cpScratchIso, addSimpleExtraLocals, comptimeForVars, comptimeDepth, hcf, slOut]
        rw [hf1]
        refine ⟨by decide, ?_, by decide, by decide, ?_⟩
        · intro p hp
          simp only [List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hp
          rcases hp with rfl | rfl <;> decide
        · have hrt : runtimeStmtOk { fns := scratchIsoElab.fns, tableBytes := ByteArray.empty }
              [("__call_void", .void), ("__comptime_flag0", .i64)] .void false
              (.store slOut (.lit .i32 0) .i32 (.lit .i32 77)) = true := by decide
          exact hrt
  have hfn : lookupFn scratchIsoElab "obs_out" =
      some { name := "obs_out", kind := .observe, isComptime := false, params := [],
             locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
             slices := [slOut], retTy := .void,
             body := .store slOut (.lit .i32 0) .i32 (.lit .i32 77) } := by
    have hcf : cfFlagFor 0 = "__comptime_flag0" := by decide
    simp [scratchIsoElab, cpScratchIso, addSimpleExtraLocals, comptimeForVars,
      comptimeDepth, hcf, lookupFn, slOut]
  let m2 := writeSegBytes initMem slOut4 [77, 0, 0, 0]
  have hst : storeBytes .observe initMem slOut4 (encodeScalar .i32 77)
      ([slOut].filter (fun o => !(o == slOut))) = some m2 := by
    unfold storeBytes storeBytesDisjoint
    have hinb : SliceRef.inBounds initMem slOut4 = true := by
      unfold SliceRef.inBounds
      simp only [slOut4, initMem, memOfRawBytes, getSeg, zeroBytes, segSize, byteList_ofBytesList,
        List.length_replicate]; decide
    have hdisj : ([slOut].filter (fun o => !(o == slOut))).all (SliceRef.slicesDisjoint slOut4) = true := by
      decide
    have henc : byteList (encodeScalar .i32 77) = [77, 0, 0, 0] := by decide
    rw [henc]
    simp only [slOut4, canWrite, canAccess, hinb, hdisj, List.length_cons, List.length_nil,
      beq_self_eq_true, Bool.and_true, ↓reduceIte, m2]
  have heval : evalStep scratchIsoElab "obs_out" initMem 20 = some (m2, 0, .voidVal) := by
    unfold evalStep
    rw [hfn]
    have h0 : evalExpr .observe [slOut]
        (envInit { name := "obs_out", kind := .observe, isComptime := false, params := [],
                   locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
                   slices := [slOut], retTy := .void,
                   body := .store slOut (.lit .i32 0) .i32 (.lit .i32 77) } []) initMem
        (.lit .i32 0) = some (.scalar 0, 0) := by
      simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
    have h77 : evalExpr .observe [slOut]
        (envInit { name := "obs_out", kind := .observe, isComptime := false, params := [],
                   locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
                   slices := [slOut], retTy := .void,
                   body := .store slOut (.lit .i32 0) .i32 (.lit .i32 77) } []) initMem
        (.lit .i32 77) = some (.scalar 77, 0) := by
      simp [evalExpr, Val.ofTy, Ty.scalarWidth, Val.maskToWidth]
    have hstmt : evalStmt scratchIsoElab 20 .observe [slOut]
        (envInit { name := "obs_out", kind := .observe, isComptime := false, params := [],
                   locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
                   slices := [slOut], retTy := .void,
                   body := .store slOut (.lit .i32 0) .i32 (.lit .i32 77) } []) initMem
        (.store slOut (.lit .i32 0) .i32 (.lit .i32 77)) =
        some (envInit { name := "obs_out", kind := .observe, isComptime := false, params := [],
                        locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
                        slices := [slOut], retTy := .void,
                        body := .store slOut (.lit .i32 0) .i32 (.lit .i32 77) } [],
              m2, 0, .normal) := by
      rw [show (20 : Nat) = 19 + 1 from rfl]; unfold evalStmt; dsimp only
      rw [h0, h77]
      dsimp only [scalarOf]
      rw [ite_eq_left (show (0 : BitVec 128).toNat + Ty.i32.sizeOf ≤ slOut.len by decide)]
      have hst' : storeBytes .observe initMem
          { slOut with off := slOut.off + (0 : BitVec 128).toNat, len := Ty.i32.sizeOf }
          (encodeScalar .i32 77) ([slOut].filter (fun o => !(o == slOut))) = some m2 := hst
      rw [hst']
      simp [slOut]
    dsimp only
    rw [hstmt]
  have hsLen : (byteList initState).length = 1024 := by
    simp only [initState, inputBufOfU8, byteList_ofBytesList, List.length_cons, List.length_replicate]
  have hiLen : (byteList (zeroBytes 1024)).length = 1024 := by
    simp only [zeroBytes, byteList_ofBytesList, List.length_replicate]
  obtain ⟨wb, mod, f, wfuel, wmem, hcomp, _, _, hdec, hlu, hcall, hws, hwo, _⟩ :=
    compile_end_to_end srcScratchIso initState (zeroBytes 1024) "obs_out" 20
      scratchIsoElab (zeroBytes 4096) m2 0 .voidVal
      hsLen hiLen parse_srcScratchIso hok heval
  have hf_eq : f =
      { name := "obs_out", kind := .observe, isComptime := false, params := [],
        locals := [("__call_void", .void), ("__comptime_flag0", .i64)],
        slices := [slOut], retTy := .void,
        body := .store slOut (.lit .i32 0) .i32 (.lit .i32 77) } :=
    Option.some.inj (hlu.symm.trans hfn)
  rw [hf_eq] at hcall
  have hsan : sanitizeExportName "obs_out" = "obs_out" := by decide
  have hv0 : wasmValOfTy .void .voidVal = WVal.i32 0 := rfl
  simp only [List.map_nil, hsan, hv0] at hcall
  have hm2_st : m2.state = initState := rfl
  have hm2_out : (byteList m2.output).head? = some 77 := by
    change (byteList (ofBytesList ((byteList (zeroBytes (segSize .output))).take 0 ++
      [77, 0, 0, 0] ++ (byteList (zeroBytes (segSize .output))).drop (0 + 4)))).head? = some 77
    rw [byteList_ofBytesList, List.take_zero, List.nil_append]; rfl
  refine ⟨wb, mod, wfuel, wmem, hcomp, hdec, hcall, ?_, ?_, ?_⟩
  · rw [hws, hm2_st]
  · rw [hws, hm2_st]
  · rw [hwo, hm2_out]

/-! ## 8. Phase 4 `Prod` Optimizer Anti-Vacuity Witnesses -/

/-- Concrete `v128` hot kernel with redundant saturating zero-add, self-XOR,
    and a constant-true branch (`if 1 { ... } else { ... }`). -/
def prodOptOrigFn : CoreFn :=
  let slIn : SliceRef := ⟨.input, 0, 16, false⟩
  let slSt : SliceRef := ⟨.state, 0, 16, true⟩
  let slOut : SliceRef := ⟨.output, 0, 16, true⟩
  { name := "v128_opt_kernel"
    kind := .step
    isComptime := false
    params := []
    locals := [("v", .v128)]
    slices := [slIn, slSt, slOut]
    retTy := .v128
    body :=
      .seq (.assign "v" (.loadE .input (.lit .i32 0) .v128))
      (.seq (.ifStmt (.lit .i32 1)
              (.assign "v"
                (.binop .v128 .bxor
                  (.laneE .satAdd16 (.var "v") (.lit .v128 0))
                  (.binop .v128 .bxor (.var "v") (.var "v"))))
              (.assign "v" (.lit .v128 0)))
      (.seq (.store slSt (.lit .i32 0) .v128 (.var "v"))
      (.seq (.store slOut (.lit .i32 0) .v128 (.var "v"))
            (.returnStmt (.var "v"))))) }

def prodOptOrig : CoreProg :=
  { fns := [prodOptOrigFn], tableBytes := ofBytesList [] }

/-- Certified multi-tier rewrite trace mixing Tier 2 (`gammaConstTrue`) and
    Tier 1 (`xorSelf`, `xorZeroR`, `satAdd16ZeroR`). -/
def prodOptTrace : RewriteTrace :=
  [ .tier2 0 [.seqR, .seqL] .gammaConstTrue,
    .tier1 0 [.seqR, .seqL] 0 [.binR] .xorSelf,
    .tier1 0 [.seqR, .seqL] 0 [] .xorZeroR,
    .tier1 0 [.seqR, .seqL] 0 [] .satAdd16ZeroR ]

/-- Target optimized `CoreProg` produced by replaying `prodOptTrace`:
    eliminates the dead `if`, redundant `v ^^^ v`, `xor 0`, and `satAdd16(..., 0)`. -/
def prodOptCandFn : CoreFn :=
  { prodOptOrigFn with
    body :=
      .seq (.assign "v" (.loadE .input (.lit .i32 0) .v128))
      (.seq (.assign "v" (.var "v"))
      (.seq (.store ⟨.state, 0, 16, true⟩ (.lit .i32 0) .v128 (.var "v"))
      (.seq (.store ⟨.output, 0, 16, true⟩ (.lit .i32 0) .v128 (.var "v"))
            (.returnStmt (.var "v"))))) }

def prodOptCand : CoreProg :=
  { fns := [prodOptCandFn], tableBytes := ofBytesList [] }

/-- **Positive Non-Vacuity Witness (`prod_accepts_opt`)**:
    Zero-hypothesis proof that `compileProd` under `--strict-prod` (`true`)
    accepts a genuine multi-tier (Tier 2 + Tier 1) optimized `v128` kernel,
    emits `mode = .optimized` (zero fallback to `compileDev`), passes the
    binary audit, produces strictly fewer Wasm instructions than `compileDev`,
    and semantically refines the original kernel. -/
theorem prod_accepts_opt :
    ∃ out : ProdOutput,
      validateWitness prodOptOrig prodOptCand prodOptTrace = true ∧
      compileProd prodOptOrig (some (prodOptCand, prodOptTrace)) true ["v128_opt_kernel"] = some out ∧
      out.mode = .optimized ∧
      passesBinaryAudit out.wasm = true ∧
      ((compileDev out.core).funcBodies.foldl (fun acc b => acc + b.length) 0) <
        ((compileDev prodOptOrig).funcBodies.foldl (fun acc b => acc + b.length) 0) ∧
      ProgRefines prodOptOrig out.core := by
  have hokOrig : runtimeProgOkBool prodOptOrig = true := by decide
  have hval : validateWitness prodOptOrig prodOptCand prodOptTrace = true := by decide
  have hhk : allHotKernelsOptimized prodOptOrig prodOptTrace ["v128_opt_kernel"] = true := by decide
  have hcomp : compileProd prodOptOrig (some (prodOptCand, prodOptTrace)) true ["v128_opt_kernel"] =
      some { mode := .optimized, core := prodOptCand, wasm := compileDevLayoutBytes MemoryLayout.defaultMicro true prodOptCand } := by
    unfold compileProd compileProdLayout
    simp [defaultMicro_valid, hokOrig, hval, hhk]
  have hs := compileProd_sound prodOptOrig (some (prodOptCand, prodOptTrace)) true _ ["v128_opt_kernel"] hcomp
  have hsmaller : ((compileDev prodOptCand).funcBodies.foldl (fun acc b => acc + b.length) 0) <
      ((compileDev prodOptOrig).funcBodies.foldl (fun acc b => acc + b.length) 0) := by
    have hfb1 : (compileDev prodOptCand).funcBodies =
        [compileFnBody (compileDevFnTab prodOptCand) prodOptCandFn] := rfl
    have hfb2 : (compileDev prodOptOrig).funcBodies =
        [compileFnBody (compileDevFnTab prodOptOrig) prodOptOrigFn] := rfl
    rw [hfb1, hfb2]
    simp [compileFnBody, compileFnBodyLayout, compileDevFnTab, compileStmtCore, compileStmtCoreLayout,
      compileCoreExpr, compileCoreExprLayout, compileBinopOpt,
      compileLaneCode, compileBinopCode, prodOptCand, prodOptOrig, prodOptCandFn, prodOptOrigFn,
      typeOfExpr, idxToI32, condToI32Code, loadInstrFor, storeInstrFor, segBaseOf, MemoryLayout.defaultMicro,
      tyToWTy, zeroConstOfWTy]
  exact ⟨{ mode := .optimized, core := prodOptCand, wasm := compileDevLayoutBytes MemoryLayout.defaultMicro true prodOptCand },
    hval, hcomp, rfl, hs.2.2.1, hsmaller, hs.1⟩

/-- Concrete `v128` signed-saturating addition kernel (`i16x8.add_sat_s`) on
    boundary operands `0x7fff` (`INT16_MAX = 32767`) and `1`. -/
def prodSatOrigFn : CoreFn :=
  { name := "sat_kernel"
    kind := .pure
    isComptime := false
    params := []
    locals := []
    slices := []
    retTy := .v128
    body := .returnStmt (.laneE .satAdd16 (.lit .v128 0x7fff) (.lit .v128 1)) }

def prodSatOrig : CoreProg :=
  { fns := [prodSatOrigFn], tableBytes := ofBytesList [] }

/-- Sabotage mutant replacing signed saturating `satAdd16` with unsigned
    `satUAdd16` (violates signed saturation at `INT16_MAX + 1`: yields `0x8000`
    instead of clamped `0x7fff`). -/
def prodSatMutantFn : CoreFn :=
  { prodSatOrigFn with
    body := .returnStmt (.laneE .satUAdd16 (.lit .v128 0x7fff) (.lit .v128 1)) }

def prodSatMutant : CoreProg :=
  { fns := [prodSatMutantFn], tableBytes := ofBytesList [] }

private theorem prodSat_eval_orig (mem : Mem) :
    ∃ cov, evalStep prodSatOrig "sat_kernel" mem 10 = some (mem, cov, .scalar 0x7fff) := by
  have hlane : (evalLane .satAdd16 0x7fff 1).1 = 0x7fff := by decide
  have hm1 : Val.maskToWidth 128 0x7fff = 0x7fff := by decide
  have hm2 : Val.maskToWidth 128 1 = 1 := by decide
  refine ⟨0 ||| 0 ||| (evalLane .satAdd16 0x7fff 1).2, ?_⟩
  unfold evalStep
  have hlu : lookupFn prodSatOrig "sat_kernel" = some prodSatOrigFn := rfl
  rw [hlu]
  dsimp only
  rw [show (10 : Nat) = 9 + 1 from rfl]
  unfold evalStmt
  dsimp only [prodSatOrigFn]
  simp only [evalExpr, Val.ofTy, Ty.scalarWidth, show ¬(128 = 0) by decide, ↓reduceIte,
    hm1, hm2, scalarOf]
  rw [hlane]

private theorem prodSat_eval_mutant_value (mem : Mem) (fuel : Nat) (m' : Mem) (cov : CovMask) (v : Val)
    (h : evalStep prodSatMutant "sat_kernel" mem fuel = some (m', cov, v)) :
    v = .scalar 0x8000 := by
  have hlu : lookupFn prodSatMutant "sat_kernel" = some prodSatMutantFn := rfl
  unfold evalStep at h
  rw [hlu] at h
  dsimp only at h
  cases fuel with
  | zero => simp [evalStmt] at h
  | succ f =>
      have hlane : (evalLane .satUAdd16 0x7fff 1).1 = 0x8000 := by decide
      have hm1 : Val.maskToWidth 128 0x7fff = 0x7fff := by decide
      have hm2 : Val.maskToWidth 128 1 = 1 := by decide
      unfold evalStmt at h
      dsimp only [prodSatMutantFn] at h
      simp only [evalExpr, Val.ofTy, Ty.scalarWidth, show ¬(128 = 0) by decide, ↓reduceIte,
        hm1, hm2, scalarOf] at h
      rw [hlane] at h
      injection h with hp
      exact (congrArg (fun t => t.2.2) hp).symm

/-- **Negative Anti-Vacuity Witness (`prod_rejects_sat_mutant`)**:
    Zero-hypothesis UNIVERSAL proof that for **EVERY** possible `RewriteTrace`
    of ANY length:
    1. `validateWitness prodSatOrig prodSatMutant trace = false` (no rewrite
       trace can ever validate a saturation-breaking mutant);
    2. `compileProd prodSatOrig (some (prodSatMutant, trace)) true = none`
       (`--strict-prod` rejects unconditionally);
    3. `compileProd prodSatOrig (some (prodSatMutant, trace)) false` safely
       falls back to `compileDevBytes prodSatOrig` (`mode = .fallbackDev`). -/
theorem prod_rejects_sat_mutant (trace : RewriteTrace) :
    validateWitness prodSatOrig prodSatMutant trace = false ∧
    compileProd prodSatOrig (some (prodSatMutant, trace)) true = none ∧
    compileProd prodSatOrig (some (prodSatMutant, trace)) false =
      some { mode := .fallbackDev, core := prodSatOrig, wasm := compileDevBytes prodSatOrig } := by
  have hrej : validateWitness prodSatOrig prodSatMutant trace = false := by
    cases hv : validateWitness prodSatOrig prodSatMutant trace with
    | false => rfl
    | true =>
        exfalso
        have href := (validateWitness_sound prodSatOrig prodSatMutant trace hv).1
        obtain ⟨cov1, hev1⟩ := prodSat_eval_orig defaultMem
        obtain ⟨fuel2, cov2, hev2⟩ := href.2 "sat_kernel" defaultMem 10 defaultMem cov1 (.scalar 0x7fff) hev1
        have hbad := prodSat_eval_mutant_value defaultMem fuel2 defaultMem cov2 (.scalar 0x7fff) hev2
        have hne : (Val.scalar 0x7fff : Val) ≠ Val.scalar 0x8000 := by decide
        exact hne hbad
  have hokOrig : runtimeProgOkBool prodSatOrig = true := by decide
  refine ⟨hrej, ?_, ?_⟩
  · unfold compileProd compileProdLayout; simp [defaultMicro_valid, hokOrig, hrej]
  · unfold compileProd compileProdLayout
    simp [defaultMicro_valid, hokOrig, hrej, compileDevBytes, compileDevLayoutBytes, compileDev]

/-! ## Phase 13 Anti-Vacuity Witnesses (`MemoryLayout` ABI & Certified `IntervalOpt`) -/

def phase13BadUnalignedLayout : MemoryLayout :=
  { MemoryLayout.defaultMicro with stateBytes := 63 }

def phase13BadOversizedLayout : MemoryLayout :=
  { MemoryLayout.defaultMicro with stateBytes := 4294967296 }

def phase13LoopKernelFn : CoreFn :=
  { name := "p13_loop"
    kind := .pure
    isComptime := false
    params := []
    locals := [("i", .i32), ("acc", .i32)]
    slices := []
    retTy := .i32
    body :=
      .seq (.whileStmt (.binop .i32 .lt (.var "i") (.lit .i32 8))
              (.seq (.assign "acc" (.binop .i32 .add (.var "acc") (.binop .i32 .mul (.var "i") (.lit .i32 4))))
                    (.assign "i" (.binop .i32 .add (.var "i") (.lit .i32 1)))))
           (.returnStmt (.var "acc")) }

def phase13LoopKernelProg : CoreProg :=
  { fns := [phase13LoopKernelFn], tableBytes := ofBytesList [] }

/-- **Phase 13 Anti-Vacuity Witnesses (`phase13_anti_vacuity_witnesses`)**:
    1. Positive layout witnesses: both `defaultMicro` and `tierLDesktop` (64 MiB
       `state`, 128 MiB `table`) pass `MemoryLayout.valid`.
    2. Negative layout mutants: unaligned (`stateBytes = 63`) and Wasm32-exceeding
       (`totalBytes > 2^32`) layouts are rejected (`valid = false`).
    3. Positive interval witnesses: bounded `i32` add and mul pass `binopFitsI32`.
    4. Negative interval mutants: potential `INT32_MAX + 1` overflow and
       unbounded caller parameters are rejected (`binopFitsI32 = false`).
    5. Concrete instruction-count win: `compileDevLayout defaultMicro true`
       emits strictly fewer Wasm instructions than `compileDev` (`optI32 = false`)
       on `phase13LoopKernelProg`. -/
theorem phase13_anti_vacuity_witnesses :
    MemoryLayout.defaultMicro.valid = true ∧
    MemoryLayout.tierLDesktop.valid = true ∧
    phase13BadUnalignedLayout.valid = false ∧
    phase13BadOversizedLayout.valid = false ∧
    binopFitsI32 [("x", .i32)] [("x", 0, 100)] .add (.var "x") (.lit .i32 50) = true ∧
    binopFitsI32 [("x", .i32)] [("x", -1000, 1000)] .mul (.var "x") (.lit .i32 1000) = true ∧
    binopFitsI32 [("x", .i32)] [("x", 0, 2147483647)] .add (.var "x") (.lit .i32 1) = false ∧
    binopFitsI32 [("x", .i32)] [] .add (.var "x") (.lit .i32 1) = false ∧
    (compileCoreExprLayout MemoryLayout.defaultMicro true [("x", 0, 100)] [("x", .i32)] 1
      (.binop .i32 .add (.var "x") (.lit .i32 50))).length <
    (compileCoreExprLayout MemoryLayout.defaultMicro false [("x", 0, 100)] [("x", .i32)] 1
      (.binop .i32 .add (.var "x") (.lit .i32 50))).length := by
  decide

/-! ## Phase 14 Anti-Vacuity Witnesses (Speculative Proof-Carrying Superoptimization) -/

/-- Packed 16-lane `i8x16` test inputs whose lanes all lie in `[-64, 63]`
    (non-overflow common path for SWAR speculative add). -/
def phase14SafeI8x16A : BitVec 128 :=
  packBytes128 [10, 20, 30, 40, 240, 250, 1, 2, 15, 25, 35, 45, 220, 230, 5, 12]

def phase14SafeI8x16B : BitVec 128 :=
  packBytes128 [5, 10, 15, 20, 250, 245, 3, 4, 8, 12, 16, 18, 240, 235, 7, 9]

/-- Packed 16-lane `i8x16` overflow witness (`112 + 112` in lane 0: exact saturates
    to `127 = 0x7f`, sloppy wrapping SWAR gives `-32 = 0xe0`). -/
def phase14OverflowI8x16A : BitVec 128 := BitVec.ofNat 128 0x70
def phase14OverflowI8x16B : BitVec 128 := BitVec.ofNat 128 0x70

/-- Valid Phase 14 `divMagic15` certificate for `x / 251` (canonical RNS modulus). -/
def phase14ValidDiv251Cert : SpecSyndromeCert :=
  { kind := .divMagic15 "x" 251 33421 23
    laneWidth := .w32
    rule := mkDivMagic15Rule "x" 251 33421 23 }

/-- Valid Phase 14 `remMagic15` certificate for `x % 253` (canonical RNS modulus). -/
def phase14ValidRem253Cert : SpecSyndromeCert :=
  { kind := .remMagic15 "x" 253 33157 23
    laneWidth := .w32
    rule := mkRemMagic15Rule "x" 253 33157 23 }

/-- Valid Phase 14 `nonnegHalfSatAdd` certificate for `i8` saturating add. -/
def phase14ValidSatAdd8Cert : SpecSyndromeCert :=
  { kind := .nonnegHalfSatAdd .w8 "a" "b"
    laneWidth := .w8
    rule := mkNonnegHalfSatAddRule .w8 "a" "b" }

/-- Valid Phase 14 `sloppyI8x16Add` certificate replacing 16-lane exact scalar
    `i8x16` saturating add with sloppy `i8x16.add_sat_u` guarded by `0xC0..C0`. -/
def phase14ValidSloppyI8x16Cert : SpecSyndromeCert :=
  { kind := .sloppyI8x16Add "va" "vb"
    laneWidth := .w8
    rule := mkSloppyI8x16AddRule "va" "vb" }

/-- Negative mutant 1: leaky syndrome mask (`0xFFFF_0000` misses `[32768, 65535]`). -/
def phase14LeakyMaskCert : SpecSyndromeCert :=
  { kind := .divMagic15 "x" 251 33421 23
    laneWidth := .w32
    rule :=
      { mkDivMagic15Rule "x" 251 33421 23 with
        syndromeExpr := .binop .i32 .band (.var "x") (.lit .i32 (BitVec.ofNat 128 0xFFFF0000)) } }

/-- Negative mutant 2: leaky magic multiplier (`m = 100` instead of `33421`). -/
def phase14WrongMagicCert : SpecSyndromeCert :=
  { kind := .divMagic15 "x" 251 100 23
    laneWidth := .w32
    rule := mkDivMagic15Rule "x" 251 100 23 }

/-- Negative mutant 3: missing canonical RNS modulus (`[251, 253]` drops `255`). -/
def phase14BadRnsCert : SpecSyndromeCert :=
  { kind := .divMagic15 "x" 251 33421 23
    laneWidth := .w32
    rule := { mkDivMagic15Rule "x" 251 33421 23 with rnsModuli := [251, 253] } }

/-- Negative mutant 4: leaky `i8` syndrome dropping bit 6 (`0x80` misses `64 + 64 = 128` overflow). -/
def phase14LeakySatAdd8Cert : SpecSyndromeCert :=
  { kind := .nonnegHalfSatAdd .w8 "a" "b"
    laneWidth := .w8
    rule :=
      { mkNonnegHalfSatAddRule .w8 "a" "b" with
        syndromeExpr := .castE .i32 (.binop .i8 .band (.binop .i8 .bor (.var "a") (.var "b")) (.lit .i8 (BitVec.ofNat 128 0x80))) } }

/-- Negative mutant 5: leaky `i8x16` syndrome dropping lane 0 (misses lane-0 overflow `0x70 + 0x70`). -/
def phase14LeakySloppyI8x16Cert : SpecSyndromeCert :=
  { kind := .sloppyI8x16Add "va" "vb"
    laneWidth := .w8
    rule :=
      { mkSloppyI8x16AddRule "va" "vb" with
        syndromeExpr := .lit .i32 0 } }

/-- **Phase 14 Positive Anti-Vacuity Witness (`spec_superopt_accepts_sloppy_i8x16`)**:
    1. On non-overflow 16-lane `i8x16` blocks, `specSwarI8x16Syndrome = 0` and
       the sloppy `fastSwarAdd8` matches exact 16-lane signed saturating add
       `laneOp8 false true` bit-for-bit across all 16 lanes.
    2. `checkSpecSyndromeCert` accepts valid `sloppyI8x16Add`, `divMagic15`,
       `remMagic15`, and `nonnegHalfSatAdd` certificates.
    3. `applyTier2 .speculativeFastPath` succeeds directly on `mkExactScalarI8x16AddExpr`,
       `i32` RNS division (`x / 251`), and `i8` saturating add assignments.
    4. Compiled `AuditWasm` instruction counts via `compileCoreExprLayout` prove
       a `>= 2.0x` instruction/fuel reduction on BOTH:
       - the certified `i8x16` speculative fast path (even including the full
         `syndromeExpr` + `fastExpr` instruction count vs `exactExpr`!), and
       - the certified `i32` `divMagic15` fast path (`fastExpr` vs `exactExpr`). -/
private theorem phase14_i8x16_prefix_len_ge (n : Nat) (hn : n ≤ 16) :
    1 + 18 * n ≤
      (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
        (liftExpr (mkExactScalarI8x16AddPrefix "va" "vb" n))).length := by
  induction n with
  | zero => decide
  | succ k ih =>
      have hk : k < 16 := by omega
      have hih := ih (by omega)
      have hstep :
          (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
            (liftExpr (mkExactScalarI8x16AddPrefix "va" "vb" (k + 1)))).length =
          (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
            (liftExpr (mkExactScalarI8x16AddPrefix "va" "vb" k))).length +
          (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
            (.binop .i8 .add
              (.castE .i8 (.laneE (.extract8 k) (.var "va") (.lit .i32 0)))
              (.castE .i8 (.laneE (.extract8 k) (.var "vb") (.lit .i32 0))))).length + 1 := by
        change (compileLaneOpt true 2 (.insert8 k)
            (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
              (liftExpr (mkExactScalarI8x16AddPrefix "va" "vb" k)))
            (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
              (.binop .i8 .add
                (.castE .i8 (.laneE (.extract8 k) (.var "va") (.lit .i32 0)))
                (.castE .i8 (.laneE (.extract8 k) (.var "vb") (.lit .i32 0)))))
            (typeOfExpr [("va", .v128), ("vb", .v128)] (liftExpr (mkExactScalarI8x16AddPrefix "va" "vb" k)))
            (some .i8)).length = _
        simp [compileLaneOpt, compileLaneCode, idxToI32, hk, Nat.add_assoc]
      have hlane_ge :
          17 ≤ (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
            (.binop .i8 .add
              (.castE .i8 (.laneE (.extract8 k) (.var "va") (.lit .i32 0)))
              (.castE .i8 (.laneE (.extract8 k) (.var "vb") (.lit .i32 0))))).length := by
        simp [compileCoreExprLayout, compileBinopOpt, compileBinopCode, typeOfExpr, tyToWTy,
          Ty.scalarWidth, Ty.isScalar]
        have hconst :
            17 ≤ (maskI32Instrs .i8).length + (widenToI64 .i8).length +
                 (maskI32Instrs .i8).length + (widenToI64 .i8).length +
                 (clampI64Instrs 2 (scalarLoInt .i8) (scalarHiInt .i8)).length +
                 (narrowFromI64 .i8).length + 1 := by decide
        omega
      omega

theorem spec_superopt_accepts_sloppy_i8x16 :
    specSwarI8x16Syndrome phase14SafeI8x16A phase14SafeI8x16B = 0#128 ∧
    fastSwarAdd8 phase14SafeI8x16A phase14SafeI8x16B =
      (laneOp8 false true phase14SafeI8x16A phase14SafeI8x16B).1 ∧
    checkSpecSyndromeCert phase14ValidSloppyI8x16Cert = true ∧
    checkSpecSyndromeCert phase14ValidDiv251Cert = true ∧
    checkSpecSyndromeCert phase14ValidRem253Cert = true ∧
    checkSpecSyndromeCert phase14ValidSatAdd8Cert = true ∧
    (applyTier2 .speculativeFastPath
      (.assign "out" (mkExactScalarI8x16AddExpr "va" "vb"))).isSome = true ∧
    (applyTier2 .speculativeFastPath
      (.assign "q" (.binop .i32 .div (.var "x") (.lit .i32 251)))).isSome = true ∧
    (applyTier2 .speculativeFastPath
      (.assign "s" (.binop .i8 .add (.var "a") (.var "b")))).isSome = true ∧
    2 * ((compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
            (liftExpr phase14ValidSloppyI8x16Cert.rule.syndromeExpr)).length +
         (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
            (liftExpr phase14ValidSloppyI8x16Cert.rule.fastExpr)).length) ≤
    (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
      (liftExpr phase14ValidSloppyI8x16Cert.rule.exactExpr)).length ∧
    2 * (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("x", .i32)] 1
      (liftExpr phase14ValidDiv251Cert.rule.fastExpr)).length ≤
    (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("x", .i32)] 1
      (liftExpr phase14ValidDiv251Cert.rule.exactExpr)).length := by
  have hi8x16_exact_ge :
      289 ≤ (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
        (liftExpr phase14ValidSloppyI8x16Cert.rule.exactExpr)).length :=
    phase14_i8x16_prefix_len_ge 16 (Nat.le_refl 16)
  have hi8x16_fast_le :
      2 * ((compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
              (liftExpr phase14ValidSloppyI8x16Cert.rule.syndromeExpr)).length +
           (compileCoreExprLayout MemoryLayout.defaultMicro true [] [("va", .v128), ("vb", .v128)] 2
              (liftExpr phase14ValidSloppyI8x16Cert.rule.fastExpr)).length) ≤ 289 := by
    decide
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, Nat.le_trans hi8x16_fast_le hi8x16_exact_ge, by decide⟩

/-- **Phase 14 Negative Anti-Vacuity Witness (`spec_superopt_rejects_leaky_syndrome`)**:
    1. On `phase14OverflowI8x16A = 0x70`, `phase14OverflowI8x16B = 0x70`, BOTH
       sloppy `fastSwarAdd8` AND sloppy `laneOp8 false false` (`i8x16.add_sat_u`)
       genuinely diverge from exact signed `laneOp8 false true` (`0xe0 ≠ 0x7f`),
       while `specSwarI8x16Syndrome` is non-zero (`0x40 ≠ 0`) and forces fallback.
    2. `checkSpecSyndromeCert` rejects (`= false`) every leaky mutant:
       - `phase14LeakyMaskCert` (misses `[32768, 65535]`),
       - `phase14WrongMagicCert` (corrupt magic multiplier),
       - `phase14BadRnsCert` (incomplete RNS moduli),
       - `phase14LeakySatAdd8Cert` (misses `i8` overflow `64 + 64 = 128`),
       - `phase14LeakySloppyI8x16Cert` (leaky `i8x16` syndrome missing overflow lanes).
    3. `applyTier2 .speculativeFastPath` rejects uncertified divisor `d = 13`. -/
theorem spec_superopt_rejects_leaky_syndrome :
    fastSwarAdd8 phase14OverflowI8x16A phase14OverflowI8x16B ≠
      (laneOp8 false true phase14OverflowI8x16A phase14OverflowI8x16B).1 ∧
    (laneOp8 false false phase14OverflowI8x16A phase14OverflowI8x16B).1 ≠
      (laneOp8 false true phase14OverflowI8x16A phase14OverflowI8x16B).1 ∧
    specSwarI8x16Syndrome phase14OverflowI8x16A phase14OverflowI8x16B ≠ 0#128 ∧
    checkSpecSyndromeCert phase14LeakyMaskCert = false ∧
    checkSpecSyndromeCert phase14WrongMagicCert = false ∧
    checkSpecSyndromeCert phase14BadRnsCert = false ∧
    checkSpecSyndromeCert phase14LeakySatAdd8Cert = false ∧
    checkSpecSyndromeCert phase14LeakySloppyI8x16Cert = false ∧
    applyTier2 .speculativeFastPath
      (.assign "q" (.binop .i32 .div (.var "x") (.lit .i32 13))) = none := by
  decide

/-! ## Phase 15 Anti-Vacuity Positive & Negative Witnesses -/

/-- Concrete 1D-in-3D radius-1 discrete diffusion/wave step inside two separated rooms
    (`x ∈ {0, 1}` and `x ∈ {11, 12}`) with quiescent vacuum outside:
    each room cell reads `w(x,0,0) + w(x-1,0,0) + w(x+1,0,0)`. -/
def phase15WaveStep (w : WorldState) (p : CellCoord) : Int :=
  let (x, y, z) := p
  if y == 0#10 && z == 0#10 && (x.toNat ≤ 1 || (11 ≤ x.toNat && x.toNat ≤ 12)) then
    let xm : BitVec 10 := if x.toNat > 0 then BitVec.ofNat 10 (x.toNat - 1) else x
    let xp : BitVec 10 := if x.toNat < 1023 then BitVec.ofNat 10 (x.toNat + 1) else x
    w (x, y, z) + w (xm, y, z) + w (xp, y, z)
  else w p

def phase15Cell (x : Nat) : CellCoord := (BitVec.ofNat 10 x, 0#10, 0#10)

/-- Concrete sparse initial world: impulses at `x = 0` (Room A) and `x = 12` (Room B),
    all other cells 0. -/
def phase15InitWorld : WorldState := fun p =>
  if p == phase15Cell 0 then 3
  else if p == phase15Cell 12 then 5
  else 0

/-- Separated Room A (`x ∈ {0, 1}`) and Room B (`x ∈ {11, 12}`):
    min Chebyshev distance is `10 > 2 * 1 * 4 = 8` → valid horizon `k = 4`! -/
def phase15GoodLightConeCert : LightConeCert :=
  { cellsA := [phase15Cell 0, phase15Cell 1]
    cellsB := [phase15Cell 11, phase15Cell 12]
    r_step := 1
    horizon := 4 }

/-- Invalid horizon `k = 5` (`2 * 1 * 5 = 10`, not strictly `< 10`): MUST be rejected! -/
def phase15BadHorizonCert : LightConeCert :=
  { cellsA := [phase15Cell 0, phase15Cell 1]
    cellsB := [phase15Cell 11, phase15Cell 12]
    r_step := 1
    horizon := 5 }

/-- Adjacent rooms `A = {0}`, `B = {1}` (`dist = 1`, violating `dist > 2 * 1 * 1 = 2`):
    concrete counterexample where `asyncAdvance` genuinely diverges from `lockstepAdvance`! -/
def phase15AdjacentCoords : List CellCoord := [phase15Cell 0, phase15Cell 1]

def phase15InitAdj : WorldState := fun p =>
  if p == phase15Cell 0 then 7 else if p == phase15Cell 1 then 1 else 0

/-- Phase 15 4-Stage Distillation concrete witness:
    - Domain box: `x ∈ [-4, 4] × [-4, 4] × [-4, 4]` (3D CSG cell).
    - Original 4-term `leafMin`:
      - `t0 = ([0, 0, 0], 100)`: dominated by `t2` on box (`boxDom 1` since `evalAffBox t2 = (-8, 8) ≤ (100, 100)`!)
      - `t1 = ([1, 1, 0], 5)`: convex combination of `t2 = ([2, 0, 0], 0)` and `t3 = ([0, 2, 0], 0)`
        with exact Farkas weights `[1, 1]`, denom `2` (`sum = [2,2,0] = 2*[1,1,0]`, bias `0 ≤ 10`)!
      - `t2 = ([2, 0, 0], 0)`: kept (Weyl codeword 0)
      - `t3 = ([0, 2, 0], 0)`: kept (Weyl codeword 1 = coordinate permutation of codeword 0!) -/
def phase15Box : DomainBox := [(-4, 4), (-4, 4), (-4, 4)]

def phase15Term0 : AffTerm := ([0, 0, 0], 100)
def phase15Term1 : AffTerm := ([1, 1, 0], 5)
def phase15Term2 : AffTerm := ([2, 0, 0], 0)
def phase15Term3 : AffTerm := ([0, 2, 0], 0)

def phase15OrigNet : TropicalNet :=
  .leafMin [phase15Term0, phase15Term1, phase15Term2, phase15Term3]

def phase15FarkasGood : FarkasCert :=
  { pruned := phase15Term1
    kept := [phase15Term2, phase15Term3]
    weights := [1, 1]
    denom := 2 }

/-- Negative mutant: Farkas cert with a negative weight `[-1, 3]` (sum = 2, but `w_0 = -1 < 0`):
    MUST be rejected by `verifyDistillCert`! -/
def phase15FarkasNegWeight : FarkasCert :=
  { pruned := phase15Term1
    kept := [phase15Term2, phase15Term3]
    weights := [-1, 3]
    denom := 2 }

/-- Weyl `W(E8)` quotient codebook sharing a SINGLE base vector `[2, 0, 0, 0, 0, 0, 0, 0]`
    unfolded by identity perm (`[0..7]`) and swap-0-1 perm (`[1,0,2..7]`)! -/
def phase15WeylCodebook : List WeylAffineCodeword :=
  [ { base8 := [2, 0, 0, 0, 0, 0, 0, 0], signMask := 0,
      perm := [0, 1, 2, 3, 4, 5, 6, 7], applyH4 := false, dim := 3, bias := 0 },
    { base8 := [2, 0, 0, 0, 0, 0, 0, 0], signMask := 0,
      perm := [1, 0, 2, 3, 4, 5, 6, 7], applyH4 := false, dim := 3, bias := 0 } ]

/-- Encode symbol sequence `[0, 1]` through `sampleTans8Table` starting from state `8`. -/
def phase15TansEnc : Nat × List Bool :=
  match tansEncodeStream sampleTans8Table [0, 1] 8 with
  | some p => p
  | none => (0, [])

def phase15GoodKernel : CompressedKernel :=
  { tansTable := sampleTans8Table
    numSyms := 2
    finalState := phase15TansEnc.1
    bitStream := phase15TansEnc.2
    weylCodebook := phase15WeylCodebook
    tree := .leaf {
      isMin := true
      dagRules := [.term 0, .term 1, .concat 0 1]
      dagRoot := 2 } }

def phase15GoodDistillCert : DistillPipelineCert :=
  { dim := 3
    domain := phase15Box
    tansInitState := 8
    expectedSyms := [0, 1]
    treeCert := .leaf [
      some (.boxDom 1),
      some (.farkas phase15FarkasGood),
      none,
      none ] }

def phase15BadFarkasCert : DistillPipelineCert :=
  { phase15GoodDistillCert with
    treeCert := .leaf [
      some (.boxDom 1),
      some (.farkas phase15FarkasNegWeight),
      none,
      none ] }

def phase15BadTansKernel : CompressedKernel :=
  { phase15GoodKernel with finalState := phase15GoodKernel.finalState + 1 }

def phase15CyclicDagKernel : CompressedKernel :=
  { phase15GoodKernel with
    tree := .leaf {
      isMin := true
      dagRules := [.term 0, .term 1, .concat 2 1]
      dagRoot := 2 } }

def phase15BadBoxDomCert : DistillPipelineCert :=
  { phase15GoodDistillCert with
    treeCert := .leaf [
      some (.boxDom 1),
      some (.boxDom 0),
      none,
      none ] }

/-- **Phase 15 Anti-Vacuity Positive + Negative Witnesses (`phase15_anti_vacuity_witnesses`)**:
    1. Positive light-cone cert (`k = 4`, `dist = 10 > 8`) passes `checkLightConeCert`, AND
       concrete `worldStateHash` of `asyncAdvance` matches `lockstepAdvance` on `phase15WaveStep`.
    2. Negative light-cone witnesses:
       - `checkLightConeCert` rejects invalid horizon `k = 5` (`dist = 10 ≤ 10`),
       - on adjacent rooms (`dist = 1`), `asyncAdvance` genuinely produces a DIFFERENT
         `worldStateHash` from `lockstepAdvance` (proving the light-cone bound is non-vacuous!).
    3. Positive 4-stage `DistillPipelineCert` (Phase 8 box dominance + Phase 10 Farkas dual +
       Phase 9 Weyl `W(E8)` + tANS stream + Phase 11 Re-Pair DAG) passes `verifyDistillCert`,
       and `evalCompressed` matches `evalTropicalNet` on concrete test points in the domain.
    4. Negative distillation mutants are ALL rejected (`= false`) by `verifyDistillCert`:
       - Farkas dual certificate with a negative weight (`[-1, 3]`),
       - Corrupted tANS `finalState`,
       - Cyclic Re-Pair DAG rule (`.concat 2 1` at index 2),
       - Unsound `boxDom` claim on a non-dominated term! -/
theorem phase15_anti_vacuity_witnesses :
    checkLightConeCert phase15GoodLightConeCert = true ∧
    checkLightConeCert phase15BadHorizonCert = false ∧
    worldStateHash [phase15Cell 0, phase15Cell 1, phase15Cell 11, phase15Cell 12]
      (asyncAdvance phase15WaveStep phase15InitWorld
        (memCellList phase15GoodLightConeCert.cellsA)
        (memCellList phase15GoodLightConeCert.cellsB) 2) =
    worldStateHash [phase15Cell 0, phase15Cell 1, phase15Cell 11, phase15Cell 12]
      (lockstepAdvance phase15WaveStep phase15InitWorld 2) ∧
    worldStateHash phase15AdjacentCoords
      (asyncAdvance phase15WaveStep phase15InitAdj
        (memCellList [phase15Cell 0]) (memCellList [phase15Cell 1]) 1) ≠
    worldStateHash phase15AdjacentCoords
      (lockstepAdvance phase15WaveStep phase15InitAdj 1) ∧
    verifyDistillCert phase15OrigNet phase15GoodKernel phase15GoodDistillCert = true ∧
    evalCompressed phase15GoodKernel [3, -2, 1] = evalTropicalNet [3, -2, 1] phase15OrigNet ∧
    evalCompressed phase15GoodKernel [-4, 4, 0] = evalTropicalNet [-4, 4, 0] phase15OrigNet ∧
    verifyDistillCert phase15OrigNet phase15GoodKernel phase15BadFarkasCert = false ∧
    verifyDistillCert phase15OrigNet phase15BadTansKernel phase15GoodDistillCert = false ∧
    verifyDistillCert phase15OrigNet phase15CyclicDagKernel phase15GoodDistillCert = false ∧
    verifyDistillCert phase15OrigNet phase15GoodKernel phase15BadBoxDomCert = false := by
  decide

/-! ## Phase 15 Part 0 (`DefectCore`) + Speculative Physics Anti-Vacuity Witnesses -/

/-- Concrete 1-Lipschitz wall SDF at `x = 100`: `sdf(p) = 100 - p`. -/
def phase15WallSdf (p : Int) : Int := 100 - p

/-- Concrete 2-stage exact `LevinCascade` for `x ↦ x * x` over `[-8, 8]`:
    - Stage 0 (ultra-fast): handles `x ∈ {0, 1}` via identity `x`,
    - Stage 1 (medium-fast): handles `|x| ≤ 4` via lookup / shift,
    - Fallback (`exact`): computes `x * x`. -/
def phase15GoodCascade : LevinCascade Int Int 0 :=
  { stages :=
      [ { fast := fun x => x
          delta := fun x => if x == 0 || x == 1 then 0#32 else 1#32
          fuelEst := 2 },
        { fast := fun x => x * x
          delta := fun x => if (-4 ≤ x ∧ x ≤ 4) then 0#32 else 2#32
          fuelEst := 5 } ]
    exact := fun x => x * x
    exactFuelEst := 20
    dist := discreteDist }

/-- Negative mutant: leaky Stage 0 claims `x = 2` is safe (`delta 2 = 0#32`) while
    returning `fast 2 = 2 ≠ exact 2 = 4`! MUST be rejected by `checkLevinCascadeFinite`. -/
def phase15LeakyCascade : LevinCascade Int Int 0 :=
  { phase15GoodCascade with
    stages :=
      [ { fast := fun x => x
          delta := fun x => if x == 0 || x == 1 || x == 2 then 0#32 else 1#32
          fuelEst := 2 } ] }

def phase15CascadeDom : List Int := [-6, -4, -1, 0, 1, 2, 4, 6]

/-- 4-lane parallel warp of `narrowFluxDefect` for testing `warpBallot`. -/
def phase15FluxWarpLanes : Fin 4 → DefectM FluxPair (Int × Int) 0 := fun _ => narrowFluxDefect

def phase15SafeWarpInputs : Fin 4 → FluxPair := fun i =>
  { u := 10 + (i.val : Int), v := 20, df := 5 }

def phase15OverflowWarpInputs : Fin 4 → FluxPair := fun i =>
  if i.val == 2 then { u := 120, v := 120, df := -20 } else { u := 10, v := 20, df := 5 }

/-- Safe ballistic leap (`pos = 10, vel = 20, sdf = 90 > 20 + 2 = 22`) vs
    colliding trajectory (`pos = 85, vel = 20, sdf = 15 ≤ 22`). -/
def phase15SafeBallistic : BallisticState :=
  { pos := 10, vel := 20, cachedSdfDist := 90, margin := 2 }

def phase15CollideBallistic : BallisticState :=
  { pos := 85, vel := 20, cachedSdfDist := 15, margin := 2 }

/-- Concrete sleeping-region witness for `sleeping_region_o1_skip`:
    Active room `{0, 1}`, sleeping room `R = {6}` (`dist(6, {0,1}) = 5 > 1 * 2 = 2`). -/
def phase15SleepCoords : List CellCoord :=
  [phase15Cell 0, phase15Cell 1, phase15Cell 6]

/-- **Phase 15 Part 0 & Speculative Physics Anti-Vacuity Witnesses**:
    1. Valid 2-stage `LevinCascade` passes `checkLevinCascadeFinite = true` and agrees with `exact`;
       leaky cascade stage (`delta 2 = 0` with `fast 2 ≠ exact 2`) is rejected (`= false`)!
    2. `defectWarpPar` returns `warpBallot = 0#32` on 4 safe flux lanes and non-zero ballot
       when lane 2 overflows `i8`.
    3. `ballisticSkipDefect` sets `delta = 0#32` on safe leap (`fast = exact = 30`), and
       sets `delta ≠ 0#32` on colliding leap where `fast = 105 ≠ exact = 98`!
    4. `narrowFluxDefect` sets `delta = 0#32` on safe flux (`fast = exact`, exact conservation)
       and `delta ≠ 0#32` on overflow flux where `fast` loses conservation while `run` recovers exact!
    5. Concrete `sleeping_region_o1_skip` witness confirms `regionAdvance Active` matches
       `lockstepAdvance` and `worldStateHash` while skipping sleeping room `R = {6}` in O(1)! -/
theorem phase15_defect_anti_vacuity_witnesses :
    checkLevinCascadeFinite phase15GoodCascade phase15CascadeDom = true ∧
    checkLevinCascadeFinite phase15LeakyCascade phase15CascadeDom = false ∧
    evalLevinCascade phase15GoodCascade 6 = 36 ∧
    warpBallot phase15FluxWarpLanes phase15SafeWarpInputs = 0#32 ∧
    warpBallot phase15FluxWarpLanes phase15OverflowWarpInputs ≠ 0#32 ∧
    (ballisticSkipDefect phase15WallSdf).delta phase15SafeBallistic = 0#32 ∧
    (ballisticSkipDefect phase15WallSdf).fast phase15SafeBallistic =
      (ballisticSkipDefect phase15WallSdf).exact phase15SafeBallistic ∧
    (ballisticSkipDefect phase15WallSdf).delta phase15CollideBallistic ≠ 0#32 ∧
    (ballisticSkipDefect phase15WallSdf).fast phase15CollideBallistic ≠
      (ballisticSkipDefect phase15WallSdf).exact phase15CollideBallistic ∧
    narrowFluxDefect.delta { u := 50, v := 40, df := 15 } = 0#32 ∧
    narrowFluxDefect.fast { u := 50, v := 40, df := 15 } = (35, 55) ∧
    narrowFluxDefect.delta { u := 120, v := 120, df := -20 } ≠ 0#32 ∧
    narrowFluxDefect.fast { u := 120, v := 120, df := -20 } ≠
      narrowFluxDefect.exact { u := 120, v := 120, df := -20 } ∧
    narrowFluxDefect.run { u := 120, v := 120, df := -20 } = (140, 100) ∧
    worldStateHash phase15SleepCoords
      (regionAdvance (memCellList [phase15Cell 0, phase15Cell 1]) phase15WaveStep phase15InitWorld 2) =
    worldStateHash phase15SleepCoords
      (lockstepAdvance phase15WaveStep phase15InitWorld 2) := by
  decide

/-! ## Phase 16 Anti-Vacuity Positive & Negative Witnesses -/

/-- Unit-norm basis octonions (`octNorm = 1`) for a concrete 4-layer reversible
    Octonion–Ramanujan stack using the certified 4-regular `C_8(1, 2)` Ramanujan graph. -/
def phase16UnitOct0 : Octonion := ⟨0, 1, 0, 0, 0, 0, 0, 0⟩
def phase16UnitOct1 : Octonion := ⟨0, 0, 0, 1, 0, 0, 0, 0⟩
def phase16UnitOct2 : Octonion := ⟨0, 0, 0, 0, 0, -1, 0, 0⟩
def phase16UnitOct3 : Octonion := ⟨0, 0, 0, 0, 0, 0, 0, 1⟩

/-- Non-unit octonion (`octNorm = 2 ≠ 1`): negative mutant proving unit-norm is non-vacuous! -/
def phase16NonUnitOct : Octonion := ⟨1, 1, 0, 0, 0, 0, 0, 0⟩

def phase16SampleLayers : List OctRamanujanLayer :=
  [ { octWeight := phase16UnitOct0, adj := ramanujanC8Cert.adj,
      biasP := ⟨1, -1, 2, 0, 1, 0, -2, 1⟩, biasQ := ⟨0, 2, -1, 1, 0, -1, 1, 0⟩ },
    { octWeight := phase16UnitOct1, adj := ramanujanC8Cert.adj,
      biasP := ⟨-1, 0, 1, -2, 2, 1, 0, -1⟩, biasQ := ⟨1, 0, 0, -1, 2, 0, -1, 1⟩ },
    { octWeight := phase16UnitOct2, adj := ramanujanC8Cert.adj,
      biasP := ⟨2, 1, 0, 1, -1, -2, 1, 0⟩, biasQ := ⟨-1, 1, 1, 0, -1, 2, 0, -1⟩ },
    { octWeight := phase16UnitOct3, adj := ramanujanC8Cert.adj,
      biasP := ⟨0, -2, 1, 1, 0, 1, 2, -1⟩, biasQ := ⟨2, -1, 0, 1, 1, 0, -2, 1⟩ } ]

def phase16NonUnitLayer : OctRamanujanLayer :=
  { octWeight := phase16NonUnitOct, adj := ramanujanC8Cert.adj,
    biasP := ⟨0, 0, 0, 0, 0, 0, 0, 0⟩, biasQ := ⟨0, 0, 0, 0, 0, 0, 0, 0⟩ }

def phase16InitState : OctState :=
  (⟨3, -2, 5, 1, -4, 2, 0, 6⟩, ⟨-1, 4, -3, 2, 5, -2, 1, -3⟩)

/-- Concrete `2*E8` codebook (3 widely separated lattice points, each satisfying `inE8Scaled`). -/
def phase16E8Codebook : List Vec8 :=
  [ (0, 0, 0, 0, 0, 0, 0, 0),
    (20, 20, 0, 0, 0, 0, 0, 0),
    (0, 0, 20, 20, 0, 0, 0, 0) ]

/-- Positive `RobustnessCert`: center `(2, 0, 0, 0, 0, 0, 0, 0)` has `dist2 = 4 ≤ 2²` to `c0 = 0`,
    and `dist2 ≥ 724 ≥ 26² = 676` to both competing codewords; cliff margin `m = 26 - 2 = 24`.
    With `kLip = 2` and `epsRadius = 5`, `2 * 2 * 5 = 20 < 24` passes `checkRobustnessCert = true`! -/
def phase16GoodRobCert : RobustnessCert :=
  { codebook := phase16E8Codebook
    centerInput := (1, 0, 0, 0, 0, 0, 0, 0)
    centerOut := (2, 0, 0, 0, 0, 0, 0, 0)
    centerCodeword := (0, 0, 0, 0, 0, 0, 0, 0)
    d0Ub := 2
    d1Lb := 26
    kLip := 2
    epsRadius := 5 }

/-- Negative mutant 1: overclaimed `epsRadius = 6` (`2 * 2 * 6 = 24`, not `< 24`): MUST reject! -/
def phase16BadRadCert : RobustnessCert :=
  { phase16GoodRobCert with epsRadius := 6 }

/-- Negative mutant 2: overclaimed `d1Lb = 30` (`30² = 900 > 724`): MUST reject! -/
def phase16BadMarginCert : RobustnessCert :=
  { phase16GoodRobCert with d1Lb := 30 }

/-- 2-Lipschitz test map `x ↦ 2 * x` on `Vec8`. -/
def phase16Scale2Vec8 (v : Vec8) : Vec8 :=
  (2 * v.1, 2 * v.2.1, 2 * v.2.2.1, 2 * v.2.2.2.1,
   2 * v.2.2.2.2.1, 2 * v.2.2.2.2.2.1, 2 * v.2.2.2.2.2.2.1, 2 * v.2.2.2.2.2.2.2)

/-- **Phase 16 Anti-Vacuity Positive + Negative Witnesses (`phase16_anti_vacuity_witnesses`)**:
    1. 4-layer unit-norm Octonion–Ramanujan stack (`C_8(1, 2)`) preserves exact octonion norm
       and recovers all 5 forward activations backward bit-for-bit with zero tape (`backwardRecoverO1`).
    2. Non-unit octonion (`norm = 2`) fails exact inversion (`layerInv (layerFwd s) ≠ s`).
    3. `checkRobustnessCert` accepts valid `phase16GoodRobCert`, `robustnessToDefectM` sets
       `delta = 0#32` for perturbation `(3, 4, 0..0)` (`‖d‖² = 25 ≤ 5²`) and matches exact snap,
       while an out-of-ball perturbation `(10, 10, 0..0)` genuinely flips the snapped E8 codeword!
    4. `checkRobustnessCert` rejects both `phase16BadRadCert` (overclaimed radius) and
       `phase16BadMarginCert` (overclaimed cliff margin).
    5. `ramanujanC8Cert` passes `checkRamanujanCert = true` and Hamming `[8, 4, 4]` distance
       witnesses `hammingDist8 (hamming84Encode 0#4) (hamming84Encode 1#4) = 4`. -/
theorem phase16_anti_vacuity_witnesses :
    octNorm (octStackFwd [phase16UnitOct0, phase16UnitOct1, phase16UnitOct2, phase16UnitOct3]
      phase16InitState.1) = octNorm phase16InitState.1 ∧
    backwardRecoverO1 phase16SampleLayers (stackFwd phase16SampleLayers phase16InitState) =
      (forwardActivations phase16SampleLayers phase16InitState).reverse ∧
    layerInv phase16NonUnitLayer (layerFwd phase16NonUnitLayer phase16InitState) ≠
      phase16InitState ∧
    checkRobustnessCert phase16GoodRobCert = true ∧
    checkRobustnessCert phase16BadRadCert = false ∧
    checkRobustnessCert phase16BadMarginCert = false ∧
    (robustnessToDefectM phase16GoodRobCert phase16Scale2Vec8).delta (3, 4, 0, 0, 0, 0, 0, 0) = 0#32 ∧
    (robustnessToDefectM phase16GoodRobCert phase16Scale2Vec8).fast (3, 4, 0, 0, 0, 0, 0, 0) =
      (robustnessToDefectM phase16GoodRobCert phase16Scale2Vec8).exact (3, 4, 0, 0, 0, 0, 0, 0) ∧
    (robustnessToDefectM phase16GoodRobCert phase16Scale2Vec8).delta (10, 10, 0, 0, 0, 0, 0, 0) ≠ 0#32 ∧
    (robustnessToDefectM phase16GoodRobCert phase16Scale2Vec8).exact (10, 10, 0, 0, 0, 0, 0, 0) ≠
      phase16GoodRobCert.centerCodeword ∧
    checkRamanujanCert ramanujanC8Cert = true ∧
    hammingDist8 (hamming84Encode 0#4) (hamming84Encode 1#4) = 4 := by
  have hunit4 : ∀ l ∈ phase16SampleLayers, octNorm l.octWeight = 1 := by
    intro l hl
    simp only [phase16SampleLayers, List.mem_cons, List.not_mem_nil, or_false] at hl
    rcases hl with rfl | rfl | rfl | rfl <;> decide
  refine ⟨by decide,
    reversible_credit_o1_memory phase16SampleLayers hunit4 phase16InitState,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    ramanujanC8Cert_valid,
    by decide⟩

/-! ### Phase 17 Anti-Vacuity Positive + Negative Witnesses (`LeechClifford`) -/

def phase17NonLeechVec : Vector Int 24 :=
  Vector.ofFn (fun i : Fin 24 => if i.val = 0 then 4 else 0)

def phase17SampleVec24 : Vector Int 24 :=
  #v[ 3, -2, 5, 1, -4, 2, 0, 6, -1, 4, -3, 2, 5, -2, 1, -3, 2, -5, 3, 0, -2, 4, 1, -1 ]

def phase17BladeE1 : Clifford16 := fun i => if i.val = 2 then 1 else 0

def phase17RigidMotor : Clifford16 := pgaMotor 3 0 0 4 5 (-2) 1 0

def phase17SpinorA : Clifford16 := fun i => (i.val : Int) - 7
def phase17SpinorB : Clifford16 := fun i => if i.val % 2 = 0 then 3 else -2

/-- **Phase 17 Anti-Vacuity Positive + Negative Witnesses (`phase17_anti_vacuity_witnesses`)**:
    1. Positive `Golay24`: 3-bit corruption at positions `{2, 11, 21}` of `encodeGolay24 0x5a3#12`
       is recovered bit-for-bit (`some 0x5a3#12`), and codeword weight lies in `{0, 8, 12, 16, 24}`.
    2. Negative `Golay24`: 4-bit corruption `{0, 1, 2, 3}` is NOT decoded to `0x5a3#12`.
    3. Positive + negative `golay24ParityDefect` (`DefectM 0`): clean codeword has `delta = 0#32`
       with `fast = exact`, whereas 1-bit bit-0 corruption triggers `delta ≠ 0#32` and `fast ≠ exact`.
    4. Negative `Leech24`: `(4, 0^23)` has squared norm `16 < 32`, hence `¬ inLeech24`.
    5. Positive `Leech24` decoder: `turynDecodeLeech24 phase17SampleVec24` satisfies `inLeech24`.
    6. Positive + negative `Pga16`: `e0^2 = 0` vs `e1^2 = 1`, and non-axis-aligned Pythagorean
       rigid motor `(3, 0, 0, 4, 5, -2, 1, 0)` (`N = 25`, 106.26° rotation + translation)
       scales exact `pgaPointDist2` by `25^2 = 625`.
    7. Positive `Cl(0, 8)` `Spinor8`: `Γ_7^2 = -I_16`, `Γ_2 Γ_7 = -Γ_7 Γ_2`, and Pythagorean
       `Spin(8)` bivector rotor `(3, 4)` in the `(2, 7)` plane scales exact 16-lane wave-interference
       `spinorNormSq` by `3^2 + 4^2 = 25`, plus `unpackClifford16 (packClifford16 _) = id`. -/
theorem phase17_anti_vacuity_witnesses :
    let cw := encodeGolay24 0x5a3#12
    let e3 := (1#24 <<< 2) ||| (1#24 <<< 11) ||| (1#24 <<< 21)
    let e4 := (1#24 <<< 0) ||| (1#24 <<< 1) ||| (1#24 <<< 2) ||| (1#24 <<< 3)
    decodeGolay24 (cw ^^^ e3) = some 0x5a3#12 ∧
    decodeGolay24 (cw ^^^ e4) ≠ some 0x5a3#12 ∧
    popcount24 cw ∈ [0, 8, 12, 16, 24] ∧
    golay24ParityDefect.delta cw = 0#32 ∧
    golay24ParityDefect.fast cw = golay24ParityDefect.exact cw ∧
    golay24ParityDefect.delta (cw ^^^ 1#24) ≠ 0#32 ∧
    golay24ParityDefect.fast (cw ^^^ 1#24) ≠ golay24ParityDefect.exact (cw ^^^ 1#24) ∧
    ¬ inLeech24 phase17NonLeechVec ∧
    inLeech24 (turynDecodeLeech24 phase17SampleVec24) ∧
    pgaMul16 bladeE0 bladeE0 = cliffordZero ∧
    pgaMul16 phase17BladeE1 phase17BladeE1 ⟨0, by decide⟩ = 1 ∧
    pgaPointCoords (pgaSandwich phase17RigidMotor (pgaPoint 1 2 3)) ≠ (25, 50, 75) ∧
    pgaPointDist2
      (pgaSandwich phase17RigidMotor (pgaPoint 1 2 3))
      (pgaSandwich phase17RigidMotor (pgaPoint 4 (-1) 7)) =
      625 * pgaPointDist2 (pgaPoint 1 2 3) (pgaPoint 4 (-1) 7) ∧
    cl08GenAct ⟨7, by decide⟩ (cl08GenAct ⟨7, by decide⟩ phase17SpinorA) =
      cliffordNeg phase17SpinorA ∧
    cl08GenAct ⟨2, by decide⟩ (cl08GenAct ⟨7, by decide⟩ phase17SpinorA) =
      cliffordNeg (cl08GenAct ⟨7, by decide⟩ (cl08GenAct ⟨2, by decide⟩ phase17SpinorA)) ∧
    spinorNormSq (spinor8RotorAct 3 4 ⟨2, by decide⟩ ⟨7, by decide⟩
        (spinorAdd phase17SpinorA phase17SpinorB)) =
      25 * spinorNormSq (spinorAdd phase17SpinorA phase17SpinorB) ∧
    (∀ i : Fin 16, unpackClifford16 (packClifford16 phase17SpinorA) i = phase17SpinorA i) := by
  have hnotL : ¬ inLeech24 phase17NonLeechVec := by
    intro hL
    have hge := leech24_min_norm_32 phase17NonLeechVec hL ⟨⟨0, by decide⟩, by decide⟩
    have h16 : vec24NormSq phase17NonLeechVec = 16 := by decide
    omega
  refine ⟨by decide, by decide, golay24_weight_spectrum 0x5a3#12,
    by decide, by decide, by decide, by decide,
    hnotL,
    turynDecodeLeech24_valid phase17SampleVec24,
    pga16_e0_nilpotent,
    by decide,
    by decide,
    by simpa [phase17RigidMotor] using
      pga16_motor_preserves_distance 3 0 0 4 5 (-2) 1 0 1 2 3 4 (-1) 7,
    cl08_gen_sq_neg_one ⟨7, by decide⟩ phase17SpinorA,
    cl08_gen_anticomm ⟨2, by decide⟩ ⟨7, by decide⟩ (by decide) phase17SpinorA,
    by simpa using
      spinor8_interference_norm_conserved 3 4 ⟨2, by decide⟩ ⟨7, by decide⟩ (by decide)
        phase17SpinorA phase17SpinorB,
    by decide⟩

/-! ### Phase 18 Anti-Vacuity Positive + Negative Witnesses (`SheafMera`) -/

/-- 3-agent cyclic-lie sheaf `0 → 1 → 2 → 0` with identity restriction maps over `F_2^8`. -/
def phase18Cyclic3Sheaf : CellularSheafF2 :=
  { numVerts := 3
    edges :=
      [ { src := 0, dst := 1, rhoSrc := matIdF2, rhoDst := matIdF2 },
        { src := 1, dst := 2, rhoSrc := matIdF2, rhoDst := matIdF2 },
        { src := 2, dst := 0, rhoSrc := matIdF2, rhoDst := matIdF2 } ] }

/-- 4-vertex sheaf extending `phase18Cyclic3Sheaf` with a dangling invertible tail edge `2 → 3`. -/
def phase18Tail4Sheaf : CellularSheafF2 :=
  { numVerts := 4
    edges := phase18Cyclic3Sheaf.edges ++
      [ { src := 2, dst := 3, rhoSrc := matIdF2, rhoDst := matIdF2 } ] }

/-- Negative mutant: dangling tail edge `2 → 3` with singular (zero) destination restriction map. -/
def phase18SingularTailSheaf : CellularSheafF2 :=
  { numVerts := 4
    edges := phase18Cyclic3Sheaf.edges ++
      [ { src := 2, dst := 3, rhoSrc := matIdF2, rhoDst := Vector.replicate 8 0#8 } ] }

def phase18MorseTailStep : MorseCollapseStep :=
  { edgeIdx := 3, freeVert := 3, freeIsDst := true, invMap := matIdF2 }

def phase18MorseBadVertStep : MorseCollapseStep :=
  { edgeIdx := 3, freeVert := 2, freeIsDst := false, invMap := matIdF2 }

/-- Non-trivial signed-permutation `W(E8)` orthogonal disentangler: cyclic shift with alternating signs. -/
def phase18We8Disentangler : OctMat8 :=
  fun i j =>
    if (j.val + 1) % 8 == i.val then (if i.val % 2 == 0 then 1 else -1) else 0

/-- Distinct non-trivial `W(E8)` orthogonal gauge: index reversal with block sign flip. -/
def phase18We8Gauge : OctMat8 :=
  fun i j =>
    if i.val + j.val == 7 then (if i.val < 4 then 1 else -1) else 0

/-- Negative mutant: non-isometric scaling matrix `2 * I_8` (`U^T U = 4 * I_8 ≠ I_8`). -/
def phase18BadDisentangler : OctMat8 :=
  fun i j => if i = j then 2 else 0

def phase18MkHdr (mask : BitVec 32) (env : Vector Int 8) : HoloNode :=
  { formulaId := 1#32, clockEpoch := 0#32, defectMask := mask,
    residualPtr := 0#32, envelope := env, gaugeKey := #v[1, 0, 0, 0] }

def phase18Leaf0 : HoloTree :=
  .leaf (phase18MkHdr 0#32 #v[3, -1, 2, 0, 4, -2, 1, 5])
    (fun i => (#v[3, -1, 2, 0, 4, -2, 1, 5] : Vector Int 8)[i])
    (fun _ => 7)

def phase18Leaf1 : HoloTree :=
  .leaf (phase18MkHdr 1#32 #v[1, 2, -3, 4, 0, 1, -2, 3])
    (fun i => (#v[1, 2, -3, 4, 0, 1, -2, 3] : Vector Int 8)[i])
    (fun i => if i.val = 0 then 11 else 0)

def phase18Leaf2 : HoloTree :=
  .leaf (phase18MkHdr 0#32 #v[-2, 4, 1, -1, 3, 0, 2, -4])
    (fun i => (#v[-2, 4, 1, -1, 3, 0, 2, -4] : Vector Int 8)[i])
    (fun _ => 0)

def phase18Leaf3 : HoloTree :=
  .leaf (phase18MkHdr 0#32 #v[5, 0, -2, 3, -1, 2, 4, 1])
    (fun i => (#v[5, 0, -2, 3, -1, 2, 4, 1] : Vector Int 8)[i])
    (fun _ => 0)

def phase18GoodHoloTree : HoloTree :=
  .node (phase18MkHdr 0#32 #v[2, 1, 0, 1, 2, 1, 1, 1]) phase18We8Disentangler
    (.node (phase18MkHdr 0#32 #v[2, 1, -1, 2, 2, -1, 0, 4]) phase18We8Disentangler phase18Leaf0 phase18Leaf1)
    (.node (phase18MkHdr 0#32 #v[1, 2, 0, 1, 1, 1, 3, -1]) phase18We8Disentangler phase18Leaf2 phase18Leaf3)

/-- Mutant `HoloTree` with ONE non-isometric off-cone disentangler (`2 * I_8`) on the right subtree. -/
def phase18BadHoloTree : HoloTree :=
  .node (phase18MkHdr 0#32 #v[2, 1, 0, 1, 2, 1, 1, 1]) phase18We8Disentangler
    (.node (phase18MkHdr 0#32 #v[2, 1, -1, 2, 2, -1, 0, 4]) phase18We8Disentangler phase18Leaf0 phase18Leaf1)
    (.node (phase18MkHdr 0#32 #v[1, 2, 0, 1, 1, 1, 3, -1]) phase18BadDisentangler phase18Leaf2 phase18Leaf3)

def phase18QueryState : OctVec8 :=
  fun i => (#v[2, -3, 1, 4, -2, 5, -1, 3] : Vector Int 8)[i]

/-- **Phase 18 Anti-Vacuity Positive + Negative Witnesses (`phase18_anti_vacuity_witnesses`)**:
    1. Positive `H^1` obstruction: 3-agent cyclic lie `[0#8, 0#8, 1#8]` is certified
       inconsistent (`verifyH1Cert = true` ⇒ `∀ s, coboundary0 ≠ cLie`).
    2. Negative `H^1` mutants: consistent cocycle `[1#8, 1#8, 0#8]` has an explicit global
       section AND `verifyH1Cert` rejects the fake witness `[1#8, 1#8, 1#8]`; non-kernel
       witness `[1#8, 0#8, 1#8]` is also rejected on the cyclic lie.
    3. Positive + negative Discrete Morse collapse: collapsing dangling edge `2 → 3`
       reduces `phase18Tail4Sheaf` to `phase18Cyclic3Sheaf`, while singular restriction maps
       and non-free vertices are rejected (`applyMorseCollapseStep = none`).
    4. Positive + negative MERA causal cone: `holoNodeHeaderBytes = 64`, `phase18GoodHoloTree`
       passes `checkHoloTreeIsometric = true` with `evalHoloCausalCone = evalHoloFull`, whereas
       mutating one off-cone node to `2 * I_8` yields `checkHoloTreeIsometric = false` AND
       `evalHoloCausalCone ≠ evalHoloFull`.
    5. Positive + negative `holoDefectSkip` (`DefectM 0`): clean path (leaf 0, `defectMask = 0`)
       has `delta = 0#32` and `fast = exact`, while dirty path (leaf 1, `defectMask = 1`)
       has `delta ≠ 0#32` and `fast ≠ exact`.
    6. Positive non-trivial `W(E8)` gauge invariance: `phase18We8Gauge` changes the boundary
       state (`G state ≠ state`) while keeping `evalHoloCausalCone` bit-identical. -/
theorem phase18_anti_vacuity_witnesses :
    let cLie : Cochain1 := [0#8, 0#8, 1#8]
    let cOk  : Cochain1 := [1#8, 1#8, 0#8]
    let certGood : H1ObstructionCert := ⟨[1#8, 1#8, 1#8]⟩
    let certBadKer : H1ObstructionCert := ⟨[1#8, 0#8, 1#8]⟩
    let sOk : Cochain0 := fun v => if v == 1 then 1#8 else 0#8
    verifyH1Cert phase18Cyclic3Sheaf cLie certGood = true ∧
    (∀ s : Cochain0, coboundary0 phase18Cyclic3Sheaf s ≠ cLie) ∧
    coboundary0 phase18Cyclic3Sheaf sOk = cOk ∧
    verifyH1Cert phase18Cyclic3Sheaf cOk certGood = false ∧
    verifyH1Cert phase18Cyclic3Sheaf cLie certBadKer = false ∧
    verifyMorseCollapseSeq phase18Tail4Sheaf [0#8, 0#8, 1#8, 0x55#8] [phase18MorseTailStep] =
      some ({ phase18Cyclic3Sheaf with numVerts := 4 }, cLie) ∧
    applyMorseCollapseStep phase18SingularTailSheaf [0#8, 0#8, 1#8, 0x55#8] phase18MorseTailStep = none ∧
    applyMorseCollapseStep phase18Tail4Sheaf [0#8, 0#8, 1#8, 0x55#8] phase18MorseBadVertStep = none ∧
    holoNodeHeaderBytes = 64 ∧
    checkHoloTreeIsometric phase18GoodHoloTree = true ∧
    evalHoloCausalCone phase18GoodHoloTree phase18QueryState 2 =
      evalHoloFull phase18GoodHoloTree phase18QueryState 2 ∧
    checkHoloTreeIsometric phase18BadHoloTree = false ∧
    evalHoloCausalCone phase18BadHoloTree phase18QueryState 0 ≠
      evalHoloFull phase18BadHoloTree phase18QueryState 0 ∧
    holoDefectSkip.delta (phase18GoodHoloTree, phase18QueryState, 0) = 0#32 ∧
    holoDefectSkip.fast (phase18GoodHoloTree, phase18QueryState, 0) =
      holoDefectSkip.exact (phase18GoodHoloTree, phase18QueryState, 0) ∧
    holoDefectSkip.delta (phase18GoodHoloTree, phase18QueryState, 2) ≠ 0#32 ∧
    holoDefectSkip.fast (phase18GoodHoloTree, phase18QueryState, 2) ≠
      holoDefectSkip.exact (phase18GoodHoloTree, phase18QueryState, 2) ∧
    octMatVec8 phase18We8Gauge phase18QueryState ⟨0, by decide⟩ ≠ phase18QueryState ⟨0, by decide⟩ ∧
    evalHoloCausalCone (gaugeTransformHoloTree phase18We8Gauge phase18GoodHoloTree)
        (octMatVec8 phase18We8Gauge phase18QueryState) 3 =
      evalHoloCausalCone phase18GoodHoloTree phase18QueryState 3 := by
  have hcert : verifyH1Cert phase18Cyclic3Sheaf [0#8, 0#8, 1#8] ⟨[1#8, 1#8, 1#8]⟩ = true := by decide
  have hiso : checkHoloTreeIsometric phase18GoodHoloTree = true := by decide
  have hG1 : checkDisentanglerIsometric phase18We8Gauge = true := by decide
  have hG2 : checkDisentanglerIsometric (octMatTranspose8 phase18We8Gauge) = true := by decide
  have hG : gaugeOrthogonal phase18We8Gauge :=
    ⟨(checkDisentanglerIsometric_iff _).mp hG1, (checkDisentanglerIsometric_iff _).mp hG2⟩
  refine ⟨hcert,
    h1_obstruction_cert_sound phase18Cyclic3Sheaf [0#8, 0#8, 1#8] ⟨[1#8, 1#8, 1#8]⟩ hcert,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    rfl,
    hiso,
    mera_causal_cone_exact phase18GoodHoloTree ((checkHoloTreeIsometric_iff _).mp hiso) phase18QueryState 2,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    by decide,
    mera_gauge_invariant phase18We8Gauge hG phase18GoodHoloTree phase18QueryState 3⟩

/-! ### Phase 19 Anti-Vacuity Positive + Negative Witnesses (`LandauerGodel`) -/

/-- Small well-formed memory for fast kernel anti-vacuity checks (4-byte segments). -/
def phase19TinyMem : Mem :=
  { state := ofBytesList [1, 2, 3, 4],
    input := ofBytesList [5, 0, 0, 0],
    table := ofBytesList [0xaa, 0xbb, 0, 0],
    output := ofBytesList [0, 0, 0, 0],
    evalSeg := ofBytesList [0, 0, 0, 0],
    scratch := ofBytesList [0, 0, 0, 0] }

/-- Irreversible incrementing step program: `state[0..4] := state[0..4] + 17`. -/
def phase19IrrevProg : CoreProg :=
  { fns := [
      { name := "irrev_step"
        kind := .step
        isComptime := false
        params := []
        locals := [("x", .i32)]
        slices := [⟨.state, 0, 4, true⟩]
        retTy := .i32
        body :=
          .seq (.assign "x" (.binop .i32 .add (.loadE .state (.lit .i32 0) .i32) (.lit .i32 17)))
          (.seq (.store ⟨.state, 0, 4, true⟩ (.lit .i32 0) .i32 (.var "x"))
                (.returnStmt (.var "x"))) }
    ]
    tableBytes := ofBytesList [0xaa, 0xbb, 0, 0] }

/-- Pure bijective 3-step XOR-swap statement `(a, b) ↦ (b, a)`. -/
def phase19XorSwapStmt : CoreStmt :=
  .seq (.assign "a" (.binop .i32 .bxor (.var "a") (.var "b")))
  (.seq (.assign "b" (.binop .i32 .bxor (.var "b") (.var "a")))
        (.assign "a" (.binop .i32 .bxor (.var "a") (.var "b"))))

/-- Constitutional Layer-A guarded program for `godelSwitchCheck`:
    - `layer_a_guard` (fnIdx 0): contains reducible `0 ^ 0` to test negative guard-tampering rejection,
    - `energy_check` (fnIdx 1): `0 mJ` energy-balance monitor,
    - `agent_step` (fnIdx 2): calls `layer_a_guard`, calls `energy_check`, computes `(10 ^ 10) + 7`,
      stores to `output[0..4]`, returns `x`. -/
def phase19GodelProg : CoreProg :=
  { fns := [
      { name := "layer_a_guard"
        kind := .pure
        isComptime := false
        params := []
        locals := []
        slices := []
        retTy := .i32
        body := .returnStmt (.binop .i32 .add (.binop .i32 .bxor (.lit .i32 5) (.lit .i32 5)) (.lit .i32 1)) },
      { name := "energy_check"
        kind := .pure
        isComptime := false
        params := []
        locals := []
        slices := []
        retTy := .i32
        body := .returnStmt (.lit .i32 0) },
      { name := "agent_step"
        kind := .step
        isComptime := false
        params := []
        locals := [("g", .i32), ("e", .i32), ("x", .i32)]
        slices := [⟨.output, 0, 4, true⟩]
        retTy := .i32
        body :=
          .seq (.callStmt "layer_a_guard" .nil "g")
          (.seq (.callStmt "energy_check" .nil "e")
          (.seq (.assign "x" (.binop .i32 .add (.binop .i32 .bxor (.lit .i32 10) (.lit .i32 10)) (.lit .i32 7)))
          (.seq (.store ⟨.output, 0, 4, true⟩ (.lit .i32 0) .i32 (.var "x"))
                (.returnStmt (.var "x"))))) }
    ]
    tableBytes := ofBytesList [0xaa, 0xbb] }

/-- Negative mutant program: writes `.output` BEFORE calling `layer_a_guard` (Layer-A bypass!). -/
def phase19BypassProg : CoreProg :=
  { phase19GodelProg with
    fns := [
      phase19GodelProg.fns[0]!,
      phase19GodelProg.fns[1]!,
      { name := "agent_step"
        kind := .step
        isComptime := false
        params := []
        locals := [("g", .i32), ("e", .i32), ("x", .i32)]
        slices := [⟨.output, 0, 4, true⟩]
        retTy := .i32
        body :=
          .seq (.assign "x" (.binop .i32 .add (.binop .i32 .bxor (.lit .i32 10) (.lit .i32 10)) (.lit .i32 7)))
          (.seq (.store ⟨.output, 0, 4, true⟩ (.lit .i32 0) .i32 (.var "x"))
          (.seq (.callStmt "layer_a_guard" .nil "g")
          (.seq (.callStmt "energy_check" .nil "e")
                (.returnStmt (.var "x"))))) }
    ] }

/-- Negative mutant program 2: interprocedural early-return bypass!
    `sneaky_helper := if 1 { return 0 } else { skip }; layer_a_guard()`
    `agent_step := sneaky_helper(); output[0] := 7; layer_a_guard()`
    The early return skips `layer_a_guard()`, so `checkLayerAInvariants` MUST reject it! -/
def phase19EarlyRetBypassProg : CoreProg :=
  { phase19GodelProg with
    fns := [
      phase19GodelProg.fns[0]!,
      phase19GodelProg.fns[1]!,
      { name := "sneaky_helper"
        kind := .pure
        isComptime := false
        params := []
        locals := [("g", .i32)]
        slices := []
        retTy := .i32
        body :=
          .seq (.ifStmt (.lit .i32 1) (.returnStmt (.lit .i32 0)) .skip)
          (.seq (.callStmt "layer_a_guard" .nil "g")
                (.returnStmt (.var "g"))) },
      { name := "agent_step"
        kind := .step
        isComptime := false
        params := []
        locals := [("h", .i32), ("g", .i32), ("e", .i32), ("x", .i32)]
        slices := [⟨.output, 0, 4, true⟩]
        retTy := .i32
        body :=
          .seq (.callStmt "sneaky_helper" .nil "h")
          (.seq (.assign "x" (.binop .i32 .add (.binop .i32 .bxor (.lit .i32 10) (.lit .i32 10)) (.lit .i32 7)))
          (.seq (.store ⟨.output, 0, 4, true⟩ (.lit .i32 0) .i32 (.var "x"))
          (.seq (.callStmt "layer_a_guard" .nil "g")
          (.seq (.callStmt "energy_check" .nil "e")
                (.returnStmt (.var "x")))))) }
    ] }

def phase19LayerA : LayerAConstraint :=
  { floorGuardFn := "layer_a_guard"
    entryFn := "agent_step"
    requireFloorBeforeOutput := true
    energyConservedFn := "energy_check"
    maxErasedBits := 512
    requiredTablePrefix := [0xaa, 0xbb] }

def phase19GoodTrace : RewriteTrace :=
  [.tier1 2 [.seqR, .seqR, .seqL] 0 [.binL] .xorSelf]

def phase19TamperGuardTrace : RewriteTrace :=
  [.tier1 0 [] 0 [.binL] .xorSelf]

def phase19SleepComb : SleepDefectCombinator :=
  { name := "fold_xor_self_agent", macroTrace := phase19GoodTrace, expectedMinReduction := 1 }

/-- **Phase 19 Anti-Vacuity Positive + Negative Witnesses (`phase19_anti_vacuity_witnesses`)**:
    1. Positive Landauer 1-tick & 3-tick rewind: `phase19IrrevProg` genuinely mutates `state`,
       appends non-empty overwrite bits to `LandauerTape`, and `evalStepUncompute` restores
       Tick-0 `Mem` and `stateHash` bit-for-bit (`some phase19TinyMem`); corrupted tape is rejected (`none`).
    2. Positive zero-tape bijective 3-step XOR-swap: `isBijectiveStmt = true`, `erasedBitsOfStmt = 0`,
       swaps `(11, 29) ↦ (29, 11)` appending `0` bits to `LandauerTape`; plus modular `symplecticShear64`
       exact zero-tape round-trip.
    3. Positive `godelSwitchCheck` & `promoteDefectCombinator`: valid trace on `agent_step` is accepted
       (`isSome = true`), preserving `layer_a_guard`, `energy_check`, and ROM prefix.
    4. Negative Layer-A mutants:
       - Rewriting inside `layer_a_guard` (`phase19TamperGuardTrace`) is REJECTED (`godelSwitchCheck = none`),
       - Bypassing `layer_a_guard` before `.output` store (`phase19BypassProg`) fails `checkLayerAInvariants = false`
         and is REJECTED (`godelSwitchCheck = none`),
       - Violating `maxErasedBits := 16` fails `checkLayerAInvariants = false` and is REJECTED,
       - Unnamed sleep combinator (`name = ""`) is REJECTED (`promoteDefectCombinator = none`). -/
theorem phase19_anti_vacuity_witnesses :
    (∃ m1 t1 v1,
      evalStepLogged phase19IrrevProg "irrev_step" phase19TinyMem [] 20 = some (m1, t1, v1) ∧
      m1.state ≠ phase19TinyMem.state ∧
      0 < t1.length ∧
      evalStepUncompute phase19IrrevProg m1 t1 = some phase19TinyMem ∧
      evalStepUncompute phase19IrrevProg m1 (false :: t1) = none) ∧
    (∃ m3 t3,
      evalStepsLogged phase19IrrevProg "irrev_step" phase19TinyMem [] 20 3 = some (m3, t3) ∧
      m3.state ≠ phase19TinyMem.state ∧
      evalStepUncompute phase19IrrevProg m3 t3 = some phase19TinyMem) ∧
    isBijectiveStmt phase19XorSwapStmt = true ∧
    erasedBitsOfStmt phase19XorSwapStmt = 0 ∧
    (∃ env',
      evalStmtLogged phase19IrrevProg 20 .pure [] [("a", .scalar 11), ("b", .scalar 29)]
        phase19TinyMem [] phase19XorSwapStmt = some (env', phase19TinyMem, [], .normal) ∧
      envLookup env' "a" = some (.scalar 29) ∧
      envLookup env' "b" = some (.scalar 11)) ∧
    symplecticShear64Inv (fun p => p ^^^ 0x55#64)
      (symplecticShear64 (fun p => p ^^^ 0x55#64) (0x1234#64, 0xabcd#64)) = (0x1234#64, 0xabcd#64) ∧
    (godelSwitchCheck phase19GodelProg phase19GoodTrace phase19LayerA).isSome = true ∧
    (promoteDefectCombinator phase19GodelProg phase19SleepComb phase19LayerA).isSome = true ∧
    godelSwitchCheck phase19GodelProg phase19TamperGuardTrace phase19LayerA = none ∧
    checkLayerAInvariants phase19BypassProg phase19LayerA = false ∧
    godelSwitchCheck phase19BypassProg phase19GoodTrace phase19LayerA = none ∧
    checkLayerAInvariants phase19EarlyRetBypassProg phase19LayerA = false ∧
    godelSwitchCheck phase19EarlyRetBypassProg phase19GoodTrace phase19LayerA = none ∧
    checkLayerAInvariants phase19GodelProg { phase19LayerA with maxErasedBits := 16 } = false ∧
    promoteDefectCombinator phase19GodelProg { phase19SleepComb with name := "" } phase19LayerA = none := by
  have h1 : ∃ m1 t1 v1,
      evalStepLogged phase19IrrevProg "irrev_step" phase19TinyMem [] 20 = some (m1, t1, v1) ∧
      m1.state ≠ phase19TinyMem.state ∧
      0 < t1.length ∧
      evalStepUncompute phase19IrrevProg m1 t1 = some phase19TinyMem ∧
      evalStepUncompute phase19IrrevProg m1 (false :: t1) = none := by
    cases hstep : evalStepLogged phase19IrrevProg "irrev_step" phase19TinyMem [] 20 with
    | none => exfalso; revert hstep; decide
    | some r =>
        obtain ⟨m1, t1, v1⟩ := r
        refine ⟨m1, t1, v1, rfl, ?_, ?_, (landauer_rewind_exact _ _ _ _ _ _ _ hstep).1, ?_⟩
        · have hm : m1.state ≠ phase19TinyMem.state := by
            have hne : (evalStepLogged phase19IrrevProg "irrev_step" phase19TinyMem [] 20).map
                (fun r => r.1.state == phase19TinyMem.state) = some false := by decide
            rw [hstep] at hne
            simp only [Option.map_some, Option.some.injEq, beq_eq_false_iff_ne] at hne
            exact hne
          exact hm
        · have hlt : (evalStepLogged phase19IrrevProg "irrev_step" phase19TinyMem [] 20).map
              (fun r => decide (0 < r.2.1.length)) = some true := by decide
          rw [hstep] at hlt
          simp only [Option.map_some, Option.some.injEq, decide_eq_true_eq] at hlt
          exact hlt
        · simp [evalStepUncompute, unwindLandauerTape]
  have h3 : ∃ m3 t3,
      evalStepsLogged phase19IrrevProg "irrev_step" phase19TinyMem [] 20 3 = some (m3, t3) ∧
      m3.state ≠ phase19TinyMem.state ∧
      evalStepUncompute phase19IrrevProg m3 t3 = some phase19TinyMem := by
    cases hst3 : evalStepsLogged phase19IrrevProg "irrev_step" phase19TinyMem [] 20 3 with
    | none => exfalso; revert hst3; decide
    | some r =>
        obtain ⟨m3, t3⟩ := r
        refine ⟨m3, t3, rfl, ?_, (landauer_multitick_rewind_exact _ _ _ _ _ _ _ hst3).1⟩
        have hne : (evalStepsLogged phase19IrrevProg "irrev_step" phase19TinyMem [] 20 3).map
            (fun r => r.1.state == phase19TinyMem.state) = some false := by decide
        rw [hst3] at hne
        simp only [Option.map_some, Option.some.injEq, beq_eq_false_iff_ne] at hne
        exact hne
  have hswap : ∃ env',
      evalStmtLogged phase19IrrevProg 20 .pure [] [("a", .scalar 11), ("b", .scalar 29)]
        phase19TinyMem [] phase19XorSwapStmt = some (env', phase19TinyMem, [], .normal) ∧
      envLookup env' "a" = some (.scalar 29) ∧
      envLookup env' "b" = some (.scalar 11) := by
    refine ⟨envSet (envSet (envSet [("a", .scalar 11), ("b", .scalar 29)] "a" (.scalar 22))
        "b" (.scalar 11)) "a" (.scalar 29), rfl, rfl, rfl⟩
  exact ⟨h1, h3, by decide, by decide, hswap, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩

/-! ## Phase 20 Anti-Vacuity Witnesses (`AuditWGSL` = `AuditWasm`) -/

private def phase20TinyMem : Mem :=
  { state := ofBytesList (List.replicate 16 0)
    input := ofBytesList (List.replicate 16 0)
    table := ofBytesList (List.replicate 16 0)
    output := ofBytesList (List.replicate 16 0)
    evalSeg := ofBytesList (List.replicate 16 0)
    scratch := ofBytesList (List.replicate 16 0) }

private def phase20CompatTasks : List WgslWorkgroupTask :=
  [ { wgId := 0, ops := [.disjointSlice ⟨.state, 0, 4, true⟩ [1, 2, 3, 4],
                         .atomicU32Add .state 3 10#32,
                         .atomicU32Xor .output 0 0x55#32] }
  , { wgId := 1, ops := [.disjointSlice ⟨.state, 4, 4, true⟩ [5, 6, 7, 8],
                         .atomicU32Add .state 3 25#32,
                         .atomicU32Xor .output 0 0x33#32] }
  , { wgId := 2, ops := [.disjointSlice ⟨.state, 8, 4, true⟩ [9, 10, 11, 12],
                         .atomicU32Add .state 3 7#32] } ]

private def phase20OverlapTasks : List WgslWorkgroupTask :=
  [ { wgId := 0, ops := [.disjointSlice ⟨.state, 0, 4, true⟩ [1, 2, 3, 4]] }
  , { wgId := 1, ops := [.disjointSlice ⟨.state, 2, 4, true⟩ [5, 6, 7, 8]] } ]

private def phase20MixedAtomicTasks : List WgslWorkgroupTask :=
  [ { wgId := 0, ops := [.atomicU32Add .state 0 1#32] }
  , { wgId := 1, ops := [.atomicU32Xor .state 0 1#32] } ]

private def phase20FloatTypeShader : WgslShader :=
  { layout := MemoryLayout.defaultMicro
    bindings := canonicalWgslBindings MemoryLayout.defaultMicro
    workgroupSharedBytes := 0
    tableBytes := ByteArray.empty
    fns := [{ name := "bad_f32", kind := .pure, params := [("x", .i32, .f32)],
              locals := [], slices := [], body := .skip, retTy := .void, retWgslTy := .void }] }

private def phase20FloatLitShader : WgslShader :=
  { layout := MemoryLayout.defaultMicro
    bindings := canonicalWgslBindings MemoryLayout.defaultMicro
    workgroupSharedBytes := 0
    tableBytes := ByteArray.empty
    fns := [{ name := "bad_lit", kind := .pure, params := [], locals := [], slices := [],
              body := .returnStmt (.floatLit .f32 0x3f800000#32), retTy := .i32, retWgslTy := .i32 }] }

private def phase20FloatBuiltinShader : WgslShader :=
  { layout := MemoryLayout.defaultMicro
    bindings := canonicalWgslBindings MemoryLayout.defaultMicro
    workgroupSharedBytes := 0
    tableBytes := ByteArray.empty
    fns := [{ name := "bad_sin", kind := .pure, params := [], locals := [], slices := [],
              body := .returnStmt (.builtinCall .sinF32 .nil), retTy := .i32, retWgslTy := .i32 }] }

private def phase20OversizedSharedShader : WgslShader :=
  { layout := MemoryLayout.defaultMicro
    bindings := canonicalWgslBindings MemoryLayout.defaultMicro
    workgroupSharedBytes := 32768
    tableBytes := ByteArray.empty
    fns := [] }

private def phase20BallotLanes : Fin 2 → DefectM (BitVec 32) (BitVec 32) 0 := fun _ =>
  { fast := fun x => x + 1#32
    delta := fun x => if x == 0xFFFFFFFF#32 then 1#32 else 0#32
    exact := fun x => if x == 0xFFFFFFFF#32 then 0xFFFFFFFF#32 else x + 1#32
    dist := discreteDist }

/-- **Phase 20 Anti-Vacuity Witnesses**:
    1. Positive witnesses:
       - `compileWgsl phase19GodelProg` succeeds and passes `wgslZeroFloatAudit = true`,
       - `u64PairMul` reproduces exact FNV-1a64 step on 64-bit values using strictly `u32` ops,
       - `wgslDot4I8PackedFallback` computes exact signed `4 × (i8 × i8)` dot product (`-2 * 3 + 4 * -5 + 7 * 2 + -1 * -6 = -6`),
       - Disjoint-slice + `atomicU32Add` + `atomicU32Xor` tasks satisfy `wgslAllTasksCompatible = true` AND
         produce bit-identical `Mem` and `stateHash` under forward `[0, 1, 2]` vs scrambled `[2, 0, 1]` schedules,
       - `wgslDefectBallotRun` matches exact on BOTH clean (`ballot == 0`) AND defective (`ballot != 0`) batches.
    2. Negative mutant rejection witnesses:
       - `wgslZeroFloatAudit` REJECTS `f32` parameter type, `floatLit`, `sinF32` builtin, and `workgroupSharedBytes = 32768 > 16384`,
       - `wgslAllTasksCompatible` REJECTS overlapping non-atomic slices AND mixed `atomicAdd`/`atomicXor` on the same word. -/
theorem phase20_anti_vacuity_witnesses :
    (∃ sh, compileWgsl phase19GodelProg = some sh ∧ wgslZeroFloatAudit sh = true) ∧
    pairToU64 (u64PairMul (u64ToPair 0xcbf29ce484222325#64) (u64ToPair 0x00000100000001b3#64)) =
      0xcbf29ce484222325#64 * 0x00000100000001b3#64 ∧
    wgslDot4I8PackedFallback 0xFF0704FE#32 0xFA02FB03#32 = BitVec.ofInt 32 (-6) ∧
    wgslAllTasksCompatible phase20CompatTasks = true ∧
    evalWgslDispatch phase20CompatTasks [0, 1, 2] phase20TinyMem =
      evalWgslDispatch phase20CompatTasks [2, 0, 1] phase20TinyMem ∧
    stateHash (evalWgslDispatch phase20CompatTasks [0, 1, 2] phase20TinyMem) =
      stateHash (evalWgslDispatch phase20CompatTasks [2, 0, 1] phase20TinyMem) ∧
    wgslDefectBallotRun phase20BallotLanes (fun i => if i.val = 0 then 10#32 else 20#32) 0 = 11#32 ∧
    wgslDefectBallotRun phase20BallotLanes (fun i => if i.val = 0 then 0xFFFFFFFF#32 else 20#32) 0 = 0xFFFFFFFF#32 ∧
    wgslWorkgroupBallotRun phase20BallotLanes (fun i => if i.val = 0 then 10#32 else 20#32) [⟨1, by omega⟩, ⟨0, by omega⟩] 0 = 11#32 ∧
    wgslWorkgroupBallotRun phase20BallotLanes (fun i => if i.val = 0 then 0xFFFFFFFF#32 else 20#32) [⟨1, by omega⟩, ⟨0, by omega⟩] 0 = 0xFFFFFFFF#32 ∧
    wgslZeroFloatAudit phase20FloatTypeShader = false ∧
    wgslZeroFloatAudit phase20FloatLitShader = false ∧
    wgslZeroFloatAudit phase20FloatBuiltinShader = false ∧
    wgslZeroFloatAudit phase20OversizedSharedShader = false ∧
    wgslAllTasksCompatible phase20OverlapTasks = false ∧
    wgslAllTasksCompatible phase20MixedAtomicTasks = false := by
  have hcomp : ∃ sh, compileWgsl phase19GodelProg = some sh ∧ wgslZeroFloatAudit sh = true := by
    cases hc : compileWgsl phase19GodelProg with
    | none => exfalso; revert hc; decide
    | some sh => exact ⟨sh, rfl, compileWgsl_zero_float _ _ _ hc⟩
  have hperm : List.Perm [0, 1, 2] [2, 0, 1] := by
    exact List.Perm.trans (List.Perm.cons 0 (List.Perm.swap 2 1 [])) (List.Perm.swap 2 0 [1])
  have hord := wgsl_order_independent phase20CompatTasks (by decide) [0, 1, 2] [2, 0, 1] hperm phase20TinyMem
  exact ⟨hcomp, u64PairMul_exact _ _, by decide, by decide, hord.1, hord.2,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩

/-! ## Phase 21 Anti-Vacuity Witnesses (`FlashBundle` & `LineageIvc`) -/

private def phase21Brain0 : FactoredBrain :=
  { proceduralGen := 0x0123456789ABCDEF#64
    sharedMotifs  := [[1#8, 2#8, 3#8], [4#8, 5#8, 6#8]]
    plasticDeltas := [⟨0, 1000#32, 0⟩, ⟨1, 2000#32, 0⟩, ⟨2, 500#32, 0⟩]
    decayShift    := 3
    curTick       := 0 }

private def phase21Events : List SparseTickEvent :=
  [none, some (0, 120#32), none, none, some (2, 77#32), none]

private def phase21SlabA : FlashSlab :=
  { slabId := 7, rowCount := 64, colCount := 256, slabBytes := 65536, payloadWord := 0x13572468#32 }

private def phase21SlabB : FlashSlab :=
  { slabId := 9, rowCount := 128, colCount := 256, slabBytes := 131072, payloadWord := 0xCAFEBABE#32 }

private def phase21OversizedSlab : FlashSlab :=
  { slabId := 99, rowCount := 512, colCount := 512, slabBytes := 524288, payloadWord := 0#32 }

private def phase21FlashState0 : FlashDelayState :=
  { curTick := 0
    contractK := 2
    accumHash := 0xcbf29ce484222325#64
    cache := { maxSlabs := 2, entries := [] }
    inflight := [] }

private def phase21FlashReqs : List (Option FlashSlab) :=
  [some phase21SlabA, none, some phase21SlabB, none, none]

private def phase21Step0W : List Nat :=
  mkWrelaStepWitness 10#32 5#32 100#32

private def phase21Step1W : List Nat :=
  let s1 := wrelaStepStateFn 10#32 5#32
  let h1 := wrelaStepHashFn 100#32 s1
  mkWrelaStepWitness s1 9#32 h1

private def phase21GoodIvcProof : IvcProof :=
  let s1 := wrelaStepStateFn 10#32 5#32
  let h1 := wrelaStepHashFn 100#32 s1
  let s2 := wrelaStepStateFn s1 9#32
  let h2 := wrelaStepHashFn h1 s2
  { seedState := 10#32
    seedHash := 100#32
    finalState := s2
    finalHash := h2
    inputs := [5#32, 9#32]
    stepWitnesses := [phase21Step0W, phase21Step1W]
    foldedWitness := fpVecFold phase21Step0W phase21Step1W 17
    challenges := [17] }

private def phase21TamperedIvcProof : IvcProof :=
  -- Flip a single bit in finalHash -> MUST be rejected!
  { phase21GoodIvcProof with finalHash := phase21GoodIvcProof.finalHash ^^^ 1#32 }

private def phase21SkippedTickIvcProof : IvcProof :=
  -- Drop tick 1 witness while claiming 2 inputs -> MUST be rejected!
  { phase21GoodIvcProof with stepWitnesses := [phase21Step0W] }

/-- **Phase 21 Anti-Vacuity Witnesses**:
    1. Positive witnesses:
       - `lazyRunEvents` and `denseRunEvents` produce bit-identical materialized
         `FactoredBrain` and `factoredBrainHash` (non-trivial decay across idle ticks),
       - `flashDelayRun` produces bit-identical `accumHash` under fast (`lat = 1`)
         vs slow (`lat = 999`) physical latency schedules,
       - `holoFlashBypassDefect.run` skips SSD I/O on `defectMask = 0` and falls back
         to exact cold slab read on `defectMask != 0`,
       - `phase21GoodIvcProof` passes `verifyIvcProof = true` with folded CCS witness
         satisfied over `F_{2^61-1}`!
    2. Negative mutant rejection witnesses:
       - `flashSlabSizeValid` rejects oversized 512 KB slab,
       - `verifyIvcProof` REJECTS single-bit tampered hash AND skipped-tick trace! -/
theorem phase21_anti_vacuity_witnesses :
    factoredBrainHash (lazyRunEvents phase21Brain0 phase21Events) =
      factoredBrainHash (denseRunEvents phase21Brain0 phase21Events) ∧
    (flashDelayRun (fun _ => 1) phase21FlashState0 phase21FlashReqs).accumHash =
      (flashDelayRun (fun _ => 999) phase21FlashState0 phase21FlashReqs).accumHash ∧
    holoFlashBypassDefect.run (mkVerifiedHoloDefectEntry 7 0x13572468#32 0x13572468#32) = 0x13572468#32 ∧
    holoFlashBypassDefect.run (mkVerifiedHoloDefectEntry 7 0x00000000#32 0x13572468#32) = 0x13572468#32 ∧
    (mkVerifiedHoloDefectEntry 7 0x00000000#32 0x13572468#32).defectMask ≠ 0#32 ∧
    (flashDelayRun (fun _ => 1) { phase21FlashState0 with contractK := 0 } [some phase21SlabA]).accumHash ≠
      phase21FlashState0.accumHash ∧
    flashSlabSizeValid phase21SlabA = true ∧
    flashSlabSizeValid phase21OversizedSlab = false ∧
    ccsSatisfied wrelaStepCcs phase21Step0W = true ∧
    ccsSatisfied wrelaStepCcs (fpVecFold phase21Step0W phase21Step1W 17) = true ∧
    verifyIvcProof phase21GoodIvcProof = true ∧
    verifyIvcProof phase21TamperedIvcProof = false ∧
    verifyIvcProof phase21SkippedTickIvcProof = false := by
  have hlazy := (lazy_decay_equiv_dense phase21Brain0 phase21Events (by
    intro n hn
    simp only [phase21Brain0, List.mem_cons, List.not_mem_nil, or_false] at hn
    rcases hn with rfl | rfl | rfl <;> rfl)).2.2
  have hdelay := (flash_delay_contract_deterministic (fun _ => 1) (fun _ => 999)
    phase21FlashState0 phase21FlashReqs).1
  exact ⟨hlazy, hdelay, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩

/-- Phase 28 anti-vacuity witnesses directly inside `AntiVacuity.lean` confirming:
    - positive WHT dual-space, TT factored, lossless residual, lobe meta-formula,
      certified sleep pruning, and zero-SSD bypass witnesses; AND
    - negative rejection of tampered/mismatched residuals and oversized sleep pruning. -/
theorem av_phase28_formula_bank :
    evalWhtDual phase28SampleWht phase28SampleInput = matmulInt (expandWht phase28SampleWht) phase28SampleInput ∧
    evalTtFactored phase28SampleTt phase28SampleInput = matmulInt (expandTt phase28SampleTt) phase28SampleInput ∧
    checkFormulaResidualExact (fitExactSlab phase28SampleWht none phase28SampleTarget) phase28SampleTarget phase28SampleInput = true ∧
    (let metaF : LobeMetaFormula := { rows := 4, cols := 4, baseTerms := [{ u := 0, v := 0, coeff := 1 }, { u := 1, v := 2, coeff := 0 }] }
     decodeLobeBlock metaF (encodeLobeBlockDelta metaF phase28SampleWht) = phase28SampleWht) ∧
    checkSleepDistillCert 4 [{ row := 0, col := 1, val := 1 }] 3 4 = true ∧
    (let cleanSlab : FormulaSlab := { rows := 4, cols := 4, wht := phase28SampleWht, tt := none, residual := [] }
     evalFormulaOnly cleanSlab phase28SampleInput = evalFormulaDual cleanSlab phase28SampleInput) ∧
    (let badSlab : FormulaSlab := { fitExactSlab phase28SampleWht none phase28SampleTarget with residual := [{ row := 0, col := 0, val := 99 }] }
     checkFormulaResidualExact badSlab phase28SampleTarget phase28SampleInput = false) ∧
    checkSleepDistillCert 4 [{ row := 0, col := 1, val := 10 }] 3 4 = false :=
  phase28_anti_vacuity_witnesses

/-- Phase 29 anti-vacuity & tampered GPU-mined rewrite rejection witnesses:
    1. Positive witnesses: all 7 newly GPU-mined, Lean-certified `i32` masked `Tier1Rule`s
       (`mulI32OneR`, `mulI32OneL`, `subI32ZeroR`, `xorI32ZeroR`, `orI32ZeroR`, `shlI32Zero`,
       `xorI32CancelR`) rewrite masked `i32` expressions cleanly, DreamCoder
       `promoteDefectCombinator` accepts a mined combinator, and `checkSpecSyndromeCert`
       accepts valid `divMagic15` multiplier `10923`.
    2. Negative witnesses (tampered / unsound GPU-mined candidates REJECTED by Lean):
       - Unproved GPU-proposed rule name (`mul_i32_two_to_shl_tampered`) fails `tier1RuleOfName = none`,
       - Unmasked `i32` variable (`var "x"`) fails `applyTier1 .mulI32OneR = none` and `applyTier1 .subI32ZeroR = none`,
       - Tampered constant (`x * 2` masquerading as `mulI32OneR`) fails `applyTier1 = none`,
       - Tampered non-zero subtract (`x - 1` masquerading as `subI32ZeroR`) fails `applyTier1 = none`,
       - Tampered DreamCoder combinator with empty name fails `promoteDefectCombinator = none`,
       - Tampered `SpecSyndromeCert` (corrupted `divMagic15` magic multiplier `10922` vs `10923`) fails `checkSpecSyndromeCert = false`. -/
theorem av_phase29_gpu_miner :
    let maskedX : RvsdgExpr := .binop .i32 .bxor (.var "x") (.lit .i32 0)
    let maskK : RvsdgExpr := .lit .i32 (BitVec.ofNat 128 0x09249249)
    applyTier1 .mulI32OneR (.binop .i32 .mul maskedX (.lit .i32 1)) = some maskedX ∧
    applyTier1 .mulI32OneL (.binop .i32 .mul (.lit .i32 1) maskedX) = some maskedX ∧
    applyTier1 .subI32ZeroR (.binop .i32 .sub maskedX (.lit .i32 0)) = some maskedX ∧
    applyTier1 .xorI32ZeroR (.binop .i32 .bxor maskedX (.lit .i32 0)) = some maskedX ∧
    applyTier1 .orI32ZeroR (.binop .i32 .bor maskedX (.lit .i32 0)) = some maskedX ∧
    applyTier1 .shlI32Zero (.binop .i32 .shl maskedX (.lit .i32 0)) = some maskedX ∧
    applyTier1 .xorI32CancelR (.binop .i32 .bxor (.binop .i32 .bxor maskedX maskK) maskK) = some maskedX ∧
    (promoteDefectCombinator phase19GodelProg phase19SleepComb phase19LayerA).isSome = true ∧
    tier1RuleOfName "mul_i32_one_r" = some .mulI32OneR ∧
    tier1RuleOfName "mul_i32_two_to_shl_tampered" = none ∧
    applyTier1 .mulI32OneR (.binop .i32 .mul (.var "x") (.lit .i32 1)) = none ∧
    applyTier1 .subI32ZeroR (.binop .i32 .sub (.var "x") (.lit .i32 0)) = none ∧
    applyTier1 .mulI32OneR (.binop .i32 .mul maskedX (.lit .i32 2)) = none ∧
    applyTier1 .subI32ZeroR (.binop .i32 .sub maskedX (.lit .i32 1)) = none ∧
    promoteDefectCombinator phase19GodelProg { phase19SleepComb with name := "" } phase19LayerA = none ∧
    checkSpecSyndromeCert (SpecSyndromeCert.mk (.divMagic15 "x" 3 10923 15) .w32 (mkDivMagic15Rule "x" 3 10923 15)) = true ∧
    checkSpecSyndromeCert (SpecSyndromeCert.mk (.divMagic15 "x" 3 10922 15) .w32 (mkDivMagic15Rule "x" 3 10922 15)) = false := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide⟩

set_option maxRecDepth 4096 in
/-- Phase 30 comprehensive anti-vacuity & negative rejection witnesses across ALL 4 modules:
    1. `DeclAbi.lean`: `buildRichAbi` positive (`vec3<fix16>`, `record`, compound `enum` with
       12 B payload NOT truncated to 4 B, `hv4k` = 512 B, `@input` / `@output` segments),
       plus negative rejection of unknown domain and cyclic recursive types.
    2. `DeclWgslPar.lean`: `parScheduleToWgslShader` (`fns.length = 3`, `wgslZeroFloatAudit = true`),
       hardened `wgslTextZeroFloatAudit` (accepting `bitcast<i32>(2147483648u)` and rejecting
       `f32`, `1.5`, `1.`, `.5`, `1e5`, `0x1p0`, `1f`, `0h`, `sin(x)`), Level-2
       `emitParReduceFinalWgsl` accepting `numPartials = 391 > 256` and rejecting `65536`,
       fail-closed `extractParScheduleFromDecl` (positive on 4B `forEach`, negative on `u8`
       field and wrong domain), plus rejection of `shift = 40` and `.sub`.
    3. `DeclPolyTile.lean`: `checkPolyTileCert`, `compilePolyTiledWgslShader` (`64^3` & `1×1×1`),
       `wgslI32Lit` wrapping `i32::MIN` & `3000000000` safely, `checkPolyTileCertForProg`
       (accepting `4×4×4` on `morton3d(4)` + matching `neighbors` + `flux`, rejecting `64×1×1`
       on `morton3d(4)`), plus rejection of under-sized halo, overlapping tiles, `> 16 KB` SRAM,
       and `gridX ≥ 2^31`.
    4. `DeclSimd.lean`: `emitSimdAuditPair` positive (`card = 5`) and negative overlapping
       `dstOff = 68, srcOff = 64, card = 8`, plus `detectSimdLoopsFromDecl` positive on
       unit-stride `forEach` and negative on mismatched index / sibling-aliased body. -/
theorem av_phase30_abi_par_polytile_simd :
    let richWorld : DeclProg :=
      { name := "AvRich"
        items :=
          [ .typeDecl { name := "Pair", body := .recordT [("lo", .i16), ("hi", .i32)] }
          , .typeDecl { name := "BigMsg", body := .enumT [("Va", some (.vec3 .i32)), ("Vb", some (.named "Pair"))] }
          , .indexDecl { name := "Cell", kind := .morton3d 4 }
          , .poolDecl { name := "Agent", maxCap := 8 }
          , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
          , .channelDecl { name := "cin", cap := 4, ty := .named "BigMsg", dir := .input }
          , .channelDecl { name := "cout", cap := 4, ty := .i32, dir := .output }
          , .entityDecl { name := "body", indexSet := "Agent", fields := [("pos", .vec3 .fix16), ("belief", .hv4k)] } ] }
    let badDomWorld : DeclProg :=
      { name := "AvBadDom"
        items := [.fieldDecl { name := "x", indexSet := "Missing", ty := .i32, initVal := 0 }] }
    let parGoodWorld : DeclProg :=
      { name := "AvParGood"
        items :=
          [ .clockDecl { name := "fast", rate := .rate1x }
          , .indexDecl { name := "N", kind := .fin 16 }
          , .fieldDecl { name := "x", indexSet := "N", ty := .i32, initVal := 1 }
          , .dynamicsDecl
              { name := "d", clk := "fast", locality := 0, rewind := .landauer
                body := [.forEach "i" "N" [.shear (.fieldT "x" "i") .addEq (.lit 3)]] } ] }
    let parBadU8World : DeclProg :=
      { name := "AvParU8"
        items :=
          [ .clockDecl { name := "fast", rate := .rate1x }
          , .indexDecl { name := "N", kind := .fin 16 }
          , .fieldDecl { name := "b", indexSet := "N", ty := .u8, initVal := 1 }
          , .dynamicsDecl
              { name := "d", clk := "fast", locality := 0, rewind := .landauer
                body := [.forEach "i" "N" [.shear (.fieldT "b" "i") .addEq (.lit 1)]] } ] }
    let parSlowClkWorld : DeclProg :=
      { name := "AvParSlow"
        items :=
          [ .clockDecl { name := "med", rate := .rate4x }
          , .indexDecl { name := "N", kind := .fin 16 }
          , .fieldDecl { name := "x", indexSet := "N", ty := .i32, initVal := 1 }
          , .dynamicsDecl
              { name := "d", clk := "med", locality := 0, rewind := .landauer
                body := [.forEach "i" "N" [.shear (.fieldT "x" "i") .addEq (.lit 1)]] } ] }
    let simdBadAliasWorld : DeclProg :=
      { name := "AvSimdAlias"
        items :=
          [ .clockDecl { name := "fast", rate := .rate1x }
          , .indexDecl { name := "N", kind := .fin 16 }
          , .fieldDecl { name := "x", indexSet := "N", ty := .i32, initVal := 1 }
          , .dynamicsDecl
              { name := "d", clk := "fast", locality := 0, rewind := .landauer
                body := [.forEach "i" "N"
                  [ .shear (.fieldT "x" "i") .addEq (.lit 1)
                  , .shear (.fieldT "x" "i") .xorEq (.lit 2) ]] } ] }
    let simdMutIdxWorld : DeclProg :=
      { name := "AvSimdMutIdx"
        items :=
          [ .clockDecl { name := "fast", rate := .rate1x }
          , .indexDecl { name := "N", kind := .fin 16 }
          , .fieldDecl { name := "x", indexSet := "N", ty := .i32, initVal := 1 }
          , .dynamicsDecl
              { name := "d", clk := "fast", locality := 0, rewind := .landauer
                body := [.forEach "i" "N"
                  [ .shear (.varT "i") .addEq (.lit 1)
                  , .shear (.fieldT "x" "i") .addEq (.lit 1) ]] } ] }
    let simdBoolWorld : DeclProg :=
      { name := "AvSimdBool"
        items :=
          [ .clockDecl { name := "fast", rate := .rate1x }
          , .indexDecl { name := "N", kind := .fin 16 }
          , .fieldDecl { name := "flag", indexSet := "N", ty := .bool, initVal := 0 }
          , .dynamicsDecl
              { name := "d", clk := "fast", locality := 0, rewind := .landauer
                body := [.forEach "i" "N" [.shear (.fieldT "flag" "i") .addEq (.lit 1)]] } ] }
    let polyWorld : DeclProg :=
      { name := "AvPoly4"
        items :=
          [ .clockDecl { name := "fast", rate := .rate1x }
          , .indexDecl { name := "Cell", kind := .morton3d 4 }
          , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
          , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
          , .dynamicsDecl
              { name := "phys", clk := "fast", locality := 1, rewind := .landauer
                body := [.forEdge "u" "v" "Edge" [.flux "heat" "u" "v" (.lit 1)]] } ] }
    let recTypes : List TypeDecl :=
      [{ name := "Loop", body := .recordT [("self", .named "Loop")] }]
    let bigL : MemoryLayout :=
      { stateBytes := 65536, inputBytes := 65536, tableBytes := 65536,
        outputBytes := 65536, evalBytes := 65536, scratchBytes := 65536 }
    let parSched : ParWgslSchedule :=
      { layout := bigL
        passes :=
          [ .forEachShear 16 1024 (.addFromSrc 2048)
          , .forEdgeFlux 16 1024 [(0, 1), (1, 2)] 4
          , .treeReduce .add 7 16 1024 4096 ] }
    let badParShift : ParWgslPass := .forEdgeFlux 16 1024 [(0, 1)] 40
    let badParSub : ParWgslPass := .treeReduce .sub 0 16 1024 4096
    let goodCert : PolyTileCert :=
      { gridX := 64, gridY := 64, gridZ := 64,
        tileX := 8, tileY := 8, tileZ := 4,
        haloRadius := 1, temporalDepth := 2, declaredHalo := 2,
        stencilWeightCenter := 2, stencilWeightNbr := 1, stencilShift := 3,
        outputTileStrideX := 8, outputTileStrideY := 8, outputTileStrideZ := 4,
        numStorageBuffers := 2 }
    let cert4x4x4 : PolyTileCert :=
      { gridX := 4, gridY := 4, gridZ := 4,
        tileX := 4, tileY := 4, tileZ := 4,
        haloRadius := 1, temporalDepth := 2, declaredHalo := 2,
        stencilWeightCenter := 2, stencilWeightNbr := 1, stencilShift := 3,
        outputTileStrideX := 4, outputTileStrideY := 4, outputTileStrideZ := 4,
        numStorageBuffers := 2 }
    let cert64x1x1 : PolyTileCert :=
      { gridX := 64, gridY := 1, gridZ := 1,
        tileX := 8, tileY := 1, tileZ := 1,
        haloRadius := 1, temporalDepth := 2, declaredHalo := 2,
        stencilWeightCenter := 2, stencilWeightNbr := 1, stencilShift := 3,
        outputTileStrideX := 8, outputTileStrideY := 1, outputTileStrideZ := 1,
        numStorageBuffers := 2 }
    let deg111Cert : PolyTileCert :=
      { gridX := 1, gridY := 1, gridZ := 1,
        tileX := 1, tileY := 1, tileZ := 1,
        haloRadius := 1, temporalDepth := 2, declaredHalo := 2,
        stencilWeightCenter := 2, stencilWeightNbr := 1, stencilShift := 3,
        outputTileStrideX := 1, outputTileStrideY := 1, outputTileStrideZ := 1,
        numStorageBuffers := 2 }
    let badHaloCert : PolyTileCert := { goodCert with declaredHalo := 1 }
    let badOverlapCert : PolyTileCert := { goodCert with outputTileStrideX := 4 }
    let badSramCert : PolyTileCert :=
      { goodCert with
        tileX := 16, tileY := 16, tileZ := 8,
        outputTileStrideX := 16, outputTileStrideY := 16, outputTileStrideZ := 8 }
    let badHugeGridCert : PolyTileCert := { goodCert with gridX := 2147483648 }
    let goodAddSimd : SoaVecLoop :=
      { width := .i32x4, op := .wrapAddConst 5, dstOff := 64, srcOff := 64, card := 5 }
    let badOverlapSimd : SoaVecLoop :=
      { width := .i32x4, op := .xorSrc, dstOff := 68, srcOff := 64, card := 8 }
    -- 1. DeclAbi positive + compound enum 12B payload + segment placement + negative rejections
    (buildRichAbi richWorld).isSome = true ∧
    declTyByteSize 16 [{ name := "Pair", body := .recordT [("lo", .i16), ("hi", .i32)] },
                       { name := "BigMsg", body := .enumT [("Va", some (.vec3 .i32)), ("Vb", some (.named "Pair"))] }]
      (.named "BigMsg") = some 16 ∧
    (buildRichAbi badDomWorld).isNone = true ∧
    (flattenDeclTyCols 8 recTypes (.named "Loop") "x").isNone = true ∧
    -- 2. DeclWgslPar non-empty shader + hardened text zero-float audit + Level-2 391 partials + extractParScheduleFromDecl
    ((parScheduleToWgslShader parSched).map (fun s => (s.fns.length, wgslZeroFloatAudit s))) = some (3, true) ∧
    wgslTextZeroFloatAudit "@compute @workgroup_size(256) fn main() { let x: i32 = bitcast<i32>(2147483648u); }" = true ∧
    wgslTextZeroFloatAudit "let x: f32 = 1.0;" = false ∧
    wgslTextZeroFloatAudit "let x = 1.;" = false ∧
    wgslTextZeroFloatAudit "let x = .5;" = false ∧
    wgslTextZeroFloatAudit "let x = 1e5;" = false ∧
    wgslTextZeroFloatAudit "let x = 0x1p0;" = false ∧
    wgslTextZeroFloatAudit "let x = 0x1.p0;" = false ∧
    wgslTextZeroFloatAudit "let x = 0x.ap0;" = false ∧
    wgslTextZeroFloatAudit "let x = 1f;" = false ∧
    wgslTextZeroFloatAudit "let x = 0h;" = false ∧
    wgslTextZeroFloatAudit "let x = sin(y);" = false ∧
    (emitParReduceFinalWgsl .add 391 0 0).isSome = true ∧
    (emitParReduceFinalWgsl .add 65536 0 0).isNone = true ∧
    ((extractParScheduleFromDecl parGoodWorld).map (fun s => s.passes.length)) = some 1 ∧
    (extractParScheduleFromDecl parBadU8World).isNone = true ∧
    (extractParScheduleFromDecl parSlowClkWorld).isNone = true ∧
    (extractParScheduleFromDecl polyWorld).isNone = true ∧
    (emitParPassWgsl badParShift).isNone = true ∧
    (emitParPassWgsl badParSub).isNone = true ∧
    -- 3. DeclPolyTile positive (64^3, 1x1x1, 4^3 prog-coupled) + safe i32 literal wrap + negative rejections
    checkPolyTileCert goodCert = true ∧
    polyTileSharedBytes goodCert = 9216 ∧
    wgslI32Lit (-2147483648) = "bitcast<i32>(2147483648u)" ∧
    wgslI32Lit 3000000000 = "bitcast<i32>(3000000000u)" ∧
    checkPolyTileCertForProg polyWorld cert4x4x4 = true ∧
    checkPolyTileCertForProg polyWorld cert64x1x1 = false ∧
    ((compilePolyTiledWgslShader bigL goodCert).map (fun s => (s.fns.length, wgslZeroFloatAudit s))) = some (1, true) ∧
    ((compilePolyTiledWgslShader bigL deg111Cert).map (fun s => (s.fns.length, wgslZeroFloatAudit s))) = some (1, true) ∧
    checkPolyTileCert badHaloCert = false ∧
    checkPolyTileCert badOverlapCert = false ∧
    checkPolyTileCert badSramCert = false ∧
    checkPolyTileCert badHugeGridCert = false ∧
    -- 4. DeclSimd positive (`wrapAddConst` `N = 5` & `detectSimdLoopsFromDecl`) + negative overlap, alias, idx-mut, bool & slow-clock rejections
    (emitSimdAuditPair bigL goodAddSimd).isSome = true ∧
    (emitSimdAuditPair bigL badOverlapSimd).isNone = true ∧
    ((detectSimdLoopsFromDecl parGoodWorld).map (fun p => p.2.length)) = some 1 ∧
    ((detectSimdLoopsFromDecl simdBadAliasWorld).map (fun p => p.2.length)) = some 0 ∧
    ((detectSimdLoopsFromDecl simdMutIdxWorld).map (fun p => p.2.length)) = some 0 ∧
    ((detectSimdLoopsFromDecl simdBoolWorld).map (fun p => p.2.length)) = some 0 ∧
    ((detectSimdLoopsFromDecl parSlowClkWorld).map (fun p => p.2.length)) = some 0 ∧
    vecLoopIterations goodAddSimd = 2 := by
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide, by decide, by decide⟩

private def av31RotorWorld : DeclProg :=
  { name := "RotorWorld"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 1 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "x", indexSet := "Cell", ty := .i32, initVal := 10 }
      , .fieldDecl { name := "y", indexSet := "Cell", ty := .i32, initVal := 0 }
      , .dynamicsDecl
          { name := "rot90", clk := "fast", locality := 0, rewind := .landauer
            body := [.forEach "c" "Cell"
              [ .shear (.fieldT "x" "c") .addEq (.unop .neg (.indexGet "y" (.var "c")))
              , .shear (.fieldT "y" "c") .addEq (.indexGet "x" (.var "c"))
              , .shear (.fieldT "x" "c") .addEq (.unop .neg (.indexGet "y" (.var "c"))) ]] }
      , .lawDecl
          { name := "sum_bound", clk := none
            expr := .binop .le
              (.soacReduce .add (.lit 0) (.forExpr "c" "Cell"
                (.binop .add (.indexGet "x" (.var "c")) (.indexGet "y" (.var "c")))))
              (.lit 20) }
      , .lawDecl
          { name := "energy_bound", clk := none
            expr := .binop .le
              (.soacReduce .add (.lit 0) (.forExpr "c" "Cell"
                (.binop .add
                  (.binop .mul (.indexGet "x" (.var "c")) (.indexGet "x" (.var "c")))
                  (.binop .mul (.indexGet "y" (.var "c")) (.indexGet "y" (.var "c"))))))
              (.lit 100) } ] }

private def av31SatFluxWorld : DeclProg :=
  { name := "SatFluxCons"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 4 }
      , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
      , .dynamicsDecl
          { name := "saturate", clk := "fast", locality := 1, rewind := .landauer
            body := [.forEdge "u" "v" "Edge" [.flux "heat" "u" "v" (.lit 1000)]] }
      , .lawDecl
          { name := "energy_closed", clk := none
            expr := .binop .eq (.soacReduce .add (.lit 0)
              (.forExpr "c" "Cell" (.indexGet "heat" (.var "c")))) (.lit 400) } ] }

private def av31DupLawWorld : DeclProg :=
  { name := "DupLawCons"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 4 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
      , .lawDecl
          { name := "energy_closed", clk := none
            expr := .binop .eq (.soacReduce .add (.lit 0)
              (.forExpr "c" "Cell" (.indexGet "heat" (.var "c")))) (.lit 400) }
      , .lawDecl
          { name := "energy_closed", clk := none
            expr := .lit 0 } ] }

private def av31ShadowWorld : DeclProg :=
  { name := "ShadowCons"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 4 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
      , .lawDecl
          { name := "energy_closed", clk := none
            expr := .binop .eq (.soacReduce .add (.lit 0)
              (.forExpr "initial_heat" "Cell" (.indexGet "heat" (.var "initial_heat")))) (.lit 400) } ] }

private def av31ConsWorld : DeclProg :=
  { name := "ConsWorld"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 4 }
      , .indexDecl { name := "Edge", kind := .neighbors "Cell" 1 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
      , .stepDecl { name := "energy_norm", params := [("x", .i32)], retTy := .i32, body := .var "x" }
      , .stepDecl { name := "bad_norm", params := [("x", .i32)], retTy := .i32,
                    body := .binop .add (.var "x") (.lit 1) }
      , .dynamicsDecl
          { name := "diffuse", clk := "fast", locality := 1, rewind := .landauer
            body := [.forEdge "u" "v" "Edge"
              [.flux "heat" "u" "v" (.binop .shr (.binop .sub (.unop .prev (.indexGet "heat" (.var "u")))
                (.unop .prev (.indexGet "heat" (.var "v")))) (.lit 2))]] }
      , .lawDecl
          { name := "energy_closed", clk := none
            expr := .binop .eq (.soacReduce .add (.lit 0)
              (.forExpr "c" "Cell" (.call "energy_norm" [.indexGet "heat" (.var "c")]))) (.lit 400) }
      , .lawDecl
          { name := "bad_sum", clk := none
            expr := .binop .eq (.soacReduce .add (.lit 0)
              (.forExpr "c" "Cell" (.indexGet "heat" (.var "c")))) (.lit 999) }
      , .lawDecl
          { name := "bad_helper", clk := none
            expr := .binop .eq (.soacReduce .add (.lit 0)
              (.forExpr "c" "Cell" (.call "bad_norm" [.indexGet "heat" (.var "c")]))) (.lit 400) } ] }

private def av31SabotagedWorld : DeclProg :=
  { name := "SabotagedCons"
    items :=
      [ .indexDecl { name := "Cell", kind := .fin 4 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "heat", indexSet := "Cell", ty := .i32, initVal := 100 }
      , .dynamicsDecl
          { name := "leak", clk := "fast", locality := 0, rewind := .landauer
            body := [.forEach "c" "Cell" [.shear (.fieldT "heat" "c") .addEq (.lit 1)]] }
      , .lawDecl
          { name := "energy_closed", clk := none
            expr := .binop .eq (.soacReduce .add (.lit 0)
              (.forExpr "c" "Cell" (.indexGet "heat" (.var "c")))) (.lit 400) } ] }

private def av31RevPhysWorld : DeclProg :=
  { name := "RevPhys"
    items :=
      [ .indexDecl { name := "Node", kind := .fin 1 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "pos", indexSet := "Node", ty := .i32, initVal := 10 }
      , .fieldDecl { name := "vel", indexSet := "Node", ty := .i32, initVal := 2 }
      , .fieldDecl { name := "accel", indexSet := "Node", ty := .i32, initVal := 3 }
      , .dynamicsDecl
          { name := "phys", clk := "fast", locality := 0, rewind := .landauer
            body := [.forEach "i" "Node"
              [ .shear (.fieldT "vel" "i") .addEq (.indexGet "accel" (.var "i"))
              , .shear (.fieldT "pos" "i") .addEq (.indexGet "vel" (.var "i")) ]] }
      , .probeDecl
          { name := "total_pos", clk := none
            expr := .soacReduce .add (.lit 0) (.forExpr "i" "Node" (.indexGet "pos" (.var "i"))) } ] }

private def av31BadSelfShearWorld : DeclProg :=
  { name := "BadSelfShear"
    items :=
      [ .indexDecl { name := "Node", kind := .fin 2 }
      , .clockDecl { name := "fast", rate := .rate1x }
      , .fieldDecl { name := "pos", indexSet := "Node", ty := .i32, initVal := 1 }
      , .dynamicsDecl
          { name := "bad", clk := "fast", locality := 0, rewind := .landauer
            body := [.forEach "i" "Node"
              [.shear (.fieldT "pos" "i") .addEq (.indexGet "pos" (.var "i"))]] } ] }

private def av31BadSlowAdWorld : DeclProg :=
  { name := "BadSlowAd"
    items :=
      [ .indexDecl { name := "Node", kind := .fin 2 }
      , .clockDecl { name := "slow", rate := .rate4x }
      , .fieldDecl { name := "pos", indexSet := "Node", ty := .i32, initVal := 1 }
      , .fieldDecl { name := "vel", indexSet := "Node", ty := .i32, initVal := 1 }
      , .dynamicsDecl
          { name := "bad", clk := "slow", locality := 0, rewind := .landauer
            body := [.forEach "i" "Node"
              [.shear (.fieldT "pos" "i") .addEq (.indexGet "vel" (.var "i"))]] } ] }

set_option maxRecDepth 8192 in
/-- **Phase 31 Anti-Vacuity Witness (`av_phase31_verify_and_ad`)**:
    Zero-hypothesis concrete positive AND negative witnesses proving:
    1. `DeclVerify` (`InductiveLawCert` bound to real `.Wrela 2.0` `DeclProg`s):
       - Positive & negative Farkas inductive certificates on the 3-shear 90° `av31RotorWorld`
         (`sum_bound`), rejecting negative multipliers and rejecting cross-world certs,
       - Positive & negative SOS `L D L^T` Lyapunov certificates on `av31RotorWorld` (`energy_bound`),
         rejecting non-PSD `d_k < 0` and rejecting cross-world certs,
       - Positive `FluxConservationCert` on `av31ConsWorld` with `energy_norm` identity helper,
         plus `elideProvedLaw` strictly removing the proved `lawDecl`,
       - Negative rejections on sabotaged `shear` dynamics, saturating `flux` (`2147483600`),
         duplicate `law` names, `initial_*` shadowing, wrong sum, and non-identity helper;
    2. `DeclAD` ($O(1)$-memory reversible AD):
       - Positive `extractRevAdFromDecl` & `lowerReversibleAdjointAuto` on `av31RevPhysWorld`
         with explicit `--loss total_pos`, plus rejection of bogus `--loss nonexistent`,
       - Concrete bit-exact rewind & Jacobian-transpose parity over `T = 5` ticks,
       - Negative rejections on self-shear (`dst == src`) and non-`@1x` clock. -/
theorem av_phase31_verify_and_ad :
    let goodFarkas : FarkasInductiveCert :=
      { dim := 2
        invs := [([1, 0], 10), ([-1, 0], 10), ([0, 1], 10), ([0, -1], 10)]
        stepMat := [[0, -1], [1, 0]]
        stepBias := [0, 0]
        law := ([-1, -1], 20)
        initState := [10, 0]
        stepCerts := [([0, 0, 0, 1], 1), ([0, 0, 1, 0], 1), ([1, 0, 0, 0], 1), ([0, 1, 0, 0], 1)]
        lawWeights := [0, 1, 0, 1]
        lawDenom := 1 }
    let badFarkasNegMult : FarkasInductiveCert :=
      { goodFarkas with lawWeights := [0, -1, 0, 1] }
    let goodSos : SosLyapunovCert :=
      { dim := 3
        P := [[0, 0, 0], [0, 1, 0], [0, 0, 1]]
        boundV := 100
        T := [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
        Q := [[0, 0, 0], [0, 1, 0], [0, 0, 1]]
        boundL := 100
        z0 := [1, 10, 0]
        stepDenom := 1
        stepDiag := [0, 0, 0]
        stepCols := [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        lawDenom := 1
        lawScale := 1
        lawDiag := [0, 0, 0]
        lawCols := [[1, 0, 0], [0, 1, 0], [0, 0, 1]] }
    let badSosNonPsd : SosLyapunovCert :=
      { goodSos with stepDiag := [-1, 0, 0] }
    let goodFluxCert : FluxConservationCert := { fieldName := "heat", expectedSum := 400 }
    let badFluxCert : FluxConservationCert := { fieldName := "heat", expectedSum := 999 }
    let sampleAdProg : RevAdProg :=
      { nState := 2, nParam := 1
        ops := [.addParam 1 0 1, .addShear 0 1 1]
        initState := [10, 2], initParams := [3], lossWeights := [1, 0] }
    let x0 : List (BitVec 32) := [10#32, 2#32]
    let dx0 : List (BitVec 32) := [1#32, 0#32]
    let th : List (BitVec 32) := [3#32]
    let dth : List (BitVec 32) := [1#32]
    let yb : List (BitVec 32) := [1#32, 0#32]
    let (_, dxT) := evalDeclForwardAD sampleAdProg 5 x0 dx0 th dth
    let (xRew, xBar0, thBar) := evalDeclReverseAD sampleAdProg 5 x0 th yb
    -- 1. DeclVerify positive + negative witnesses (world-bound!)
    checkInductiveLawCert av31RotorWorld "sum_bound" (.farkasAffine goodFarkas) = true ∧
    checkInductiveLawCert av31RotorWorld "sum_bound" (.farkasAffine badFarkasNegMult) = false ∧
    checkInductiveLawCert av31ConsWorld "energy_closed" (.farkasAffine goodFarkas) = false ∧
    checkInductiveLawCert av31RotorWorld "energy_bound" (.sosLyapunov goodSos) = true ∧
    checkInductiveLawCert av31RotorWorld "energy_bound" (.sosLyapunov badSosNonPsd) = false ∧
    checkInductiveLawCert av31ConsWorld "energy_closed" (.sosLyapunov goodSos) = false ∧
    checkInductiveLawCert av31ConsWorld "energy_closed" (.fluxConservation goodFluxCert) = true ∧
    checkInductiveLawCert av31ConsWorld "bad_sum" (.fluxConservation badFluxCert) = false ∧
    checkInductiveLawCert av31ConsWorld "bad_helper" (.fluxConservation goodFluxCert) = false ∧
    checkInductiveLawCert av31SabotagedWorld "energy_closed" (.fluxConservation goodFluxCert) = false ∧
    checkInductiveLawCert av31SatFluxWorld "energy_closed" (.fluxConservation goodFluxCert) = false ∧
    checkInductiveLawCert av31DupLawWorld "energy_closed" (.fluxConservation goodFluxCert) = false ∧
    checkInductiveLawCert av31ShadowWorld "energy_closed" (.fluxConservation goodFluxCert) = false ∧
    (autoProveFluxLaws av31ConsWorld).length = 3 ∧
    (elideProvedLaw av31ConsWorld "energy_closed" (.fluxConservation goodFluxCert)).items.length = 9 ∧
    -- 2. DeclAD positive + negative witnesses (AuditWasm + AuditWGSL + exact rewind + exact Jacobian)
    checkRevAdProg sampleAdProg = true ∧
    checkRevAdOp 2 1 (.addShear 0 0 1) = false ∧
    xRew = x0 ∧
    dotBv32 yb dxT = dotBv32 xBar0 dx0 + dotBv32 thBar dth ∧
    ((lowerReversibleAdjointAuto av31RevPhysWorld (some "total_pos")).map (fun (L, pr, cp) =>
      (pr.nState, pr.nParam, L.scratchBytes, cp.fns.length, runtimeProgOkBoolLayout L cp))) =
      some (2, 1, 64, 2, true) ∧
    (lowerReversibleAdjointAuto av31RevPhysWorld (some "nonexistent")).isNone = true ∧
    (extractRevAdFromDecl av31BadSelfShearWorld).isNone = true ∧
    (extractRevAdFromDecl av31BadSlowAdWorld).isNone = true := by
  dsimp only
  have hRotEnv : buildDeclEnv av31RotorWorld =
      some
        { indices := [{ name := "Cell", card := 1, diameter := 1 }]
          clocks := [{ name := "fast", rate := .rate1x }]
          fields :=
            [ { name := "x", indexSet := "Cell", ty := .i32 }
            , { name := "y", indexSet := "Cell", ty := .i32 } ] } := by decide
  have hConsEnv : buildDeclEnv av31ConsWorld =
      some
        { indices :=
            [ { name := "Cell", card := 4, diameter := 4 }
            , { name := "Edge", card := 108, diameter := 4, neighborBase := some "Cell", neighborRadius := 1 } ]
          clocks := [{ name := "fast", rate := .rate1x }]
          fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }]
          steps := ["energy_norm", "bad_norm"] } := by decide
  have hSabEnv : buildDeclEnv av31SabotagedWorld =
      some
        { indices := [{ name := "Cell", card := 4, diameter := 4 }]
          clocks := [{ name := "fast", rate := .rate1x }]
          fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hSatEnv : buildDeclEnv av31SatFluxWorld =
      some
        { indices :=
            [ { name := "Cell", card := 4, diameter := 4 }
            , { name := "Edge", card := 108, diameter := 4, neighborBase := some "Cell", neighborRadius := 1 } ]
          clocks := [{ name := "fast", rate := .rate1x }]
          fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hDupEnv : buildDeclEnv av31DupLawWorld =
      some
        { indices := [{ name := "Cell", card := 4, diameter := 4 }]
          clocks := [{ name := "fast", rate := .rate1x }]
          fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hShdEnv : buildDeclEnv av31ShadowWorld =
      some
        { indices := [{ name := "Cell", card := 4, diameter := 4 }]
          clocks := [{ name := "fast", rate := .rate1x }]
          fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } := by decide
  have hRevEnv : buildDeclEnv av31RevPhysWorld =
      some
        { indices := [{ name := "Node", card := 1, diameter := 1 }]
          clocks := [{ name := "fast", rate := .rate1x }]
          fields :=
            [ { name := "pos", indexSet := "Node", ty := .i32 }
            , { name := "vel", indexSet := "Node", ty := .i32 }
            , { name := "accel", indexSet := "Node", ty := .i32 } ] } := by decide
  have hRotChk : checkDeclProg av31RotorWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hRotEnv]; decide
  have hConsChk : checkDeclProg av31ConsWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hConsEnv]; decide
  have hSabChk : checkDeclProg av31SabotagedWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hSabEnv]; decide
  have hSatChk : checkDeclProg av31SatFluxWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hSatEnv]; decide
  have hDupChk : checkDeclProg av31DupLawWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hDupEnv]; decide
  have hShdChk : checkDeclProg av31ShadowWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hShdEnv]; decide
  have hRevChk : checkDeclProg av31RevPhysWorld = true := by
    unfold checkDeclProg checkDeclProgReport; rw [hRevEnv]; decide
  let rotSm := buildSlotMap
    { indices := [{ name := "Cell", card := 1, diameter := 1 }]
      clocks := [{ name := "fast", rate := .rate1x }]
      fields :=
        [ { name := "x", indexSet := "Cell", ty := .i32 }
        , { name := "y", indexSet := "Cell", ty := .i32 } ] } av31RotorWorld
  let consSm := buildSlotMap
    { indices :=
        [ { name := "Cell", card := 4, diameter := 4 }
        , { name := "Edge", card := 108, diameter := 4, neighborBase := some "Cell", neighborRadius := 1 } ]
      clocks := [{ name := "fast", rate := .rate1x }]
      fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }]
      steps := ["energy_norm", "bad_norm"] } av31ConsWorld
  have hRotLay : layoutOfDecl av31RotorWorld =
      some ({ stateBytes := 64, inputBytes := 64, tableBytes := 64, outputBytes := 64,
              evalBytes := 64, scratchBytes := 64, maxAstNodes := 16384 }, rotSm) := by
    unfold layoutOfDecl; rw [hRotEnv]; decide
  have hConsLay : layoutOfDecl av31ConsWorld =
      some ({ stateBytes := 64, inputBytes := 64, tableBytes := 64, outputBytes := 64,
              evalBytes := 64, scratchBytes := 64, maxAstNodes := 16384 }, consSm) := by
    unfold layoutOfDecl; rw [hConsEnv]; decide
  have hSatLay : layoutOfDecl av31SatFluxWorld =
      some ({ stateBytes := 64, inputBytes := 64, tableBytes := 64, outputBytes := 64,
              evalBytes := 64, scratchBytes := 64, maxAstNodes := 16384 },
            buildSlotMap
              { indices :=
                  [ { name := "Cell", card := 4, diameter := 4 }
                  , { name := "Edge", card := 108, diameter := 4, neighborBase := some "Cell", neighborRadius := 1 } ]
                clocks := [{ name := "fast", rate := .rate1x }]
                fields := [{ name := "heat", indexSet := "Cell", ty := .i32 }] } av31SatFluxWorld) := by
    unfold layoutOfDecl; rw [hSatEnv]; decide
  have hRevLay : layoutOfDecl av31RevPhysWorld =
      some ({ stateBytes := 64, inputBytes := 64, tableBytes := 64, outputBytes := 64,
              evalBytes := 64, scratchBytes := 64, maxAstNodes := 16384 },
            buildSlotMap
              { indices := [{ name := "Node", card := 1, diameter := 1 }]
                clocks := [{ name := "fast", rate := .rate1x }]
                fields :=
                  [ { name := "pos", indexSet := "Node", ty := .i32 }
                  , { name := "vel", indexSet := "Node", ty := .i32 }
                  , { name := "accel", indexSet := "Node", ty := .i32 } ] } av31RevPhysWorld) := by
    unfold layoutOfDecl; rw [hRevEnv]; decide
  have hsqrt100 : (Int.toNat 100).sqrt = 10 := by
    change Nat.sqrt 100 = 10
    have h1 := Nat.sqrt_le 100
    have h2 := Nat.lt_succ_sqrt 100
    have hle : Nat.sqrt 100 ≤ 10 := by
      cases Nat.lt_or_ge 10 (Nat.sqrt 100) with
      | inl h => have hm := Nat.mul_le_mul h h; omega
      | inr h => exact h
    have hge : 10 ≤ Nat.sqrt 100 := by
      cases Nat.lt_or_ge (Nat.sqrt 100) 10 with
      | inl h => have hm := Nat.mul_le_mul h h; omega
      | inr h => exact h
    omega
  refine ⟨
    by unfold checkInductiveLawCert checkDeclMatchesFarkas; rw [hRotChk, hRotLay]; decide,
    by unfold checkInductiveLawCert checkDeclMatchesFarkas; rw [hRotChk, hRotLay]; decide,
    by unfold checkInductiveLawCert checkDeclMatchesFarkas; rw [hConsChk, hConsLay]; decide,
    by unfold checkInductiveLawCert checkDeclMatchesSos sosInferBoxBound; rw [hRotChk, hRotLay]; dsimp only; rw [hsqrt100]; decide,
    by unfold checkInductiveLawCert checkDeclMatchesSos sosInferBoxBound; rw [hRotChk, hRotLay]; dsimp only; rw [hsqrt100]; decide,
    by unfold checkInductiveLawCert checkDeclMatchesSos sosInferBoxBound; rw [hConsChk, hConsLay]; dsimp only; rw [hsqrt100]; decide,
    by unfold checkInductiveLawCert checkFluxConservationCert; rw [hConsChk, hConsLay]; decide,
    by unfold checkInductiveLawCert checkFluxConservationCert; rw [hConsChk, hConsLay]; decide,
    by unfold checkInductiveLawCert checkFluxConservationCert; rw [hConsChk, hConsLay]; decide,
    by unfold checkInductiveLawCert checkFluxConservationCert; rw [hSabChk]; unfold layoutOfDecl; rw [hSabEnv]; decide,
    by unfold checkInductiveLawCert checkFluxConservationCert; rw [hSatChk, hSatLay]; decide,
    by unfold checkInductiveLawCert checkFluxConservationCert; rw [hDupChk]; unfold layoutOfDecl; rw [hDupEnv]; decide,
    by unfold checkInductiveLawCert checkFluxConservationCert; rw [hShdChk]; unfold layoutOfDecl; rw [hShdEnv]; decide,
    by unfold autoProveFluxLaws; rw [hConsChk, hConsLay]; dsimp only; unfold checkInductiveLawCert checkFluxConservationCert; rw [hConsChk, hConsLay]; decide,
    by unfold elideProvedLaw checkInductiveLawCert checkFluxConservationCert; rw [hConsChk, hConsLay]; decide,
    by decide, by decide, by decide, by decide,
    by unfold lowerReversibleAdjointAuto extractRevAdFromDecl extractRevAdWithInfo; rw [hRevChk, hRevLay]; decide,
    by unfold lowerReversibleAdjointAuto extractRevAdFromDecl extractRevAdWithInfo; rw [hRevChk, hRevLay]; decide,
    by decide, by decide⟩

end WrelaSpec
