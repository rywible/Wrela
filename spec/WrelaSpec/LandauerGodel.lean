/-
  WrelaSpec.LandauerGodel — Phase 19 Certified Landauer Garbage-Bit Rewind,
  Executable Gödel Machine (`godelSwitchCheck`), and DreamCoder Sleep
  Combinator Promotion (`promoteDefectCombinator`).

  Trusted core theorems (zero `sorry`/`axiom`/`native_decide`/`Float`/`partial`):
  1. `erasedBitsOfStmt`: exact worst-case bit-erasure accounting over `CoreStmt`,
     distinguishing bijective XOR-shear / XOR-swap operations (`0` erased bits)
     from irreversible overwrites and control-flow merges.
  2. `evalStepLogged` & `evalStepUncompute`: Bennett reversible logging of
     minimal overwritten-slice `MemUndo` bit records onto `LandauerTape : List Bool`
     and exact reverse uncomputation.
  3. `evalStepLogged_equiv_evalStep`: logged execution agrees bit-for-bit with
     canonical `evalStep` on final memory and return value.
  4. `landauer_rewind_exact` & `landauer_multitick_rewind_exact`: any terminating
     single-tick or multi-tick logged execution rewinds bit-for-bit back to the
     initial `Mem` and initial `stateHash`.
  5. `bijective_stmt_zero_tape` & `symplectic_shear_zero_tape`: pure bijective
     XOR-shear / XOR-swap statements and modular symplectic shears append `0` bits
     to `LandauerTape` and invert exactly with zero tape.
  6. `LayerAConstraint` & `checkLayerAInvariants`: syntactic constitutional floor
     guard supremacy (floor guard called on every path before any `.output` store,
     immutable floor guard and energy monitor functions, bounded bit erasure,
     immutable ROM prefix).
  7. `godelSwitchCheck` & `godelSwitchCheck_sound`: linear-time proof-carrying
     self-modification checker guaranteeing `ProgRefines`, `RuntimeProgOk`,
     `preservesLayerA`, and bit-exact Wasm compilation (`godelSwitchCheck_compiles_sound`).
  8. `promoteDefectCombinator` & `promoteDefectCombinator_sound`: DreamCoder sleep
     combinator promotion preserving `ProgRefines`, `RuntimeProgOk`, and `preservesLayerA`.
-/
import WrelaSpec.CompileProd
import WrelaSpec.DefectCore

namespace WrelaSpec

/-! ## 1. Exact Landauer Bit-Erasure Metric & Bijective Recognizer -/

mutual
/-- Exact check whether variable `x` occurs free anywhere in `CoreExpr`. -/
def exprMentionsVar (x : String) : CoreExpr → Bool
  | .lit _ _ => false
  | .var n => n == x
  | .binop _ _ a b => exprMentionsVar x a || exprMentionsVar x b
  | .unop _ _ a => exprMentionsVar x a
  | .loadE _ idx _ => exprMentionsVar x idx
  | .sizeOfE _ => false
  | .alignOfE _ => false
  | .offsetOfE _ _ => false
  | .laneE _ a b => exprMentionsVar x a || exprMentionsVar x b
  | .castE _ a => exprMentionsVar x a
  | .enumMk _ _ p => exprMentionsVar x p
  | .structMk _ fs => exprListMentionsVar x fs

def exprListMentionsVar (x : String) : ExprList → Bool
  | .nil => false
  | .cons hd tl => exprMentionsVar x hd || exprListMentionsVar x tl
end

/-- Recognize an unconditionally bijective XOR-shear assignment `x ← x ⊕ rhs`
    where `x` does not occur free in `rhs` and `ty` is a scalar width type. -/
def isBijectiveXorAssign (name : String) (e : CoreExpr) : Bool :=
  match e with
  | .binop ty .bxor (.var v) rhs =>
      ty.isScalar && (v == name) && !exprMentionsVar name rhs
  | .binop ty .bxor rhs (.var v) =>
      ty.isScalar && (v == name) && !exprMentionsVar name rhs
  | _ => false

/-- Recognize statements composed strictly of zero-erasure bijective operations
    (`skip`, bijective XOR-shear / 3-step XOR-swap, `bakeLut`, `returnStmt`, `seq`). -/
def isBijectiveStmt : CoreStmt → Bool
  | .skip => true
  | .bakeLut _ _ => true
  | .assign name e => isBijectiveXorAssign name e
  | .seq a b => isBijectiveStmt a && isBijectiveStmt b
  | _ => false

/-- Worst-case scalar/vector bit-width of an overwritten `CoreExpr` target. -/
def exprTargetBits : CoreExpr → Nat
  | .lit ty _ => ty.sizeOf * 8
  | .binop ty _ _ _ => ty.sizeOf * 8
  | .unop ty _ _ => ty.sizeOf * 8
  | .loadE _ _ ty => ty.sizeOf * 8
  | .castE ty _ => ty.sizeOf * 8
  | .laneE _ _ _ => 128
  | .enumMk ty _ _ => ty.sizeOf * 8
  | .structMk ty _ => ty.sizeOf * 8
  | _ => 64

mutual
/-- Worst-case bit erasure (`erasedBitsOfStmt`) per `CoreStmt`:
    - Bijective XOR-shears & `skip`/`return`/`break`: `0` bits.
    - Irreversible `assign`: bit-width of overwritten local.
    - Irreversible `store`: `ty.sizeOf * 8` overwritten memory bits.
    - Branches / loops / matches: decision bits + worst-case body. -/
def erasedBitsOfStmt : CoreStmt → Nat
  | .skip => 0
  | .breakStmt => 0
  | .returnStmt _ => 0
  | .bakeLut _ _ => 0
  | .assign name e => if isBijectiveXorAssign name e then 0 else exprTargetBits e
  | .store _ _ ty _ => ty.sizeOf * 8
  | .callStmt _ _ _ => 64
  | .assignComptime _ _ _ => 0
  | .comptimeFor _ lo hi body => (hi - lo) * erasedBitsOfStmt body
  | .seq a b => erasedBitsOfStmt a + erasedBitsOfStmt b
  | .ifStmt _ t e => 1 + max (erasedBitsOfStmt t) (erasedBitsOfStmt e)
  | .whileStmt _ b => 1 + erasedBitsOfStmt b
  | .matchStmt _ arms d => 1 + max (erasedBitsOfArms arms) (erasedBitsOfStmt d)
  | .catchBreak b ob => 1 + erasedBitsOfStmt b + erasedBitsOfStmt ob

def erasedBitsOfArms : ArmList → Nat
  | .nil => 0
  | .cons _ body rest => max (erasedBitsOfStmt body) (erasedBitsOfArms rest)
end

theorem bijective_stmt_erasedBits_zero : ∀ (s : CoreStmt), isBijectiveStmt s = true →
    erasedBitsOfStmt s = 0
  | .skip, _ => rfl
  | .bakeLut _ _, _ => rfl
  | .assign name e, hb => by
      unfold isBijectiveStmt at hb
      simp [erasedBitsOfStmt, hb]
  | .seq a b, hb => by
      unfold isBijectiveStmt at hb
      simp only [Bool.and_eq_true] at hb
      simp [erasedBitsOfStmt, bijective_stmt_erasedBits_zero a hb.1, bijective_stmt_erasedBits_zero b hb.2]
  | .store _ _ _ _, hb => by simp [isBijectiveStmt] at hb
  | .callStmt _ _ _, hb => by simp [isBijectiveStmt] at hb
  | .assignComptime _ _ _, hb => by simp [isBijectiveStmt] at hb
  | .comptimeFor _ _ _ _, hb => by simp [isBijectiveStmt] at hb
  | .ifStmt _ _ _, hb => by simp [isBijectiveStmt] at hb
  | .whileStmt _ _, hb => by simp [isBijectiveStmt] at hb
  | .matchStmt _ _ _, hb => by simp [isBijectiveStmt] at hb
  | .breakStmt, hb => by simp [isBijectiveStmt] at hb
  | .catchBreak _ _, hb => by simp [isBijectiveStmt] at hb
  | .returnStmt _, hb => by simp [isBijectiveStmt] at hb

/-! ## 2. Prefix-Free Bit-Level `LandauerTape` Codec (`List Bool`) -/

abbrev LandauerTape := List Bool

/-- Fixed-width `k`-bit LSB-first encoding of a natural number into `List Bool`. -/
def encodeNatBits : Nat → Nat → List Bool
  | 0, _ => []
  | k + 1, n => (n % 2 == 1) :: encodeNatBits k (n / 2)

/-- Inverse decoder for `encodeNatBits k`: consumes exactly `k` bits. -/
def decodeNatBits : Nat → List Bool → Option (Nat × List Bool)
  | 0, bs => some (0, bs)
  | _k + 1, [] => none
  | k + 1, b :: rest =>
      match decodeNatBits k rest with
      | none => none
      | some (v, rem) => some ((if b then 1 else 0) + 2 * v, rem)

private theorem decodeNatBits_encodeNatBits (k n : Nat) (hlt : n < 2 ^ k) (rest : List Bool) :
    decodeNatBits k (encodeNatBits k n ++ rest) = some (n, rest) := by
  induction k generalizing n with
  | zero =>
      have hn : n = 0 := by simp at hlt; omega
      subst hn; rfl
  | succ k ih =>
      simp only [encodeNatBits, List.cons_append, decodeNatBits]
      have hdiv : n / 2 < 2 ^ k := by
        rw [Nat.pow_succ] at hlt; omega
      rw [ih (n / 2) hdiv]
      simp only [Option.some.injEq, Prod.mk.injEq, and_true]
      by_cases hodd : n % 2 = 1
      · simp [hodd]; omega
      · have hev : n % 2 = 0 := by omega
        simp [hev]; omega

def segToNat : Segment → Nat
  | .state => 0
  | .input => 1
  | .table => 2
  | .output => 3
  | .evalSeg => 4
  | .scratch => 5

def natToSeg : Nat → Option Segment
  | 0 => some .state
  | 1 => some .input
  | 2 => some .table
  | 3 => some .output
  | 4 => some .evalSeg
  | 5 => some .scratch
  | _ => none

private theorem natToSeg_segToNat (s : Segment) : natToSeg (segToNat s) = some s := by
  cases s <;> rfl

private theorem segToNat_lt8 (s : Segment) : segToNat s < 2 ^ 3 := by
  cases s <;> decide

def encodeByteListBits : List UInt8 → List Bool
  | [] => []
  | b :: bs => encodeNatBits 8 b.toNat ++ encodeByteListBits bs

def decodeByteListBits : Nat → List Bool → Option (List UInt8 × List Bool)
  | 0, bits => some ([], bits)
  | n + 1, bits =>
      match decodeNatBits 8 bits with
      | none => none
      | some (v, rem) =>
          match decodeByteListBits n rem with
          | none => none
          | some (bs, rem2) => some (UInt8.ofNat v :: bs, rem2)

private theorem decodeByteListBits_encode (bs : List UInt8) (rest : List Bool) :
    decodeByteListBits bs.length (encodeByteListBits bs ++ rest) = some (bs, rest) := by
  induction bs with
  | nil => rfl
  | cons b tl ih =>
      simp only [List.length_cons, encodeByteListBits, List.append_assoc, decodeByteListBits]
      have hlt : b.toNat < 2 ^ 8 := b.toNat_lt
      rw [decodeNatBits_encodeNatBits 8 b.toNat hlt]
      dsimp only
      rw [ih]
      simp [UInt8.ofNat_toNat]

/-- One minimal memory-overwrite undo record: `(seg, off, oldBytes)`. -/
structure MemUndoRecord where
  seg : Segment
  off : Nat
  oldBytes : List UInt8
  deriving DecidableEq, Repr

/-- Prefix-free `List Bool` encoding of a `MemUndoRecord`:
    `[true] ++ seg(3b) ++ off(32b) ++ len(8b) ++ oldBytes(8*len b)`. -/
def encodeMemUndo (r : MemUndoRecord) : List Bool :=
  true :: (encodeNatBits 3 (segToNat r.seg) ++
    encodeNatBits 32 r.off ++
    encodeNatBits 8 r.oldBytes.length ++
    encodeByteListBits r.oldBytes)

/-- Decode one `MemUndoRecord` from the head of a `LandauerTape` (after consuming `true`). -/
def decodeMemUndoBody (bits : List Bool) : Option (MemUndoRecord × List Bool) :=
  match decodeNatBits 3 bits with
  | none => none
  | some (sNat, rem1) =>
      match natToSeg sNat with
      | none => none
      | some seg =>
          match decodeNatBits 32 rem1 with
          | none => none
          | some (off, rem2) =>
              match decodeNatBits 8 rem2 with
              | none => none
              | some (len, rem3) =>
                  match decodeByteListBits len rem3 with
                  | none => none
                  | some (bs, rem4) => some ({ seg := seg, off := off, oldBytes := bs }, rem4)

private theorem decodeMemUndoBody_encode (r : MemUndoRecord)
    (hoff : r.off < 2 ^ 32) (hlen : r.oldBytes.length < 2 ^ 8) (rest : List Bool) :
    decodeMemUndoBody
      (encodeNatBits 3 (segToNat r.seg) ++ encodeNatBits 32 r.off ++
        encodeNatBits 8 r.oldBytes.length ++ encodeByteListBits r.oldBytes ++ rest) =
      some (r, rest) := by
  unfold decodeMemUndoBody
  simp only [List.append_assoc]
  rw [decodeNatBits_encodeNatBits 3 (segToNat r.seg) (segToNat_lt8 r.seg)]
  dsimp only
  rw [natToSeg_segToNat r.seg]
  dsimp only
  rw [decodeNatBits_encodeNatBits 32 r.off hoff]
  dsimp only
  rw [decodeNatBits_encodeNatBits 8 r.oldBytes.length hlen]
  dsimp only
  rw [decodeByteListBits_encode r.oldBytes rest]

/-! ## 3. Exact `writeSegBytes` Reversibility Lemma -/

private theorem setSeg_setSeg_eq (m : Mem) (seg : Segment) (a b : ByteArray) :
    setSeg (setSeg m seg a) seg b = setSeg m seg b := by
  cases m; cases seg <;> rfl

private theorem setSeg_getSeg_self (m : Mem) (seg : Segment) :
    setSeg m seg (getSeg m seg) = m := by
  cases m; cases seg <;> rfl

/-- Overwriting a slice `[off, off + len)` and then writing back the original
    `oldBytes = (cur.drop off).take len` restores `Mem` **bit-for-bit**! -/
theorem writeSegBytes_undo_exact (m : Mem) (s : SliceRef) (newBytes : List UInt8)
    (hinb : s.inBounds m = true) (hlen : newBytes.length = s.len) :
    let oldBytes := ((byteList (getSeg m s.seg)).drop s.off).take s.len
    writeSegBytes (writeSegBytes m s newBytes) s oldBytes = m := by
  intro oldBytes
  have hle : s.off + s.len ≤ (byteList (getSeg m s.seg)).length := by
    unfold SliceRef.inBounds at hinb
    exact of_decide_eq_true hinb
  have holdLen : oldBytes.length = s.len := by
    dsimp only [oldBytes]
    rw [List.length_take, List.length_drop]
    omega
  unfold writeSegBytes
  dsimp only
  rw [getSeg_setSeg_self, setSeg_setSeg_eq, byteList_ofBytesList]
  have hcur_eq : ∀ (cur : List UInt8), s.off + s.len ≤ cur.length →
      let ob := (cur.drop s.off).take s.len
      (cur.take s.off ++ newBytes ++ cur.drop (s.off + newBytes.length)).take s.off ++ ob ++
      (cur.take s.off ++ newBytes ++ cur.drop (s.off + newBytes.length)).drop (s.off + ob.length) = cur := by
    intro cur hcurLen ob
    have hobLen : ob.length = s.len := by
      dsimp only [ob]; rw [List.length_take, List.length_drop]; omega
    have htakeLen : (cur.take s.off).length = s.off := List.length_take_of_le (by omega)
    have htake : (cur.take s.off ++ newBytes ++ cur.drop (s.off + newBytes.length)).take s.off =
        cur.take s.off := by
      rw [List.append_assoc, List.take_append_of_le_length (by omega),
        List.take_of_length_le (by omega)]
    have hdrop : (cur.take s.off ++ newBytes ++ cur.drop (s.off + newBytes.length)).drop
        (s.off + ob.length) = cur.drop (s.off + s.len) := by
      have hpre : (cur.take s.off ++ newBytes).length = s.off + ob.length := by
        rw [List.length_append, htakeLen, hlen, hobLen]
      rw [List.drop_append_of_le_length (by omega), List.drop_of_length_le (by omega),
        List.nil_append, hlen]
    rw [htake, hdrop]
    dsimp only [ob]
    rw [List.append_assoc, ← List.drop_drop, List.take_append_drop, List.take_append_drop]
  rw [hcur_eq (byteList (getSeg m s.seg)) hle, ofBytesList_byteList, setSeg_getSeg_self]

/-! ## 4. Bennett Logged Evaluator (`evalStepLogged`) & Exact Uncompute (`evalStepUncompute`) -/

/-- Exact reverse replay of `LandauerTape` (`List Bool`) memory undo records.
    Recursively consumes `true :: <MemUndoRecord>` entries from head to tail until
    `[]`, restoring every overwritten byte slice in reverse chronological order.
    Returns `none` if the tape is malformed or truncated! -/
def unwindLandauerTape (fuel : Nat) (mem : Mem) : LandauerTape → Option Mem
  | [] => some mem
  | false :: _ => none
  | true :: rest =>
      match fuel with
      | 0 => none
      | fuel' + 1 =>
          match decodeMemUndoBody rest with
          | none => none
          | some (uRec, rem) =>
              let sl : SliceRef := { seg := uRec.seg, off := uRec.off, len := uRec.oldBytes.length, isMut := true }
              unwindLandauerTape fuel' (writeSegBytes mem sl uRec.oldBytes) rem

/-- Top-level `evalStepUncompute`: pops minimal overwrite bits from `tape'` to invert
    the logged execution on `mem'` back to the initial `Mem`. -/
def evalStepUncompute (_prog : CoreProg) (mem' : Mem) (tape' : LandauerTape) : Option Mem :=
  unwindLandauerTape tape'.length mem' tape'

private theorem unwindLandauerTape_mono (f1 f2 : Nat) (hle : f1 ≤ f2)
    (mem : Mem) (tape : LandauerTape) (m0 : Mem)
    (h : unwindLandauerTape f1 mem tape = some m0) :
    unwindLandauerTape f2 mem tape = some m0 := by
  induction f1 generalizing f2 mem tape with
  | zero =>
      cases tape with
      | nil => simpa [unwindLandauerTape] using h
      | cons b rest => cases b <;> simp [unwindLandauerTape] at h
  | succ f1 ih =>
      cases f2 with
      | zero => omega
      | succ f2 =>
          cases tape with
          | nil => simpa [unwindLandauerTape] using h
          | cons b rest =>
              cases b with
              | false => simp [unwindLandauerTape] at h
              | true =>
                  unfold unwindLandauerTape at h ⊢
                  cases hd : decodeMemUndoBody rest with
                  | none => simp [hd] at h
                  | some p =>
                      simp only [hd] at h ⊢
                      exact ih f2 (by omega) _ p.2 h

private theorem unwindLandauerTape_push (f : Nat) (r : MemUndoRecord)
    (hoff : r.off < 2 ^ 32) (hlen : r.oldBytes.length < 2 ^ 8)
    (mAfter mBefore m0 : Mem) (tape : LandauerTape)
    (hundo : writeSegBytes mAfter { seg := r.seg, off := r.off, len := r.oldBytes.length, isMut := true } r.oldBytes = mBefore)
    (hrest : unwindLandauerTape f mBefore tape = some m0) :
    unwindLandauerTape (f + 1) mAfter (encodeMemUndo r ++ tape) = some m0 := by
  unfold encodeMemUndo
  simp only [List.cons_append, unwindLandauerTape]
  rw [decodeMemUndoBody_encode r hoff hlen tape]
  dsimp only
  rw [hundo]
  exact hrest

mutual
/-- Bennett-logged statement evaluator: executes identically to `evalStmt`, pushing
    ONLY minimal overwritten-slice `MemUndoRecord` bits onto `tape : LandauerTape`
    when a `store` mutates memory (pushing `0` bits on pure/bijective steps or
    no-op stores where `oldBytes == newBytes`). -/
def evalStmtLogged (prog : CoreProg) : Nat → FnKind → List SliceRef →
    Env → Mem → LandauerTape → CoreStmt →
    Option (Env × Mem × LandauerTape × Flow)
  | 0, _, _, _, _, _, _ => none
  | fuel + 1, kind, slices, env, mem, tape, stmt =>
    match stmt with
    | .skip => some (env, mem, tape, .normal)
    | .seq a b =>
        match evalStmtLogged prog fuel kind slices env mem tape a with
        | none => none
        | some (e1, m1, t1, .breakF) => some (e1, m1, t1, .breakF)
        | some (e1, m1, t1, .returnF v) => some (e1, m1, t1, .returnF v)
        | some (e1, m1, t1, .normal) =>
            evalStmtLogged prog fuel kind slices e1 m1 t1 b
    | .assign name e =>
        match evalExpr kind slices env mem e with
        | none => none
        | some (v, _) => some (envSet env name v, mem, tape, .normal)
    | .store slice idx ty e =>
        match evalExpr kind slices env mem idx,
              evalExpr kind slices env mem e with
        | some (vi, _), some (ve, _) =>
            match scalarOf vi, scalarOf ve with
            | some bi, some be =>
                let eff : SliceRef := { slice with off := slice.off + bi.toNat, len := ty.sizeOf }
                let others := slices.filter (fun o => !(o == slice))
                if bi.toNat + ty.sizeOf ≤ slice.len then
                  if eff.off < 2 ^ 32 && eff.len < 2 ^ 8 then
                    let newBs := encodeScalar ty be
                    match storeBytes kind mem eff newBs others with
                    | none => none
                    | some m2 =>
                        let oldBytes := ((byteList (getSeg mem eff.seg)).drop eff.off).take eff.len
                        let tape' :=
                          if oldBytes == byteList newBs then tape
                          else encodeMemUndo { seg := eff.seg, off := eff.off, oldBytes := oldBytes } ++ tape
                        some (env, m2, tape', .normal)
                  else none
                else none
            | _, _ => none
        | _, _ => none
    | .callStmt fn args result =>
        match lookupFn prog fn with
        | none => none
        | some callee =>
            match evalExprList kind slices env mem args with
            | none => none
            | some (vals, _) =>
                match evalStmtLogged prog fuel callee.kind (callee.slices ++ slices)
                    (envInit callee vals) mem tape callee.body with
                | none => none
                | some (_, m2, t2, .returnF v) => some (envSet env result v, m2, t2, .normal)
                | some (_, m2, t2, .normal) => some (envSet env result .voidVal, m2, t2, .normal)
                | some (_, _, _, .breakF) => none
    | .assignComptime name fn args =>
        match lookupFn prog fn with
        | none => none
        | some callee =>
            if !callee.isComptime then none
            else
              match evalExprList kind slices env mem args with
              | none => none
              | some (vals, _) =>
                  match evalStmtLogged prog fuel callee.kind (callee.slices ++ slices)
                      (envInit callee vals) mem tape callee.body with
                  | none => none
                  | some (_, m2, t2, .returnF v) => some (envSet env name v, m2, t2, .normal)
                  | some (_, m2, t2, .normal) => some (envSet env name .voidVal, m2, t2, .normal)
                  | some (_, _, _, .breakF) => none
    | .comptimeFor var lo hi body =>
        let env1 := envSet env var (.scalar (BitVec.ofNat 128 lo))
        let cond : CoreExpr :=
          .binop .i64 .lt (.var var) (.lit .i64 (BitVec.ofNat 128 hi))
        let body' : CoreStmt := .seq body
          (.assign var (.binop .i64 .add (.var var) (.lit .i64 1)))
        evalWhileLogged prog fuel kind slices env1 mem tape cond body'
    | .bakeLut _ _ => some (env, mem, tape, .normal)
    | .ifStmt cond t e =>
        match evalExpr kind slices env mem cond with
        | none => none
        | some (vc, _) =>
            match scalarOf vc with
            | none => none
            | some bc =>
                if bc = 0 then evalStmtLogged prog fuel kind slices env mem tape e
                else evalStmtLogged prog fuel kind slices env mem tape t
    | .whileStmt cond body =>
        evalWhileLogged prog fuel kind slices env mem tape cond body
    | .matchStmt scrut arms d =>
        match evalExpr kind slices env mem scrut with
        | none => none
        | some (vs, _) =>
            let tagOpt : Option Nat := match vs with
              | .enumVal t _ => some t
              | .scalar b => some b.toNat
              | _ => none
            match tagOpt with
            | none => none
            | some tag =>
                match findArm arms tag with
                | some body => evalStmtLogged prog fuel kind slices env mem tape body
                | none => evalStmtLogged prog fuel kind slices env mem tape d
    | .catchBreak body onBreak =>
        match evalStmtLogged prog fuel kind slices env mem tape body with
        | none => none
        | some (e1, m1, t1, .breakF) =>
            evalStmtLogged prog fuel kind slices e1 m1 t1 onBreak
        | some (e1, m1, t1, f) => some (e1, m1, t1, f)
    | .breakStmt => some (env, mem, tape, .breakF)
    | .returnStmt e =>
        match evalExpr kind slices env mem e with
        | none => none
        | some (v, _) => some (env, mem, tape, .returnF v)

def evalWhileLogged (prog : CoreProg) : Nat → FnKind → List SliceRef →
    Env → Mem → LandauerTape → CoreExpr → CoreStmt →
    Option (Env × Mem × LandauerTape × Flow)
  | 0, _, _, _, _, _, _, _ => none
  | fuel + 1, kind, slices, env, mem, tape, cond, body =>
      match evalExpr kind slices env mem cond with
      | none => none
      | some (vc, _) =>
          match scalarOf vc with
          | none => none
          | some bc =>
              if bc = 0 then some (env, mem, tape, .normal)
              else
                match evalStmtLogged prog fuel kind slices env mem tape body with
                | none => none
                | some (e1, m1, t1, .breakF) => some (e1, m1, t1, .normal)
                | some (e1, m1, t1, .returnF v) => some (e1, m1, t1, .returnF v)
                | some (e1, m1, t1, .normal) =>
                    evalWhileLogged prog fuel kind slices e1 m1 t1 cond body
end

/-- Top-level `evalStepLogged`: runs function `fnName` with zero-initialized params
    logging minimal overwritten-memory undo bits onto `tape`. -/
def evalStepLogged (prog : CoreProg) (fnName : String) (mem : Mem)
    (tape : LandauerTape) (fuel : Nat) : Option (Mem × LandauerTape × Val) :=
  match lookupFn prog fnName with
  | none => none
  | some f =>
      match evalStmtLogged prog fuel f.kind f.slices (envInit f []) mem tape f.body with
      | none => none
      | some (_, m2, t2, .returnF v) => some (m2, t2, v)
      | some (_, m2, t2, .normal) => some (m2, t2, .voidVal)
      | some (_, _, _, .breakF) => none

/-- Multi-tick `evalStepsLogged`: runs `fnName` across a sequence of `input` buffers,
    accumulating a single unified `LandauerTape` across all ticks. -/
def evalStepsLogged (prog : CoreProg) (fnName : String) (mem : Mem)
    (tape : LandauerTape) (fuel : Nat) : Nat → Option (Mem × LandauerTape)
  | 0 => some (mem, tape)
  | n + 1 =>
      match evalStepLogged prog fnName mem tape fuel with
      | none => none
      | some (m1, t1, _) => evalStepsLogged prog fnName m1 t1 fuel n

/-! ### Exact Rewind & Equivalence Proofs -/

private theorem storeBytes_some_decomp (k : FnKind) (m : Mem) (s : SliceRef)
    (bs : ByteArray) (others : List SliceRef) (m2 : Mem)
    (h : storeBytes k m s bs others = some m2) :
    s.inBounds m = true ∧ (byteList bs).length = s.len ∧ m2 = writeSegBytes m s (byteList bs) := by
  unfold storeBytes storeBytesDisjoint at h
  split at h
  · rename_i hcond
    simp only [Option.some.injEq] at h
    simp only [Bool.and_eq_true, beq_iff_eq] at hcond
    exact ⟨hcond.1.1.2, hcond.1.2, h.symm⟩
  · simp at h

private theorem writeSegBytes_noop_eq (m : Mem) (s : SliceRef) (newBytes : List UInt8)
    (hinb : s.inBounds m = true)
    (heq : ((byteList (getSeg m s.seg)).drop s.off).take s.len = newBytes) :
    writeSegBytes m s newBytes = m := by
  have hle : s.off + s.len ≤ (byteList (getSeg m s.seg)).length := by
    unfold SliceRef.inBounds at hinb; exact of_decide_eq_true hinb
  have hlen : newBytes.length = s.len := by
    rw [← heq, List.length_take, List.length_drop]; omega
  unfold writeSegBytes
  dsimp only
  rw [hlen, ← heq]
  have hreconst : ∀ (cur : List UInt8),
      cur.take s.off ++ (cur.drop s.off).take s.len ++ cur.drop (s.off + s.len) = cur := by
    intro cur
    rw [List.append_assoc, ← List.drop_drop, List.take_append_drop, List.take_append_drop]
  rw [hreconst (byteList (getSeg m s.seg)), ofBytesList_byteList, setSeg_getSeg_self]

/-- Core Landauer invariant: whenever `evalStmtLogged` transitions `(mem, tape)` to
    `(mem', tape')`, `tape' = delta ++ tape` where `unwindLandauerTape delta.length mem' tape'`
    reduces cleanly to `unwindLandauerTape ... mem tape` (i.e. undoing `delta` restores `mem`!). -/
def TapeUndoes (mem mem' : Mem) (tape tape' : LandauerTape) : Prop :=
  ∃ delta : LandauerTape,
    tape' = delta ++ tape ∧
    ∀ (f : Nat) (m0 : Mem),
      unwindLandauerTape f mem tape = some m0 →
      unwindLandauerTape (delta.length + f) mem' tape' = some m0

private theorem tapeUndoes_refl (mem : Mem) (tape : LandauerTape) :
    TapeUndoes mem mem tape tape :=
  ⟨[], rfl, fun f m0 h => by simpa using h⟩

private theorem tapeUndoes_trans {m1 m2 m3 : Mem} {t1 t2 t3 : LandauerTape}
    (h12 : TapeUndoes m1 m2 t1 t2) (h23 : TapeUndoes m2 m3 t2 t3) :
    TapeUndoes m1 m3 t1 t3 := by
  obtain ⟨d1, ht2, hu1⟩ := h12
  obtain ⟨d2, ht3, hu2⟩ := h23
  refine ⟨d2 ++ d1, by rw [ht3, ht2, List.append_assoc], fun f m0 hm0 => ?_⟩
  have h1 := hu1 f m0 hm0
  have h2 := hu2 (d1.length + f) m0 h1
  simpa [List.length_append, Nat.add_assoc] using h2

private theorem evalStmtLogged_and_while_tapeUndoes (prog : CoreProg) (fuel : Nat) :
    (∀ kind slices env mem tape stmt env' mem' tape' flow,
      evalStmtLogged prog fuel kind slices env mem tape stmt = some (env', mem', tape', flow) →
      TapeUndoes mem mem' tape tape') ∧
    (∀ kind slices env mem tape cond body env' mem' tape' flow,
      evalWhileLogged prog fuel kind slices env mem tape cond body = some (env', mem', tape', flow) →
      TapeUndoes mem mem' tape tape') := by
  induction fuel with
  | zero =>
      constructor
      · intro _ _ _ _ _ _ _ _ _ _ h; simp [evalStmtLogged] at h
      · intro _ _ _ _ _ _ _ _ _ _ _ h; simp [evalWhileLogged] at h
  | succ fuel ih =>
      obtain ⟨ihStmt, ihWhile⟩ := ih
      constructor
      · intro kind slices env mem tape stmt env' mem' tape' flow h
        cases stmt with
        | skip =>
            simp only [evalStmtLogged, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨_, rfl, rfl, _⟩ := h
            exact tapeUndoes_refl mem tape
        | breakStmt =>
            simp only [evalStmtLogged, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨_, rfl, rfl, _⟩ := h
            exact tapeUndoes_refl mem tape
        | bakeLut _ _ =>
            simp only [evalStmtLogged, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨_, rfl, rfl, _⟩ := h
            exact tapeUndoes_refl mem tape
        | assign name e =>
            unfold evalStmtLogged at h
            cases he : evalExpr kind slices env mem e with
            | none => simp [he] at h
            | some p =>
                simp only [he, Option.some.injEq, Prod.mk.injEq] at h
                obtain ⟨_, rfl, rfl, _⟩ := h
                exact tapeUndoes_refl mem tape
        | returnStmt e =>
            unfold evalStmtLogged at h
            cases he : evalExpr kind slices env mem e with
            | none => simp [he] at h
            | some p =>
                simp only [he, Option.some.injEq, Prod.mk.injEq] at h
                obtain ⟨_, rfl, rfl, _⟩ := h
                exact tapeUndoes_refl mem tape
        | seq a b =>
            unfold evalStmtLogged at h
            cases ha : evalStmtLogged prog fuel kind slices env mem tape a with
            | none => simp [ha] at h
            | some r1 =>
                obtain ⟨e1, m1, t1, fl1⟩ := r1
                have hu1 := ihStmt kind slices env mem tape a e1 m1 t1 fl1 ha
                cases fl1 with
                | breakF =>
                    simp only [ha, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨_, rfl, rfl, _⟩ := h
                    exact hu1
                | returnF v =>
                    simp only [ha, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨_, rfl, rfl, _⟩ := h
                    exact hu1
                | normal =>
                    simp only [ha] at h
                    exact tapeUndoes_trans hu1 (ihStmt kind slices e1 m1 t1 b env' mem' tape' flow h)
        | store slice idx ty e =>
            unfold evalStmtLogged at h
            cases hi : evalExpr kind slices env mem idx with
            | none => simp [hi] at h
            | some pi =>
                cases he : evalExpr kind slices env mem e with
                | none => simp [hi, he] at h
                | some pe =>
                    simp only [hi, he] at h
                    cases hsi : scalarOf pi.1 with
                    | none => simp [hsi] at h
                    | some bi =>
                        cases hse : scalarOf pe.1 with
                        | none => simp [hsi, hse] at h
                        | some be =>
                            simp only [hsi, hse] at h
                            split at h
                            · split at h
                              · rename_i hbounds
                                simp only [Bool.and_eq_true, decide_eq_true_eq] at hbounds
                                cases hst : storeBytes kind mem
                                    { slice with off := slice.off + bi.toNat, len := ty.sizeOf }
                                    (encodeScalar ty be) (slices.filter (fun o => !(o == slice))) with
                                | none => simp [hst] at h
                                | some m2 =>
                                    simp only [hst, Option.some.injEq, Prod.mk.injEq] at h
                                    obtain ⟨_, rfl, rfl, _⟩ := h
                                    obtain ⟨hinb, hlen, hm2⟩ := storeBytes_some_decomp _ _ _ _ _ _ hst
                                    let eff : SliceRef := { slice with off := slice.off + bi.toNat, len := ty.sizeOf }
                                    let oldBytes := ((byteList (getSeg mem eff.seg)).drop eff.off).take eff.len
                                    change TapeUndoes mem m2 tape
                                      (if oldBytes == byteList (encodeScalar ty be) then tape
                                       else encodeMemUndo { seg := eff.seg, off := eff.off, oldBytes := oldBytes } ++ tape)
                                    by_cases hsame : (oldBytes == byteList (encodeScalar ty be)) = true
                                    · simp only [hsame, ↓reduceIte]
                                      have heqBs : oldBytes = byteList (encodeScalar ty be) := beq_iff_eq.mp hsame
                                      have hnoop : m2 = mem := by
                                        rw [hm2]; exact writeSegBytes_noop_eq mem eff _ hinb heqBs
                                      rw [hnoop]; exact tapeUndoes_refl mem tape
                                    · simp only [hsame, Bool.false_eq_true, ↓reduceIte]
                                      let uRec : MemUndoRecord := { seg := eff.seg, off := eff.off, oldBytes := oldBytes }
                                      have hle : eff.off + eff.len ≤ (byteList (getSeg mem eff.seg)).length := by
                                        unfold SliceRef.inBounds at hinb; exact of_decide_eq_true hinb
                                      have holdLen : oldBytes.length = eff.len := by
                                        dsimp only [oldBytes]; rw [List.length_take, List.length_drop]; omega
                                      have hundo : writeSegBytes m2
                                          { seg := uRec.seg, off := uRec.off, len := uRec.oldBytes.length, isMut := true }
                                          uRec.oldBytes = mem := by
                                        rw [hm2]
                                        have hsl : writeSegBytes (writeSegBytes mem eff (byteList (encodeScalar ty be)))
                                            { seg := uRec.seg, off := uRec.off, len := uRec.oldBytes.length, isMut := true }
                                            uRec.oldBytes =
                                            writeSegBytes (writeSegBytes mem eff (byteList (encodeScalar ty be)))
                                            eff oldBytes := by
                                          rfl
                                        rw [hsl]
                                        exact writeSegBytes_undo_exact mem eff (byteList (encodeScalar ty be)) hinb hlen
                                      refine ⟨encodeMemUndo uRec, rfl, fun f m0 hm0 => ?_⟩
                                      have h1 := unwindLandauerTape_push f uRec hbounds.1
                                        (by rw [holdLen]; exact hbounds.2) m2 mem m0 tape hundo hm0
                                      have hge : f + 1 ≤ (encodeMemUndo uRec).length + f := by
                                        simp only [encodeMemUndo, List.length_cons]; omega
                                      exact unwindLandauerTape_mono (f + 1) _ hge m2 (encodeMemUndo uRec ++ tape) m0 h1
                              · simp at h
                            · simp at h
        | callStmt fn args result =>
            unfold evalStmtLogged at h
            cases hlu : lookupFn prog fn with
            | none => simp [hlu] at h
            | some callee =>
                simp only [hlu] at h
                cases hargs : evalExprList kind slices env mem args with
                | none => simp [hargs] at h
                | some pa =>
                    simp only [hargs] at h
                    cases hc : evalStmtLogged prog fuel callee.kind (callee.slices ++ slices)
                        (envInit callee pa.1) mem tape callee.body with
                    | none => simp [hc] at h
                    | some rc =>
                        obtain ⟨ec, mc, tc, flc⟩ := rc
                        have huc := ihStmt callee.kind (callee.slices ++ slices)
                          (envInit callee pa.1) mem tape callee.body ec mc tc flc hc
                        cases flc with
                        | returnF v =>
                            simp only [hc, Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨_, rfl, rfl, _⟩ := h; exact huc
                        | normal =>
                            simp only [hc, Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨_, rfl, rfl, _⟩ := h; exact huc
                        | breakF => simp [hc] at h
        | assignComptime name fn args =>
            unfold evalStmtLogged at h
            cases hlu : lookupFn prog fn with
            | none => simp [hlu] at h
            | some callee =>
                simp only [hlu] at h
                split at h
                · simp at h
                · cases hargs : evalExprList kind slices env mem args with
                  | none => simp [hargs] at h
                  | some pa =>
                      simp only [hargs] at h
                      cases hc : evalStmtLogged prog fuel callee.kind (callee.slices ++ slices)
                          (envInit callee pa.1) mem tape callee.body with
                      | none => simp [hc] at h
                      | some rc =>
                          obtain ⟨ec, mc, tc, flc⟩ := rc
                          have huc := ihStmt callee.kind (callee.slices ++ slices)
                            (envInit callee pa.1) mem tape callee.body ec mc tc flc hc
                          cases flc with
                          | returnF v =>
                              simp only [hc, Option.some.injEq, Prod.mk.injEq] at h
                              obtain ⟨_, rfl, rfl, _⟩ := h; exact huc
                          | normal =>
                              simp only [hc, Option.some.injEq, Prod.mk.injEq] at h
                              obtain ⟨_, rfl, rfl, _⟩ := h; exact huc
                          | breakF => simp [hc] at h
        | comptimeFor var lo hi body =>
            unfold evalStmtLogged at h
            exact ihWhile kind slices _ mem tape _ _ env' mem' tape' flow h
        | ifStmt cond t e =>
            unfold evalStmtLogged at h
            cases hc : evalExpr kind slices env mem cond with
            | none => simp [hc] at h
            | some pc =>
                simp only [hc] at h
                cases hsc : scalarOf pc.1 with
                | none => simp [hsc] at h
                | some bc =>
                    simp only [hsc] at h
                    split at h
                    · exact ihStmt kind slices env mem tape e env' mem' tape' flow h
                    · exact ihStmt kind slices env mem tape t env' mem' tape' flow h
        | whileStmt cond body =>
            unfold evalStmtLogged at h
            exact ihWhile kind slices env mem tape cond body env' mem' tape' flow h
        | matchStmt scrut arms d =>
            unfold evalStmtLogged at h
            cases hs : evalExpr kind slices env mem scrut with
            | none => simp [hs] at h
            | some ps =>
                simp only [hs] at h
                cases htag : (match ps.1 with | .enumVal t _ => some t | .scalar b => some b.toNat | _ => none) with
                | none => simp [htag] at h
                | some tag =>
                    simp only [htag] at h
                    cases ha : findArm arms tag with
                    | some body =>
                        simp only [ha] at h
                        exact ihStmt kind slices env mem tape body env' mem' tape' flow h
                    | none =>
                        simp only [ha] at h
                        exact ihStmt kind slices env mem tape d env' mem' tape' flow h
        | catchBreak body onBreak =>
            unfold evalStmtLogged at h
            cases hb : evalStmtLogged prog fuel kind slices env mem tape body with
            | none => simp [hb] at h
            | some rb =>
                obtain ⟨e1, m1, t1, fl1⟩ := rb
                have hu1 := ihStmt kind slices env mem tape body e1 m1 t1 fl1 hb
                cases fl1 with
                | breakF =>
                    simp only [hb] at h
                    exact tapeUndoes_trans hu1 (ihStmt kind slices e1 m1 t1 onBreak env' mem' tape' flow h)
                | normal =>
                    simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨_, rfl, rfl, _⟩ := h; exact hu1
                | returnF v =>
                    simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨_, rfl, rfl, _⟩ := h; exact hu1
      · intro kind slices env mem tape cond body env' mem' tape' flow h
        unfold evalWhileLogged at h
        cases hc : evalExpr kind slices env mem cond with
        | none => simp [hc] at h
        | some pc =>
            simp only [hc] at h
            cases hsc : scalarOf pc.1 with
            | none => simp [hsc] at h
            | some bc =>
                simp only [hsc] at h
                split at h
                · simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨_, rfl, rfl, _⟩ := h
                  exact tapeUndoes_refl mem tape
                · cases hb : evalStmtLogged prog fuel kind slices env mem tape body with
                  | none => simp [hb] at h
                  | some rb =>
                      obtain ⟨e1, m1, t1, fl1⟩ := rb
                      have hu1 := ihStmt kind slices env mem tape body e1 m1 t1 fl1 hb
                      cases fl1 with
                      | breakF =>
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨_, rfl, rfl, _⟩ := h; exact hu1
                      | returnF v =>
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨_, rfl, rfl, _⟩ := h; exact hu1
                      | normal =>
                          simp only [hb] at h
                          exact tapeUndoes_trans hu1 (ihWhile kind slices e1 m1 t1 cond body env' mem' tape' flow h)

/-- **Landauer Exact Rewind Theorem (`landauer_rewind_exact`)**:
    For ANY terminating logged execution `(mem', tape', v) = evalStepLogged prog fnName mem [] fuel`,
    uncomputing `mem'` with `tape'` restores `mem` **bit-for-bit** and reproduces `stateHash mem`! -/
theorem landauer_rewind_exact (prog : CoreProg) (fnName : String)
    (mem mem' : Mem) (tape' : LandauerTape) (v : Val) (fuel : Nat)
    (h : evalStepLogged prog fnName mem [] fuel = some (mem', tape', v)) :
    evalStepUncompute prog mem' tape' = some mem ∧
    ∃ m0, evalStepUncompute prog mem' tape' = some m0 ∧ stateHash m0 = stateHash mem := by
  unfold evalStepLogged at h
  cases hlu : lookupFn prog fnName with
  | none => simp [hlu] at h
  | some f =>
      simp only [hlu] at h
      cases hs : evalStmtLogged prog fuel f.kind f.slices (envInit f []) mem [] f.body with
      | none => simp [hs] at h
      | some rs =>
          obtain ⟨e2, m2, t2, fl2⟩ := rs
          have hu := (evalStmtLogged_and_while_tapeUndoes prog fuel).1
            f.kind f.slices (envInit f []) mem [] f.body e2 m2 t2 fl2 hs
          have hmt : m2 = mem' ∧ t2 = tape' := by
            cases fl2 with
            | returnF rv =>
                simp only [hs, Option.some.injEq, Prod.mk.injEq] at h
                exact ⟨h.1, h.2.1⟩
            | normal =>
                simp only [hs, Option.some.injEq, Prod.mk.injEq] at h
                exact ⟨h.1, h.2.1⟩
            | breakF => simp [hs] at h
          obtain ⟨rfl, rfl⟩ := hmt
          obtain ⟨delta, hteq, hund⟩ := hu
          have hbase : unwindLandauerTape 0 mem [] = some mem := rfl
          have hres := hund 0 mem hbase
          have hlen : delta.length + 0 = t2.length := by rw [hteq]; simp
          rw [hlen] at hres
          exact ⟨hres, mem, hres, rfl⟩

/-- **Multi-Tick Landauer Exact Rewind Theorem (`landauer_multitick_rewind_exact`)**:
    For ANY `T`-tick logged execution `evalStepsLogged prog fnName mem [] fuel T = some (memT, tapeT)`,
    uncomputing `memT` with the single unified `tapeT` restores Tick-0 `mem` and `stateHash mem`
    bit-for-bit! -/
theorem landauer_multitick_rewind_exact (prog : CoreProg) (fnName : String)
    (mem memT : Mem) (tapeT : LandauerTape) (fuel T : Nat)
    (h : evalStepsLogged prog fnName mem [] fuel T = some (memT, tapeT)) :
    evalStepUncompute prog memT tapeT = some mem ∧
    ∃ m0, evalStepUncompute prog memT tapeT = some m0 ∧ stateHash m0 = stateHash mem := by
  have hgen : ∀ (n : Nat) (mCur mEnd : Mem) (tCur tEnd : LandauerTape),
      evalStepsLogged prog fnName mCur tCur fuel n = some (mEnd, tEnd) →
      TapeUndoes mCur mEnd tCur tEnd := by
    intro n
    induction n with
    | zero =>
        intro mCur mEnd tCur tEnd h0
        simp only [evalStepsLogged, Option.some.injEq, Prod.mk.injEq] at h0
        obtain ⟨rfl, rfl⟩ := h0
        exact tapeUndoes_refl mCur tCur
    | succ n ih =>
        intro mCur mEnd tCur tEnd hstep
        unfold evalStepsLogged at hstep
        cases h1 : evalStepLogged prog fnName mCur tCur fuel with
        | none => simp [h1] at hstep
        | some r1 =>
            obtain ⟨m1, t1, v1⟩ := r1
            simp only [h1] at hstep
            have hu1 : TapeUndoes mCur m1 tCur t1 := by
              unfold evalStepLogged at h1
              cases hlu : lookupFn prog fnName with
              | none => simp [hlu] at h1
              | some f =>
                  simp only [hlu] at h1
                  cases hs : evalStmtLogged prog fuel f.kind f.slices (envInit f []) mCur tCur f.body with
                  | none => simp [hs] at h1
                  | some rs =>
                      obtain ⟨e2, m2, t2, fl2⟩ := rs
                      have hu := (evalStmtLogged_and_while_tapeUndoes prog fuel).1
                        f.kind f.slices (envInit f []) mCur tCur f.body e2 m2 t2 fl2 hs
                      cases fl2 with
                      | returnF _ =>
                          simp only [hs, Option.some.injEq, Prod.mk.injEq] at h1
                          obtain ⟨rfl, rfl, _⟩ := h1; exact hu
                      | normal =>
                          simp only [hs, Option.some.injEq, Prod.mk.injEq] at h1
                          obtain ⟨rfl, rfl, _⟩ := h1; exact hu
                      | breakF => simp [hs] at h1
            exact tapeUndoes_trans hu1 (ih m1 mEnd t1 tEnd hstep)
  obtain ⟨delta, hteq, hund⟩ := hgen T mem memT [] tapeT h
  have hres := hund 0 mem rfl
  have hlen : delta.length + 0 = tapeT.length := by rw [hteq]; simp
  rw [hlen] at hres
  exact ⟨hres, mem, hres, rfl⟩

/-- Exact operational equivalence between `evalStepLogged` and canonical `evalStep`:
    every terminating `evalStepLogged` produces the exact same `(mem', val)` as `evalStep`. -/
private theorem evalStmtLogged_and_while_sound_eval (prog : CoreProg) (fuel : Nat) :
    (∀ kind slices env mem tape stmt env' mem' tape' flow,
      evalStmtLogged prog fuel kind slices env mem tape stmt = some (env', mem', tape', flow) →
      ∃ cov, evalStmt prog fuel kind slices env mem stmt = some (env', mem', cov, flow)) ∧
    (∀ kind slices env mem tape cond body env' mem' tape' flow,
      evalWhileLogged prog fuel kind slices env mem tape cond body = some (env', mem', tape', flow) →
      ∀ count, ∃ cov, evalWhile prog fuel kind slices count env mem cond body = some (env', mem', cov, flow)) := by
  induction fuel with
  | zero =>
      constructor
      · intro _ _ _ _ _ _ _ _ _ _ h; simp [evalStmtLogged] at h
      · intro _ _ _ _ _ _ _ _ _ _ _ h; simp [evalWhileLogged] at h
  | succ fuel ih =>
      obtain ⟨ihStmt, ihWhile⟩ := ih
      constructor
      · intro kind slices env mem tape stmt env' mem' tape' flow h
        cases stmt with
        | skip =>
            simp only [evalStmtLogged, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, rfl, _, rfl⟩ := h; exact ⟨0, rfl⟩
        | breakStmt =>
            simp only [evalStmtLogged, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, rfl, _, rfl⟩ := h; exact ⟨0, rfl⟩
        | bakeLut _ _ =>
            simp only [evalStmtLogged, Option.some.injEq, Prod.mk.injEq] at h
            obtain ⟨rfl, rfl, _, rfl⟩ := h; exact ⟨0, rfl⟩
        | assign name e =>
            unfold evalStmtLogged at h
            cases he : evalExpr kind slices env mem e with
            | none => simp [he] at h
            | some p =>
                simp only [he, Option.some.injEq, Prod.mk.injEq] at h
                obtain ⟨rfl, rfl, _, rfl⟩ := h
                exact ⟨p.2, by simp [evalStmt, he]⟩
        | returnStmt e =>
            unfold evalStmtLogged at h
            cases he : evalExpr kind slices env mem e with
            | none => simp [he] at h
            | some p =>
                simp only [he, Option.some.injEq, Prod.mk.injEq] at h
                obtain ⟨rfl, rfl, _, rfl⟩ := h
                exact ⟨p.2, by simp [evalStmt, he]⟩
        | seq a b =>
            unfold evalStmtLogged at h
            cases ha : evalStmtLogged prog fuel kind slices env mem tape a with
            | none => simp [ha] at h
            | some r1 =>
                obtain ⟨e1, m1, t1, fl1⟩ := r1
                obtain ⟨c1, hea⟩ := ihStmt kind slices env mem tape a e1 m1 t1 fl1 ha
                cases fl1 with
                | breakF =>
                    simp only [ha, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨rfl, rfl, _, rfl⟩ := h
                    exact ⟨c1, by simp [evalStmt, hea]⟩
                | returnF v =>
                    simp only [ha, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨rfl, rfl, _, rfl⟩ := h
                    exact ⟨c1, by simp [evalStmt, hea]⟩
                | normal =>
                    simp only [ha] at h
                    obtain ⟨c2, heb⟩ := ihStmt kind slices e1 m1 t1 b env' mem' tape' flow h
                    exact ⟨c1 ||| c2, by simp [evalStmt, hea, heb]⟩
        | store slice idx ty e =>
            unfold evalStmtLogged at h
            cases hi : evalExpr kind slices env mem idx with
            | none => simp [hi] at h
            | some pi =>
                cases he : evalExpr kind slices env mem e with
                | none => simp [hi, he] at h
                | some pe =>
                    simp only [hi, he] at h
                    cases hsi : scalarOf pi.1 with
                    | none => simp [hsi] at h
                    | some bi =>
                        cases hse : scalarOf pe.1 with
                        | none => simp [hsi, hse] at h
                        | some be =>
                            simp only [hsi, hse] at h
                            split at h
                            · rename_i hlen
                              split at h
                              · cases hst : storeBytes kind mem
                                    { slice with off := slice.off + bi.toNat, len := ty.sizeOf }
                                    (encodeScalar ty be) (slices.filter (fun o => !(o == slice))) with
                                | none => simp [hst] at h
                                | some m2 =>
                                    simp only [hst, Option.some.injEq, Prod.mk.injEq] at h
                                    obtain ⟨rfl, rfl, _, rfl⟩ := h
                                    exact ⟨pi.2 ||| pe.2 ||| (if slice.seg = .scratch || slice.seg = .evalSeg then covScratch else 0),
                                      by simp [evalStmt, hi, he, hsi, hse, hlen, hst]⟩
                              · simp at h
                            · simp at h
        | callStmt fn args result =>
            unfold evalStmtLogged at h
            cases hlu : lookupFn prog fn with
            | none => simp [hlu] at h
            | some callee =>
                simp only [hlu] at h
                cases hargs : evalExprList kind slices env mem args with
                | none => simp [hargs] at h
                | some pa =>
                    simp only [hargs] at h
                    cases hc : evalStmtLogged prog fuel callee.kind (callee.slices ++ slices)
                        (envInit callee pa.1) mem tape callee.body with
                    | none => simp [hc] at h
                    | some rc =>
                        obtain ⟨ec, mc, tc, flc⟩ := rc
                        obtain ⟨c2, hec⟩ := ihStmt callee.kind (callee.slices ++ slices)
                          (envInit callee pa.1) mem tape callee.body ec mc tc flc hc
                        cases flc with
                        | returnF v =>
                            simp only [hc, Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨rfl, rfl, _, rfl⟩ := h
                            exact ⟨pa.2 ||| c2, by simp [evalStmt, hlu, hargs, hec]⟩
                        | normal =>
                            simp only [hc, Option.some.injEq, Prod.mk.injEq] at h
                            obtain ⟨rfl, rfl, _, rfl⟩ := h
                            exact ⟨pa.2 ||| c2, by simp [evalStmt, hlu, hargs, hec]⟩
                        | breakF => simp [hc] at h
        | assignComptime name fn args =>
            unfold evalStmtLogged at h
            cases hlu : lookupFn prog fn with
            | none => simp [hlu] at h
            | some callee =>
                simp only [hlu] at h
                split at h
                · simp at h
                · rename_i hct
                  cases hargs : evalExprList kind slices env mem args with
                  | none => simp [hargs] at h
                  | some pa =>
                      simp only [hargs] at h
                      cases hc : evalStmtLogged prog fuel callee.kind (callee.slices ++ slices)
                          (envInit callee pa.1) mem tape callee.body with
                      | none => simp [hc] at h
                      | some rc =>
                          obtain ⟨ec, mc, tc, flc⟩ := rc
                          obtain ⟨c2, hec⟩ := ihStmt callee.kind (callee.slices ++ slices)
                            (envInit callee pa.1) mem tape callee.body ec mc tc flc hc
                          cases flc with
                          | returnF v =>
                              simp only [hc, Option.some.injEq, Prod.mk.injEq] at h
                              obtain ⟨rfl, rfl, _, rfl⟩ := h
                              exact ⟨pa.2 ||| c2, by simp [evalStmt, hlu, hct, hargs, hec]⟩
                          | normal =>
                              simp only [hc, Option.some.injEq, Prod.mk.injEq] at h
                              obtain ⟨rfl, rfl, _, rfl⟩ := h
                              exact ⟨pa.2 ||| c2, by simp [evalStmt, hlu, hct, hargs, hec]⟩
                          | breakF => simp [hc] at h
        | comptimeFor var lo hi body =>
            unfold evalStmtLogged at h
            exact ihWhile kind slices _ mem tape _ _ env' mem' tape' flow h 0
        | ifStmt cond t e =>
            unfold evalStmtLogged at h
            cases hc : evalExpr kind slices env mem cond with
            | none => simp [hc] at h
            | some pc =>
                simp only [hc] at h
                cases hsc : scalarOf pc.1 with
                | none => simp [hsc] at h
                | some bc =>
                    simp only [hsc] at h
                    split at h
                    · rename_i hbc
                      obtain ⟨c2, he2⟩ := ihStmt kind slices env mem tape e env' mem' tape' flow h
                      exact ⟨pc.2 ||| c2, by simp only [evalStmt, hc, hsc, hbc, ↓reduceIte, he2]⟩
                    · rename_i hbc
                      obtain ⟨c2, he2⟩ := ihStmt kind slices env mem tape t env' mem' tape' flow h
                      exact ⟨pc.2 ||| c2, by simp only [evalStmt, hc, hsc, hbc, ↓reduceIte, he2]⟩
        | whileStmt cond body =>
            unfold evalStmtLogged at h
            exact ihWhile kind slices env mem tape cond body env' mem' tape' flow h 0
        | matchStmt scrut arms d =>
            unfold evalStmtLogged at h
            cases hs : evalExpr kind slices env mem scrut with
            | none => simp [hs] at h
            | some ps =>
                simp only [hs] at h
                cases htag : (match ps.1 with | .enumVal t _ => some t | .scalar b => some b.toNat | _ => none) with
                | none => simp [htag] at h
                | some tag =>
                    simp only [htag] at h
                    cases ha : findArm arms tag with
                    | some body =>
                        simp only [ha] at h
                        obtain ⟨c2, he2⟩ := ihStmt kind slices env mem tape body env' mem' tape' flow h
                        refine ⟨ps.2 ||| c2 ||| covMatch, ?_⟩
                        unfold evalStmt; dsimp only; rw [hs]; dsimp only
                        cases hp1 : ps.1 <;> simp [hp1] at htag ⊢
                        · subst htag; simp [ha, he2]
                        · subst htag; simp [ha, he2]
                    | none =>
                        simp only [ha] at h
                        obtain ⟨c2, he2⟩ := ihStmt kind slices env mem tape d env' mem' tape' flow h
                        refine ⟨ps.2 ||| c2 ||| covMatchDefault, ?_⟩
                        unfold evalStmt; dsimp only; rw [hs]; dsimp only
                        cases hp1 : ps.1 <;> simp [hp1] at htag ⊢
                        · subst htag; simp [ha, he2]
                        · subst htag; simp [ha, he2]
        | catchBreak body onBreak =>
            unfold evalStmtLogged at h
            cases hb : evalStmtLogged prog fuel kind slices env mem tape body with
            | none => simp [hb] at h
            | some rb =>
                obtain ⟨e1, m1, t1, fl1⟩ := rb
                obtain ⟨c1, heb⟩ := ihStmt kind slices env mem tape body e1 m1 t1 fl1 hb
                cases fl1 with
                | breakF =>
                    simp only [hb] at h
                    obtain ⟨c2, heo⟩ := ihStmt kind slices e1 m1 t1 onBreak env' mem' tape' flow h
                    exact ⟨c1 ||| c2, by simp [evalStmt, heb, heo]⟩
                | normal =>
                    simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨rfl, rfl, _, rfl⟩ := h
                    exact ⟨c1, by simp [evalStmt, heb]⟩
                | returnF v =>
                    simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                    obtain ⟨rfl, rfl, _, rfl⟩ := h
                    exact ⟨c1, by simp [evalStmt, heb]⟩
      · intro kind slices env mem tape cond body env' mem' tape' flow h count
        unfold evalWhileLogged at h
        cases hc : evalExpr kind slices env mem cond with
        | none => simp [hc] at h
        | some pc =>
            simp only [hc] at h
            cases hsc : scalarOf pc.1 with
            | none => simp [hsc] at h
            | some bc =>
                simp only [hsc] at h
                split at h
                · rename_i hbc
                  simp only [Option.some.injEq, Prod.mk.injEq] at h
                  obtain ⟨rfl, rfl, _, rfl⟩ := h
                  exact ⟨pc.2 ||| (if count = 0 then covLoop0 else 0), by simp only [evalWhile, hc, hsc, hbc, ↓reduceIte]⟩
                · rename_i hbc
                  cases hb : evalStmtLogged prog fuel kind slices env mem tape body with
                  | none => simp [hb] at h
                  | some rb =>
                      obtain ⟨e1, m1, t1, fl1⟩ := rb
                      obtain ⟨c1, heb⟩ := ihStmt kind slices env mem tape body e1 m1 t1 fl1 hb
                      cases fl1 with
                      | breakF =>
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨rfl, rfl, _, rfl⟩ := h
                          exact ⟨pc.2 ||| c1 ||| loopCov count, by simp only [evalWhile, hc, hsc, hbc, ↓reduceIte, heb]⟩
                      | returnF v =>
                          simp only [hb, Option.some.injEq, Prod.mk.injEq] at h
                          obtain ⟨rfl, rfl, _, rfl⟩ := h
                          exact ⟨pc.2 ||| c1 ||| loopCov count, by simp only [evalWhile, hc, hsc, hbc, ↓reduceIte, heb]⟩
                      | normal =>
                          simp only [hb] at h
                          obtain ⟨c2, hew⟩ := ihWhile kind slices e1 m1 t1 cond body env' mem' tape' flow h (count + 1)
                          exact ⟨pc.2 ||| c1 ||| c2 ||| loopCov count, by simp only [evalWhile, hc, hsc, hbc, ↓reduceIte, heb, hew]⟩

theorem evalStepLogged_equiv_evalStep (prog : CoreProg) (fnName : String)
    (mem mem' : Mem) (tape tape' : LandauerTape) (v : Val) (fuel : Nat)
    (h : evalStepLogged prog fnName mem tape fuel = some (mem', tape', v)) :
    ∃ cov, evalStep prog fnName mem fuel = some (mem', cov, v) := by
  unfold evalStepLogged at h
  cases hlu : lookupFn prog fnName with
  | none => simp [hlu] at h
  | some f =>
      simp only [hlu] at h
      cases hs : evalStmtLogged prog fuel f.kind f.slices (envInit f []) mem tape f.body with
      | none => simp [hs] at h
      | some rs =>
          obtain ⟨e2, m2, t2, fl2⟩ := rs
          obtain ⟨cov, hes⟩ := (evalStmtLogged_and_while_sound_eval prog fuel).1
            f.kind f.slices (envInit f []) mem tape f.body e2 m2 t2 fl2 hs
          cases fl2 with
          | returnF rv =>
              simp only [hs, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, _, rfl⟩ := h
              exact ⟨cov, by simp [evalStep, hlu, hes]⟩
          | normal =>
              simp only [hs, Option.some.injEq, Prod.mk.injEq] at h
              obtain ⟨rfl, _, rfl⟩ := h
              exact ⟨cov, by simp [evalStep, hlu, hes]⟩
          | breakF => simp [hs] at h

/-! ## 5. Zero-Tape Bijective XOR-Swap & Symplectic Shear Theorems -/

/-- **Zero-Tape Bijective Statement Theorem (`bijective_stmt_zero_tape`)**:
    Any pure bijective XOR-shear / XOR-swap statement (`isBijectiveStmt s = true`)
    has `erasedBitsOfStmt s = 0` AND appends **EXACTLY `0` bits** to `LandauerTape`
    (`tape' = tape`, `mem' = mem`) during `evalStmtLogged`! -/
theorem bijective_stmt_zero_tape (prog : CoreProg) (fuel : Nat)
    (kind : FnKind) (slices : List SliceRef) (env : Env) (mem : Mem)
    (tape : LandauerTape) (s : CoreStmt)
    (hb : isBijectiveStmt s = true)
    (env' : Env) (mem' : Mem) (tape' : LandauerTape) (flow : Flow)
    (heval : evalStmtLogged prog fuel kind slices env mem tape s = some (env', mem', tape', flow)) :
    erasedBitsOfStmt s = 0 ∧ tape' = tape ∧ mem' = mem := by
  refine ⟨bijective_stmt_erasedBits_zero s hb, ?_⟩
  induction fuel generalizing env mem tape s env' mem' tape' flow with
  | zero => simp [evalStmtLogged] at heval
  | succ fuel ih =>
      cases s with
      | skip =>
          simp only [evalStmtLogged, Option.some.injEq, Prod.mk.injEq] at heval
          obtain ⟨_, rfl, rfl, _⟩ := heval; exact ⟨rfl, rfl⟩
      | bakeLut _ _ =>
          simp only [evalStmtLogged, Option.some.injEq, Prod.mk.injEq] at heval
          obtain ⟨_, rfl, rfl, _⟩ := heval; exact ⟨rfl, rfl⟩
      | assign name e =>
          unfold evalStmtLogged at heval
          cases he : evalExpr kind slices env mem e with
          | none => simp [he] at heval
          | some p =>
              simp only [he, Option.some.injEq, Prod.mk.injEq] at heval
              obtain ⟨_, rfl, rfl, _⟩ := heval; exact ⟨rfl, rfl⟩
      | seq a b =>
          unfold isBijectiveStmt at hb
          simp only [Bool.and_eq_true] at hb
          unfold evalStmtLogged at heval
          cases ha : evalStmtLogged prog fuel kind slices env mem tape a with
          | none => simp [ha] at heval
          | some r1 =>
              obtain ⟨e1, m1, t1, fl1⟩ := r1
              obtain ⟨ht1, hm1⟩ := ih env mem tape a hb.1 e1 m1 t1 fl1 ha
              cases fl1 with
              | breakF =>
                  simp only [ha, Option.some.injEq, Prod.mk.injEq] at heval
                  obtain ⟨_, rfl, rfl, _⟩ := heval; exact ⟨ht1, hm1⟩
              | returnF v =>
                  simp only [ha, Option.some.injEq, Prod.mk.injEq] at heval
                  obtain ⟨_, rfl, rfl, _⟩ := heval; exact ⟨ht1, hm1⟩
              | normal =>
                  simp only [ha] at heval
                  obtain ⟨ht2, hm2⟩ := ih e1 m1 t1 b hb.2 env' mem' tape' flow heval
                  exact ⟨ht2.trans ht1, hm2.trans hm1⟩
      | _ => simp [isBijectiveStmt] at hb

/-- Exact inverse for a 3-step XOR-swap `(a, b) ↦ (b, a)` on `BitVec 64 × BitVec 64`
    with `0` tape bits. -/
def xorSwap64 (p : BitVec 64 × BitVec 64) : BitVec 64 × BitVec 64 :=
  let a1 := p.1 ^^^ p.2
  let b1 := p.2 ^^^ a1
  let a2 := a1 ^^^ b1
  (a2, b1)

/-- Modular symplectic shear `(q, p) ↦ (q + f p, p)` and its exact zero-tape inverse
    `(q', p') ↦ (q' - f p', p')` on `BitVec 64 × BitVec 64`. -/
def symplecticShear64 (f : BitVec 64 → BitVec 64) (st : BitVec 64 × BitVec 64) :
    BitVec 64 × BitVec 64 :=
  (st.1 + f st.2, st.2)

def symplecticShear64Inv (f : BitVec 64 → BitVec 64) (st : BitVec 64 × BitVec 64) :
    BitVec 64 × BitVec 64 :=
  (st.1 - f st.2, st.2)

theorem symplectic_shear_zero_tape (f : BitVec 64 → BitVec 64) (st : BitVec 64 × BitVec 64) :
    symplecticShear64Inv f (symplecticShear64 f st) = st ∧
    symplecticShear64 f (symplecticShear64Inv f st) = st ∧
    xorSwap64 (xorSwap64 st) = st := by
  obtain ⟨q, p⟩ := st
  refine ⟨?_, ?_, ?_⟩
  · unfold symplecticShear64 symplecticShear64Inv
    simp only [Prod.mk.injEq, and_true]
    bv_omega
  · unfold symplecticShear64 symplecticShear64Inv
    simp only [Prod.mk.injEq, and_true]
    bv_omega
  · unfold xorSwap64
    simp only [Prod.mk.injEq]
    constructor <;> (apply BitVec.eq_of_getLsbD_eq; intro i hi; simp)

/-! ## 6. Layer-A Constitutional Supremacy & Executable Gödel Machine (`GodelSwitch`) -/

/-- Constitutional Layer-A invariant specification that NO self-modification may violate:
    1. `floorGuardFn`: immutable constitutional safety guard function name.
    2. `entryFn`: entry `@step` kernel subject to constitutional guard enforcement.
    3. `requireFloorBeforeOutput`: every syntactic path reaching ANY `.store` to `.output`
       in `entryFn` must have already called `floorGuardFn`.
    4. `energyConservedFn`: optional immutable `0 mJ` energy-balance monitor function that
       must remain untouched and called in `entryFn` (if non-empty).
    5. `maxErasedBits`: optional upper bound on `erasedBitsOfStmt` of `entryFn` (`0` = unbounded).
    6. `requiredTablePrefix`: immutable ROM table prefix bytes (e.g., constitutional thresholds). -/
structure LayerAConstraint where
  floorGuardFn : String
  entryFn : String
  requireFloorBeforeOutput : Bool
  energyConservedFn : String
  maxErasedBits : Nat
  requiredTablePrefix : List UInt8
  deriving DecidableEq, Repr

/-- 4-bool path-sensitive interprocedural guard-before-output summary:
    - `ok`: no `.store` to `.output` (direct or via any reachable callee) executes while `called = false`,
    - `normCalled`: `guardFn` is guaranteed called on EVERY `.normal` exit path,
    - `retCalled`: `guardFn` is guaranteed called on EVERY `.returnF` exit path,
    - `brkCalled`: `guardFn` is guaranteed called on EVERY `.breakF` exit path. -/
structure GuardFlowSummary where
  ok : Bool
  normCalled : Bool
  retCalled : Bool
  brkCalled : Bool
  deriving DecidableEq, Repr

mutual
/-- Interprocedural syntactic path-sensitive dataflow check (structurally recursive on `fuel`):
    Tracks all three exit channels (`.normal`, `.returnF`, `.breakF`) separately so an early
    `return` or `break` inside a callee or `.seq` prefix can NEVER falsely mark `guardFn`
    as called! Conservatively rejects on `fuel = 0` or unknown callee. -/
def checkGuardBeforeOutput (prog : CoreProg) (guardFn : String) :
    Nat → Bool → CoreStmt → GuardFlowSummary
  | 0, _, _ => ⟨false, false, false, false⟩
  | _ + 1, called, .skip => ⟨true, called, true, true⟩
  | _ + 1, called, .bakeLut _ _ => ⟨true, called, true, true⟩
  | _ + 1, called, .assign _ _ => ⟨true, called, true, true⟩
  | _ + 1, called, .assignComptime _ _ _ => ⟨true, called, true, true⟩
  | _ + 1, called, .returnStmt _ => ⟨true, true, called, true⟩
  | _ + 1, called, .breakStmt => ⟨true, true, true, called⟩
  | _ + 1, called, .store slice _ _ _ =>
      if slice.seg == .output then ⟨called, called, true, true⟩
      else ⟨true, called, true, true⟩
  | fuel + 1, called, .callStmt fn _ _ =>
      if fn == guardFn then
        ⟨true, true, true, true⟩
      else if called then
        ⟨true, true, true, true⟩
      else
        match lookupFn prog fn with
        | none => ⟨false, false, false, false⟩
        | some callee =>
            let s := checkGuardBeforeOutput prog guardFn fuel false callee.body
            -- Caller resumes normally whether callee exited `.normal` OR `.returnF`!
            let calledAfter := s.normCalled && s.retCalled
            ⟨s.ok, calledAfter, true, true⟩
  | fuel + 1, called, .seq a b =>
      let sa := checkGuardBeforeOutput prog guardFn fuel called a
      let sb := checkGuardBeforeOutput prog guardFn fuel sa.normCalled b
      ⟨sa.ok && sb.ok, sb.normCalled, sa.retCalled && sb.retCalled, sa.brkCalled && sb.brkCalled⟩
  | fuel + 1, called, .ifStmt _ t e =>
      let st := checkGuardBeforeOutput prog guardFn fuel called t
      let se := checkGuardBeforeOutput prog guardFn fuel called e
      ⟨st.ok && se.ok, st.normCalled && se.normCalled,
       st.retCalled && se.retCalled, st.brkCalled && se.brkCalled⟩
  | fuel + 1, called, .whileStmt _ body =>
      -- Loop body may execute 0 times (leaving `called`), or break out to normal (requiring `sb.brkCalled`).
      let sb := checkGuardBeforeOutput prog guardFn fuel called body
      ⟨sb.ok, called && sb.brkCalled, sb.retCalled, true⟩
  | fuel + 1, called, .comptimeFor _ _ _ body =>
      -- Conservative across 0-trip or early-break exits.
      let sb := checkGuardBeforeOutput prog guardFn fuel called body
      ⟨sb.ok, called && sb.brkCalled, sb.retCalled, true⟩
  | fuel + 1, called, .matchStmt _ arms d =>
      let sa := checkGuardBeforeOutputArms prog guardFn fuel called arms
      let sd := checkGuardBeforeOutput prog guardFn fuel called d
      ⟨sa.ok && sd.ok, sa.normCalled && sd.normCalled,
       sa.retCalled && sd.retCalled, sa.brkCalled && sd.brkCalled⟩
  | fuel + 1, called, .catchBreak b ob =>
      let sb := checkGuardBeforeOutput prog guardFn fuel called b
      let so := checkGuardBeforeOutput prog guardFn fuel sb.brkCalled ob
      ⟨sb.ok && so.ok, sb.normCalled && so.normCalled,
       sb.retCalled && so.retCalled, so.brkCalled⟩

def checkGuardBeforeOutputArms (prog : CoreProg) (guardFn : String) :
    Nat → Bool → ArmList → GuardFlowSummary
  | 0, _, _ => ⟨false, false, false, false⟩
  | _ + 1, _, .nil => ⟨true, true, true, true⟩
  | fuel + 1, called, .cons _ body rest =>
      let sb := checkGuardBeforeOutput prog guardFn fuel called body
      let sr := checkGuardBeforeOutputArms prog guardFn fuel called rest
      ⟨sb.ok && sr.ok, sb.normCalled && sr.normCalled,
       sb.retCalled && sr.retCalled, sb.brkCalled && sr.brkCalled⟩
end

mutual
/-- Check whether `stmt` statically contains a call to `fnName`. -/
def stmtCallsFn (fnName : String) : CoreStmt → Bool
  | .callStmt fn _ _ => fn == fnName
  | .seq a b => stmtCallsFn fnName a || stmtCallsFn fnName b
  | .ifStmt _ t e => stmtCallsFn fnName t || stmtCallsFn fnName e
  | .whileStmt _ b => stmtCallsFn fnName b
  | .comptimeFor _ _ _ b => stmtCallsFn fnName b
  | .matchStmt _ arms d => armsCallsFn fnName arms || stmtCallsFn fnName d
  | .catchBreak b ob => stmtCallsFn fnName b || stmtCallsFn fnName ob
  | _ => false

def armsCallsFn (fnName : String) : ArmList → Bool
  | .nil => false
  | .cons _ b rest => stmtCallsFn fnName b || armsCallsFn fnName rest
end

/-- Decidable Layer-A constitutional invariant checker on `CoreProg`. -/
def checkLayerAInvariants (prog : CoreProg) (c : LayerAConstraint) : Bool :=
  let hasGuard :=
    if c.floorGuardFn == "" then true
    else (lookupFn prog c.floorGuardFn).isSome
  let hasEnergy :=
    if c.energyConservedFn == "" then true
    else (lookupFn prog c.energyConservedFn).isSome
  let entryOk :=
    if c.entryFn == "" then true
    else
      match lookupFn prog c.entryFn with
      | none => false
      | some f =>
          let guardFlowOk :=
            if c.requireFloorBeforeOutput && c.floorGuardFn != "" then
              (checkGuardBeforeOutput prog c.floorGuardFn (progSize prog + 1) false f.body).ok &&
              stmtCallsFn c.floorGuardFn f.body
            else true
          let energyFlowOk :=
            if c.energyConservedFn != "" then
              stmtCallsFn c.energyConservedFn f.body
            else true
          let erasureOk :=
            if c.maxErasedBits == 0 then true
            else decide (erasedBitsOfStmt f.body ≤ c.maxErasedBits)
          guardFlowOk && energyFlowOk && erasureOk
  let tableOk :=
    (byteList prog.tableBytes).take c.requiredTablePrefix.length == c.requiredTablePrefix
  hasGuard && hasEnergy && entryOk && tableOk

/-- Check that no step in `tr` modifies any function named `protectedFn`. -/
def traceProtectsFn (prog : CoreProg) (tr : RewriteTrace) (protectedFn : String) : Bool :=
  if protectedFn == "" then true
  else
    tr.all (fun step =>
      match prog.fns[rewriteStepFnIdx step]? with
      | none => false
      | some f => f.name != protectedFn)

/-- Formal Layer-A preservation relation between current `cur` and self-modified `cand`:
    1. `cand` satisfies `checkLayerAInvariants cand c = true`,
    2. `floorGuardFn` is **strictly identical** (cannot be weakened or rewritten),
    3. `energyConservedFn` (if non-empty) is **strictly identical**,
    4. `tableBytes` (constitutional ROM segment) is **strictly identical**. -/
def preservesLayerA (cur cand : CoreProg) (c : LayerAConstraint) : Prop :=
  checkLayerAInvariants cand c = true ∧
  (c.floorGuardFn ≠ "" → lookupFn cand c.floorGuardFn = lookupFn cur c.floorGuardFn) ∧
  (c.energyConservedFn ≠ "" → lookupFn cand c.energyConservedFn = lookupFn cur c.energyConservedFn) ∧
  cand.tableBytes = cur.tableBytes

private theorem updateFnAt_preserves_other_name (fns fns' : List RvsdgFn) (idx : Nat)
    (g : RvsdgFn → Option RvsdgFn) (prot : String)
    (hupd : updateFnAt fns idx g = some fns')
    (hprot : (match fns[idx]? with | none => false | some f => f.name != prot) = true)
    (hnamePres : ∀ f f', g f = some f' → f'.name = f.name) :
    (fns'.map liftFn).find? (fun f => f.name == prot) =
      (fns.map liftFn).find? (fun f => f.name == prot) ∧
    fns'.map RvsdgFn.name = fns.map RvsdgFn.name := by
  induction fns generalizing idx fns' with
  | nil => simp [updateFnAt] at hupd
  | cons f fs ih =>
      cases idx with
      | zero =>
          simp only [updateFnAt] at hupd
          cases hgf : g f with
          | none => simp [hgf] at hupd
          | some f' =>
              simp only [hgf, Option.map_some, Option.some.injEq] at hupd
              subst hupd
              simp only [List.getElem?_cons_zero] at hprot
              have hne : f.name ≠ prot := by simpa using hprot
              have hne1 : (f.name == prot) = false := beq_false_of_ne hne
              have hne2 : (f'.name == prot) = false := by
                rw [hnamePres f f' hgf]; exact hne1
              constructor
              · simp [liftFn, hne1, hne2]
              · simp [hnamePres f f' hgf]
      | succ k =>
          simp only [updateFnAt] at hupd
          cases hrec : updateFnAt fs k g with
          | none => simp [hrec] at hupd
          | some fs' =>
              simp only [hrec, Option.map_some, Option.some.injEq] at hupd
              subst hupd
              simp only [List.getElem?_cons_succ] at hprot
              obtain ⟨hfind, hnames⟩ := ih fs' k hrec hprot
              constructor
              · simp only [List.map_cons, List.find?_cons]
                cases (liftFn f).name == prot <;> simp [hfind]
              · simp [hnames]

private theorem tier1Fn_name_pres (rPath : RegionPath) (slot : Nat) (ePath : ExprPath)
    (rule : Tier1Rule) (f f' : RvsdgFn)
    (hg : (match getRegionAt f.body rPath with
            | none => none
            | some subR =>
                match getRegionExprSlot subR slot with
                | none => none
                | some slotE =>
                    match getExprAt slotE ePath with
                    | none => none
                    | some subE =>
                        match applyTier1 rule subE with
                        | none => none
                        | some subE' =>
                            match setExprAt slotE ePath subE' with
                            | none => none
                            | some slotE' =>
                                match setRegionExprSlot subR slot slotE' with
                                | none => none
                                | some subR' =>
                                    match setRegionAt f.body rPath subR' with
                                    | none => none
                                    | some body' => some { f with body := body' }) = some f') :
    f'.name = f.name := by
  cases h1 : getRegionAt f.body rPath with
  | none => simp [h1] at hg
  | some subR =>
      simp only [h1] at hg
      cases h2 : getRegionExprSlot subR slot with
      | none => simp [h2] at hg
      | some slotE =>
          simp only [h2] at hg
          cases h3 : getExprAt slotE ePath with
          | none => simp [h3] at hg
          | some subE =>
              simp only [h3] at hg
              cases h4 : applyTier1 rule subE with
              | none => simp [h4] at hg
              | some subE' =>
                  simp only [h4] at hg
                  cases h5 : setExprAt slotE ePath subE' with
                  | none => simp [h5] at hg
                  | some slotE' =>
                      simp only [h5] at hg
                      cases h6 : setRegionExprSlot subR slot slotE' with
                      | none => simp [h6] at hg
                      | some subR' =>
                          simp only [h6] at hg
                          cases h7 : setRegionAt f.body rPath subR' with
                          | none => simp [h7] at hg
                          | some body' =>
                              simp only [h7, Option.some.injEq] at hg
                              subst hg; rfl

private theorem tier2Fn_name_pres (rPath : RegionPath) (rule : Tier2Rule) (f f' : RvsdgFn)
    (hg : (match getRegionAt f.body rPath with
            | none => none
            | some subR =>
                match applyTier2 rule subR with
                | none => none
                | some subR' =>
                    match setRegionAt f.body rPath subR' with
                    | none => none
                    | some body' => some { f with body := body' }) = some f') :
    f'.name = f.name := by
  cases h1 : getRegionAt f.body rPath with
  | none => simp [h1] at hg
  | some subR =>
      simp only [h1] at hg
      cases h2 : applyTier2 rule subR with
      | none => simp [h2] at hg
      | some subR' =>
          simp only [h2] at hg
          cases h3 : setRegionAt f.body rPath subR' with
          | none => simp [h3] at hg
          | some body' =>
              simp only [h3, Option.some.injEq] at hg
              subst hg; rfl

private theorem applyStep_preserves_protected (p p' : RvsdgProg) (step : RewriteStep) (prot : String)
    (h : applyStep p step = some p')
    (hprot : (match p.fns[rewriteStepFnIdx step]? with | none => false | some f => f.name != prot) = true) :
    lookupFn (liftProg p') prot = lookupFn (liftProg p) prot ∧
    p'.fns.map RvsdgFn.name = p.fns.map RvsdgFn.name ∧
    p'.tableBytes = p.tableBytes := by
  cases step with
  | tier1 fnIdx rPath slot ePath rule =>
      unfold applyStep at h
      unfold rewriteStepFnIdx at hprot
      obtain ⟨fns', hu, hpeq⟩ := Option.map_eq_some_iff.mp h
      subst hpeq
      obtain ⟨hfind, hnames⟩ := updateFnAt_preserves_other_name p.fns fns' fnIdx _ prot hu hprot
        (tier1Fn_name_pres rPath slot ePath rule)
      exact ⟨hfind, hnames, rfl⟩
  | tier2 fnIdx rPath rule =>
      unfold applyStep at h
      unfold rewriteStepFnIdx at hprot
      obtain ⟨fns', hu, hpeq⟩ := Option.map_eq_some_iff.mp h
      subst hpeq
      obtain ⟨hfind, hnames⟩ := updateFnAt_preserves_other_name p.fns fns' fnIdx _ prot hu hprot
        (tier2Fn_name_pres rPath rule)
      exact ⟨hfind, hnames, rfl⟩

private theorem getElem?_name_of_map_eq {α β : Type} (f : α → String) (g : β → String)
    (xs : List α) (ys : List β) (heq : xs.map f = ys.map g) (idx : Nat) :
    (xs[idx]?.map f) = (ys[idx]?.map g) := by
  induction xs generalizing ys idx with
  | nil =>
      cases ys with
      | nil => rfl
      | cons _ _ => simp at heq
  | cons x xs ih =>
      cases ys with
      | nil => simp at heq
      | cons y ys =>
          simp only [List.map_cons, List.cons.injEq] at heq
          cases idx with
          | zero => simp [heq.1]
          | succ k => exact ih ys heq.2 k

private theorem replayRewrites_preserves_protected (cur : CoreProg) (tr : RewriteTrace)
    (newRvsdg : RvsdgProg) (prot : String)
    (hrep : replayRewrites (lowerProg cur) tr = some newRvsdg)
    (hprot : traceProtectsFn cur tr prot = true) :
    (prot ≠ "" → lookupFn (liftProg newRvsdg) prot = lookupFn cur prot) ∧
    (liftProg newRvsdg).tableBytes = cur.tableBytes := by
  have hgen : ∀ (steps : RewriteTrace) (p p' : RvsdgProg),
      replayRewrites p steps = some p' →
      p.fns.map RvsdgFn.name = cur.fns.map CoreFn.name →
      (prot ≠ "" → steps.all (fun s => match cur.fns[rewriteStepFnIdx s]? with | none => false | some f => f.name != prot) = true) →
      (prot ≠ "" → lookupFn (liftProg p') prot = lookupFn (liftProg p) prot) ∧
      p'.tableBytes = p.tableBytes := by
    intro steps
    induction steps with
    | nil =>
        intro p p' hr _ _
        simp only [replayRewrites, Option.some.injEq] at hr
        subst hr
        exact ⟨fun _ => rfl, rfl⟩
    | cons st rest ih =>
        intro p p' hr hnames hall
        unfold replayRewrites at hr
        cases h1 : applyStep p st with
        | none => simp [h1] at hr
        | some p1 =>
            simp only [h1] at hr
            by_cases hne : prot = ""
            · have htab1 : p1.tableBytes = p.tableBytes := by
                cases st with
                | tier1 _ _ _ _ _ =>
                    unfold applyStep at h1
                    obtain ⟨_, _, hpeq⟩ := Option.map_eq_some_iff.mp h1
                    subst hpeq; rfl
                | tier2 _ _ _ =>
                    unfold applyStep at h1
                    obtain ⟨_, _, hpeq⟩ := Option.map_eq_some_iff.mp h1
                    subst hpeq; rfl
              have hnames1 : p1.fns.map RvsdgFn.name = cur.fns.map CoreFn.name := by
                have hs : p1.fns.map RvsdgFn.name = p.fns.map RvsdgFn.name := by
                  have hupdPres : ∀ (fns fns' : List RvsdgFn) (idx : Nat) (g : RvsdgFn → Option RvsdgFn),
                      updateFnAt fns idx g = some fns' →
                      (∀ f f', g f = some f' → f'.name = f.name) →
                      fns'.map RvsdgFn.name = fns.map RvsdgFn.name := by
                    intro fns
                    induction fns with
                    | nil => intro _ _ _ h; simp [updateFnAt] at h
                    | cons hd tl ihtl =>
                        intro fns' idx g hu hnp
                        cases idx with
                        | zero =>
                            simp only [updateFnAt] at hu
                            cases hgf : g hd with
                            | none => simp [hgf] at hu
                            | some hd' =>
                                simp only [hgf, Option.map_some, Option.some.injEq] at hu
                                subst hu; simp [hnp hd hd' hgf]
                        | succ k =>
                            simp only [updateFnAt] at hu
                            cases hrc : updateFnAt tl k g with
                            | none => simp [hrc] at hu
                            | some tl' =>
                                simp only [hrc, Option.map_some, Option.some.injEq] at hu
                                subst hu; simp [ihtl tl' k g hrc hnp]
                  cases st with
                  | tier1 _ rPath slot ePath rule =>
                      unfold applyStep at h1
                      obtain ⟨fns', hu, hpeq⟩ := Option.map_eq_some_iff.mp h1
                      subst hpeq
                      exact hupdPres p.fns fns' _ _ hu (tier1Fn_name_pres rPath slot ePath rule)
                  | tier2 _ rPath rule =>
                      unfold applyStep at h1
                      obtain ⟨fns', hu, hpeq⟩ := Option.map_eq_some_iff.mp h1
                      subst hpeq
                      exact hupdPres p.fns fns' _ _ hu (tier2Fn_name_pres rPath rule)
                exact hs.trans hnames
              have hrec := ih p1 p' hr hnames1 (fun h => absurd hne h)
              exact ⟨fun h => absurd hne h, hrec.2.trans htab1⟩
            · have hall' := hall hne
              simp only [List.all_cons, Bool.and_eq_true] at hall'
              have hpst : (match p.fns[rewriteStepFnIdx st]? with | none => false | some f => f.name != prot) = true := by
                have hmap := getElem?_name_of_map_eq RvsdgFn.name CoreFn.name p.fns cur.fns hnames (rewriteStepFnIdx st)
                cases hpf : p.fns[rewriteStepFnIdx st]? <;> cases hcf : cur.fns[rewriteStepFnIdx st]? <;>
                  simp [hpf, hcf] at hmap hall' ⊢
                rw [hmap]; exact hall'.1
              obtain ⟨hlu1, hn1, ht1⟩ := applyStep_preserves_protected p p1 st prot h1 hpst
              obtain ⟨hlu2, ht2⟩ := ih p1 p' hr (hn1.trans hnames) (fun _ => hall'.2)
              exact ⟨fun hn => (hlu2 hn).trans hlu1, ht2.trans ht1⟩
  have hln : (lowerProg cur).fns.map RvsdgFn.name = cur.fns.map CoreFn.name := by
    simp [lowerProg, List.map_map, Function.comp, lowerFn]
  have hall : prot ≠ "" → tr.all (fun s => match cur.fns[rewriteStepFnIdx s]? with | none => false | some f => f.name != prot) = true := by
    intro hne
    unfold traceProtectsFn at hprot
    have hbeq : (prot == "") = false := beq_false_of_ne hne
    simpa [hbeq] using hprot
  obtain ⟨hlu, htab⟩ := hgen tr (lowerProg cur) newRvsdg hrep hln hall
  have hlift0 : liftProg (lowerProg cur) = cur := liftProg_lowerProg cur
  exact ⟨fun hne => by rw [← hlift0]; exact hlu hne, by simpa [liftProg, lowerProg] using htab⟩

/-- **Executable Gödel Machine Proof-Carrying Self-Modification Checker (`godelSwitchCheck`)**:
    Accepts a self-modification trace `tr` on `cur` under Layer-A constraint `c` iff:
    1. `cur` passes `runtimeProgOkBool` and `checkLayerAInvariants`,
    2. `tr` is non-empty and never modifies `c.floorGuardFn` or `c.energyConservedFn`,
    3. `replayRewrites (lowerProg cur) tr = some newRvsdg` succeeds,
    4. `cand := liftProg newRvsdg` passes `runtimeProgOkBool` and `checkLayerAInvariants`. -/
def godelSwitchCheck (cur : CoreProg) (tr : RewriteTrace) (c : LayerAConstraint) :
    Option CoreProg :=
  if runtimeProgOkBool cur &&
     checkLayerAInvariants cur c &&
     !tr.isEmpty &&
     traceProtectsFn cur tr c.floorGuardFn &&
     traceProtectsFn cur tr c.energyConservedFn then
    match replayRewrites (lowerProg cur) tr with
    | none => none
    | some newRvsdg =>
        let cand := liftProg newRvsdg
        if runtimeProgOkBool cand && checkLayerAInvariants cand c then
          some cand
        else none
  else none

/-- **Executable Gödel Machine Soundness Theorem (`godelSwitchCheck_sound`)**:
    Every self-modification accepted by `godelSwitchCheck cur tr c = some cand`
    is guaranteed to satisfy:
    - `ProgRefines cur cand` (semantic bit-exact equivalence on every tick!),
    - `RuntimeProgOk cand` (full static type/bounds/export safety!),
    - `preservesLayerA cur cand c` (constitutional floor supremacy, untouched guard & ROM)! -/
theorem godelSwitchCheck_sound (cur cand : CoreProg) (tr : RewriteTrace) (c : LayerAConstraint)
    (h : godelSwitchCheck cur tr c = some cand) :
    ProgRefines cur cand ∧ RuntimeProgOk cand ∧ preservesLayerA cur cand c := by
  unfold godelSwitchCheck at h
  split at h
  · rename_i hpre
    simp only [Bool.and_eq_true] at hpre
    cases hrep : replayRewrites (lowerProg cur) tr with
    | none => simp [hrep] at h
    | some newRvsdg =>
        simp only [hrep] at h
        split at h
        · rename_i hpost
          simp only [Option.some.injEq] at h
          subst h
          simp only [Bool.and_eq_true] at hpost
          have href : ProgRefines cur (liftProg newRvsdg) := by
            have hr := replayRewrites_sound tr (lowerProg cur) newRvsdg hrep
            simpa [liftProg_lowerProg] using hr
          have hok : RuntimeProgOk (liftProg newRvsdg) := runtimeProgOkBool_sound _ hpost.1
          obtain ⟨hfg, htab⟩ := replayRewrites_preserves_protected cur tr newRvsdg c.floorGuardFn hrep hpre.1.2
          obtain ⟨hen, _⟩ := replayRewrites_preserves_protected cur tr newRvsdg c.energyConservedFn hrep hpre.2
          exact ⟨href, hok, hpost.2, hfg, hen, htab⟩
        · simp at h
  · simp at h

/-- **End-to-End Wasm Compilation Soundness for `GodelSwitch`**:
    Any self-modified program accepted by `godelSwitchCheck` compiles to an audited
    `AuditWasm` binary matching `cur` bit-for-bit on `evalWasmCallMem`, `stateHash`,
    `output`, and return value! -/
theorem godelSwitchCheck_compiles_sound (cur cand : CoreProg) (tr : RewriteTrace)
    (c : LayerAConstraint) (h : godelSwitchCheck cur tr c = some cand) :
    passesBinaryAudit (compileDevBytes cand) = true ∧
    ∀ (fnName : String) (mem : Mem) (fuel : Nat) (m2 : Mem) (cov : CovMask) (v : Val),
      mem.WF →
      evalStep cur fnName mem fuel = some (m2, cov, v) →
      ∃ (mod : AuditModule) (f : CoreFn) (wfuel : Nat),
        lookupFn cand fnName = some f ∧
        wellFormedAudit mod = true ∧
        decodeAuditWasm (compileDevBytes cand) = some mod ∧
        evalWasmCallMem mod (sanitizeExportName fnName)
          (f.params.map (fun p => WVal.zeroOf (tyToWTy p.2)))
          (wasmMemOf mem) wfuel =
          some ([wasmValOfTy f.retTy v], wasmMemOf m2) ∧
        m2.WF ∧
        stateHashBytes (ofBytesList ((wasmMemOf m2).take 1024)) = stateHash m2 := by
  obtain ⟨href, hok, _⟩ := godelSwitchCheck_sound cur cand tr c h
  refine ⟨(compileDev_total_layout MemoryLayout.defaultMicro defaultMicro_valid false cand hok.2.1 hok.2.2.2.1).2.2, ?_⟩
  intro fnName mem fuel m2 cov v hwf hev
  obtain ⟨fuel2, cov2, hev2⟩ := href.2 fnName mem fuel m2 cov v hev
  obtain ⟨mod, f, wfuel, hlu, hwfMod, hdec, hcall, hm2wf, hhash⟩ :=
    compileDev_sound_step_mem cand fnName mem fuel2 m2 cov2 v hok hwf hev2
  exact ⟨mod, f, wfuel, hlu, hwfMod, hdec, hcall, hm2wf, hhash⟩

/-! ## 7. DreamCoder Sleep Combinator Promotion (`promoteDefectCombinator`) -/

/-- A DreamCoder offline sleep-phase discovered combinator packaging a recurring
    verified rewrite macro `macroTrace` plus an optional defect-skip threshold. -/
structure SleepDefectCombinator where
  name : String
  macroTrace : RewriteTrace
  expectedMinReduction : Nat
  deriving DecidableEq, Repr

/-- Promote a DreamCoder sleep-discovered combinator into the live kernel via
    `godelSwitchCheck`, enforcing `ProgRefines`, `RuntimeProgOk`, and `preservesLayerA`. -/
def promoteDefectCombinator (cur : CoreProg) (comb : SleepDefectCombinator)
    (c : LayerAConstraint) : Option CoreProg :=
  if comb.name == "" then none
  else godelSwitchCheck cur comb.macroTrace c

/-- **DreamCoder Sleep Combinator Promotion Soundness Theorem (`promoteDefectCombinator_sound`)**:
    Any promoted combinator accepted by `promoteDefectCombinator` satisfies
    `ProgRefines`, `RuntimeProgOk`, and `preservesLayerA`! -/
theorem promoteDefectCombinator_sound (cur cand : CoreProg)
    (comb : SleepDefectCombinator) (c : LayerAConstraint)
    (h : promoteDefectCombinator cur comb c = some cand) :
    ProgRefines cur cand ∧ RuntimeProgOk cand ∧ preservesLayerA cur cand c := by
  unfold promoteDefectCombinator at h
  split at h
  · simp at h
  · exact godelSwitchCheck_sound cur cand comb.macroTrace c h

/-- Lift a verified `DefectM 0` fast-path combinator into a guarded combinator whose
    fallback is always `exact` whenever `delta x ≠ 0#32`, guaranteeing zero error
    across the entire domain! -/
def promotedDefectEval {X Y : Type} (d : DefectM X Y 0) (x : X) : Y :=
  if d.delta x == 0#32 then d.fast x else d.exact x

theorem promotedDefectEval_exact {X Y : Type} [DecidableEq Y]
    (d : DefectM X Y 0) (hd : d.dist = discreteDist) (hs : d.sound) (x : X) :
    promotedDefectEval d x = d.exact x := by
  unfold promotedDefectEval
  split
  · rename_i h0
    have hzero : d.delta x = 0#32 := beq_iff_eq.mp h0
    have hle := hs x hzero
    rw [hd] at hle
    unfold discreteDist at hle
    by_cases heq : d.fast x = d.exact x
    · exact heq
    · simp [heq] at hle
  · rfl

end WrelaSpec
