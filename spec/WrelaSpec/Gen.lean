/-
  WrelaSpec.Gen — verified program generator and rejection oracle.

  The generator is a universal seed decoder: any core program has a
  seed encoding (mixed-radix Gödel numbering over the AST), and
  `genCoreProg` decodes a seed to a candidate program, keeping it
  iff the core checker accepts it (otherwise a fixed default
  program). Soundness is the filter; completeness is the
  encode/decode round trip. Buffers are generated from an
  edge-biased byte pool (boundary values and Hamming codewords).
-/
import WrelaSpec.Render
import WrelaSpec.Comptime

namespace WrelaSpec

/-- Seed pairing: `pairN a b + 1 = 2^a * (2b + 1)`, computed by
    recursion on `a` so inversion is structural. -/
def pairN : Nat → Nat → Nat
  | 0, b => 2 * b
  | a + 1, b => 2 * pairN a b + 1

/-- Inverse of `pairN` (well-founded recursion stripping factors
    of two). -/
def unpairN : Nat → Nat × Nat
  | 0 => (0, 0)
  | n + 1 =>
      if (n + 1) % 2 == 0 then (0, (n + 1) / 2)
      else ((unpairN ((n + 1) / 2)).1 + 1, (unpairN ((n + 1) / 2)).2)
termination_by n => n

theorem unpairN_zero : unpairN 0 = (0, 0) := by simp [unpairN]

theorem unpairN_succ_even {n : Nat} (h : (n + 1) % 2 = 0) :
    unpairN (n + 1) = (0, (n + 1) / 2) := by
  simp [unpairN, h]

theorem unpairN_succ_odd {n : Nat} (h : (n + 1) % 2 ≠ 0) :
    unpairN (n + 1) =
      ((unpairN ((n + 1) / 2)).1 + 1, (unpairN ((n + 1) / 2)).2) := by
  simp [unpairN, h]

theorem unpairN_pairN : ∀ (a b : Nat), unpairN (pairN a b) = (a, b) := by
  intro a
  induction a with
  | zero =>
      intro b
      cases b with
      | zero => exact unpairN_zero
      | succ b =>
          have h1 : pairN 0 (b + 1) = (2 * b + 1) + 1 := by
            simp [pairN]; omega
          rw [h1, unpairN_succ_even (by omega)]
          congr 1
          omega
  | succ a ih =>
      intro b
      have h1 : pairN (a + 1) b = (2 * pairN a b) + 1 := rfl
      rw [h1, unpairN_succ_odd (by omega)]
      have h2 : (2 * pairN a b + 1) / 2 = pairN a b := by omega
      rw [h2, ih b]

/-- Encode a list of nats as a seed (`[]` ↦ 0, cons ↦ pair + 1). -/
def encNatList : List Nat → Nat
  | [] => 0
  | x :: xs => pairN x (encNatList xs) + 1

/-- Decode a seed to a list of nats, fuel-bounded by length. -/
def decodeNatList : Nat → Nat → List Nat
  | 0, _ => []
  | _ + 1, 0 => []
  | f + 1, n + 1 => (unpairN n).1 :: decodeNatList f (unpairN n).2

theorem decodeNatList_encNatList : ∀ (f : Nat) (l : List Nat),
    l.length ≤ f → decodeNatList f (encNatList l) = l := by
  intro f
  induction f with
  | zero =>
      intro l hl
      simp at hl
      subst hl
      rfl
  | succ f ih =>
      intro l hl
      cases l with
      | nil => rfl
      | cons x xs =>
          have hlen : xs.length ≤ f := by
            simp at hl ⊢; omega
          have h1 : encNatList (x :: xs) = pairN x (encNatList xs) + 1 := rfl
          rw [h1]
          show (unpairN (pairN x (encNatList xs))).1 ::
              decodeNatList f (unpairN (pairN x (encNatList xs))).2 = x :: xs
          rw [unpairN_pairN]
          simp only []
          rw [ih xs hlen]

theorem encNatList_length_le : ∀ (l : List Nat) (f : Nat),
    l.length ≤ f → ∃ s, decodeNatList f s = l :=
  fun l f hl => ⟨encNatList l, decodeNatList_encNatList f l hl⟩

/-- Encode a string as a seed (char codes). -/
def encString (s : String) : Nat := encNatList (s.toList.map Char.toNat)

/-- Decode a seed to a string. -/
def decodeString (f : Nat) (seed : Nat) : String :=
  String.ofList ((decodeNatList f seed).map (fun n => Char.ofNat n))

theorem decodeString_encString (f : Nat) (s : String)
    (h : s.toList.length ≤ f) :
    decodeString f (encString s) = s := by
  have hmap : (s.toList.map Char.toNat).map (fun n => Char.ofNat n) =
      s.toList := by
    rw [List.map_map]
    exact map_id_of_forall _ _ (fun c _ => Char.ofNat_toNat c)
  unfold decodeString encString
  rw [decodeNatList_encNatList f _ (by simpa using h), hmap]
  exact String.ofList_toList

/- Encode a core program fragment size measure. All depths are
    sums (not maxima) so subterm bounds follow by `omega`. -/
mutual
def tyDepth : Ty → Nat
  | .structTy fs => 1 + tyListDepth fs
  | .enumTy _ ps => 1 + tyListDepth ps
  | .sliceTy e _ => 1 + tyDepth e
  | _ => 1

def tyListDepth : TyList → Nat
  | .nil => 1
  | .cons t rest => 1 + tyDepth t + tyListDepth rest
end

def encBool (b : Bool) : Nat := if b then 1 else 0

def decodeBool (n : Nat) : Bool := n == 1

theorem decodeBool_encBool (b : Bool) : decodeBool (encBool b) = b := by
  cases b <;> rfl

mutual
/-- Encode a type as `tag + 16 * payload`. -/
def encTy : Ty → Nat
  | .i8 => 0 | .i16 => 1 | .u8 => 2 | .u16 => 3 | .i32 => 4
  | .i64 => 5 | .fix16 => 6 | .q15 => 7 | .q12 => 8
  | .bam16 => 9 | .v128 => 10 | .void => 11
  | .structTy fs => 12 + 16 * encTyList fs
  | .enumTy n ps => 13 + 16 * pairN n (encTyList ps)
  | .sliceTy e b => 14 + 16 * pairN (encTy e) (encBool b)

def encTyList : TyList → Nat
  | .nil => 0
  | .cons t rest => pairN (encTy t) (encTyList rest) + 1
end

mutual
/-- Decode a type from a seed, fuel-bounded by `tyDepth`. -/
def decodeTy : Nat → Nat → Ty
  | 0, _ => .i32
  | f + 1, seed =>
      match seed % 16 with
      | 0 => .i8
      | 1 => .i16
      | 2 => .u8
      | 3 => .u16
      | 4 => .i32
      | 5 => .i64
      | 6 => .fix16
      | 7 => .q15
      | 8 => .q12
      | 9 => .bam16
      | 10 => .v128
      | 11 => .void
      | 12 => .structTy (decodeTyList f (seed / 16))
      | 13 => .enumTy (unpairN (seed / 16)).1
          (decodeTyList f (unpairN (seed / 16)).2)
      | 14 => .sliceTy (decodeTy f (unpairN (seed / 16)).1)
          (decodeBool (unpairN (seed / 16)).2)
      | _ => .i8

def decodeTyList : Nat → Nat → TyList
  | 0, _ => .nil
  | _ + 1, 0 => .nil
  | f + 1, n + 1 =>
      .cons (decodeTy f (unpairN n).1) (decodeTyList f (unpairN n).2)
end

theorem tyDepth_pos : ∀ (ty : Ty), 1 ≤ tyDepth ty := by
  intro ty
  cases ty <;> simp only [tyDepth] <;> omega

theorem tyListDepth_pos : ∀ (l : TyList), 1 ≤ tyListDepth l := by
  intro l
  cases l <;> simp only [tyListDepth] <;> omega

/-- Completeness for types, by fuel induction (both motives are
    proved together, since `induction` does not support the mutual
    `TyList`). -/
theorem decodeTyEnc_all : ∀ (f : Nat),
    (∀ (ty : Ty), tyDepth ty ≤ f → decodeTy f (encTy ty) = ty) ∧
    (∀ (l : TyList), tyListDepth l ≤ f →
      decodeTyList f (encTyList l) = l) := by
  intro f
  induction f with
  | zero =>
      constructor
      · intro ty h
        cases ty <;> simp [tyDepth] at h
      · intro l h
        cases l with
        | nil => simp [tyListDepth] at h
        | cons t rest =>
            simp [tyListDepth] at h
  | succ f ih =>
      constructor
      · intro ty h
        cases ty with
        | i8 => rfl
        | i16 => rfl
        | u8 => rfl
        | u16 => rfl
        | i32 => rfl
        | i64 => rfl
        | fix16 => rfl
        | q15 => rfl
        | q12 => rfl
        | bam16 => rfl
        | v128 => rfl
        | void => rfl
        | structTy fs =>
            have hfs : tyListDepth fs ≤ f := by
              simp [tyDepth] at h ⊢; omega
            show decodeTy (f + 1) (12 + 16 * encTyList fs) = .structTy fs
            have htag : (12 + 16 * encTyList fs) % 16 = 12 := by omega
            have hdiv : (12 + 16 * encTyList fs) / 16 = encTyList fs := by
              omega
            simp [decodeTy, htag, hdiv, ih.2 fs hfs]
        | enumTy n ps =>
            have hps : tyListDepth ps ≤ f := by
              simp [tyDepth] at h ⊢; omega
            show decodeTy (f + 1) (13 + 16 * pairN n (encTyList ps)) =
              .enumTy n ps
            have htag : (13 + 16 * pairN n (encTyList ps)) % 16 = 13 := by
              omega
            have hdiv : (13 + 16 * pairN n (encTyList ps)) / 16 =
                pairN n (encTyList ps) := by omega
            simp [decodeTy, htag, hdiv, unpairN_pairN, ih.2 ps hps]
        | sliceTy e b =>
            have he : tyDepth e ≤ f := by
              simp [tyDepth] at h ⊢; omega
            show decodeTy (f + 1) (14 + 16 * pairN (encTy e) (encBool b)) =
              .sliceTy e b
            have htag : (14 + 16 * pairN (encTy e) (encBool b)) % 16 = 14 := by
              omega
            have hdiv : (14 + 16 * pairN (encTy e) (encBool b)) / 16 =
                pairN (encTy e) (encBool b) := by omega
            simp [decodeTy, htag, hdiv, unpairN_pairN, ih.1 e he,
              decodeBool_encBool]
      · intro l h
        cases l with
        | nil => rfl
        | cons t rest =>
            have hrest : tyListDepth rest ≤ f := by
              simp [tyListDepth] at h ⊢; omega
            have ht : tyDepth t ≤ f := by
              simp [tyListDepth] at h ⊢; omega
            have h1 : encTyList (.cons t rest) =
                pairN (encTy t) (encTyList rest) + 1 := rfl
            rw [h1]
            show TyList.cons (decodeTy f (unpairN (pairN (encTy t)
                (encTyList rest))).1)
              (decodeTyList f (unpairN (pairN (encTy t)
                (encTyList rest))).2) = .cons t rest
            rw [unpairN_pairN]
            simp only []
            rw [ih.1 t ht, ih.2 rest hrest]

theorem decodeTy_encTy (f : Nat) (ty : Ty) (h : tyDepth ty ≤ f) :
    decodeTy f (encTy ty) = ty := (decodeTyEnc_all f).1 ty h

theorem decodeTyList_encTyList (f : Nat) (l : TyList)
    (h : tyListDepth l ≤ f) :
    decodeTyList f (encTyList l) = l := (decodeTyEnc_all f).2 l h

/-- Small-enum codecs (index encodings, complete by case split). -/
def encBinOp : BinOp → Nat
  | .add => 0 | .sub => 1 | .mul => 2 | .div => 3 | .rem => 4
  | .band => 5 | .bor => 6 | .bxor => 7 | .shl => 8 | .shr => 9
  | .eq => 10 | .ne => 11 | .lt => 12 | .gt => 13 | .le => 14 | .ge => 15

def decodeBinOp : Nat → BinOp
  | 0 => .add | 1 => .sub | 2 => .mul | 3 => .div | 4 => .rem
  | 5 => .band | 6 => .bor | 7 => .bxor | 8 => .shl | 9 => .shr
  | 10 => .eq | 11 => .ne | 12 => .lt | 13 => .gt | 14 => .le
  | 15 => .ge | _ => .add

theorem decodeBinOp_encBinOp (op : BinOp) : decodeBinOp (encBinOp op) = op := by
  cases op <;> rfl

def encUnOp : UnOp → Nat
  | .neg => 0 | .bnot => 1 | .lnot => 2

def decodeUnOp : Nat → UnOp
  | 0 => .neg | 1 => .bnot | _ => .lnot

theorem decodeUnOp_encUnOp (op : UnOp) : decodeUnOp (encUnOp op) = op := by
  cases op <;> rfl

def encSegment : Segment → Nat
  | .state => 0 | .input => 1 | .table => 2 | .output => 3
  | .evalSeg => 4 | .scratch => 5

def decodeSegment : Nat → Segment
  | 0 => .state | 1 => .input | 2 => .table | 3 => .output
  | 4 => .evalSeg | _ => .scratch

theorem decodeSegment_encSegment (s : Segment) :
    decodeSegment (encSegment s) = s := by
  cases s <;> rfl

def encFnKind : FnKind → Nat
  | .pure => 0 | .step => 1 | .observe => 2 | .evalFn => 3 | .init => 4

def decodeFnKind : Nat → FnKind
  | 0 => .pure | 1 => .step | 2 => .observe | 3 => .evalFn | _ => .init

theorem decodeFnKind_encFnKind (k : FnKind) :
    decodeFnKind (encFnKind k) = k := by
  cases k <;> rfl

/-- Lane operations: `pairN tag index` (index 0 for plain ops). -/
def encLaneOp : LaneOp → Nat
  | .satAdd8 => pairN 0 0 | .satSub8 => pairN 1 0
  | .satAdd16 => pairN 2 0 | .satSub16 => pairN 3 0
  | .satUAdd8 => pairN 4 0 | .satUSub8 => pairN 5 0
  | .satUAdd16 => pairN 6 0 | .satUSub16 => pairN 7 0
  | .swizzle => pairN 8 0 | .dotI16 => pairN 9 0 | .popcnt8 => pairN 10 0
  | .splat8 => pairN 11 0 | .splat16 => pairN 12 0
  | .shl8 => pairN 13 0 | .shr8 => pairN 14 0
  | .shl16 => pairN 15 0 | .shr16 => pairN 16 0
  | .shrS8 => pairN 17 0 | .shrS16 => pairN 18 0
  | .extract8 i => pairN 19 i | .extract16 i => pairN 20 i
  | .insert8 i => pairN 21 i | .insert16 i => pairN 22 i

def decodeLaneOp (n : Nat) : LaneOp :=
  match (unpairN n).1 with
  | 0 => .satAdd8 | 1 => .satSub8 | 2 => .satAdd16 | 3 => .satSub16
  | 4 => .satUAdd8 | 5 => .satUSub8 | 6 => .satUAdd16 | 7 => .satUSub16
  | 8 => .swizzle | 9 => .dotI16 | 10 => .popcnt8
  | 11 => .splat8 | 12 => .splat16
  | 13 => .shl8 | 14 => .shr8 | 15 => .shl16 | 16 => .shr16
  | 17 => .shrS8 | 18 => .shrS16
  | 19 => .extract8 (unpairN n).2 | 20 => .extract16 (unpairN n).2
  | 21 => .insert8 (unpairN n).2 | 22 => .insert16 (unpairN n).2
  | _ => .satAdd8

theorem decodeLaneOp_encLaneOp (op : LaneOp) :
    decodeLaneOp (encLaneOp op) = op := by
  cases op <;>
    show decodeLaneOp (pairN _ _) = _ <;>
    unfold decodeLaneOp <;>
    rw [unpairN_pairN] <;>
    rfl

mutual
/- Depth measures for expressions (sums; every `Ty`/`String`
   component contributes its own depth). -/
def depthExpr : CoreExpr → Nat
  | .lit ty _ => 1 + tyDepth ty
  | .var name => 1 + (name.toList.length + 1)
  | .binop ty _ a b => 1 + tyDepth ty + depthExpr a + depthExpr b
  | .unop ty _ a => 1 + tyDepth ty + depthExpr a
  | .loadE _ idx ty => 1 + tyDepth ty + depthExpr idx
  | .sizeOfE ty => 1 + tyDepth ty
  | .alignOfE ty => 1 + tyDepth ty
  | .offsetOfE fs _ => 1 + tyListDepth fs
  | .laneE _ a b => 1 + depthExpr a + depthExpr b
  | .castE ty a => 1 + tyDepth ty + depthExpr a
  | .enumMk ty _ p => 1 + tyDepth ty + depthExpr p
  | .structMk ty fs => 1 + tyDepth ty + depthExprList fs

def depthExprList : ExprList → Nat
  | .nil => 1
  | .cons e rest => 1 + depthExpr e + depthExprList rest
end

mutual
def depthStmt : CoreStmt → Nat
  | .skip => 1
  | .seq a b => 1 + depthStmt a + depthStmt b
  | .assign name e => 1 + (name.toList.length + 1) + depthExpr e
  | .store _ idx ty e => 1 + tyDepth ty + depthExpr idx + depthExpr e
  | .callStmt fn args result =>
      1 + (fn.toList.length + 1) + depthExprList args +
        (result.toList.length + 1)
  | .assignComptime name fn args =>
      1 + (name.toList.length + 1) + (fn.toList.length + 1) +
        depthExprList args
  | .comptimeFor var _ _ body =>
      1 + (var.toList.length + 1) + depthStmt body
  | .bakeLut _ vals => 1 + depthExprList vals
  | .ifStmt c t e => 1 + depthExpr c + depthStmt t + depthStmt e
  | .whileStmt c b => 1 + depthExpr c + depthStmt b
  | .matchStmt s arms d =>
      1 + depthExpr s + depthArmList arms + depthStmt d
  | .breakStmt => 1
  | .catchBreak b ob => 1 + depthStmt b + depthStmt ob
  | .returnStmt e => 1 + depthExpr e

def depthArmList : ArmList → Nat
  | .nil => 1
  | .cons _ body rest => 1 + depthStmt body + depthArmList rest
end

def depthPairList : List (String × Ty) → Nat
  | [] => 1
  | p :: rest =>
      1 + (p.1.toList.length + 1) + tyDepth p.2 + depthPairList rest

def depthSlices : List SliceRef → Nat
  | [] => 1
  | s :: rest => 1 + s.off + s.len + depthSlices rest

def depthFn (f : CoreFn) : Nat :=
  1 + (f.name.toList.length + 1) + depthPairList f.params +
    depthPairList f.locals + depthSlices f.slices + depthStmt f.body +
    tyDepth f.retTy

def depthProg (p : CoreProg) : Nat :=
  1 + (p.fns.foldr (fun f acc => (depthFn f + 1) + acc) 0) +
    (byteList p.tableBytes).length + 1

mutual
/-- Encode a core expression as `tag + 16 * payload`. -/
def encExpr : CoreExpr → Nat
  | .lit ty v => 0 + 16 * pairN (encTy ty) v.toNat
  | .var name => 1 + 16 * encString name
  | .binop ty op a b =>
      2 + 16 * pairN (encTy ty)
        (pairN (encBinOp op) (pairN (encExpr a) (encExpr b)))
  | .unop ty op a =>
      3 + 16 * pairN (encTy ty) (pairN (encUnOp op) (encExpr a))
  | .loadE seg idx ty =>
      4 + 16 * pairN (encSegment seg) (pairN (encExpr idx) (encTy ty))
  | .sizeOfE ty => 5 + 16 * encTy ty
  | .alignOfE ty => 6 + 16 * encTy ty
  | .offsetOfE fs idx => 7 + 16 * pairN (encTyList fs) idx
  | .laneE op a b =>
      8 + 16 * pairN (encLaneOp op) (pairN (encExpr a) (encExpr b))
  | .castE ty a => 9 + 16 * pairN (encTy ty) (encExpr a)
  | .enumMk ty tag p =>
      10 + 16 * pairN (encTy ty) (pairN tag (encExpr p))
  | .structMk ty fs =>
      11 + 16 * pairN (encTy ty) (encExprList fs)

def encExprList : ExprList → Nat
  | .nil => 0
  | .cons e rest => pairN (encExpr e) (encExprList rest) + 1
end

mutual
/-- Decode a core expression from a seed, fuel-bounded by
    `depthExpr`. -/
def decodeExpr : Nat → Nat → CoreExpr
  | 0, _ => .lit .i32 0
  | f + 1, seed =>
      match seed % 16 with
      | 0 => .lit (decodeTy f (unpairN (seed / 16)).1)
          (BitVec.ofNat 128 (unpairN (seed / 16)).2)
      | 1 => .var (decodeString f (seed / 16))
      | 2 => .binop (decodeTy f (unpairN (seed / 16)).1)
          (decodeBinOp (unpairN (unpairN (seed / 16)).2).1)
          (decodeExpr f (unpairN (unpairN (unpairN (seed / 16)).2).2).1)
          (decodeExpr f (unpairN (unpairN (unpairN (seed / 16)).2).2).2)
      | 3 => .unop (decodeTy f (unpairN (seed / 16)).1)
          (decodeUnOp (unpairN (unpairN (seed / 16)).2).1)
          (decodeExpr f (unpairN (unpairN (seed / 16)).2).2)
      | 4 => .loadE (decodeSegment (unpairN (seed / 16)).1)
          (decodeExpr f (unpairN (unpairN (seed / 16)).2).1)
          (decodeTy f (unpairN (unpairN (seed / 16)).2).2)
      | 5 => .sizeOfE (decodeTy f (seed / 16))
      | 6 => .alignOfE (decodeTy f (seed / 16))
      | 7 => .offsetOfE (decodeTyList f (unpairN (seed / 16)).1)
          (unpairN (seed / 16)).2
      | 8 => .laneE (decodeLaneOp (unpairN (seed / 16)).1)
          (decodeExpr f (unpairN (unpairN (seed / 16)).2).1)
          (decodeExpr f (unpairN (unpairN (seed / 16)).2).2)
      | 9 => .castE (decodeTy f (unpairN (seed / 16)).1)
          (decodeExpr f (unpairN (seed / 16)).2)
      | 10 => .enumMk (decodeTy f (unpairN (seed / 16)).1)
          (unpairN (unpairN (seed / 16)).2).1
          (decodeExpr f (unpairN (unpairN (seed / 16)).2).2)
      | 11 => .structMk (decodeTy f (unpairN (seed / 16)).1)
          (decodeExprList f (unpairN (seed / 16)).2)
      | _ => .lit .i32 0

def decodeExprList : Nat → Nat → ExprList
  | 0, _ => .nil
  | _ + 1, 0 => .nil
  | f + 1, n + 1 =>
      .cons (decodeExpr f (unpairN n).1) (decodeExprList f (unpairN n).2)
end

theorem depthExpr_pos : ∀ (e : CoreExpr), 1 ≤ depthExpr e := by
  intro e
  cases e <;> simp only [depthExpr] <;> omega

theorem depthExprList_pos : ∀ (l : ExprList), 1 ≤ depthExprList l := by
  intro l
  cases l <;> simp only [depthExprList] <;> omega

/-- Completeness for expressions, by fuel induction. -/
theorem decodeExprEnc_all : ∀ (f : Nat),
    (∀ (e : CoreExpr), depthExpr e ≤ f → decodeExpr f (encExpr e) = e) ∧
    (∀ (l : ExprList), depthExprList l ≤ f →
      decodeExprList f (encExprList l) = l) := by
  intro f
  induction f with
  | zero =>
      constructor
      · intro e h
        have h1 := depthExpr_pos e
        omega
      · intro l h
        have h1 := depthExprList_pos l
        omega
  | succ f ih =>
      constructor
      · intro e h
        cases e with
        | lit ty v =>
            have hty : tyDepth ty ≤ f := by
              simp only [depthExpr] at h; omega
            have hb : BitVec.ofNat 128 v.toNat = v := by
              apply BitVec.eq_of_toNat_eq
              rw [BitVec.toNat_ofNat]
              exact Nat.mod_eq_of_lt v.isLt
            have htag : (0 + 16 * pairN (encTy ty) v.toNat) % 16 = 0 := by
              omega
            have hdiv : (0 + 16 * pairN (encTy ty) v.toNat) / 16 =
                pairN (encTy ty) v.toNat := by omega
            simp [decodeExpr, encExpr, htag, hdiv, unpairN_pairN,
              decodeTy_encTy f ty hty, hb]
        | var name =>
            have hlen : name.toList.length ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (1 + 16 * encString name) % 16 = 1 := by omega
            have hdiv : (1 + 16 * encString name) / 16 =
                encString name := by omega
            simp [decodeExpr, encExpr, htag, hdiv, decodeString_encString f name hlen]
        | binop ty op a b =>
            have hty : tyDepth ty ≤ f := by
              simp only [depthExpr] at h; omega
            have ha : depthExpr a ≤ f := by
              simp only [depthExpr] at h; omega
            have hb : depthExpr b ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (2 + 16 * pairN (encTy ty) (pairN (encBinOp op)
                (pairN (encExpr a) (encExpr b)))) % 16 = 2 := by omega
            have hdiv : (2 + 16 * pairN (encTy ty) (pairN (encBinOp op)
                (pairN (encExpr a) (encExpr b)))) / 16 =
                pairN (encTy ty) (pairN (encBinOp op)
                  (pairN (encExpr a) (encExpr b))) := by omega
            simp [decodeExpr, encExpr, htag, hdiv, unpairN_pairN,
              decodeTy_encTy f ty hty, decodeBinOp_encBinOp op,
              ih.1 a ha, ih.1 b hb]
        | unop ty op a =>
            have hty : tyDepth ty ≤ f := by
              simp only [depthExpr] at h; omega
            have ha : depthExpr a ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (3 + 16 * pairN (encTy ty)
                (pairN (encUnOp op) (encExpr a))) % 16 = 3 := by omega
            have hdiv : (3 + 16 * pairN (encTy ty)
                (pairN (encUnOp op) (encExpr a))) / 16 =
                pairN (encTy ty) (pairN (encUnOp op) (encExpr a)) := by omega
            simp [decodeExpr, encExpr, htag, hdiv, unpairN_pairN,
              decodeTy_encTy f ty hty, decodeUnOp_encUnOp op, ih.1 a ha]
        | loadE seg idx ty =>
            have hty : tyDepth ty ≤ f := by
              simp only [depthExpr] at h; omega
            have hidx : depthExpr idx ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (4 + 16 * pairN (encSegment seg)
                (pairN (encExpr idx) (encTy ty))) % 16 = 4 := by omega
            have hdiv : (4 + 16 * pairN (encSegment seg)
                (pairN (encExpr idx) (encTy ty))) / 16 =
                pairN (encSegment seg) (pairN (encExpr idx) (encTy ty)) := by
              omega
            simp [decodeExpr, encExpr, htag, hdiv, unpairN_pairN,
              decodeSegment_encSegment seg, ih.1 idx hidx,
              decodeTy_encTy f ty hty]
        | sizeOfE ty =>
            have hty : tyDepth ty ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (5 + 16 * encTy ty) % 16 = 5 := by omega
            have hdiv : (5 + 16 * encTy ty) / 16 = encTy ty := by omega
            simp [decodeExpr, encExpr, htag, hdiv, decodeTy_encTy f ty hty]
        | alignOfE ty =>
            have hty : tyDepth ty ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (6 + 16 * encTy ty) % 16 = 6 := by omega
            have hdiv : (6 + 16 * encTy ty) / 16 = encTy ty := by omega
            simp [decodeExpr, encExpr, htag, hdiv, decodeTy_encTy f ty hty]
        | offsetOfE fs idx =>
            have hfs : tyListDepth fs ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (7 + 16 * pairN (encTyList fs) idx) % 16 = 7 := by
              omega
            have hdiv : (7 + 16 * pairN (encTyList fs) idx) / 16 =
                pairN (encTyList fs) idx := by omega
            simp [decodeExpr, encExpr, htag, hdiv, unpairN_pairN,
              decodeTyList_encTyList f fs hfs]
        | laneE op a b =>
            have ha : depthExpr a ≤ f := by
              simp only [depthExpr] at h; omega
            have hb : depthExpr b ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (8 + 16 * pairN (encLaneOp op)
                (pairN (encExpr a) (encExpr b))) % 16 = 8 := by omega
            have hdiv : (8 + 16 * pairN (encLaneOp op)
                (pairN (encExpr a) (encExpr b))) / 16 =
                pairN (encLaneOp op) (pairN (encExpr a) (encExpr b)) := by
              omega
            simp [decodeExpr, encExpr, htag, hdiv, unpairN_pairN,
              decodeLaneOp_encLaneOp op, ih.1 a ha, ih.1 b hb]
        | castE ty a =>
            have hty : tyDepth ty ≤ f := by
              simp only [depthExpr] at h; omega
            have ha : depthExpr a ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (9 + 16 * pairN (encTy ty) (encExpr a)) % 16 = 9 := by
              omega
            have hdiv : (9 + 16 * pairN (encTy ty) (encExpr a)) / 16 =
                pairN (encTy ty) (encExpr a) := by omega
            simp [decodeExpr, encExpr, htag, hdiv, unpairN_pairN,
              decodeTy_encTy f ty hty, ih.1 a ha]
        | enumMk ty tag p =>
            have hty : tyDepth ty ≤ f := by
              simp only [depthExpr] at h; omega
            have hp : depthExpr p ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (10 + 16 * pairN (encTy ty)
                (pairN tag (encExpr p))) % 16 = 10 := by omega
            have hdiv : (10 + 16 * pairN (encTy ty)
                (pairN tag (encExpr p))) / 16 =
                pairN (encTy ty) (pairN tag (encExpr p)) := by omega
            simp [decodeExpr, encExpr, htag, hdiv, unpairN_pairN,
              decodeTy_encTy f ty hty, ih.1 p hp]
        | structMk ty fs =>
            have hty : tyDepth ty ≤ f := by
              simp only [depthExpr] at h; omega
            have hfs : depthExprList fs ≤ f := by
              simp only [depthExpr] at h; omega
            have htag : (11 + 16 * pairN (encTy ty)
                (encExprList fs)) % 16 = 11 := by omega
            have hdiv : (11 + 16 * pairN (encTy ty)
                (encExprList fs)) / 16 =
                pairN (encTy ty) (encExprList fs) := by omega
            simp [decodeExpr, encExpr, htag, hdiv, unpairN_pairN,
              decodeTy_encTy f ty hty, ih.2 fs hfs]
      · intro l h
        cases l with
        | nil => rfl
        | cons e rest =>
            have he : depthExpr e ≤ f := by
              simp only [depthExprList] at h; omega
            have hrest : depthExprList rest ≤ f := by
              simp only [depthExprList] at h; omega
            have h1 : encExprList (.cons e rest) =
                pairN (encExpr e) (encExprList rest) + 1 := rfl
            rw [h1]
            show ExprList.cons (decodeExpr f (unpairN (pairN (encExpr e)
                (encExprList rest))).1)
              (decodeExprList f (unpairN (pairN (encExpr e)
                (encExprList rest))).2) = .cons e rest
            rw [unpairN_pairN]
            simp only []
            rw [ih.1 e he, ih.2 rest hrest]

theorem decodeExpr_encExpr (f : Nat) (e : CoreExpr)
    (h : depthExpr e ≤ f) : decodeExpr f (encExpr e) = e :=
  (decodeExprEnc_all f).1 e h

theorem decodeExprList_encExprList (f : Nat) (l : ExprList)
    (h : depthExprList l ≤ f) : decodeExprList f (encExprList l) = l :=
  (decodeExprEnc_all f).2 l h

/-- Encode a slice reference. -/
def encSlice (s : SliceRef) : Nat :=
  pairN (encSegment s.seg) (pairN s.off (pairN s.len (encBool s.isMut)))

/-- Decode a slice reference. -/
def decodeSliceNat (n : Nat) : SliceRef :=
  match unpairN n with
  | (sg, rest1) =>
    match unpairN rest1 with
    | (off, rest2) =>
      match unpairN rest2 with
      | (len, mus) =>
          { seg := decodeSegment sg, off := off, len := len,
            isMut := decodeBool mus }

theorem decodeSliceNat_encSlice (s : SliceRef) :
    decodeSliceNat (encSlice s) = s := by
  cases s with
  | mk seg off len isMut =>
      show decodeSliceNat (pairN _ (pairN _ (pairN _ _))) = _
      unfold decodeSliceNat
      simp only [unpairN_pairN, decodeSegment_encSegment, decodeBool_encBool]

mutual
/-- Encode a core statement as `tag + 16 * payload`. -/
def encStmt : CoreStmt → Nat
  | .skip => 0
  | .seq a b => 1 + 16 * pairN (encStmt a) (encStmt b)
  | .assign name e => 2 + 16 * pairN (encString name) (encExpr e)
  | .store slice idx ty e =>
      3 + 16 * pairN (encSlice slice)
        (pairN (encExpr idx) (pairN (encTy ty) (encExpr e)))
  | .callStmt fn args result =>
      4 + 16 * pairN (encString fn)
        (pairN (encExprList args) (encString result))
  | .assignComptime name fn args =>
      5 + 16 * pairN (encString name)
        (pairN (encString fn) (encExprList args))
  | .comptimeFor var lo hi body =>
      6 + 16 * pairN (encString var) (pairN lo (pairN hi (encStmt body)))
  | .bakeLut off vals => 7 + 16 * pairN off (encExprList vals)
  | .ifStmt c t e =>
      8 + 16 * pairN (encExpr c) (pairN (encStmt t) (encStmt e))
  | .whileStmt c b => 9 + 16 * pairN (encExpr c) (encStmt b)
  | .matchStmt s arms d =>
      10 + 16 * pairN (encExpr s) (pairN (encArmList arms) (encStmt d))
  | .breakStmt => 11
  | .catchBreak b ob =>
      12 + 16 * pairN (encStmt b) (encStmt ob)
  | .returnStmt e => 13 + 16 * encExpr e

def encArmList : ArmList → Nat
  | .nil => 0
  | .cons tag body rest =>
      pairN tag (pairN (encStmt body) (encArmList rest)) + 1
end

mutual
/-- Decode a core statement from a seed, fuel-bounded by
    `depthStmt`. -/
def decodeStmt : Nat → Nat → CoreStmt
  | 0, _ => .skip
  | f + 1, seed =>
      match seed % 16 with
      | 0 => .skip
      | 1 => .seq (decodeStmt f (unpairN (seed / 16)).1)
          (decodeStmt f (unpairN (seed / 16)).2)
      | 2 => .assign (decodeString f (unpairN (seed / 16)).1)
          (decodeExpr f (unpairN (seed / 16)).2)
      | 3 => .store (decodeSliceNat (unpairN (seed / 16)).1)
          (decodeExpr f (unpairN (unpairN (seed / 16)).2).1)
          (decodeTy f (unpairN (unpairN (unpairN (seed / 16)).2).2).1)
          (decodeExpr f (unpairN (unpairN (unpairN (seed / 16)).2).2).2)
      | 4 => .callStmt (decodeString f (unpairN (seed / 16)).1)
          (decodeExprList f (unpairN (unpairN (seed / 16)).2).1)
          (decodeString f (unpairN (unpairN (seed / 16)).2).2)
      | 5 => .assignComptime (decodeString f (unpairN (seed / 16)).1)
          (decodeString f (unpairN (unpairN (seed / 16)).2).1)
          (decodeExprList f (unpairN (unpairN (seed / 16)).2).2)
      | 6 => .comptimeFor (decodeString f (unpairN (seed / 16)).1)
          (unpairN (unpairN (seed / 16)).2).1
          (unpairN (unpairN (unpairN (seed / 16)).2).2).1
          (decodeStmt f (unpairN (unpairN (unpairN (seed / 16)).2).2).2)
      | 7 => .bakeLut (unpairN (seed / 16)).1
          (decodeExprList f (unpairN (seed / 16)).2)
      | 8 => .ifStmt (decodeExpr f (unpairN (seed / 16)).1)
          (decodeStmt f (unpairN (unpairN (seed / 16)).2).1)
          (decodeStmt f (unpairN (unpairN (seed / 16)).2).2)
      | 9 => .whileStmt (decodeExpr f (unpairN (seed / 16)).1)
          (decodeStmt f (unpairN (seed / 16)).2)
      | 10 => .matchStmt (decodeExpr f (unpairN (seed / 16)).1)
          (decodeArmList f (unpairN (unpairN (seed / 16)).2).1)
          (decodeStmt f (unpairN (unpairN (seed / 16)).2).2)
      | 11 => .breakStmt
      | 12 => .catchBreak (decodeStmt f (unpairN (seed / 16)).1)
          (decodeStmt f (unpairN (seed / 16)).2)
      | 13 => .returnStmt (decodeExpr f (seed / 16))
      | _ => .skip

def decodeArmList : Nat → Nat → ArmList
  | 0, _ => .nil
  | _ + 1, 0 => .nil
  | f + 1, n + 1 =>
      .cons (unpairN n).1
        (decodeStmt f (unpairN (unpairN n).2).1)
        (decodeArmList f (unpairN (unpairN n).2).2)
end

theorem depthStmt_pos : ∀ (s : CoreStmt), 1 ≤ depthStmt s := by
  intro s
  cases s <;> simp only [depthStmt] <;> omega

theorem depthArmList_pos : ∀ (l : ArmList), 1 ≤ depthArmList l := by
  intro l
  cases l <;> simp only [depthArmList] <;> omega

/-- Completeness for statements, by fuel induction. -/
theorem decodeStmtEnc_all : ∀ (f : Nat),
    (∀ (s : CoreStmt), depthStmt s ≤ f → decodeStmt f (encStmt s) = s) ∧
    (∀ (l : ArmList), depthArmList l ≤ f →
      decodeArmList f (encArmList l) = l) := by
  intro f
  induction f with
  | zero =>
      constructor
      · intro s h
        have h1 := depthStmt_pos s
        omega
      · intro l h
        have h1 := depthArmList_pos l
        omega
  | succ f ih =>
      constructor
      · intro s h
        cases s with
        | skip => rfl
        | seq a b =>
            have ha : depthStmt a ≤ f := by
              simp only [depthStmt] at h; omega
            have hb : depthStmt b ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (1 + 16 * pairN (encStmt a) (encStmt b)) % 16 = 1 := by
              omega
            have hdiv : (1 + 16 * pairN (encStmt a) (encStmt b)) / 16 =
                pairN (encStmt a) (encStmt b) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              ih.1 a ha, ih.1 b hb]
        | assign name e =>
            have hname : name.toList.length ≤ f := by
              simp only [depthStmt] at h; omega
            have he : depthExpr e ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (2 + 16 * pairN (encString name)
                (encExpr e)) % 16 = 2 := by omega
            have hdiv : (2 + 16 * pairN (encString name)
                (encExpr e)) / 16 =
                pairN (encString name) (encExpr e) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              decodeString_encString f name hname,
              decodeExpr_encExpr f e he]
        | store slice idx ty e =>
            have hidx : depthExpr idx ≤ f := by
              simp only [depthStmt] at h; omega
            have hty : tyDepth ty ≤ f := by
              simp only [depthStmt] at h; omega
            have he : depthExpr e ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (3 + 16 * pairN (encSlice slice) (pairN
                (encExpr idx) (pairN (encTy ty) (encExpr e)))) % 16 = 3 := by
              omega
            have hdiv : (3 + 16 * pairN (encSlice slice) (pairN
                (encExpr idx) (pairN (encTy ty) (encExpr e)))) / 16 =
                pairN (encSlice slice) (pairN (encExpr idx)
                  (pairN (encTy ty) (encExpr e))) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              decodeSliceNat_encSlice slice, decodeExpr_encExpr f idx hidx,
              decodeTy_encTy f ty hty, decodeExpr_encExpr f e he]
        | callStmt fn args result =>
            have hfn : fn.toList.length ≤ f := by
              simp only [depthStmt] at h; omega
            have hargs : depthExprList args ≤ f := by
              simp only [depthStmt] at h; omega
            have hres : result.toList.length ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (4 + 16 * pairN (encString fn) (pairN
                (encExprList args) (encString result))) % 16 = 4 := by omega
            have hdiv : (4 + 16 * pairN (encString fn) (pairN
                (encExprList args) (encString result))) / 16 =
                pairN (encString fn) (pairN (encExprList args)
                  (encString result)) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              decodeString_encString f fn hfn,
              decodeExprList_encExprList f args hargs,
              decodeString_encString f result hres]
        | assignComptime name fn args =>
            have hname : name.toList.length ≤ f := by
              simp only [depthStmt] at h; omega
            have hfn : fn.toList.length ≤ f := by
              simp only [depthStmt] at h; omega
            have hargs : depthExprList args ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (5 + 16 * pairN (encString name) (pairN
                (encString fn) (encExprList args))) % 16 = 5 := by omega
            have hdiv : (5 + 16 * pairN (encString name) (pairN
                (encString fn) (encExprList args))) / 16 =
                pairN (encString name) (pairN (encString fn)
                  (encExprList args)) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              decodeString_encString f name hname,
              decodeString_encString f fn hfn,
              decodeExprList_encExprList f args hargs]
        | comptimeFor var lo hi body =>
            have hvar : var.toList.length ≤ f := by
              simp only [depthStmt] at h; omega
            have hbody : depthStmt body ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (6 + 16 * pairN (encString var)
                (pairN lo (pairN hi (encStmt body)))) % 16 = 6 := by omega
            have hdiv : (6 + 16 * pairN (encString var)
                (pairN lo (pairN hi (encStmt body)))) / 16 =
                pairN (encString var) (pairN lo (pairN hi (encStmt body))) := by
              omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              decodeString_encString f var hvar, ih.1 body hbody]
        | bakeLut off vals =>
            have hvals : depthExprList vals ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (7 + 16 * pairN off (encExprList vals)) % 16 = 7 := by
              omega
            have hdiv : (7 + 16 * pairN off (encExprList vals)) / 16 =
                pairN off (encExprList vals) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              decodeExprList_encExprList f vals hvals]
        | ifStmt c t e =>
            have hc : depthExpr c ≤ f := by
              simp only [depthStmt] at h; omega
            have ht : depthStmt t ≤ f := by
              simp only [depthStmt] at h; omega
            have he : depthStmt e ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (8 + 16 * pairN (encExpr c)
                (pairN (encStmt t) (encStmt e))) % 16 = 8 := by omega
            have hdiv : (8 + 16 * pairN (encExpr c)
                (pairN (encStmt t) (encStmt e))) / 16 =
                pairN (encExpr c) (pairN (encStmt t) (encStmt e)) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              decodeExpr_encExpr f c hc, ih.1 t ht, ih.1 e he]
        | whileStmt c b =>
            have hc : depthExpr c ≤ f := by
              simp only [depthStmt] at h; omega
            have hb : depthStmt b ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (9 + 16 * pairN (encExpr c)
                (encStmt b)) % 16 = 9 := by omega
            have hdiv : (9 + 16 * pairN (encExpr c)
                (encStmt b)) / 16 =
                pairN (encExpr c) (encStmt b) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              decodeExpr_encExpr f c hc, ih.1 b hb]
        | matchStmt scrut arms d =>
            have hs : depthExpr scrut ≤ f := by
              simp only [depthStmt] at h; omega
            have harms : depthArmList arms ≤ f := by
              simp only [depthStmt] at h; omega
            have hd : depthStmt d ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (10 + 16 * pairN (encExpr scrut) (pairN
                (encArmList arms) (encStmt d))) % 16 = 10 := by omega
            have hdiv : (10 + 16 * pairN (encExpr scrut) (pairN
                (encArmList arms) (encStmt d))) / 16 =
                pairN (encExpr scrut) (pairN (encArmList arms)
                  (encStmt d)) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              decodeExpr_encExpr f scrut hs, ih.2 arms harms, ih.1 d hd]
        | breakStmt => rfl
        | catchBreak b ob =>
            have hb : depthStmt b ≤ f := by
              simp only [depthStmt] at h; omega
            have hob : depthStmt ob ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (12 + 16 * pairN (encStmt b)
                (encStmt ob)) % 16 = 12 := by omega
            have hdiv : (12 + 16 * pairN (encStmt b)
                (encStmt ob)) / 16 =
                pairN (encStmt b) (encStmt ob) := by omega
            simp [decodeStmt, encStmt, htag, hdiv, unpairN_pairN,
              ih.1 b hb, ih.1 ob hob]
        | returnStmt e =>
            have he : depthExpr e ≤ f := by
              simp only [depthStmt] at h; omega
            have htag : (13 + 16 * encExpr e) % 16 = 13 := by omega
            have hdiv : (13 + 16 * encExpr e) / 16 = encExpr e := by omega
            simp [decodeStmt, encStmt, htag, hdiv,
              decodeExpr_encExpr f e he]
      · intro l h
        cases l with
        | nil => rfl
        | cons tag body rest =>
            have hbody : depthStmt body ≤ f := by
              simp only [depthArmList] at h; omega
            have hrest : depthArmList rest ≤ f := by
              simp only [depthArmList] at h; omega
            have h1 : encArmList (.cons tag body rest) =
                pairN tag (pairN (encStmt body) (encArmList rest)) + 1 := rfl
            rw [h1]
            show ArmList.cons ((unpairN (pairN tag (pairN (encStmt body)
                (encArmList rest)))).1)
              (decodeStmt f ((unpairN (unpairN (pairN tag (pairN
                (encStmt body) (encArmList rest)))).2).1))
              (decodeArmList f ((unpairN (unpairN (pairN tag (pairN
                (encStmt body) (encArmList rest)))).2).2)) = .cons tag body rest
            rw [unpairN_pairN]
            simp only [unpairN_pairN]
            rw [ih.1 body hbody, ih.2 rest hrest]

theorem decodeStmt_encStmt (f : Nat) (s : CoreStmt)
    (h : depthStmt s ≤ f) : decodeStmt f (encStmt s) = s :=
  (decodeStmtEnc_all f).1 s h

theorem decodeArmList_encArmList (f : Nat) (l : ArmList)
    (h : depthArmList l ≤ f) : decodeArmList f (encArmList l) = l :=
  (decodeStmtEnc_all f).2 l h

/-- Encode a parameter/local list. -/
def encPairList : List (String × Ty) → Nat
  | [] => 0
  | p :: rest => pairN (pairN (encString p.1) (encTy p.2)) (encPairList rest) + 1

/-- Decode a parameter/local list. -/
def decodePairList : Nat → Nat → List (String × Ty)
  | 0, _ => []
  | _ + 1, 0 => []
  | f + 1, n + 1 =>
      (decodeString f (unpairN (unpairN n).1).1,
        decodeTy f (unpairN (unpairN n).1).2) ::
        decodePairList f (unpairN n).2

theorem depthPairList_pos : ∀ (l : List (String × Ty)),
    1 ≤ depthPairList l := by
  intro l
  cases l with
  | nil => decide
  | cons p rest => simp only [depthPairList]; omega

theorem decodePairList_encPairList : ∀ (f : Nat)
    (l : List (String × Ty)), depthPairList l ≤ f →
    decodePairList f (encPairList l) = l := by
  intro f
  induction f with
  | zero =>
      intro l h
      cases l with
      | nil => simp [depthPairList] at h
      | cons p rest =>
          have h1 := depthPairList_pos rest
          have h2 := tyDepth_pos p.2
          simp only [depthPairList] at h
          omega
  | succ f ih =>
      intro l h
      cases l with
      | nil => rfl
      | cons p rest =>
          obtain ⟨s, t⟩ := p
          have hs : s.toList.length ≤ f := by
            simp only [depthPairList] at h; omega
          have ht : tyDepth t ≤ f := by
            simp only [depthPairList] at h; omega
          have hrest : depthPairList rest ≤ f := by
            simp only [depthPairList] at h; omega
          have h1 : encPairList ((s, t) :: rest) =
              pairN (pairN (encString s) (encTy t)) (encPairList rest) + 1 :=
            rfl
          rw [h1]
          show (decodeString f (unpairN (unpairN (pairN (pairN
                (encString s) (encTy t)) (encPairList rest))).1).1,
              decodeTy f (unpairN (unpairN (pairN (pairN
                (encString s) (encTy t)) (encPairList rest))).1).2) ::
              decodePairList f (unpairN (pairN (pairN (encString s)
                (encTy t)) (encPairList rest))).2 = (s, t) :: rest
          rw [unpairN_pairN]
          simp only [unpairN_pairN]
          rw [decodeString_encString f s hs, decodeTy_encTy f t ht,
            ih rest hrest]

/-- Encode a slice list. -/
def encSlices : List SliceRef → Nat
  | [] => 0
  | s :: rest => pairN (encSlice s) (encSlices rest) + 1

/-- Decode a slice list. -/
def decodeSlicesList : Nat → Nat → List SliceRef
  | 0, _ => []
  | _ + 1, 0 => []
  | f + 1, n + 1 =>
      decodeSliceNat (unpairN n).1 :: decodeSlicesList f (unpairN n).2

theorem depthSlices_pos : ∀ (l : List SliceRef), 1 ≤ depthSlices l := by
  intro l
  cases l with
  | nil => decide
  | cons s rest => simp only [depthSlices]; omega

theorem decodeSlicesList_encSlices : ∀ (f : Nat) (l : List SliceRef),
    depthSlices l ≤ f → decodeSlicesList f (encSlices l) = l := by
  intro f
  induction f with
  | zero =>
      intro l h
      cases l with
      | nil => simp [depthSlices] at h
      | cons s rest =>
          have h1 := depthSlices_pos rest
          simp only [depthSlices] at h
          omega
  | succ f ih =>
      intro l h
      cases l with
      | nil => rfl
      | cons s rest =>
          have hrest : depthSlices rest ≤ f := by
            simp only [depthSlices] at h; omega
          have h1 : encSlices (s :: rest) =
              pairN (encSlice s) (encSlices rest) + 1 := rfl
          rw [h1]
          show decodeSliceNat (unpairN (pairN (encSlice s)
              (encSlices rest))).1 ::
            decodeSlicesList f (unpairN (pairN (encSlice s)
              (encSlices rest))).2 = s :: rest
          rw [unpairN_pairN]
          simp only []
          rw [decodeSliceNat_encSlice s, ih rest hrest]

/-- Encode a core function. -/
def encFn (fn : CoreFn) : Nat :=
  pairN (encString fn.name) (pairN (encFnKind fn.kind)
    (pairN (encBool fn.isComptime) (pairN (encPairList fn.params)
      (pairN (encPairList fn.locals) (pairN (encSlices fn.slices)
        (pairN (encStmt fn.body) (encTy fn.retTy)))))))

/-- Decode a core function. -/
def decodeFn (f : Nat) (seed : Nat) : CoreFn :=
  match unpairN seed with
  | (nm, r1) =>
    match unpairN r1 with
    | (kd, r2) =>
      match unpairN r2 with
      | (cp, r3) =>
        match unpairN r3 with
        | (pm, r4) =>
          match unpairN r4 with
          | (lc, r5) =>
            match unpairN r5 with
            | (sl, r6) =>
              { name := decodeString f nm, kind := decodeFnKind kd,
                isComptime := decodeBool cp,
                params := decodePairList f pm,
                locals := decodePairList f lc,
                slices := decodeSlicesList f sl,
                body := decodeStmt f (unpairN r6).1,
                retTy := decodeTy f (unpairN r6).2 }

theorem depthFn_pos : ∀ (fn : CoreFn), 1 ≤ depthFn fn := by
  intro fn
  simp only [depthFn]; omega

theorem decodeFn_encFn (f : Nat) (fn : CoreFn) (h : depthFn fn ≤ f) :
    decodeFn f (encFn fn) = fn := by
  cases f with
  | zero =>
      have h1 := depthFn_pos fn
      omega
  | succ f =>
      obtain ⟨name, kind, isComp, params, locals, slices, body, retTy⟩ := fn
      have hname : name.toList.length ≤ f := by
        simp only [depthFn] at h; omega
      have hparams : depthPairList params ≤ f := by
        simp only [depthFn] at h; omega
      have hlocals : depthPairList locals ≤ f := by
        simp only [depthFn] at h; omega
      have hslices : depthSlices slices ≤ f := by
        simp only [depthFn] at h; omega
      have hbody : depthStmt body ≤ f := by
        simp only [depthFn] at h; omega
      have hret : tyDepth retTy ≤ f := by
        simp only [depthFn] at h; omega
      simp [decodeFn, encFn, unpairN_pairN,
        decodeString_encString (f + 1) name (by omega),
        decodeFnKind_encFnKind kind, decodeBool_encBool isComp,
        decodePairList_encPairList (f + 1) params (by omega),
        decodePairList_encPairList (f + 1) locals (by omega),
        decodeSlicesList_encSlices (f + 1) slices (by omega),
        decodeStmt_encStmt (f + 1) body (by omega),
        decodeTy_encTy (f + 1) retTy (by omega)]

/-- Encode a function list. -/
def encFnList : List CoreFn → Nat
  | [] => 0
  | fn :: rest => pairN (encFn fn) (encFnList rest) + 1

/-- Decode a function list. -/
def decodeFnList : Nat → Nat → List CoreFn
  | 0, _ => []
  | _ + 1, 0 => []
  | f + 1, n + 1 => decodeFn f (unpairN n).1 :: decodeFnList f (unpairN n).2

theorem decodeFnList_encFnList : ∀ (f : Nat) (l : List CoreFn),
    (l.foldr (fun x acc => (depthFn x + 1) + acc) 0) ≤ f →
    decodeFnList f (encFnList l) = l := by
  intro f
  induction f with
  | zero =>
      intro l h
      cases l with
      | nil => rfl
      | cons fn rest =>
          have h2 : (fn :: rest).foldr (fun x acc => (depthFn x + 1) + acc) 0 =
              (depthFn fn + 1) + rest.foldr (fun x acc => (depthFn x + 1) + acc) 0 := rfl
          rw [h2] at h
          have h1 := depthFn_pos fn
          exfalso
          omega
  | succ f ih =>
      intro l h
      cases l with
      | nil => rfl
      | cons fn rest =>
          have h2 : (fn :: rest).foldr (fun x acc => (depthFn x + 1) + acc) 0 =
              (depthFn fn + 1) + rest.foldr (fun x acc => (depthFn x + 1) + acc) 0 := rfl
          rw [h2] at h
          have hfn : depthFn fn ≤ f := by omega
          have hrest : (rest.foldr (fun x acc => (depthFn x + 1) + acc) 0) ≤ f := by
            omega
          have h1 : encFnList (fn :: rest) =
              pairN (encFn fn) (encFnList rest) + 1 := rfl
          rw [h1]
          show decodeFn f (unpairN (pairN (encFn fn)
              (encFnList rest))).1 ::
            decodeFnList f (unpairN (pairN (encFn fn)
              (encFnList rest))).2 = fn :: rest
          rw [unpairN_pairN]
          simp only []
          rw [decodeFn_encFn f fn hfn, ih rest hrest]

/-- Encode a whole core program. -/
def encProg (p : CoreProg) : Nat :=
  pairN (encFnList p.fns)
    (encNatList ((byteList p.tableBytes).map UInt8.toNat))

/-- Decode a whole core program. -/
def decodeProg (f : Nat) (seed : Nat) : CoreProg :=
  { fns := decodeFnList f (unpairN seed).1,
    tableBytes := ofBytesList
      ((decodeNatList f (unpairN seed).2).map UInt8.ofNat) }

theorem ofBytesList_byteList (b : ByteArray) :
    ofBytesList (byteList b) = b := by
  cases b with
  | mk arr => simp [ofBytesList, byteList]

theorem decodeProg_encProg (f : Nat) (p : CoreProg)
    (h : depthProg p ≤ f) : decodeProg f (encProg p) = p := by
  obtain ⟨fns, tb⟩ := p
  have h' : depthProg ⟨fns, tb⟩ =
      1 + (fns.foldr (fun x acc => (depthFn x + 1) + acc) 0) +
        (byteList tb).length + 1 := by simp only [depthProg]
  have hfns : (fns.foldr (fun x acc => (depthFn x + 1) + acc) 0) ≤ f := by
    omega
  have hbytes : ((byteList tb).map UInt8.toNat).length ≤ f := by
    simp only [List.length_map]
    omega
  have hmap : ((byteList tb).map UInt8.toNat).map UInt8.ofNat =
      byteList tb := by
    rw [List.map_map]
    exact map_id_of_forall _ _ (fun c _ => UInt8.ofNat_toNat)
  show decodeProg f (pairN (encFnList fns)
      (encNatList ((byteList tb).map UInt8.toNat))) = ⟨fns, tb⟩
  simp [decodeProg, encProg, unpairN_pairN,
    decodeFnList_encFnList f fns hfns,
    decodeNatList_encNatList f _ hbytes, hmap, ofBytesList_byteList]

/-- The fallback program emitted when a decoded candidate fails
    the checker. -/
def defaultCoreProg : CoreProg := ⟨[fnWitness], ofBytesList []⟩

theorem checkProg_defaultCoreProg : checkProg defaultCoreProg = true := by
  decide

/-- The verified generator: decode a candidate program from the
    seed and keep it iff it passes the core checker. -/
def genCoreProg (n : Nat) (seed : Nat) : CoreProg :=
  if checkProg (decodeProg n seed) then decodeProg n seed
  else defaultCoreProg

/-- Generator soundness: every generated program is well-typed,
    satisfies the segment permissions, and obeys slice
    non-aliasing (all as enforced by `checkProg`). -/
theorem gen_sound (n : Nat) (seed : Nat) :
    checkProg (genCoreProg n seed) = true := by
  unfold genCoreProg
  by_cases h : checkProg (decodeProg n seed) = true
  · rw [ite_eq_left h]; exact h
  · rw [ite_eq_right h]; exact checkProg_defaultCoreProg

/-- Generator completeness: every well-checked program of depth
    at most `n` is generated by some seed. -/
theorem gen_complete (p : CoreProg) (hcheck : checkProg p = true)
    (hdepth : depthProg p ≤ n) :
    ∃ seed, genCoreProg n seed = p := by
  refine ⟨encProg p, ?_⟩
  have hdec : decodeProg n (encProg p) = p :=
    decodeProg_encProg n p hdepth
  unfold genCoreProg
  rw [hdec, ite_eq_left hcheck]

/-- The 16 extended-Hamming `[8,4,4]` codeword bytes. -/
def hammingCodewords : List UInt8 :=
  [0, 15, 51, 60, 85, 90, 102, 105, 150, 153, 165, 170, 195, 204, 240, 255]

/-- Edge-biased byte pool: small values, signed/unsigned boundary
    bytes, fixed-point fractional boundaries, and the Hamming
    codewords. -/
def edgePool : List UInt8 :=
  [0, 1, 2, 127, 128, 254, 255] ++
  [0, 0, 0, 128] ++ [255, 255, 255, 127] ++
  [0, 128] ++ [255, 127] ++ [0, 1, 0, 255] ++
  [0, 64] ++ [0, 8] ++
  hammingCodewords

/-- Edge-biased buffer generator: `len` bytes cycling through the
    pool starting at a seed-derived offset. -/
def genBuffers (seed : Nat) (len : Nat) : List UInt8 :=
  (List.range len).map (fun i => edgePool.getD ((seed + i) % edgePool.length) 0)

theorem genBuffers_length (seed len : Nat) :
    (genBuffers seed len).length = len := by
  simp [genBuffers]

theorem mem_map_getD_range : ∀ (l : List UInt8) (v : UInt8),
    v ∈ l → v ∈ (List.range l.length).map (fun i => l.getD i 0) := by
  intro l
  induction l with
  | nil =>
      intro v hv
      simp at hv
  | cons a l ih =>
      intro v hv
      cases hv with
      | head =>
          apply List.mem_map.mpr
          refine ⟨0, by simp, ?_⟩
          rfl
      | tail _ hv =>
          obtain ⟨i, hi, hieq⟩ := List.mem_map.mp (ih v hv)
          apply List.mem_map.mpr
          refine ⟨i + 1, ?_, ?_⟩
          · simp only [List.mem_range, List.length_cons] at hi ⊢
            omega
          · exact hieq

theorem genBuffers_edge_mem (v : UInt8) (hv : v ∈ edgePool) :
    v ∈ genBuffers 0 edgePool.length := by
  have hcong : (List.range edgePool.length).map
        (fun i => edgePool.getD ((0 + i) % edgePool.length) 0) =
      (List.range edgePool.length).map (fun i => edgePool.getD i 0) := by
    apply List.map_congr_left
    intro i hi
    rw [Nat.zero_add, Nat.mod_eq_of_lt (List.mem_range.mp hi)]
  unfold genBuffers
  rw [hcong]
  exact mem_map_getD_range edgePool v hv

/-- Step-kind variant of `fnWitness2` (a well-checked program:
    `pure` functions may not store). -/
def fnWitness3 : CoreFn := { fnWitness2 with kind := .step }

def witness3Prog : CoreProg := ⟨[fnWitness3], ofBytesList []⟩

theorem checkProg_witness3Prog : checkProg witness3Prog = true := by
  decide

/-- Comptime-tier probe program: a `@comptime`-style pure function
    containing a `@bake_lut4` table, a constant-bound `comptimeFor`,
    and a `size_of` query. -/
def comptimeProbeFn : CoreFn :=
  { name := "probe", kind := .pure, isComptime := true, params := [],
    locals := [("__call_void", .void)], slices := [],
    body := .seq (.bakeLut 0 (.cons (.lit .i32 7) .nil))
      (.seq (.comptimeFor "i" 0 3 .skip)
        (.returnStmt (.sizeOfE .i64))),
    retTy := .i64 }

def comptimeProbeProg : CoreProg := ⟨[comptimeProbeFn], ofBytesList []⟩

theorem checkProg_comptimeProbeProg :
    checkProg comptimeProbeProg = true := by
  decide

/-- The comptime tier is in the generator's support: some seed
    generates the comptime probe program exactly. -/
theorem gen_comptime_tier_support :
    ∃ seed, genCoreProg (depthProg comptimeProbeProg) seed =
      comptimeProbeProg :=
  gen_complete comptimeProbeProg checkProg_comptimeProbeProg (by omega)

/-- Grammar-coverage witness: one step function exercising unary
    ops, casts, lane calls, call statements, comptime assignment,
    if/while/match/break productions. -/
def fnWitness4 : CoreFn :=
  { name := "mega", kind := .step, isComptime := false,
    params := [("x", .i32)],
    locals := [("y", .i32), ("z", .i8), ("__call_void", .void)],
    slices := [],
    body :=
      .seq (.assign "y" (.unop .i32 .neg (.var "x")))
      (.seq (.assign "y" (.castE .i32 (.var "y")))
      (.seq (.assign "z" (.laneE (.extract8 0) (.lit .v128 0)
              (.lit .i32 0)))
      (.seq (.callStmt "h" .nil "__call_void")
      (.seq (.assignComptime "y" "cfn" .nil)
      (.seq (.ifStmt (.var "x") (.assign "y" (.lit .i32 2)) .skip)
      (.seq (.whileStmt (.var "x")
              (.seq .breakStmt (.assign "y" (.lit .i32 3))))
      (.seq (.matchStmt (.var "x")
              (.cons 0 (.assign "y" (.lit .i32 4)) .nil)
              (.assign "y" (.lit .i32 5)))
        (.returnStmt (.var "y"))))))))),
    retTy := .i32 }

def helperFn : CoreFn :=
  { name := "h", kind := .pure, isComptime := false, params := [],
    locals := [("__call_void", .void)], slices := [], body := .skip,
    retTy := .void }

def comptimeHelperFn : CoreFn :=
  { name := "cfn", kind := .pure, isComptime := true, params := [],
    locals := [("__call_void", .void)], slices := [],
    body := .returnStmt (.lit .i32 0), retTy := .i32 }

def witness4Prog : CoreProg :=
  ⟨[fnWitness4, helperFn, comptimeHelperFn], ofBytesList []⟩

theorem checkProg_witness4Prog : checkProg witness4Prog = true := by
  simp [checkProg, witness4Prog, fnWitness4, helperFn, comptimeHelperFn,
    checkStmt, checkExpr, checkExprList, checkArmList,
    slicesPairwiseDisjoint, kindLe, lookupFn, scopeHas, scopeTy,
    typeOfExpr, slicesSubset, assignsVar, assignsFlag,
    containsComptimeForVar, containsOuterBreak, loadsInCallGraph,
    exprContainsLoad, exprListContainsLoad, armLoadsInCallGraph,
    Ty.sizeOf, segSize]
  decide

set_option maxRecDepth 8192 in
/-- CovMask bucket activation over the generator's support: every
    bucket reachable from the two witness programs (function,
    assign, store, comptimeFor, return, bakeLut, block, binop, lit,
    var, load, sizeQuery) is activated by some generated program.
    The `decl` and `forLoop` buckets are not reachable through the
    renderer (see README deviations). -/
theorem gen_covMask_activation :
    ∀ v : BitVec 64,
      v = 1 ∨ v = 4 ∨ v = 8 ∨ v = 128 ∨ v = 512 ∨ v = 4096 ∨
        v = 16384 ∨ v = 32768 ∨ v = 131072 ∨ v = 262144 ∨
        v = 524288 ∨ v = 2097152 ∨ v = 16 ∨ v = 32 ∨ v = 256 ∨
        v = 1024 ∨ v = 2048 ∨ v = 8192 ∨ v = 65536 ∨ v = 1048576 ∨
        v = 4194304 →
      ∃ seed, ∃ p : CoreProg,
        genCoreProg (depthProg p) seed = p ∧
          ((surfCovMask ((parse (progToks p 0)).getD ⟨[]⟩)) &&& v) ≠ 0 := by
  have hgen3 : ∃ seed, genCoreProg (depthProg witness3Prog) seed =
      witness3Prog :=
    gen_complete witness3Prog checkProg_witness3Prog (by omega)
  obtain ⟨seed3, hseed3⟩ := hgen3
  have hgenc : ∃ seed, genCoreProg (depthProg comptimeProbeProg) seed =
      comptimeProbeProg :=
    gen_complete comptimeProbeProg checkProg_comptimeProbeProg (by omega)
  obtain ⟨seedc, hseedc⟩ := hgenc
  have hgen4 : ∃ seed, genCoreProg (depthProg witness4Prog) seed =
      witness4Prog :=
    gen_complete witness4Prog checkProg_witness4Prog (by omega)
  obtain ⟨seed4, hseed4⟩ := hgen4
  intro v hv
  rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact ⟨seed3, witness3Prog, hseed3, by decide⟩
  · exact ⟨seed3, witness3Prog, hseed3, by decide⟩
  · exact ⟨seed3, witness3Prog, hseed3, by decide⟩
  · exact ⟨seedc, comptimeProbeProg, hseedc, by decide⟩
  · exact ⟨seed3, witness3Prog, hseed3, by decide⟩
  · exact ⟨seedc, comptimeProbeProg, hseedc, by decide⟩
  · exact ⟨seed3, witness3Prog, hseed3, by decide⟩
  · exact ⟨seed3, witness3Prog, hseed3, by decide⟩
  · exact ⟨seed3, witness3Prog, hseed3, by decide⟩
  · exact ⟨seed3, witness3Prog, hseed3, by decide⟩
  · exact ⟨seed3, witness3Prog, hseed3, by decide⟩
  · exact ⟨seedc, comptimeProbeProg, hseedc, by decide⟩
  · exact ⟨seed4, witness4Prog, hseed4, by decide⟩
  · exact ⟨seed4, witness4Prog, hseed4, by decide⟩
  · exact ⟨seed4, witness4Prog, hseed4, by decide⟩
  · exact ⟨seed4, witness4Prog, hseed4, by decide⟩
  · exact ⟨seed4, witness4Prog, hseed4, by decide⟩
  · exact ⟨seed4, witness4Prog, hseed4, by decide⟩
  · exact ⟨seed4, witness4Prog, hseed4, by decide⟩
  · exact ⟨seed4, witness4Prog, hseed4, by decide⟩
  · exact ⟨seed4, witness4Prog, hseed4, by decide⟩

/-- The formal front-end pipeline: lex → parse → desugar →
    comptime elaboration. -/
def oraclePipeline (b : ByteArray) : Option (CoreProg × ByteArray) :=
  (lex b).bind (fun toks => (parse toks).bind (fun sp =>
    (desugar sp).bind elaborateComptime))

/-- The negative rejection oracle: `true` iff the pipeline rejects
    the input at some stage. -/
def oracleRejects (b : ByteArray) : Bool :=
  (oraclePipeline b).isNone

theorem oracle_pipeline_some_iff (b : ByteArray) (q : CoreProg × ByteArray) :
    oraclePipeline b = some q ↔
      ∃ toks sp cp, lex b = some toks ∧ parse toks = some sp ∧
        desugar sp = some cp ∧ elaborateComptime cp = some q := by
  constructor
  · intro h
    cases hlex : lex b with
    | none => simp [oraclePipeline, hlex] at h
    | some toks =>
        cases hparse : parse toks with
        | none => simp [oraclePipeline, hlex, hparse] at h
        | some sp =>
            cases hdes : desugar sp with
            | none => simp [oraclePipeline, hlex, hparse, hdes] at h
            | some cp =>
                simp only [oraclePipeline, hlex, hparse, hdes,
                  Option.bind_some] at h
                exact ⟨toks, sp, cp, rfl, hparse, hdes, h⟩
  · intro h
    obtain ⟨toks, sp, cp, h1, h2, h3, h4⟩ := h
    simp [oraclePipeline, h1, h2, h3, h4]

/-- Mandatory rejection: when `lex` fails, the pipeline rejects. -/
theorem oracle_rejects_of_lex_none (b : ByteArray)
    (h : lex b = none) : oracleRejects b = true := by
  simp [oracleRejects, oraclePipeline, h]

/-- Mandatory rejection: when parsing fails, the pipeline rejects. -/
theorem oracle_rejects_of_parse_none (b : ByteArray) (toks : List Token)
    (h1 : lex b = some toks) (h2 : parse toks = none) :
    oracleRejects b = true := by
  simp [oracleRejects, oraclePipeline, h1, h2]

/-- Mandatory rejection: when desugaring fails, the pipeline
    rejects. -/
theorem oracle_rejects_of_desugar_none (b : ByteArray)
    (toks : List Token) (sp : SurfProg)
    (h1 : lex b = some toks) (h2 : parse toks = some sp)
    (h3 : desugar sp = none) :
    oracleRejects b = true := by
  simp [oracleRejects, oraclePipeline, h1, h2, h3]

/-- Mandatory rejection: when comptime elaboration fails (e.g.
    fuel exhaustion), the pipeline rejects. -/
theorem oracle_rejects_of_elaborate_none (b : ByteArray)
    (toks : List Token) (sp : SurfProg) (cp : CoreProg)
    (h1 : lex b = some toks) (h2 : parse toks = some sp)
    (h3 : desugar sp = some cp) (h4 : elaborateComptime cp = none) :
    oracleRejects b = true := by
  simp [oracleRejects, oraclePipeline, h1, h2, h3, h4]

/-- Soundness of the oracle: a rejected input has no pipeline
    output, so every conforming compiler must reject it too. -/
theorem oracle_rejects_sound (b : ByteArray)
    (h : oracleRejects b = true) :
    ∀ q, oraclePipeline b ≠ some q := by
  intro q hq
  have hnone : oraclePipeline b = none := by
    simpa [oracleRejects] using h
  rw [hq] at hnone
  simp at hnone


/-- Semantic-coverage witness programs (one per saturation/loop/
    match/scratch event). -/
def sat8MaxProg : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .returnStmt (.binop .i8 .add (.lit .i8 127) (.lit .i8 1)),
      retTy := .i8 }], ofBytesList []⟩

def sat8MinProg : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .returnStmt (.binop .i8 .add
        (.lit .i8 (BitVec.ofNat 128 (2 ^ 128 - 128)))
        (.lit .i8 (BitVec.ofNat 128 (2 ^ 128 - 1)))),
      retTy := .i8 }], ofBytesList []⟩

def sat16MaxProg : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .returnStmt (.binop .i16 .add (.lit .i16 32767) (.lit .i16 1)),
      retTy := .i16 }], ofBytesList []⟩

def sat16MinProg : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .returnStmt (.binop .i16 .add
        (.lit .i16 (BitVec.ofNat 128 (2 ^ 128 - 32768)))
        (.lit .i16 (BitVec.ofNat 128 (2 ^ 128 - 1)))),
      retTy := .i16 }], ofBytesList []⟩

def fixCarryProg : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .returnStmt (.binop .fix16 .add (.lit .fix16 200)
        (.lit .fix16 200)),
      retTy := .fix16 }], ofBytesList []⟩

def loopProg (n : Nat) : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("i", .i64), ("__call_void", .void)], slices := [],
      body := .seq (.assign "i" (.lit .i64 0))
        (.seq (.whileStmt (.binop .i64 .lt (.var "i") (.lit .i64 n))
            (.assign "i" (.binop .i64 .add (.var "i") (.lit .i64 1))))
          (.returnStmt (.var "i"))),
      retTy := .i64 }], ofBytesList []⟩

def matchProg : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false,
      params := [("x", .i32)], locals := [("__call_void", .void)],
      slices := [],
      body := .matchStmt (.var "x")
        (.cons 0 (.returnStmt (.lit .i32 1)) .nil)
        (.returnStmt (.lit .i32 2)),
      retTy := .i32 }], ofBytesList []⟩

def matchDefaultProg : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .matchStmt (.lit .i32 1)
        (.cons 0 (.returnStmt (.lit .i32 1)) .nil)
        (.returnStmt (.lit .i32 2)),
      retTy := .i32 }], ofBytesList []⟩

def scratchProg : CoreProg :=
  ⟨[{ name := "f", kind := .step, isComptime := false, params := [],
      locals := [("__call_void", .void)],
      slices := [{ seg := .scratch, off := 0, len := segSize .scratch,
                   isMut := true }],
      body := .seq
        (.store { seg := .scratch, off := 0, len := segSize .scratch,
                  isMut := true } (.lit .i32 0) .i32 (.lit .i32 1))
        (.returnStmt (.lit .i32 0)),
      retTy := .i32 }], ofBytesList []⟩

/-- Small memory for the scratch witness (avoids deep replication
    in kernel `decide` evaluation). -/
def smallMem : Mem :=
  ⟨ofBytesList [], ofBytesList [], ofBytesList [], ofBytesList [],
   ofBytesList [], ofBytesList (List.replicate 16 0)⟩

/-- Semantic CovMask activation: every one of the 13 semantic
    coverage bits is produced by evaluating some generated
    program. -/
theorem gen_semantic_cov_activation :
    ∀ v : BitVec 64,
      v = 1 ∨ v = 2 ∨ v = 4 ∨ v = 8 ∨ v = 16 ∨ v = 32 ∨ v = 64 ∨
        v = 128 ∨ v = 256 ∨ v = 512 ∨ v = 1024 ∨ v = 2048 ∨ v = 4096 →
      ∃ seed, ∃ p : CoreProg, ∃ (name : String) (mem : Mem) (fuel : Nat),
        genCoreProg (depthProg p) seed = p ∧
          ((evalStep p name mem fuel).map
            (fun r => r.2.1 &&& v)).getD 0 ≠ 0 := by
  have g8max : ∃ seed, genCoreProg (depthProg sat8MaxProg) seed =
      sat8MaxProg :=
    gen_complete sat8MaxProg (by decide) (by omega)
  have g8min : ∃ seed, genCoreProg (depthProg sat8MinProg) seed =
      sat8MinProg :=
    gen_complete sat8MinProg (by decide) (by omega)
  have g16max : ∃ seed, genCoreProg (depthProg sat16MaxProg) seed =
      sat16MaxProg :=
    gen_complete sat16MaxProg (by decide) (by omega)
  have g16min : ∃ seed, genCoreProg (depthProg sat16MinProg) seed =
      sat16MinProg :=
    gen_complete sat16MinProg (by decide) (by omega)
  have gfix : ∃ seed, genCoreProg (depthProg fixCarryProg) seed =
      fixCarryProg :=
    gen_complete fixCarryProg (by decide) (by omega)
  have gloop0 : ∃ seed, genCoreProg (depthProg (loopProg 0)) seed =
      loopProg 0 :=
    gen_complete (loopProg 0) (by decide) (by omega)
  have gloop1 : ∃ seed, genCoreProg (depthProg (loopProg 1)) seed =
      loopProg 1 :=
    gen_complete (loopProg 1) (by decide) (by omega)
  have gloop9 : ∃ seed, genCoreProg (depthProg (loopProg 9)) seed =
      loopProg 9 :=
    gen_complete (loopProg 9) (by decide) (by omega)
  have gmatch : ∃ seed, genCoreProg (depthProg matchProg) seed =
      matchProg :=
    gen_complete matchProg (by decide) (by omega)
  have gmatchd : ∃ seed, genCoreProg (depthProg matchDefaultProg) seed =
      matchDefaultProg :=
    gen_complete matchDefaultProg (by decide) (by omega)
  have gscratch : ∃ seed, genCoreProg (depthProg scratchProg) seed =
      scratchProg :=
    gen_complete scratchProg (by decide) (by omega)
  obtain ⟨s8max, hs8max⟩ := g8max
  obtain ⟨s8min, hs8min⟩ := g8min
  obtain ⟨s16max, hs16max⟩ := g16max
  obtain ⟨s16min, hs16min⟩ := g16min
  obtain ⟨sfix, hsfix⟩ := gfix
  obtain ⟨sloop0, hsloop0⟩ := gloop0
  obtain ⟨sloop1, hsloop1⟩ := gloop1
  obtain ⟨sloop9, hsloop9⟩ := gloop9
  obtain ⟨smatch, hsmatch⟩ := gmatch
  obtain ⟨smatchd, hsmatchd⟩ := gmatchd
  obtain ⟨sscratch, hsscratch⟩ := gscratch
  intro v hv
  rcases hv with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl
  · exact ⟨s8max, sat8MaxProg, "f", defaultMem, 1000, hs8max, by decide⟩
  · exact ⟨s16max, sat16MaxProg, "f", defaultMem, 1000, hs16max, by decide⟩
  · exact ⟨sfix, fixCarryProg, "f", defaultMem, 1000, hsfix, by decide⟩
  · exact ⟨sloop0, loopProg 0, "f", defaultMem, 1000, hsloop0, by decide⟩
  · exact ⟨sloop1, loopProg 1, "f", defaultMem, 1000, hsloop1, by decide⟩
  · exact ⟨sloop9, loopProg 9, "f", defaultMem, 1000, hsloop9, by decide⟩
  · exact ⟨smatch, matchProg, "f", defaultMem, 1000, hsmatch, by decide⟩
  · exact ⟨sscratch, scratchProg, "f", smallMem, 1000, hsscratch, by decide⟩
  · exact ⟨s8min, sat8MinProg, "f", defaultMem, 1000, hs8min, by decide⟩
  · exact ⟨s8max, sat8MaxProg, "f", defaultMem, 1000, hs8max, by decide⟩
  · exact ⟨s16min, sat16MinProg, "f", defaultMem, 1000, hs16min, by decide⟩
  · exact ⟨s16max, sat16MaxProg, "f", defaultMem, 1000, hs16max, by decide⟩
  · exact ⟨smatchd, matchDefaultProg, "f", defaultMem, 1000, hsmatchd, by decide⟩




/- Whether a statement contains a `comptimeFor`. -/
mutual
def hasComptimeFor : CoreStmt → Bool
  | .seq a b => hasComptimeFor a || hasComptimeFor b
  | .comptimeFor _ _ _ _ => true
  | .ifStmt _ t e => hasComptimeFor t || hasComptimeFor e
  | .whileStmt _ b => hasComptimeFor b
  | .matchStmt _ arms d => hasComptimeForArmList arms || hasComptimeFor d
  | .catchBreak a b => hasComptimeFor a || hasComptimeFor b
  | _ => false

def hasComptimeForArmList : ArmList → Bool
  | .nil => false
  | .cons _ b rest => hasComptimeFor b || hasComptimeForArmList rest
end

/- Whether a statement contains a `@bake_lut4`. -/
mutual
def hasBakeLut : CoreStmt → Bool
  | .bakeLut _ _ => true
  | .seq a b => hasBakeLut a || hasBakeLut b
  | .comptimeFor _ _ _ b => hasBakeLut b
  | .ifStmt _ t e => hasBakeLut t || hasBakeLut e
  | .whileStmt _ b => hasBakeLut b
  | .matchStmt _ arms d => hasBakeLutArmList arms || hasBakeLut d
  | .catchBreak a b => hasBakeLut a || hasBakeLut b
  | _ => false

def hasBakeLutArmList : ArmList → Bool
  | .nil => false
  | .cons _ b rest => hasBakeLut b || hasBakeLutArmList rest
end

/-- The comptime-tier wrapper function: a `@comptime` pure function
    wrapping a generated pure expression `decodeExpr n exprSeed`,
    with a constant-bound `comptimeFor`, a `@bake_lut4`, and
    `size_of`/`offset_of` queries. -/
def comptimeWrapperFn (n exprSeed : Nat) : CoreFn :=
  { name := "tier", kind := .pure, isComptime := true, params := [],
    locals := [("x", .i64), ("__call_void", .void)], slices := [],
    body := .seq (.assign "x" (decodeExpr n exprSeed))
      (.seq (.comptimeFor "i" 0 3
              (.bakeLut 0 (.cons (.lit .i32 7) .nil)))
        (.returnStmt (.binop .i64 .add (.sizeOfE .i64)
          (.offsetOfE (.cons .i32 .nil) 0)))),
    retTy := .i64 }

/-- Comptime-tier candidate: split the seed into a base-program
    seed and a wrapped-expression seed, prepend the wrapper. -/
def tierCandidate (n seed : Nat) : CoreProg :=
  { fns := comptimeWrapperFn n (unpairN seed).2 ::
      (decodeProg n (unpairN seed).1).fns,
    tableBytes := (decodeProg n (unpairN seed).1).tableBytes }

/-- The comptime generator tier: kept iff the checker accepts the
    candidate, else the comptime probe program. -/
def genComptimeCoreProg (n seed : Nat) : CoreProg :=
  if checkProg (tierCandidate n seed) then tierCandidate n seed
  else comptimeProbeProg

theorem genComptime_sound (n seed : Nat) :
    checkProg (genComptimeCoreProg n seed) = true := by
  unfold genComptimeCoreProg
  by_cases h : checkProg (tierCandidate n seed) = true
  · rw [ite_eq_left h]; exact h
  · rw [ite_eq_right h]; exact checkProg_comptimeProbeProg

/-- Every comptime-tier output contains a `@comptime` function
    with a `comptimeFor` in its body. -/
theorem genComptime_content (n seed : Nat) :
    ∃ f ∈ (genComptimeCoreProg n seed).fns,
      f.isComptime = true ∧ hasComptimeFor f.body = true := by
  unfold genComptimeCoreProg
  by_cases h : checkProg (tierCandidate n seed) = true
  · rw [ite_eq_left h]
    exact ⟨comptimeWrapperFn n (unpairN seed).2, by simp [tierCandidate],
      rfl, by simp [comptimeWrapperFn, hasComptimeFor]⟩
  · rw [ite_eq_right h]
    exact ⟨comptimeProbeFn, by simp [comptimeProbeProg], rfl, by decide⟩

/-- The tier actually emits a wrapped candidate for some seed:
    the seed splits into the default program and the literal
    expression `7`, and the candidate passes the checker. -/
theorem genComptime_tier_exhibits :
    ∃ seed, genComptimeCoreProg (depthProg defaultCoreProg) seed =
        tierCandidate (depthProg defaultCoreProg) seed ∧
      decodeExpr (depthProg defaultCoreProg) (unpairN seed).2 =
        .lit .i64 7 ∧
      hasBakeLut (comptimeWrapperFn (depthProg defaultCoreProg)
        (unpairN seed).2).body = true ∧
      hasComptimeFor (comptimeWrapperFn (depthProg defaultCoreProg)
        (unpairN seed).2).body = true := by
  have hdecP : decodeProg (depthProg defaultCoreProg)
      (encProg defaultCoreProg) = defaultCoreProg :=
    decodeProg_encProg _ _ (by omega)
  have hdecE : decodeExpr (depthProg defaultCoreProg)
      (encExpr (.lit .i64 7)) = .lit .i64 7 :=
    decodeExpr_encExpr _ _ (by decide)
  have hcheck : checkProg (tierCandidate (depthProg defaultCoreProg)
      (pairN (encProg defaultCoreProg) (encExpr (.lit .i64 7)))) = true := by
    have htc : tierCandidate (depthProg defaultCoreProg)
        (pairN (encProg defaultCoreProg) (encExpr (.lit .i64 7))) =
        { fns := comptimeWrapperFn (depthProg defaultCoreProg)
            (encExpr (.lit .i64 7)) :: defaultCoreProg.fns,
          tableBytes := defaultCoreProg.tableBytes } := by
      simp [tierCandidate, unpairN_pairN, hdecP]
    rw [htc]
    simp only [comptimeWrapperFn, hdecE]
    simp [defaultCoreProg, fnWitness,
      checkProg, checkStmt, checkExpr, checkExprList, checkArmList,
      slicesPairwiseDisjoint, kindLe, lookupFn, scopeHas, scopeTy,
      typeOfExpr, slicesSubset, assignsVar, assignsFlag,
      containsComptimeForVar, containsOuterBreak, loadsInCallGraph,
      exprContainsLoad, exprListContainsLoad, armLoadsInCallGraph,
      Ty.sizeOf, segSize]
    decide
  refine ⟨pairN (encProg defaultCoreProg) (encExpr (.lit .i64 7)),
    ?_, ?_, ?_, ?_⟩
  · unfold genComptimeCoreProg
    rw [ite_eq_left hcheck]
  · rw [unpairN_pairN]
    exact hdecE
  · simp [comptimeWrapperFn, hasBakeLut, unpairN_pairN]
  · simp [comptimeWrapperFn, hasComptimeFor, unpairN_pairN]

/-- Every pool byte occurs in `genBuffers` at any seed, given a
    buffer at least one full pool cycle long. -/
theorem genBuffers_edge_mem_all (seed len : Nat)
    (hlen : edgePool.length ≤ len) (v : UInt8) (hv : v ∈ edgePool) :
    v ∈ genBuffers seed len := by
  obtain ⟨idx, hidxmem, hidxeq⟩ :=
    List.mem_map.mp (mem_map_getD_range edgePool v hv)
  have hidxlt : idx < edgePool.length := List.mem_range.mp hidxmem
  have hL : edgePool.length = 43 := by decide
  by_cases hle : seed % edgePool.length ≤ idx
  · apply List.mem_map.mpr
    refine ⟨idx - seed % edgePool.length,
      List.mem_range.mpr (by omega), ?_⟩
    show edgePool.getD ((seed + (idx - seed % edgePool.length)) %
      edgePool.length) 0 = v
    have hmod : (seed + (idx - seed % edgePool.length)) %
        edgePool.length = idx := by
      rw [hL] at hle ⊢
      omega
    rw [hmod]
    exact hidxeq
  · apply List.mem_map.mpr
    refine ⟨idx + edgePool.length - seed % edgePool.length,
      List.mem_range.mpr (by omega), ?_⟩
    show edgePool.getD ((seed + (idx + edgePool.length -
      seed % edgePool.length)) % edgePool.length) 0 = v
    have hmod : (seed + (idx + edgePool.length -
        seed % edgePool.length)) % edgePool.length = idx := by
      rw [hL] at ⊢
      omega
    rw [hmod]
    exact hidxeq

/-- Single-byte mutation of a buffer (oracle fuzzing input). -/
def mutateByte (b : ByteArray) (i : Nat) (v : UInt8) : ByteArray :=
  ofBytesList ((byteList b).set i v)

theorem byteList_mutateByte (b : ByteArray) (i : Nat) (v : UInt8) :
    byteList (mutateByte b i v) = (byteList b).set i v :=
  byteList_ofBytesList _

theorem mutateByte_length (b : ByteArray) (i : Nat) (v : UInt8) :
    (byteList (mutateByte b i v)).length = (byteList b).length := by
  rw [byteList_mutateByte, List.length_set]

/-- Mutations that no longer lex are mandatory rejects. -/
theorem mutateByte_rejects_of_lex_none (b : ByteArray) (i : Nat)
    (v : UInt8) (h : lex (mutateByte b i v) = none) :
    oracleRejects (mutateByte b i v) = true :=
  oracle_rejects_of_lex_none _ h


/-- Lane saturation witness: `satAdd8` over all-127 lanes sets the
    covSat8/covSat8Max bits through the lane path. -/
def laneSat8Prog : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .returnStmt (.laneE .satAdd8
        (.lit .v128 (BitVec.ofNat 128 (127 * (256 ^ 16 - 1) / 255)))
        (.lit .v128 (BitVec.ofNat 128 (127 * (256 ^ 16 - 1) / 255)))),
      retTy := .v128 }], ofBytesList []⟩

/-- Lane saturation witness: `satAdd16` over all-32767 lanes. -/
def laneSat16Prog : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .returnStmt (.laneE .satAdd16
        (.lit .v128 (BitVec.ofNat 128 (32767 * (65536 ^ 8 - 1) / 65535)))
        (.lit .v128 (BitVec.ofNat 128 (32767 * (65536 ^ 8 - 1) / 65535)))),
      retTy := .v128 }], ofBytesList []⟩

/-- q15 fixed-point carry witness. -/
def fixCarryQ15Prog : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .returnStmt (.binop .q15 .add (.lit .q15 16384)
        (.lit .q15 16384)),
      retTy := .q15 }], ofBytesList []⟩

/-- q12 fixed-point carry witness. -/
def fixCarryQ12Prog : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .returnStmt (.binop .q12 .add (.lit .q12 2048)
        (.lit .q12 2048)),
      retTy := .q12 }], ofBytesList []⟩

/-- Exhaustive-arms match witness (tags 0, 1, 2 plus default). -/
def matchExhaustiveProg : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("__call_void", .void)], slices := [],
      body := .matchStmt (.lit .i32 2)
        (.cons 0 (.returnStmt (.lit .i32 10))
        (.cons 1 (.returnStmt (.lit .i32 11))
        (.cons 2 (.returnStmt (.lit .i32 12)) .nil)))
        (.returnStmt (.lit .i32 99)),
      retTy := .i32 }], ofBytesList []⟩

/-- `evalSeg` write witness (sets covScratch via the evalSeg
    disjunct). -/
def evalSegProg : CoreProg :=
  ⟨[{ name := "f", kind := .step, isComptime := false, params := [],
      locals := [("__call_void", .void)],
      slices := [{ seg := .evalSeg, off := 0, len := segSize .evalSeg,
                   isMut := true }],
      body := .seq
        (.store { seg := .evalSeg, off := 0, len := segSize .evalSeg,
                  isMut := true } (.lit .i32 0) .i32 (.lit .i32 1))
        (.returnStmt (.lit .i32 0)),
      retTy := .i32 }], ofBytesList []⟩

def smallMemEval : Mem :=
  ⟨ofBytesList [], ofBytesList [], ofBytesList [], ofBytesList [],
   ofBytesList (List.replicate 16 0), ofBytesList []⟩

/-- Lane saturation activation (covSat8 + covSat8Max via satAdd8). -/
theorem gen_lane_sat8_activation :
    ∃ seed, genCoreProg (depthProg laneSat8Prog) seed = laneSat8Prog ∧
      ((evalStep laneSat8Prog "f" defaultMem 1000).map
        (fun r => r.2.1 &&& (1 : BitVec 64))).getD 0 ≠ 0 ∧
      ((evalStep laneSat8Prog "f" defaultMem 1000).map
        (fun r => r.2.1 &&& (512 : BitVec 64))).getD 0 ≠ 0 := by
  have hgen : ∃ seed, genCoreProg (depthProg laneSat8Prog) seed =
      laneSat8Prog :=
    gen_complete laneSat8Prog (by decide) (by omega)
  obtain ⟨seed, hseed⟩ := hgen
  exact ⟨seed, hseed, by decide, by decide⟩

/-- Lane saturation activation (covSat16 + covSat16Max via satAdd16). -/
theorem gen_lane_sat16_activation :
    ∃ seed, genCoreProg (depthProg laneSat16Prog) seed = laneSat16Prog ∧
      ((evalStep laneSat16Prog "f" defaultMem 1000).map
        (fun r => r.2.1 &&& (2 : BitVec 64))).getD 0 ≠ 0 ∧
      ((evalStep laneSat16Prog "f" defaultMem 1000).map
        (fun r => r.2.1 &&& (2048 : BitVec 64))).getD 0 ≠ 0 := by
  have hgen : ∃ seed, genCoreProg (depthProg laneSat16Prog) seed =
      laneSat16Prog :=
    gen_complete laneSat16Prog (by decide) (by omega)
  obtain ⟨seed, hseed⟩ := hgen
  exact ⟨seed, hseed, by decide, by decide⟩

/-- q15 fixed-point carry activation. -/
theorem gen_fixCarry_q15_activation :
    ∃ seed, genCoreProg (depthProg fixCarryQ15Prog) seed =
        fixCarryQ15Prog ∧
      ((evalStep fixCarryQ15Prog "f" defaultMem 1000).map
        (fun r => r.2.1 &&& (4 : BitVec 64))).getD 0 ≠ 0 := by
  have hgen : ∃ seed, genCoreProg (depthProg fixCarryQ15Prog) seed =
      fixCarryQ15Prog :=
    gen_complete fixCarryQ15Prog (by decide) (by omega)
  obtain ⟨seed, hseed⟩ := hgen
  exact ⟨seed, hseed, by decide⟩

/-- q12 fixed-point carry activation. -/
theorem gen_fixCarry_q12_activation :
    ∃ seed, genCoreProg (depthProg fixCarryQ12Prog) seed =
        fixCarryQ12Prog ∧
      ((evalStep fixCarryQ12Prog "f" defaultMem 1000).map
        (fun r => r.2.1 &&& (4 : BitVec 64))).getD 0 ≠ 0 := by
  have hgen : ∃ seed, genCoreProg (depthProg fixCarryQ12Prog) seed =
      fixCarryQ12Prog :=
    gen_complete fixCarryQ12Prog (by decide) (by omega)
  obtain ⟨seed, hseed⟩ := hgen
  exact ⟨seed, hseed, by decide⟩

/-- Exhaustive-arms match activation. -/
theorem gen_match_exhaustive_activation :
    ∃ seed, genCoreProg (depthProg matchExhaustiveProg) seed =
        matchExhaustiveProg ∧
      ((evalStep matchExhaustiveProg "f" defaultMem 1000).map
        (fun r => r.2.1 &&& (64 : BitVec 64))).getD 0 ≠ 0 := by
  have hgen : ∃ seed, genCoreProg (depthProg matchExhaustiveProg) seed =
      matchExhaustiveProg :=
    gen_complete matchExhaustiveProg (by decide) (by omega)
  obtain ⟨seed, hseed⟩ := hgen
  exact ⟨seed, hseed, by decide⟩

/-- evalSeg write activation. -/
theorem gen_evalSeg_activation :
    ∃ seed, genCoreProg (depthProg evalSegProg) seed = evalSegProg ∧
      ((evalStep evalSegProg "f" smallMemEval 1000).map
        (fun r => r.2.1 &&& (128 : BitVec 64))).getD 0 ≠ 0 := by
  have hgen : ∃ seed, genCoreProg (depthProg evalSegProg) seed =
      evalSegProg :=
    gen_complete evalSegProg (by decide) (by omega)
  obtain ⟨seed, hseed⟩ := hgen
  exact ⟨seed, hseed, by decide⟩

/-- Surface witness for the `decl` grammar bucket. -/
def declProgSurf : SurfProg :=
  ⟨[{ name := "f", attrs := ["pure"], params := [], retTy := some .void,
      body := .block (.cons (.decl "x" .i32 none) (.cons .skip .nil)) }]⟩

def declProgCore : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("x", .i32), ("__call_void", .void)], slices := [],
      body := .seq (.assign "x" (.lit .i32 0)) .skip,
      retTy := .void }], ofBytesList []⟩

theorem desugar_declProgSurf :
    desugar declProgSurf = some declProgCore := by
  simp [declProgSurf, declProgCore, desugar, desugarFn, desugarStmt,
    desugarStmtList, seqOfList, fnKindOfAttrs, segWindows, collectSegs,
    collectSegsList', collectSegsExpr, collectSegsList,
    collectDecls, collectDeclsList, collectAssigns, collectAssignsList,
    collectForVars, collectForVarsList, dedupByName, desugarFnList]

/-- Surface witness for the `forLoop` grammar bucket. -/
def forLoopProgSurf : SurfProg :=
  ⟨[{ name := "f", attrs := ["pure"], params := [], retTy := some .void,
      body := .forLoop "i" (.lit .i64 0) (.lit .i64 3) .skip }]⟩

def forLoopProgCore : CoreProg :=
  ⟨[{ name := "f", kind := .pure, isComptime := false, params := [],
      locals := [("i", .i64), ("__call_void", .void)], slices := [],
      body := .seq (.assign "i" (.castE .i64 (.lit .i64 0)))
        (.whileStmt (.binop .i64 .lt (.var "i") (.castE .i64 (.lit .i64 3)))
          (.seq .skip (.assign "i"
            (.binop .i64 .add (.var "i") (.lit .i64 1))))),
      retTy := .void }], ofBytesList []⟩

theorem desugar_forLoopProgSurf :
    desugar forLoopProgSurf = some forLoopProgCore := by
  simp [forLoopProgSurf, forLoopProgCore, desugar, desugarFn, desugarStmt,
    desugarExpr, seqOfList, fnKindOfAttrs, segWindows, collectSegs,
    collectSegsList', collectSegsExpr, collectSegsList,
    collectDecls, collectDeclsList, collectAssigns, collectAssignsList,
    collectForVars, collectForVarsList, dedupByName, desugarFnList,
    typeOfSurf, Ty.scalarWidth]

/-- The remaining two grammar buckets (`decl`, `forLoop`) are
    activated by surface programs whose desugarings are generated. -/
theorem gen_covMask_activation_surf :
    ∀ v : BitVec 64, v = 2 ∨ v = 64 →
      ∃ seed, ∃ (sp : SurfProg) (cp : CoreProg),
        genCoreProg (depthProg cp) seed = cp ∧
          desugar sp = some cp ∧
          ((surfCovMask sp) &&& v) ≠ 0 := by
  have hgendecl : ∃ seed, genCoreProg (depthProg declProgCore) seed =
      declProgCore :=
    gen_complete declProgCore (by decide) (by omega)
  have hgenfor : ∃ seed, genCoreProg (depthProg forLoopProgCore) seed =
      forLoopProgCore :=
    gen_complete forLoopProgCore (by decide) (by omega)
  obtain ⟨sdecl, hsdecl⟩ := hgendecl
  obtain ⟨sfor, hsfor⟩ := hgenfor
  intro v hv
  rcases hv with rfl | rfl
  · exact ⟨sdecl, declProgSurf, declProgCore, hsdecl,
      desugar_declProgSurf, by decide⟩
  · exact ⟨sfor, forLoopProgSurf, forLoopProgCore, hsfor,
      desugar_forLoopProgSurf, by decide⟩


theorem edgePool_contains_boundaries :
    (0 : UInt8) ∈ edgePool ∧ (1 : UInt8) ∈ edgePool ∧
    (255 : UInt8) ∈ edgePool ∧ (128 : UInt8) ∈ edgePool ∧
    (127 : UInt8) ∈ edgePool ∧ (64 : UInt8) ∈ edgePool ∧
    (8 : UInt8) ∈ edgePool := by
  decide

/-- Binary popcount (structural, via `Nat.testBit` over 8 bits). -/
def popcountNat (n : Nat) : Nat :=
  ((List.range 8).filter (fun i => n.testBit i)).length

/-- Hamming distance between two bytes (popcount of the xor). -/
def hammingDist (a b : UInt8) : Nat := popcountNat (a ^^^ b).toNat

/-- The 16 codewords are pairwise at Hamming distance at least 4
    (the extended `[8,4,4]` code). -/
theorem hamming_codewords_min_dist :
    ∀ a ∈ hammingCodewords, ∀ b ∈ hammingCodewords, a ≠ b →
      4 ≤ hammingDist a b := by
  decide

/-- Renderability predicate (boolean form of the round-trip
    fragment conditions). -/
def renderableBool (p : CoreProg) : Bool :=
  (p.tableBytes == ofBytesList []) &&
  p.fns.all (fun f =>
    (surfStmtOfCore f.body).isSome &&
    surfStmtOk ((surfStmtOfCore f.body).getD .skip) &&
    coreStmtOk f.retTy (fnScopeOf f ((surfStmtOfCore f.body).getD .skip))
      f.body &&
    decide (f.locals =
      fnLocalsOf f ((surfStmtOfCore f.body).getD .skip)) &&
    decide (segWindows (collectSegs ((surfStmtOfCore f.body).getD .skip)) =
      some f.slices))

theorem renderableBool_of_fnRoundTripOk (p : CoreProg)
    (htable : p.tableBytes = ofBytesList [])
    (hFn : ∀ f ∈ p.fns, fnRoundTripOk f) :
    renderableBool p = true := by
  unfold renderableBool
  rw [htable]
  simp only [beq_self_eq_true, Bool.true_and, List.all_eq_true]
  intro f hf
  obtain ⟨body', hbody, hokb, -, -, -, -, hstmt, hlocals, hslices⟩ :=
    hFn f hf
  simp only [hbody, Option.isSome_some, Bool.true_and, Option.getD_some,
    Bool.and_eq_true]
  exact ⟨⟨⟨hokb, hstmt⟩, by simp [hlocals]⟩, by simp [hslices]⟩

theorem renderableBool_defaultCoreProg :
    renderableBool defaultCoreProg = true := by
  apply renderableBool_of_fnRoundTripOk _ rfl
  intro f hf
  simp [defaultCoreProg] at hf
  subst hf
  exact fnRoundTripOk_example

/-- Generator variant filtered for renderability as well as
    checking, so every emitted program round-trips through the
    hostile renderer (no `invalid;` fallbacks). -/
def genRenderableCoreProg (n seed : Nat) : CoreProg :=
  if checkProg (decodeProg n seed) && renderableBool (decodeProg n seed)
  then decodeProg n seed else defaultCoreProg

theorem genRenderable_sound (n seed : Nat) :
    checkProg (genRenderableCoreProg n seed) = true ∧
      renderableBool (genRenderableCoreProg n seed) = true := by
  unfold genRenderableCoreProg
  by_cases h : (checkProg (decodeProg n seed) &&
      renderableBool (decodeProg n seed)) = true
  · rw [ite_eq_left h]
    simp only [Bool.and_eq_true] at h
    exact h
  · rw [ite_eq_right h]
    exact ⟨checkProg_defaultCoreProg, renderableBool_defaultCoreProg⟩

theorem genRenderable_complete (p : CoreProg)
    (hcheck : checkProg p = true)
    (hFn : ∀ f ∈ p.fns, fnRoundTripOk f)
    (htable : p.tableBytes = ofBytesList [])
    (hdepth : depthProg p ≤ n) :
    ∃ seed, genRenderableCoreProg n seed = p := by
  refine ⟨encProg p, ?_⟩
  have hdec : decodeProg n (encProg p) = p :=
    decodeProg_encProg n p hdepth
  unfold genRenderableCoreProg
  rw [hdec, ite_eq_left (by
    simp only [Bool.and_eq_true]
    exact ⟨hcheck, renderableBool_of_fnRoundTripOk p htable hFn⟩)]

/-- Mutations that fail at the parse stage are mandatory rejects. -/
theorem mutateByte_rejects_of_parse_none (b : ByteArray) (i : Nat)
    (v : UInt8) (toks : List Token)
    (hlex : lex (mutateByte b i v) = some toks)
    (hparse : parse toks = none) :
    oracleRejects (mutateByte b i v) = true :=
  oracle_rejects_of_parse_none _ _ hlex hparse

/-- Mutations that fail at the desugar stage are mandatory rejects. -/
theorem mutateByte_rejects_of_desugar_none (b : ByteArray) (i : Nat)
    (v : UInt8) (toks : List Token) (sp : SurfProg)
    (hlex : lex (mutateByte b i v) = some toks)
    (hparse : parse toks = some sp)
    (hdes : desugar sp = none) :
    oracleRejects (mutateByte b i v) = true :=
  oracle_rejects_of_desugar_none _ _ _ hlex hparse hdes

end WrelaSpec
