/-
  WrelaSpec.Eval — fuel-bounded BitVec operational semantics.
  Every evaluation function recurses structurally on an explicit
  fuel argument, so termination is by construction. Results carry a
  `CovMask : BitVec 64` coverage bitmask (see the `cov*` constants).
-/
import WrelaSpec.CoreAST

namespace WrelaSpec

abbrev Env := List (String × Val)
abbrev CovMask := BitVec 64

def covSat8 : CovMask := 1
def covSat16 : CovMask := 2
def covFixCarry : CovMask := 4
def covLoop0 : CovMask := 8
def covLoop1 : CovMask := 16
def covLoopGt8 : CovMask := 32
def covMatch : CovMask := 64
def covScratch : CovMask := 128
/-- Finer saturation bits (INT_MIN / INT_MAX clamp events per width);
    the legacy combined bits `covSat8`/`covSat16` are also set. -/
def covSat8Min : CovMask := 256
def covSat8Max : CovMask := 512
def covSat16Min : CovMask := 1024
def covSat16Max : CovMask := 2048
def covMatchDefault : CovMask := 4096

/-- Loop coverage for the iteration starting at index `count`:
    `covLoop1` means "≥1 iterations occurred" (the first iteration),
    `covLoopGt8` means "a 9th or later iteration occurred". -/
def loopCov (count : Nat) : CovMask :=
  if count = 0 then covLoop1 else if 8 ≤ count then covLoopGt8 else 0

inductive Flow where
  | normal
  | breakF
  | returnF (v : Val)
  deriving Repr, Inhabited

def envLookup (env : Env) (name : String) : Option Val :=
  (env.find? (fun p => p.1 == name)).map Prod.snd

def envSet (env : Env) (name : String) (v : Val) : Env :=
  (name, v) :: env

mutual
/-- The canonical zero value of a type (structs fieldwise, enums with
    tag 0 and a zero payload). -/
def zeroValOfTy : Ty → Val
  | .structTy fs => .structVal (zeroValList fs)
  | .enumTy _ ps =>
      .enumVal 0 (match zeroValList ps with
        | .cons v _ => v
        | .nil => .voidVal)
  | .void => .voidVal
  | ty => Option.getD (Val.ofTy ty 0) .voidVal

def zeroValList : TyList → ValList
  | .nil => .nil
  | .cons t ts => .cons (zeroValOfTy t) (zeroValList ts)
end

def envOfParams : List (String × Ty) → List Val → Env
  | [], _ => []
  | (n, t) :: ps, [] => (n, zeroValOfTy t) :: envOfParams ps []
  | (n, _) :: ps, v :: vs => (n, v) :: envOfParams ps vs

def envInit (f : CoreFn) (args : List Val) : Env :=
  envOfParams f.params args ++
    f.locals.map (fun p => (p.1, zeroValOfTy p.2))

def scalarOf : Val → Option (BitVec 128)
  | .scalar b => some b
  | _ => none

/-- v128 lane helpers on `BitVec 128`. -/
def bytesOf128 (v : BitVec 128) : List Nat := encodeLE 16 v.toNat

def packBytes128 (l : List Nat) : BitVec 128 :=
  BitVec.ofNat 128 (decodeLE l)

def lanes16Of128 (v : BitVec 128) : List Nat :=
  (List.range 8).map (fun i => (v.toNat / 65536 ^ i) % 65536)

def packLanes16 (l : List Nat) : BitVec 128 :=
  packBytes128 (l.flatMap (fun x => encodeLE 2 x))

def sNat (w n : Nat) : Int :=
  if n < 2 ^ (w - 1) then (n : Int) else (n : Int) - 2 ^ w

def laneSat (w : Nat) (signed : Bool) (a b : Nat) : Nat :=
  (satAddBV signed (BitVec.ofNat w a) (BitVec.ofNat w b)).toNat

def laneSatSub (w : Nat) (signed : Bool) (a b : Nat) : Nat :=
  (satSubBV signed (BitVec.ofNat w a) (BitVec.ofNat w b)).toNat

def laneCov (w : Nat) (signed : Bool) (a b : Nat) (sub : Bool) :
    CovMask :=
  let exact : Int :=
    if signed then
      (if sub then sNat w a - sNat w b else sNat w a + sNat w b)
    else
      (if sub then (a : Int) - (b : Int) else (a : Int) + (b : Int))
  let lo : Int := if signed then -(2 ^ (w - 1) : Int) else 0
  let hi : Int :=
    if signed then 2 ^ (w - 1) - 1 else 2 ^ w - 1
  let minBit : CovMask := if w = 8 then covSat8Min else covSat16Min
  let maxBit : CovMask := if w = 8 then covSat8Max else covSat16Max
  let legacy : CovMask := if w = 8 then covSat8 else covSat16
  (if exact < lo then minBit ||| legacy else 0) |||
    (if hi < exact then maxBit ||| legacy else 0)

def laneOp8 (sub signed : Bool) (a b : BitVec 128) :
    BitVec 128 × CovMask :=
  let bs := List.zipWith (fun x y => (x, y)) (bytesOf128 a) (bytesOf128 b)
  let f := if sub then laneSatSub 8 signed else laneSat 8 signed
  (packBytes128 (bs.map (fun p => f p.1 p.2)),
   bs.foldl (fun acc p => acc ||| laneCov 8 signed p.1 p.2 sub) 0)

def laneOp16 (sub signed : Bool) (a b : BitVec 128) :
    BitVec 128 × CovMask :=
  let bs := List.zipWith (fun x y => (x, y)) (lanes16Of128 a) (lanes16Of128 b)
  let f := if sub then laneSatSub 16 signed else laneSat 16 signed
  (packLanes16 (bs.map (fun p => f p.1 p.2)),
   bs.foldl (fun acc p => acc ||| laneCov 16 signed p.1 p.2 sub) 0)

def laneShiftArith (w : Nat) (a : BitVec 128) (k : Nat) : BitVec 128 :=
  let lanes := if w = 8 then bytesOf128 a else lanes16Of128 a
  let shifted := lanes.map (fun x =>
    ((sNat w x >>> (k % w)) % (2 ^ w : Int)).toNat)
  if w = 8 then packBytes128 shifted else packLanes16 shifted

def laneSwizzle (a idx : BitVec 128) : BitVec 128 :=
  let byteAt := bytesOf128 a
  packBytes128 ((bytesOf128 idx).map (fun i =>
    if i < 16 then byteAt.getD i 0 else 0))

def laneDot (a b : BitVec 128) : BitVec 128 :=
  let la := lanes16Of128 a
  let lb := lanes16Of128 b
  let lane (j : Nat) : Int :=
    sNat 16 (la.getD (2 * j) 0) * sNat 16 (lb.getD (2 * j) 0) +
    sNat 16 (la.getD (2 * j + 1) 0) * sNat 16 (lb.getD (2 * j + 1) 0)
  let total : Nat :=
    (List.range 4).foldl (fun acc j =>
      acc + (lane j % (2 ^ 32 : Int)).toNat * (2 ^ 32) ^ j) 0
  BitVec.ofNat 128 total

def lanePopcnt8 (a : BitVec 128) : BitVec 128 :=
  packBytes128 ((bytesOf128 a).map (fun byte =>
    ((List.range 8).filter (fun i => Nat.testBit byte i)).length))

def laneShift (w : Nat) (left : Bool) (a : BitVec 128) (k : Nat) :
    BitVec 128 :=
  let lanes := if w = 8 then bytesOf128 a else lanes16Of128 a
  let mod := 2 ^ w
  let shifted := lanes.map (fun x =>
    if left then (x * 2 ^ (k % w)) % mod else x / 2 ^ (k % w))
  if w = 8 then packBytes128 shifted else packLanes16 shifted

/-- Scalar binary operation on widened values, with coverage events. -/
def evalBinop (ty : Ty) (op : BinOp) (a b : BitVec 128) :
    BitVec 128 × CovMask :=
  let w := ty.scalarWidth
  let satCov (exact : Int) : CovMask :=
    let lo : Int := if ty.isSigned then -(2 ^ (w - 1) : Int) else 0
    let hi : Int := if ty.isSigned then 2 ^ (w - 1) - 1 else 2 ^ w - 1
    let minBit : CovMask :=
      if ty = .i8 then covSat8Min else if ty = .i16 then covSat16Min else 0
    let maxBit : CovMask :=
      if ty = .i8 then covSat8Max else if ty = .i16 then covSat16Max else 0
    let legacy : CovMask :=
      if ty = .i8 then covSat8 else if ty = .i16 then covSat16 else 0
    (if exact < lo then minBit ||| legacy else 0) |||
      (if hi < exact then maxBit ||| legacy else 0)
  let fracPart (x : Int) : Int := x % (2 ^ ty.fracBits : Int)
  match op with
  | .add =>
      (satAdd ty a b,
       satCov (Val.toIntOf ty a + Val.toIntOf ty b) |||
         (if ty.fracBits > 0 &&
             (2 ^ ty.fracBits : Int) ≤
               fracPart (Val.toIntOf ty a) + fracPart (Val.toIntOf ty b)
          then covFixCarry else 0))
  | .sub =>
      (satSub ty a b,
       satCov (Val.toIntOf ty a - Val.toIntOf ty b) |||
         (if ty.fracBits > 0 &&
             fracPart (Val.toIntOf ty a) < fracPart (Val.toIntOf ty b)
          then covFixCarry else 0))
  | .mul =>
      let exact := Val.toIntOf ty a * Val.toIntOf ty b
      let carry : CovMask :=
        if ty.fracBits > 0 && exact % (2 ^ ty.fracBits : Int) ≠ 0
          then covFixCarry else 0
      (fixMul ty a b, satCov (exact / (2 ^ ty.fracBits : Int)) ||| carry)
  | .div => (safeDiv ty a b, 0)
  | .rem => (safeRem ty a b, 0)
  | .band => (Val.maskToWidth w (a &&& b), 0)
  | .bor => (Val.maskToWidth w (a ||| b), 0)
  | .bxor => (Val.maskToWidth w (a ^^^ b), 0)
  | .shl =>
      (Val.maskToWidth w (a <<< (((b.toNat) % max w 1))), 0)
  | .shr =>
      if ty.isSigned then
        (BitVec.ofNat 128
          (clampPack w true
            (Val.toIntOf ty a >>> (b.toNat % max w 1))).toNat, 0)
      else
        (Val.maskToWidth w (a >>> (b.toNat % max w 1)), 0)
  | .eq => (if Val.toIntOf ty a = Val.toIntOf ty b then 1 else 0, 0)
  | .ne => (if Val.toIntOf ty a ≠ Val.toIntOf ty b then 1 else 0, 0)
  | .lt => (if Val.toIntOf ty a < Val.toIntOf ty b then 1 else 0, 0)
  | .gt => (if Val.toIntOf ty a > Val.toIntOf ty b then 1 else 0, 0)
  | .le => (if Val.toIntOf ty a ≤ Val.toIntOf ty b then 1 else 0, 0)
  | .ge => (if Val.toIntOf ty a ≥ Val.toIntOf ty b then 1 else 0, 0)

def evalUnop (ty : Ty) (op : UnOp) (a : BitVec 128) :
    BitVec 128 × CovMask :=
  match op with
  | .neg => (satSub ty 0 a, 0)
  | .bnot => (Val.maskToWidth ty.scalarWidth (~~~a), 0)
  | .lnot => (if (Val.maskToWidth ty.scalarWidth a) = 0 then 1 else 0, 0)

def evalLane (op : LaneOp) (a b : BitVec 128) :
    BitVec 128 × CovMask :=
  match op with
  | .satAdd8 => laneOp8 false true a b
  | .satSub8 => laneOp8 true true a b
  | .satUAdd8 => laneOp8 false false a b
  | .satUSub8 => laneOp8 true false a b
  | .satAdd16 => laneOp16 false true a b
  | .satSub16 => laneOp16 true true a b
  | .satUAdd16 => laneOp16 false false a b
  | .satUSub16 => laneOp16 true false a b
  | .swizzle => (laneSwizzle a b, 0)
  | .dotI16 => (laneDot a b, 0)
  | .popcnt8 => (lanePopcnt8 a, 0)
  | .splat8 => (packBytes128 (List.replicate 16 (a.toNat % 256)), 0)
  | .splat16 => (packLanes16 (List.replicate 8 (a.toNat % 65536)), 0)
  | .shl8 => (laneShift 8 true a b.toNat, 0)
  | .shr8 => (laneShift 8 false a b.toNat, 0)
  | .shl16 => (laneShift 16 true a b.toNat, 0)
  | .shr16 => (laneShift 16 false a b.toNat, 0)
  | .shrS8 => (laneShiftArith 8 a b.toNat, 0)
  | .shrS16 => (laneShiftArith 16 a b.toNat, 0)
  | .extract8 i => (BitVec.ofNat 128 ((bytesOf128 a).getD i 0), 0)
  | .extract16 i => (BitVec.ofNat 128 ((lanes16Of128 a).getD i 0), 0)
  | .insert8 i =>
      (packBytes128 ((bytesOf128 a).set i (b.toNat % 256)), 0)
  | .insert16 i =>
      (packLanes16 ((lanes16Of128 a).set i (b.toNat % 65536)), 0)

/-- Convert a plain list of values to the mutual `ValList`. -/
def ValList.ofList : List Val → ValList
  | [] => .nil
  | v :: vs => .cons v (ValList.ofList vs)

mutual
def evalExprList (kind : FnKind) (slices : List SliceRef) (env : Env)
    (mem : Mem) : ExprList → Option (List Val × CovMask)
  | .nil => some ([], 0)
  | .cons e rest =>
      match evalExpr kind slices env mem e with
      | none => none
      | some (v, c) =>
          match evalExprList kind slices env mem rest with
          | none => none
          | some (vs, c2) => some (v :: vs, c ||| c2)

def evalExpr (kind : FnKind) (slices : List SliceRef) (env : Env)
    (mem : Mem) : CoreExpr → Option (Val × CovMask)
  | .lit ty v =>
      match Val.ofTy ty v with
      | some val => some (val, 0)
      | none => none
  | .var name =>
      (envLookup env name).map (fun v => (v, 0))
  | .binop ty op a b =>
      match evalExpr kind slices env mem a,
            evalExpr kind slices env mem b with
      | some (va, ca), some (vb, cb) =>
          match scalarOf va, scalarOf vb with
          | some ba, some bb =>
              let (r, c) := evalBinop ty op ba bb
              some (.scalar r, ca ||| cb ||| c)
          | _, _ => none
      | _, _ => none
  | .unop ty op a =>
      match evalExpr kind slices env mem a with
      | some (va, ca) =>
          (scalarOf va).map (fun ba =>
            let (r, c) := evalUnop ty op ba
            (.scalar r, ca ||| c))
      | none => none
  | .loadE seg idx ty =>
      match evalExpr kind slices env mem idx with
      | none => none
      | some (vi, ci) =>
          (scalarOf vi).bind (fun bi =>
            let slice : SliceRef :=
              { seg := seg, off := bi.toNat, len := ty.sizeOf,
                isMut := false }
            if slices.any (fun s => s.containsSlice slice) then
              match loadBytes kind mem slice slices with
              | none => none
              | some bs => some (.scalar (decodeScalar ty bs), ci)
            else none)
  | .sizeOfE ty => some (.scalar (BitVec.ofNat 128 ty.sizeOf), 0)
  | .alignOfE ty => some (.scalar (BitVec.ofNat 128 ty.alignOf), 0)
  | .offsetOfE fs idx =>
      (offsetOf fs idx).map (fun o =>
        (.scalar (BitVec.ofNat 128 o), 0))
  | .laneE op a b =>
      match evalExpr kind slices env mem a,
            evalExpr kind slices env mem b with
      | some (va, ca), some (vb, cb) =>
          match scalarOf va, scalarOf vb with
          | some ba, some bb =>
              let (r, c) := evalLane op ba bb
              some (.scalar r, ca ||| cb ||| c)
          | _, _ => none
      | _, _ => none
  | .castE ty a =>
      match evalExpr kind slices env mem a with
      | some (va, ca) =>
          (scalarOf va).bind (fun ba =>
            (Val.ofTy ty ba).map (fun v => (v, ca)))
      | none => none
  | .enumMk _ tag p =>
      (evalExpr kind slices env mem p).map (fun (v, c) =>
        (.enumVal tag v, c))
  | .structMk _ fields =>
      (evalExprList kind slices env mem fields).map (fun (vs, c) =>
        (.structVal (ValList.ofList vs), c))
end

/-- Find a match arm by tag. -/
def findArm : ArmList → Nat → Option CoreStmt
  | .nil, _ => none
  | .cons t body rest, tag =>
      if t = tag then some body else findArm rest tag

mutual
def evalStmt (prog : CoreProg) : Nat → FnKind → List SliceRef → Env →
    Mem → CoreStmt → Option (Env × Mem × CovMask × Flow)
  | 0, _, _, _, _, _ => none
  | fuel + 1, kind, slices, env, mem, stmt =>
    match stmt with
    | .skip => some (env, mem, 0, .normal)
    | .seq a b =>
        match evalStmt prog fuel kind slices env mem a with
        | none => none
        | some (e1, m1, c1, .returnF v) =>
            some (e1, m1, c1, .returnF v)
        | some (e1, m1, c1, .breakF) =>
            some (e1, m1, c1, .breakF)
        | some (e1, m1, c1, .normal) =>
            match evalStmt prog fuel kind slices e1 m1 b with
            | none => none
            | some (e2, m2, c2, f) => some (e2, m2, c1 ||| c2, f)
    | .assign name e =>
        match evalExpr kind slices env mem e with
        | none => none
        | some (v, c) => some (envSet env name v, mem, c, .normal)
    | .store slice idx ty e =>
        match evalExpr kind slices env mem idx,
              evalExpr kind slices env mem e with
        | some (vi, ci), some (ve, ce) =>
            match scalarOf vi, scalarOf ve with
            | some bi, some be =>
                let eff : SliceRef := { slice with off := slice.off + bi.toNat, len := ty.sizeOf }
                let others := slices.filter (fun o => !(o == slice))
                if bi.toNat + ty.sizeOf ≤ slice.len then
                match storeBytes kind mem eff (encodeScalar ty be)
                    others with
                | none => none
                | some m2 =>
                    let cov := ci ||| ce |||
                      (if eff.seg = .scratch || eff.seg = .evalSeg
                       then covScratch else 0)
                    some (env, m2, cov, .normal)
                else none
            | _, _ => none
        | _, _ => none
    | .callStmt fn args result =>
        match lookupFn prog fn with
        | none => none
        | some callee =>
            match evalExprList kind slices env mem args with
            | none => none
            | some (vals, c0) =>
                match evalStmt prog fuel callee.kind (callee.slices ++ slices)
                    (envInit callee vals) mem callee.body with
                | none => none
                | some (_, m2, c2, .returnF v) =>
                    some (envSet env result v, m2, c0 ||| c2, .normal)
                | some (_, m2, c2, .normal) =>
                    some (envSet env result .voidVal, m2,
                      c0 ||| c2, .normal)
                | some (_, _, _, .breakF) => none
    | .assignComptime name fn args =>
        match lookupFn prog fn with
        | none => none
        | some callee =>
            if !callee.isComptime then none
            else
              match evalExprList kind slices env mem args with
              | none => none
              | some (vals, c0) =>
                  match evalStmt prog fuel callee.kind (callee.slices ++ slices)
                      (envInit callee vals) mem callee.body with
                  | none => none
                  | some (_, m2, c2, .returnF v) =>
                      some (envSet env name v, m2, c0 ||| c2, .normal)
                  | some (_, m2, c2, .normal) =>
                      some (envSet env name .voidVal, m2,
                        c0 ||| c2, .normal)
                  | some (_, _, _, .breakF) => none
    | .comptimeFor var lo hi body =>
        let env1 := envSet env var (.scalar (BitVec.ofNat 128 lo))
        let cond : CoreExpr :=
          .binop .i64 .lt (.var var) (.lit .i64 (BitVec.ofNat 128 hi))
        let body' : CoreStmt := .seq body
          (.assign var (.binop .i64 .add (.var var) (.lit .i64 1)))
        evalWhile prog fuel kind slices 0 env1 mem cond body'
    | .bakeLut _ _ =>
        -- Only meaningful pre-elaboration; elaborateComptime lowers
        -- this to concrete table bytes (Phase 3). Post-elaboration
        -- programs contain none, and runtime treats it as a no-op.
        some (env, mem, 0, .normal)
    | .ifStmt cond t e =>
        match evalExpr kind slices env mem cond with
        | none => none
        | some (vc, cc) =>
            match scalarOf vc with
            | none => none
            | some bc =>
                if bc = 0 then
                  match evalStmt prog fuel kind slices env mem e with
                  | none => none
                  | some (e2, m2, c2, f) =>
                      some (e2, m2, cc ||| c2, f)
                else
                  match evalStmt prog fuel kind slices env mem t with
                  | none => none
                  | some (e2, m2, c2, f) =>
                      some (e2, m2, cc ||| c2, f)
    | .whileStmt cond body =>
        evalWhile prog fuel kind slices 0 env mem cond body
    | .matchStmt scrut arms d =>
        match evalExpr kind slices env mem scrut with
        | none => none
        | some (vs, cs) =>
            let tagOpt : Option Nat := match vs with
              | .enumVal t _ => some t
              | .scalar b => some b.toNat
              | _ => none
            match tagOpt with
            | none => none
            | some tag =>
                match findArm arms tag with
                | some body =>
                    match evalStmt prog fuel kind slices env mem body with
                    | none => none
                    | some (e2, m2, c2, f) =>
                        some (e2, m2, cs ||| c2 ||| covMatch, f)
                | none =>
                    match evalStmt prog fuel kind slices env mem d with
                    | none => none
                    | some (e2, m2, c2, f) =>
                        some (e2, m2, cs ||| c2 ||| covMatchDefault, f)
    | .catchBreak body onBreak =>
        match evalStmt prog fuel kind slices env mem body with
        | none => none
        | some (e1, m1, c1, .breakF) =>
            match evalStmt prog fuel kind slices e1 m1 onBreak with
            | none => none
            | some (e2, m2, c2, f) => some (e2, m2, c1 ||| c2, f)
        | some (e1, m1, c1, f) => some (e1, m1, c1, f)
    | .breakStmt => some (env, mem, 0, .breakF)
    | .returnStmt e =>
        match evalExpr kind slices env mem e with
        | none => none
        | some (v, c) => some (env, mem, c, .returnF v)

def evalWhile (prog : CoreProg) : Nat → FnKind → List SliceRef → Nat →
    Env → Mem → CoreExpr → CoreStmt →
    Option (Env × Mem × CovMask × Flow)
  | 0, _, _, _, _, _, _, _ => none
  | fuel + 1, kind, slices, count, env, mem, cond, body =>
    match evalExpr kind slices env mem cond with
    | none => none
    | some (vc, cc) =>
        match scalarOf vc with
        | none => none
        | some bc =>
            if bc = 0 then
              some (env, mem,
                cc ||| (if count = 0 then covLoop0 else 0), .normal)
            else
              match evalStmt prog fuel kind slices env mem body with
              | none => none
              | some (e1, m1, c1, .breakF) =>
                  some (e1, m1, cc ||| c1 ||| loopCov count, .normal)
              | some (e1, m1, c1, .returnF v) =>
                  some (e1, m1, cc ||| c1 ||| loopCov count, .returnF v)
              | some (e1, m1, c1, .normal) =>
                  match evalWhile prog fuel kind slices (count + 1)
                      e1 m1 cond body with
                  | none => none
                  | some (e2, m2, c2, f) =>
                      some (e2, m2, cc ||| c1 ||| c2 |||
                        loopCov count, f)
end

/-- Evaluate a function as a pure/comptime computation: bind args,
    run the body with the given fuel, return its return value. -/
def evalPure (prog : CoreProg) (name : String) (args : List Val)
    (mem : Mem) (fuel : Nat) : Option Val :=
  match lookupFn prog name with
  | none => none
  | some f =>
      match evalStmt prog fuel f.kind f.slices (envInit f args) mem
          f.body with
      | some (_, _, _, .returnF v) => some v
      | some (_, _, _, .normal) => some .voidVal
      | _ => none

/-- One host step of a named function (params default to zero values;
    buffers arrive via `mem`). Returns the new memory, the coverage
    mask, and the return value. -/
def evalStep (prog : CoreProg) (name : String) (mem : Mem)
    (fuel : Nat) : Option (Mem × CovMask × Val) :=
  match lookupFn prog name with
  | none => none
  | some f =>
      match evalStmt prog fuel f.kind f.slices (envInit f []) mem
          f.body with
      | some (_, m2, c, .returnF v) => some (m2, c, v)
      | some (_, m2, c, .normal) => some (m2, c, .voidVal)
      | _ => none

/-- Pad/truncate baked table bytes to the canonical table size. -/
def paddedTable (bs : ByteArray) : ByteArray :=
  let l := byteList bs
  if l.length ≤ segSize .table then
    ofBytesList (l ++ List.replicate (segSize .table - l.length) 0)
  else
    ofBytesList (l.take (segSize .table))

/-- Install a program's baked table bytes into the table segment. -/
def withTable (prog : CoreProg) (mem : Mem) : Mem :=
  setSeg mem .table (paddedTable prog.tableBytes)

end WrelaSpec
