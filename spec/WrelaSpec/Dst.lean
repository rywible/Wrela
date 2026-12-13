/-
  WrelaSpec.Dst — Phase 3 Lean 4 Compiler DST Orchestrator (`wrela-dst`).

  Drives deterministic simulation testing of the certified compiler against
  physical-silicon Wasmtime (`crates/wrela-exec` built on `crates/wrela-host`):
  - Spawns persistent `wrela-exec` worker processes across CPU cores with
    `IO.asTask` (`Task.Priority.dedicated`) and reaps every child cleanly via
    the explicit `0xFFFF_FFFF` shutdown sentinel + `try ... finally`.
  - Generates genuinely diverse random well-typed `fnRoundTripOk` `CoreProg`s
    (`genRandomRenderableProg`) rendered through the hostile `Render.render`
    unparser (enforcing a strict non-vacuity distinctness gate), PLUS
    seed-parameterized edge/grammar/all-23-`v128`-SIMD/comptime/table sources
    and `mutateByte` invalid byte strings + banned tuning hints.
  - Compiles valid programs with `compileDevBytes`, checks `passesBinaryAudit`,
    `decodeAuditWasm`, and `wellFormedAudit`, runs both Lean `evalStep` and
    physical Wasmtime (`wrela-exec`), and asserts exact raw-byte equality on
    `state` (1024 B), `output` (1024 B), FNV-1a-64 `stateHash`, `evalSeg` hash,
    `scratch` hash, `input`/`table` immutability, AND Wasm return type + bits.
  - Enforces mandatory `CovMask` gates across BOTH all 13 semantic edge bits
    (`0x1fff`) and all 23 grammar production bits (`0x7fffff`).
  - Includes deterministic, failure-category-preserving AST shrinking
    (`shrinkCounterexample`) with a self-test verifying BOTH strict size
    reduction AND continued reproduction of the exact failure category.
  - Includes a 25-mutant compiler sabotage suite (`sabotageMutants`) requiring
    100% (25/25) mutant kill rate within a fixed seed budget.

  TCB hygiene: zero `sorry`, `admit`, `axiom`, `constant`, `Float`,
  `native_decide`, `partial`, or `unsafe`.
-/
import WrelaSpec.AntiVacuity

namespace WrelaSpec.Dst

/-! ## 1. Little-endian binary codec for `wrela-exec` framed stdin/stdout protocol -/

def pushU32LE (ba : ByteArray) (v : UInt32) : ByteArray :=
  let ba := ba.push (v &&& 0xff).toUInt8
  let ba := ba.push ((v >>> 8) &&& 0xff).toUInt8
  let ba := ba.push ((v >>> 16) &&& 0xff).toUInt8
  ba.push ((v >>> 24) &&& 0xff).toUInt8

def pushU64LE (ba : ByteArray) (v : UInt64) : ByteArray :=
  let ba := pushU32LE ba v.toUInt32
  pushU32LE ba (v >>> 32).toUInt32

def getU32LE (ba : ByteArray) (off : Nat) : UInt32 :=
  let b0 := (ba.get! off).toUInt32
  let b1 := (ba.get! (off + 1)).toUInt32
  let b2 := (ba.get! (off + 2)).toUInt32
  let b3 := (ba.get! (off + 3)).toUInt32
  b0 ||| (b1 <<< 8) ||| (b2 <<< 16) ||| (b3 <<< 24)

def getU64LE (ba : ByteArray) (off : Nat) : UInt64 :=
  let lo := (getU32LE ba off).toUInt64
  let hi := (getU32LE ba (off + 4)).toUInt64
  lo ||| (hi <<< 32)

def getU128LE (ba : ByteArray) (off : Nat) : Nat :=
  let lo := (getU64LE ba off).toNat
  let hi := (getU64LE ba (off + 8)).toNat
  lo + hi * (2 ^ 64)

/-- Read exactly `need` bytes from a pipe handle using bounded retries
    (zero `partial`, O(1) fast path on single-chunk reads). -/
def readExactAux (h : IO.FS.Handle) : Nat → Nat → ByteArray → IO ByteArray
  | 0, need, acc =>
      if need == 0 then pure acc
      else throw (IO.userError "wrela-exec pipe read exceeded retry budget")
  | fuel + 1, need, acc => do
      if need == 0 then
        pure acc
      else
        let chunk ← h.read need.toUSize
        if chunk.size == 0 then
          throw (IO.userError s!"unexpected EOF from wrela-exec ({need} bytes remaining)")
        else if chunk.size == need && acc.size == 0 then
          pure chunk
        else
          readExactAux h fuel (need - chunk.size) (acc ++ chunk)

def readExact (h : IO.FS.Handle) (need : Nat) : IO ByteArray :=
  if need == 0 then pure ByteArray.empty
  else readExactAux h (need + 64) need ByteArray.empty

structure ExecResponse where
  status : UInt8
  fuelUsed : UInt64
  stateHash : UInt64
  evalHash : UInt64
  scratchHash : UInt64
  retTypeTag : UInt8 -- 0=none/void, 1=i32, 2=i64, 3=v128
  returnBits : Nat
  stateBytes : ByteArray
  outputBytes : ByteArray

structure ExecWorker where
  stdin : IO.FS.Handle
  child : IO.Process.Child { stdin := .null, stdout := .piped, stderr := .inherit }

def ExecWorker.spawn (execPath : String) : IO ExecWorker := do
  let child ← IO.Process.spawn {
    cmd := execPath
    args := #[]
    stdin := .piped
    stdout := .piped
    stderr := .inherit
  }
  let (stdin, child') ← child.takeStdin
  pure { stdin := stdin, child := child' }

def ExecWorker.call (w : ExecWorker) (wasmBytes : ByteArray) (fnName : String)
    (stateBytes inputBytes : ByteArray) (fuelLimit : UInt64) : IO ExecResponse := do
  let fnBytes := srcBytes fnName
  let mut req := ByteArray.empty
  req := pushU32LE req wasmBytes.size.toUInt32
  req := pushU32LE req fnBytes.size.toUInt32
  req := pushU32LE req stateBytes.size.toUInt32
  req := pushU32LE req inputBytes.size.toUInt32
  req := pushU64LE req fuelLimit
  req := req ++ wasmBytes ++ fnBytes ++ stateBytes ++ inputBytes
  w.stdin.write req
  w.stdin.flush
  -- Header: 1 (status) + 8 (fuel) + 8 (stateHash) + 8 (evalHash) + 8 (scratchHash)
  --       + 1 (retType) + 16 (retBits) + 4 (stLen) + 4 (outLen) = 58 B
  let hdr ← readExact w.child.stdout 58
  let status := hdr.get! 0
  let fuelUsed := getU64LE hdr 1
  let stHash := getU64LE hdr 9
  let evHash := getU64LE hdr 17
  let scHash := getU64LE hdr 25
  let retType := hdr.get! 33
  let retBits := getU128LE hdr 34
  let stLen := (getU32LE hdr 50).toNat
  let outLen := (getU32LE hdr 54).toNat
  if status == 0 then
    if stLen != 1024 || outLen != 1024 then
      throw (IO.userError s!"wrela-exec protocol error: expected 1024/1024 on status=0, got {stLen}/{outLen}")
  else
    if stLen != 0 || outLen != 0 then
      throw (IO.userError s!"wrela-exec protocol error: expected 0/0 on status={status}, got {stLen}/{outLen}")
  let stBs ← readExact w.child.stdout stLen
  let outBs ← readExact w.child.stdout outLen
  pure {
    status := status
    fuelUsed := fuelUsed
    stateHash := stHash
    evalHash := evHash
    scratchHash := scHash
    retTypeTag := retType
    returnBits := retBits
    stateBytes := stBs
    outputBytes := outBs
  }

def ExecWorker.close (w : ExecWorker) : IO UInt32 := do
  -- Best-effort shutdown sentinel so even if the child already exited we still reap it.
  try
    w.stdin.write (pushU32LE ByteArray.empty 0xffffffff)
    w.stdin.flush
  catch _ =>
    pure ()
  w.child.wait

/-- Run an IO action with a persistent `ExecWorker`, guaranteeing child reaping on exit or error. -/
def withExecWorker (execPath : String) (f : ExecWorker → IO α) : IO α := do
  let w ← ExecWorker.spawn execPath
  try
    f w
  finally
    let _ ← w.close

/-! ## 2. Deterministic PRNG, Constructive Random `fnRoundTripOk` Generator & Corpus -/

/-- SplitMix64 step (pure `UInt64`, zero `Float`). -/
def sm64 (x : UInt64) : UInt64 :=
  let z := x + 0x9e3779b97f4a7c15
  let z := (z ^^^ (z >>> 30)) * 0xbf58476d1ce4e5b9
  let z := (z ^^^ (z >>> 27)) * 0x94d049bb133111eb
  z ^^^ (z >>> 31)

def pickNat (seed : Nat) (bound : Nat) : Nat :=
  if bound == 0 then 0 else (sm64 seed.toUInt64).toNat % bound

/-- Edge-biased 1024-byte buffer built from `Gen.genBuffers`. -/
def dstBuf1024 (seed : Nat) : ByteArray :=
  ofBytesList (genBuffers seed 1024)

/-- 13-bit required semantic `CovMask` (`0x1fff`). -/
def requiredSemanticMask : BitVec 64 := 0x1fff

/-- 23-bit required grammar `surfCovMask` (`0x7fffff`). -/
def requiredGrammarMask : BitVec 64 := 0x7fffff

-- Constructive random well-typed `fnRoundTripOk` `CoreProg` generator driven by `seed`,
-- rendered through `Render.render` (hostile comments/whitespace/CRLF/parens).

def randI32BinOp (k : Nat) : BinOp :=
  match k % 14 with
  | 0 => .add | 1 => .sub | 2 => .mul | 3 => .band | 4 => .bor
  | 5 => .bxor | 6 => .shl | 7 => .shr | 8 => .lt | 9 => .le
  | 10 => .eq | 11 => .ne | 12 => .gt | _ => .ge

def randI32Leaf (seed : Nat) : CoreExpr :=
  match pickNat seed 8 with
  | 0 => .var "a"
  | 1 => .var "b"
  | 2 => .var "c"
  | 3 => .loadE .input (.lit .i32 (BitVec.ofNat 128 (4 * pickNat (seed + 3) 4))) .i32
  | 4 => .loadE .state (.lit .i32 (BitVec.ofNat 128 (4 * pickNat (seed + 5) 4))) .i32
  | 5 => .lit .i32 (BitVec.ofNat 128 (pickNat (seed + 7) 500))
  | 6 => .unop .i32 .bnot (.var "a")
  | _ => .unop .i32 .neg (.var "b")

def randI32Expr : Nat → Nat → CoreExpr
  | 0, seed => randI32Leaf seed
  | d + 1, seed =>
      let kind := pickNat (seed * 3 + d) 10
      if kind < 5 then
        let op := randI32BinOp (pickNat (seed * 5 + d) 14)
        .binop .i32 op (randI32Expr d (seed * 7 + 1)) (randI32Expr d (seed * 11 + 2))
      else if kind == 5 then
        -- Safe non-zero divisor for Euclidean div/rem
        let dval := 1 + pickNat (seed * 13 + d) 31
        let op := if pickNat (seed + d) 2 == 0 then BinOp.div else BinOp.rem
        .binop .i32 op (randI32Expr d (seed * 17 + 3)) (.lit .i32 (BitVec.ofNat 128 dval))
      else if kind == 6 then
        let un := match pickNat (seed * 19 + d) 3 with | 0 => UnOp.neg | 1 => UnOp.bnot | _ => UnOp.lnot
        .unop .i32 un (randI32Expr d (seed * 23 + 4))
      else if kind == 7 then
        -- v128 lane expression lowered back to i32 via extract8 + cast
        let laneOp := match pickNat (seed * 29 + d) 6 with
          | 0 => LaneOp.satAdd8 | 1 => LaneOp.satSub8 | 2 => LaneOp.satUAdd8
          | 3 => LaneOp.satUSub8 | 4 => LaneOp.shl8 | _ => LaneOp.shrS8
        let v1 : CoreExpr := .laneE .splat8 (randI32Leaf (seed + 31)) (.lit .i32 0)
        let v2 : CoreExpr := if laneOp == .shl8 || laneOp == .shrS8 then
            .lit .i32 (BitVec.ofNat 128 (pickNat (seed + 37) 7))
          else .laneE .splat8 (randI32Leaf (seed + 41)) (.lit .i32 0)
        .castE .i32 (.laneE (.extract8 (pickNat (seed + 43) 16)) (.laneE laneOp v1 v2) (.lit .i32 0))
      else
        randI32Leaf (seed * 31 + d)

def randStmt : Nat → Nat → CoreStmt
  | 0, seed =>
      let dst := match pickNat seed 3 with | 0 => "a" | 1 => "b" | _ => "c"
      .assign dst (randI32Expr 1 (seed * 5 + 1))
  | d + 1, seed =>
      match pickNat (seed * 7 + d) 6 with
      | 0 =>
          let dst := match pickNat (seed + 1) 3 with | 0 => "a" | 1 => "b" | _ => "c"
          .assign dst (randI32Expr 2 (seed * 11 + d))
      | 1 =>
          .ifStmt (randI32Expr 1 (seed * 13 + 1))
            (randStmt d (seed * 17 + 2))
            (randStmt d (seed * 19 + 3))
      | 2 =>
          let scr := .binop .i32 .band (randI32Leaf (seed + 23)) (.lit .i32 3)
          .matchStmt scr
            (.cons 0 (randStmt d (seed * 29 + 1))
              (.cons 1 (randStmt d (seed * 31 + 2)) .nil))
            (randStmt d (seed * 37 + 3))
      | 3 =>
          -- Bounded random loop (0..5 iterations, guaranteed terminating)
          let lim := pickNat (seed * 41 + d) 6
          let dst := match pickNat (seed * 43 + 1) 3 with | 0 => "a" | 1 => "b" | _ => "c"
          .seq (.assign "i" (.lit .i32 0))
            (.whileStmt (.binop .i32 .lt (.var "i") (.lit .i32 (BitVec.ofNat 128 lim)))
              (.seq (.assign dst (randI32Expr 1 (seed * 43 + 7)))
                    (.assign "i" (.binop .i32 .add (.var "i") (.lit .i32 1)))))
      | 4 =>
          -- Ephemeral scratch write (must never leak to state)
          let off := 4 * pickNat (seed * 47 + d) 4
          .store ⟨.scratch, 0, 256, true⟩ (.lit .i32 (BitVec.ofNat 128 off)) .i32
            (randI32Expr 1 (seed * 53 + 1))
      | _ =>
          .seq (randStmt d (seed * 59 + 1)) (randStmt d (seed * 61 + 2))

/-- Constructive random well-typed, `renderableBool`-valid `CoreProg` generator.
    Guaranteed to produce diverse, non-default programs that round-trip through
    the hostile `Render.render` unparser (`lex → parse → desugar`). -/
def genRandomRenderableProg (seed : Nat) : CoreProg :=
  let slIn : SliceRef := ⟨.input, 0, 1024, false⟩
  let slSt : SliceRef := ⟨.state, 0, 1024, true⟩
  let slOut : SliceRef := ⟨.output, 0, 1024, true⟩
  let slScr : SliceRef := ⟨.scratch, 0, 256, true⟩
  let stOff := 4 * pickNat (seed * 3 + 1) 4
  let outOff := 4 * pickNat (seed * 5 + 2) 4
  let initA := .assign "a" (.loadE .input (.lit .i32 0) .i32)
  let initB := .assign "b" (.loadE .state (.lit .i32 0) .i32)
  let initC := .assign "c" (.lit .i32 (BitVec.ofNat 128 (1 + pickNat (seed * 7 + 3) 999)))
  let s1 := randStmt 1 (seed * 11 + 1)
  let s2 := randStmt 1 (seed * 13 + 2)
  let finExpr := .binop .i32 .add (.binop .i32 .bxor (.var "a") (.var "b")) (.var "c")
  let storeSt := .store slSt (.lit .i32 (BitVec.ofNat 128 stOff)) .i32 finExpr
  let storeOut := .store slOut (.lit .i32 (BitVec.ofNat 128 outOff)) .i32 (.var "a")
  let ret := .returnStmt finExpr
  let body :=
    .seq initA (.seq initB (.seq initC (.seq s1 (.seq s2 (.seq storeSt (.seq storeOut ret))))))
  let fn : CoreFn := {
    name := "step"
    kind := .step
    isComptime := false
    params := []
    locals := [("a", .i32), ("b", .i32), ("c", .i32), ("i", .i32), ("__call_void", .void)]
    slices := [slIn, slSt, slOut, slScr]
    retTy := .i32
    body := body
  }
  { fns := [fn], tableBytes := ofBytesList [] }

/-- Curated seed-parameterized `.Wrela` source generator covering EVERY
    grammar production, EVERY semantic edge bit, ALL 23 `v128` SIMD lane ops,
    ALL scalar/fixed-point types, `i64` sat/div/rem, `bake_lut4`, `@comptime`,
    `for`/`comptime_for`/`while`/`break`/`match`, `scratch`/`eval`/`table`
    isolation, PLUS genuinely diverse random `CoreProg`s rendered through the
    hostile `Render.render` unparser (40% of seeds, `seed % 20 ≥ 12`). -/
def dstCaseForSeed (seed : Nat) : ByteArray × String × Bool :=
  let k := seed % 20
  let a := 1 + pickNat (seed * 7 + 1) 120
  let b := 1 + pickNat (seed * 13 + 3) 120
  let c := pickNat (seed * 17 + 5) 250
  match k with
  | 0 =>
      -- 8-bit saturation min & max (`covSat8`, `covSat8Min`, `covSat8Max`)
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let x : i8 = (100 as i8) + ({a} as i8);\n" ++
        s!"  let y : i8 = (0 as i8) - (100 as i8) - ({b} as i8);\n" ++
        s!"  let z : i32 = (x as i32) + (y as i32) + input[0];\n" ++
        s!"  state[0] = z; output[0] = z; return z;\n}\n"
      (srcBytes src, "step", false)
  | 1 =>
      -- 16-bit saturation min & max (`covSat16`, `covSat16Min`, `covSat16Max`)
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let p : i16 = (25000 as i16) + (25000 as i16);\n" ++
        s!"  let n : i16 = (0 as i16) - (25000 as i16) - (25000 as i16);\n" ++
        s!"  let r : i32 = (p as i32) + (n as i32) + ({c});\n" ++
        s!"  state[0] = r; output[0] = r; return r;\n}\n"
      (srcBytes src, "step", false)
  | 2 =>
      -- Fixed-point Q8.8 (`fix16`), Q1.15 (`q15`), Q4.12 (`q12`) carries + mul (`covFixCarry`)
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let f1 : fix16 = (384 as fix16) + (384 as fix16);\n" ++
        s!"  let f2 : fix16 = f1 * (512 as fix16);\n" ++
        s!"  let q1 : q15 = (20000 as q15) + (20000 as q15);\n" ++
        s!"  let q2 : q12 = (3000 as q12) + (3000 as q12);\n" ++
        s!"  let r : i32 = (f2 as i32) + (q1 as i32) + (q2 as i32) + ({a});\n" ++
        s!"  state[0] = r; output[0] = r; return r;\n}\n"
      (srcBytes src, "step", false)
  | 3 =>
      -- Loops: 0-iter (`covLoop0`), 1-iter (`covLoop1`), >8-iter (`covLoopGt8`), `for`, `break`
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let s : i32 = 0;\n" ++
        s!"  let i : i32 = 0;\n" ++
        s!"  while (i < 0) \{ s = s + 1; }\n" ++
        s!"  while (i < 1) \{ s = s + ({a}); i = i + 1; }\n" ++
        s!"  for j in 0..12 \{ s = s + j; if (j == 11) \{ break; } else \{ s = s + 1; } }\n" ++
        s!"  state[0] = s; output[0] = s; return s;\n}\n"
      (srcBytes src, "step", false)
  | 4 =>
      -- `match` arm hit (`covMatch`) AND default (`covMatchDefault`) + `unop` (`-`, `~`, `!`)
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let m1 : i32 = 0;\n" ++
        s!"  let m2 : i32 = 0;\n" ++
        s!"  let t : i32 = {seed % 2};\n" ++
        s!"  match (t) \{ 0 -> m1 = {a}; 1 -> m1 = {b}; _ -> m1 = 99; }\n" ++
        s!"  match (7) \{ 0 -> m2 = 1; 1 -> m2 = 2; _ -> m2 = ~({c}); }\n" ++
        s!"  let r : i32 = m1 + m2 + (-{a}) + (!0);\n" ++
        s!"  state[0] = r; output[0] = r; return r;\n}\n"
      (srcBytes src, "step", false)
  | 5 =>
      -- `scratch` isolation (`covScratch`) + `@observe`
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  scratch[0] = {a + b};\n" ++
        s!"  let v : i32 = scratch[0] + input[0];\n" ++
        s!"  output[0] = v; state[0] = v; return v;\n}\n" ++
        s!"@observe fn obs() \{ output[0] = {c}; }\n"
      (srcBytes src, "step", false)
  | 6 =>
      -- `v128` signed & unsigned 8-bit & 16-bit saturating add/sub (8 lane ops + splat8/16 + extract8/16)
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let va : v128 = splat8({100 + (a % 25)});\n" ++
        s!"  let vb : v128 = splat8({100 + (b % 25)});\n" ++
        s!"  let r1 : i32 = (extract8(sadd8(va, vb), 0) as i32) + (extract8(ssub8(splat8(-100), vb), 0) as i32);\n" ++
        s!"  let r2 : i32 = (extract8(usadd8(splat8(200), splat8(100)), 0) as i32) + (extract8(ussub8(splat8(10), splat8(50)), 0) as i32);\n" ++
        s!"  let r3 : i32 = (extract16(sadd16(splat16(25000), splat16(25000)), 0) as i32) + (extract16(ssub16(splat16(-25000), splat16(25000)), 0) as i32);\n" ++
        s!"  let r4 : i32 = (extract16(usadd16(splat16(50000), splat16(30000)), 0) as i32) + (extract16(ussub16(splat16(100), splat16(500)), 0) as i32);\n" ++
        s!"  let r : i32 = r1 + r2 + r3 + r4;\n" ++
        s!"  state[0] = r; output[0] = r; return r;\n}\n"
      (srcBytes src, "step", false)
  | 7 =>
      -- Remaining 11 `v128` lane ops: swizzle, dot, popcnt, shl8, shr8, shl16, shr16, shrs8, shrs16, insert8, insert16
      -- Combined with case 6, ALL 23 `LaneOp` constructors execute directly on Wasmtime SIMD128!
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let v0 : v128 = insert8(splat8({a}), {(a + 37) % 120 + 1}, 1);\n" ++
        s!"  let idx : v128 = insert8(splat8(0), 1, 0);\n" ++
        s!"  let sw : i32 = extract8(swizzle(v0, idx), 0) as i32;\n" ++
        s!"  let dt : i32 = extract16(dot(splat16({a % 16}), splat16({b % 16})), 0) as i32;\n" ++
        s!"  let pc : i32 = extract8(popcnt(splat8({c})), 0) as i32;\n" ++
        s!"  let sh8 : i32 = (extract8(shl8(splat8({a % 32}), 2), 0) as i32) + (extract8(shr8(splat8({c}), 1), 0) as i32) + (extract8(shrs8(splat8(-{(a % 64) + 1}), 2), 0) as i32);\n" ++
        s!"  let sh16 : i32 = (extract16(shl16(splat16({a % 100}), 3), 0) as i32) + (extract16(shr16(splat16({c + 500}), 2), 0) as i32) + (extract16(shrs16(splat16(-{b + 300}), 3), 0) as i32);\n" ++
        s!"  let ins16 : i32 = extract16(insert16(splat16({a}), {b + 300}, 2), 2) as i32;\n" ++
        s!"  let r : i32 = sw + dt + pc + sh8 + sh16 + ins16;\n" ++
        s!"  state[0] = r; output[0] = r; return r;\n}\n"
      (srcBytes src, "step", false)
  | 8 =>
      -- `@comptime` + `comptime_for` + `bake_lut4` + `size_of`/`align_of` + `callStmt` + table load
      let src :=
        s!"@comptime @pure fn ct_k() -> i32 \{ return {a} + {b}; }\n" ++
        s!"@step fn helper() \{ output[4] = {c}; }\n" ++
        s!"@init fn init_tbl() \{ bake_lut4(0, {a % 16}, {b % 16}, {c % 16}, {(a + b) % 16}); }\n" ++
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let k : i32 = 0;\n" ++
        s!"  @comptime k = ct_k();\n" ++
        s!"  let acc : i32 = k + (size_of(i32) as i32) + (align_of(i64) as i32) + table[0];\n" ++
        s!"  comptime_for i in 0..4 \{ acc = acc + (i as i32); }\n" ++
        s!"  helper();\n" ++
        s!"  state[0] = acc; output[0] = acc; return acc;\n}\n"
      (srcBytes src, "step", false)
  | 9 =>
      -- Scalar Euclidean `div` / `rem` (i32) + comparisons + bitwise
      let d := 1 + (b % 15)
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let x : i32 = input[0] + {a * 7 + 5};\n" ++
        s!"  let q : i32 = x / {d};\n" ++
        s!"  let rem : i32 = x % {d};\n" ++
        s!"  let cmp : i32 = (x < {a * 7 + 5}) + (x <= {a * 7 + 5}) + (x == {a * 7 + 5}) + (x != {a * 7 + 5});\n" ++
        s!"  let bw : i32 = ((x & 255) | ({b} ^ 170)) + ((({a} & 15) << 3) >> 1);\n" ++
        s!"  let r : i32 = q + rem + cmp + bw;\n" ++
        s!"  state[0] = r; output[0] = r; return r;\n}\n"
      (srcBytes src, "step", false)
  | 10 =>
      -- `i64` saturating mul + Euclidean div/rem AND `i64` return type verification
      let src :=
        s!"@step fn step() -> i64 \{\n" ++
        s!"  let x : i64 = ({a + 100000} as i64) * ({b + 100000} as i64);\n" ++
        s!"  let y : i64 = x / ({1 + (c % 97)} as i64);\n" ++
        s!"  let z : i64 = x % ({1 + (c % 97)} as i64);\n" ++
        s!"  let r : i64 = y + z;\n" ++
        s!"  let lo : i32 = (r & (2147483647 as i64)) as i32;\n" ++
        s!"  state[0] = lo; output[0] = lo; return r;\n}\n"
      (srcBytes src, "step", false)
  | 11 =>
      -- Hostile multi-segment read/write (`input` + `state` feedback + `output` + `scratch`)
      let src :=
        s!"@step fn step() -> i32 \{\n" ++
        s!"  let prev : i32 = state[0];\n" ++
        s!"  let inp : i32 = input[0];\n" ++
        s!"  let nxt : i32 = (prev ^ inp) + {a};\n" ++
        s!"  scratch[0] = nxt - {b};\n" ++
        s!"  let outv : i32 = nxt + (scratch[0] & 63);\n" ++
        s!"  state[0] = nxt; output[0] = outv; return outv;\n}\n"
      (srcBytes src, "step", false)
  | _ =>
      -- Genuine random well-typed `CoreProg` rendered through hostile `Render.render`!
      let p := genRandomRenderableProg seed
      let rendered := render p seed
      (srcBytes rendered, "step", true)

/-! ## 3. Differential Oracle (Lean `evalStep` vs Physical-Silicon Wasmtime `wrela-exec`) -/

structure DiffFailure where
  seed : Nat
  fnName : String
  reason : String
  prog : Option CoreProg
  stateBytes : ByteArray
  inputBytes : ByteArray
  deriving Inhabited

/-- Coarse failure category used by the AST shrinker to prevent drifting to an
    unrelated error (e.g. audit failure vs stateHash mismatch). -/
def failureCategory (msg : String) : String :=
  if msg.startsWith "binary audit" then "binary_audit"
  else if msg.startsWith "decodeAuditWasm" then "decode_audit"
  else if msg.startsWith "wellFormedAudit" then "well_formed"
  else if msg.startsWith "immutable segment" then "immutable_segment"
  else if msg.startsWith "stateHash mismatch" then "state_hash"
  else if msg.startsWith "raw state bytes mismatch" then "state_bytes"
  else if msg.startsWith "raw output bytes mismatch" then "output_bytes"
  else if msg.startsWith "evalSeg hash mismatch" then "eval_seg"
  else if msg.startsWith "scratch hash mismatch" then "scratch_seg"
  else if msg.startsWith "return value mismatch" then "return_val"
  else if msg.startsWith "wrela-exec failed" then "wasm_exec_err"
  else "other"

/-- Expected Wasm wire `retTypeTag` matching `crates/wrela-host::ReturnVal::type_tag`
    (note `CompileDev` lowers `.void` functions to `i32` returning `0`). -/
def expectedRetTag (retTy : Ty) : UInt8 :=
  match tyToWTy retTy with
  | .i32 => 1
  | .i64 => 2
  | .v128 => 3

/-- Validate BOTH Wasm value type (`retTypeTag`) AND exact return value bits
    against `wasmValOfTy retTy v`. -/
def returnMatches (retTy : Ty) (v : Val) (retTypeTag : UInt8) (retBits : Nat) : Bool :=
  if retTypeTag != expectedRetTag retTy then false
  else
    match wasmValOfTy retTy v with
    | .i32 b => retBits == b.toNat
    | .i64 b => retBits == b.toNat
    | .v128 b => retBits == b.toNat

/-- Compile `prog'` with `compileFn` and differentially execute Lean `evalStep`
    vs physical-silicon Wasmtime (`wrela-exec`), checking ALL 6 segments
    (`state`, `output`, `evalSeg`, `scratch`, plus immutable `input`/`table`),
    `stateHash`, and typed return value. -/
def diffProgWithCompiler (w : ExecWorker)
    (compileFn : CoreProg → ByteArray) (auditRequired : Bool)
    (prog' : CoreProg) (fnName : String)
    (stateBytes inputBytes : ByteArray)
    (coreFuel : Nat) (wasmFuel : UInt64) : IO (Except String (Bool × CovMask × UInt64)) := do
  let wasmBytes := compileFn prog'
  if auditRequired then
    if !passesBinaryAudit wasmBytes then
      return .error "binary audit rejected compiled wasm"
    match decodeAuditWasm wasmBytes with
    | none => return .error "decodeAuditWasm rejected compiled wasm"
    | some mod =>
        if !wellFormedAudit mod then
          return .error "wellFormedAudit rejected compiled module"
  let initMem := memOfRawBytes stateBytes inputBytes prog'.tableBytes
  match evalStep prog' fnName initMem coreFuel with
  | none =>
      return .ok (false, 0, 0)
  | some (m2, cov, v) =>
      let f? := lookupFn prog' fnName
      let retTy := match f? with | some f => f.retTy | none => .void
      let sanName := sanitizeExportName fnName
      let resp ← w.call wasmBytes sanName stateBytes inputBytes wasmFuel
      if resp.status == 4 then
        return .error "immutable segment (input or table) mutated by wasm guest"
      if resp.status != 0 then
        return .error s!"wrela-exec failed with status={resp.status} fuel={resp.fuelUsed}"
      let expectedHash := (stateHash m2).toNat.toUInt64
      if resp.stateHash != expectedHash then
        return .error s!"stateHash mismatch: wasm=0x{Nat.toDigits 16 resp.stateHash.toNat |> String.ofList} lean=0x{Nat.toDigits 16 expectedHash.toNat |> String.ofList}"
      if resp.stateBytes != m2.state then
        return .error "raw state bytes mismatch (1024 B)"
      if resp.outputBytes != m2.output then
        return .error "raw output bytes mismatch (1024 B)"
      let expectedEvalHash := (stateHashBytes m2.evalSeg).toNat.toUInt64
      if resp.evalHash != expectedEvalHash then
        return .error s!"evalSeg hash mismatch: wasm=0x{Nat.toDigits 16 resp.evalHash.toNat |> String.ofList} lean=0x{Nat.toDigits 16 expectedEvalHash.toNat |> String.ofList}"
      let expectedScratchHash := (stateHashBytes m2.scratch).toNat.toUInt64
      if resp.scratchHash != expectedScratchHash then
        return .error s!"scratch hash mismatch: wasm=0x{Nat.toDigits 16 resp.scratchHash.toNat |> String.ofList} lean=0x{Nat.toDigits 16 expectedScratchHash.toNat |> String.ofList}"
      if !returnMatches retTy v resp.retTypeTag resp.returnBits then
        return .error s!"return value mismatch: wasmType={resp.retTypeTag} expectedType={expectedRetTag retTy} wasmRet={resp.returnBits}"
      return .ok (true, cov, resp.fuelUsed)

/-- Parse, elaborate, compile, and differentially test raw `.Wrela` source bytes. -/
def diffSource (w : ExecWorker) (src : ByteArray) (fnName : String)
    (stateBytes inputBytes : ByteArray)
    (compileFn : CoreProg → ByteArray := compileDevBytes)
    (auditRequired : Bool := true) :
    IO (Except (String × Option CoreProg) (Bool × BitVec 64 × CovMask × UInt64)) := do
  match lex src with
  | none => return .error ("lex failed", none)
  | some toks =>
      match parseWithCov toks with
      | none => return .error ("parse failed", none)
      | some (sp, gcov) =>
          match desugar sp with
          | none => return .error ("desugar failed", none)
          | some cp =>
              match elaborateComptime cp with
              | none => return .error ("elaborateComptime failed", none)
              | some (prog, tableBytes) =>
                  let prog' : CoreProg := { prog with tableBytes := tableBytes }
                  if !checkProg prog' || !(progSize prog' ≤ MemoryLayout.defaultMicro.maxAstNodes) ||
                      !listNoDup (prog'.fns.map (fun f => sanitizeExportName f.name)) ||
                      !prog'.fns.all (fun f => !(sanitizeExportName f.name == "memory")) then
                    return .ok (false, gcov, 0, 0)
                  match ← diffProgWithCompiler w compileFn auditRequired prog' fnName
                      stateBytes inputBytes 400 2000000 with
                  | .error msg => return .error (msg, some prog')
                  | .ok (executed, scov, fuel) => return .ok (executed, gcov, scov, fuel)

/-! ## 4. Failure-Category-Preserving AST Shrinking -/

mutual
def stmtCallsFn (target : String) : CoreStmt → Bool
  | .callStmt fn _ _ => fn == target
  | .assignComptime _ fn _ => fn == target
  | .seq a b => stmtCallsFn target a || stmtCallsFn target b
  | .ifStmt _ t e => stmtCallsFn target t || stmtCallsFn target e
  | .whileStmt _ b => stmtCallsFn target b
  | .matchStmt _ arms d => armCallsFn target arms || stmtCallsFn target d
  | .catchBreak b ob => stmtCallsFn target b || stmtCallsFn target ob
  | .comptimeFor _ _ _ b => stmtCallsFn target b
  | _ => false

def armCallsFn (target : String) : ArmList → Bool
  | .nil => false
  | .cons _ b rest => stmtCallsFn target b || armCallsFn target rest
end

/-- Generate single-step simplified `CoreStmt` candidates strictly smaller than `s`. -/
def shrinkStmtCandidates : CoreStmt → List CoreStmt
  | .skip => []
  | .seq a b =>
      [a, b, .skip] ++
      (shrinkStmtCandidates a).map (fun a' => .seq a' b) ++
      (shrinkStmtCandidates b).map (fun b' => .seq a b')
  | .ifStmt c t e =>
      [t, e, .skip] ++
      (shrinkStmtCandidates t).map (fun t' => .ifStmt c t' e) ++
      (shrinkStmtCandidates e).map (fun e' => .ifStmt c t e')
  | .whileStmt c b =>
      [.skip, b] ++ (shrinkStmtCandidates b).map (fun b' => .whileStmt c b')
  | .matchStmt _ _ d => [d, .skip]
  | .catchBreak b ob => [b, ob, .skip]
  | .assign _ _ | .store _ _ _ _ | .callStmt _ _ _ | .breakStmt => [.skip]
  | .returnStmt _ => []
  | .assignComptime _ _ _ | .comptimeFor _ _ _ _ | .bakeLut _ _ => [.skip]

/-- Generate single-step smaller `CoreProg` candidates preserving `checkProg`
    and never dropping functions still called by `fnName`. -/
def shrinkProgCandidates (prog : CoreProg) (fnName : String) : List CoreProg :=
  let dropUnusedFns : List CoreProg :=
    match lookupFn prog fnName with
    | none => []
    | some targetFn =>
        let kept := prog.fns.filter (fun g => g.name == fnName || stmtCallsFn g.name targetFn.body)
        if kept.length < prog.fns.length then [{ prog with fns := kept }] else []
  let bodyShrinks : List CoreProg :=
    prog.fns.flatMap (fun f =>
      if f.name == fnName then
        (shrinkStmtCandidates f.body).map (fun b' =>
          { prog with fns := prog.fns.map (fun g => if g.name == fnName then { g with body := b' } else g) })
      else [])
  (dropUnusedFns ++ bodyShrinks).filter (fun cand =>
    checkProg cand && decide (progSize cand < progSize prog) &&
    decide (progSize cand ≤ MemoryLayout.defaultMicro.maxAstNodes))

def findFirstFailing (w : ExecWorker) (compileFn : CoreProg → ByteArray) (auditRequired : Bool)
    (fnName : String) (stateBytes inputBytes : ByteArray) (expectedCat : String) :
    List CoreProg → IO (Option CoreProg)
  | [] => pure none
  | c :: rest => do
      match ← diffProgWithCompiler w compileFn auditRequired c fnName stateBytes inputBytes 400 2000000 with
      | .error msg =>
          if failureCategory msg == expectedCat then pure (some c)
          else findFirstFailing w compileFn auditRequired fnName stateBytes inputBytes expectedCat rest
      | .ok _ =>
          findFirstFailing w compileFn auditRequired fnName stateBytes inputBytes expectedCat rest

/-- Fuel-bounded greedy AST shrinker: reduces a failing `CoreProg` until no
    strictly smaller `checkProg`-valid candidate reproduces the same failure category. -/
def shrinkCounterexampleAux (w : ExecWorker) (compileFn : CoreProg → ByteArray) (auditRequired : Bool)
    (fnName : String) (stateBytes inputBytes : ByteArray) (expectedCat : String) :
    Nat → CoreProg → IO CoreProg
  | 0, cur => pure cur
  | fuel + 1, cur => do
      let cands := shrinkProgCandidates cur fnName
      match ← findFirstFailing w compileFn auditRequired fnName stateBytes inputBytes expectedCat cands with
      | none => pure cur
      | some smaller =>
          shrinkCounterexampleAux w compileFn auditRequired fnName stateBytes inputBytes expectedCat fuel smaller

def shrinkCounterexample (w : ExecWorker) (compileFn : CoreProg → ByteArray) (auditRequired : Bool)
    (prog : CoreProg) (fnName : String) (stateBytes inputBytes : ByteArray)
    (initialReason : String) : IO CoreProg :=
  shrinkCounterexampleAux w compileFn auditRequired fnName stateBytes inputBytes
    (failureCategory initialReason) 32 prog

/-! ## 5. 25-Mutant Compiler Sabotage Suite -/

structure SabotageMutant where
  id : String
  description : String
  compile : CoreProg → ByteArray
  auditRequired : Bool := true

def mapModuleInstrs (f : AuditInstr → AuditInstr) (mod : AuditModule) : AuditModule :=
  { mod with funcBodies := mod.funcBodies.map (fun body => body.map f) }

mutual
def mapCoreExpr (f : CoreExpr → CoreExpr) : CoreExpr → CoreExpr
  | .binop ty op a b => f (.binop ty op (mapCoreExpr f a) (mapCoreExpr f b))
  | .unop ty op a => f (.unop ty op (mapCoreExpr f a))
  | .loadE seg idx ty => f (.loadE seg (mapCoreExpr f idx) ty)
  | .laneE op a b => f (.laneE op (mapCoreExpr f a) (mapCoreExpr f b))
  | .castE ty a => f (.castE ty (mapCoreExpr f a))
  | .enumMk ty tag p => f (.enumMk ty tag (mapCoreExpr f p))
  | .structMk ty fs => f (.structMk ty (mapCoreExprList f fs))
  | e => f e

def mapCoreExprList (f : CoreExpr → CoreExpr) : ExprList → ExprList
  | .nil => .nil
  | .cons e rest => .cons (mapCoreExpr f e) (mapCoreExprList f rest)
end

mutual
def mapCoreStmt (fe : CoreExpr → CoreExpr) (fs : CoreStmt → CoreStmt) : CoreStmt → CoreStmt
  | .seq a b => fs (.seq (mapCoreStmt fe fs a) (mapCoreStmt fe fs b))
  | .assign nm e => fs (.assign nm (mapCoreExpr fe e))
  | .store sl idx ty e => fs (.store sl (mapCoreExpr fe idx) ty (mapCoreExpr fe e))
  | .callStmt fn args res => fs (.callStmt fn (mapCoreExprList fe args) res)
  | .ifStmt c t e => fs (.ifStmt (mapCoreExpr fe c) (mapCoreStmt fe fs t) (mapCoreStmt fe fs e))
  | .whileStmt c b => fs (.whileStmt (mapCoreExpr fe c) (mapCoreStmt fe fs b))
  | .matchStmt sc arms d => fs (.matchStmt (mapCoreExpr fe sc) (mapCoreArms fe fs arms) (mapCoreStmt fe fs d))
  | .catchBreak b ob => fs (.catchBreak (mapCoreStmt fe fs b) (mapCoreStmt fe fs ob))
  | .returnStmt e => fs (.returnStmt (mapCoreExpr fe e))
  | s => fs s

def mapCoreArms (fe : CoreExpr → CoreExpr) (fs : CoreStmt → CoreStmt) : ArmList → ArmList
  | .nil => .nil
  | .cons tag b rest => .cons tag (mapCoreStmt fe fs b) (mapCoreArms fe fs rest)
end

def mapProgAST (fe : CoreExpr → CoreExpr) (fs : CoreStmt → CoreStmt) (p : CoreProg) : CoreProg :=
  { p with fns := p.fns.map (fun fn => { fn with body := mapCoreStmt fe fs fn.body }) }

/-- Raw Wasm module containing a forbidden `f32.const 0.0` opcode (`0x43`) to
    test that `passesBinaryAudit` catches non-audited / floating-point codegen. -/
def forbiddenFloatWasm : ByteArray :=
  ofBytesList [
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    0x01, 0x05, 0x01, 0x60, 0x00, 0x01, 0x7f,
    0x03, 0x02, 0x01, 0x00,
    0x05, 0x04, 0x01, 0x01, 0x01, 0x01,
    0x07, 0x11, 0x02,
      0x06, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 0x02, 0x00,
      0x04, 0x73, 0x74, 0x65, 0x70, 0x00, 0x00,
    0x0a, 0x0c, 0x01, 0x0a, 0x00,
      0x43, 0x00, 0x00, 0x00, 0x00, -- f32.const 0.0 (FORBIDDEN!)
      0x1a,                         -- drop
      0x41, 0x00,                   -- i32.const 0
      0x0b
  ]

/-- The 25-mutant compiler sabotage suite (exact count: 25). -/
def sabotageMutants : List SabotageMutant := [
  { id := "m01_sat8_add_wrap"
    description := "Replace v128 i8x16.add_sat_s with wrapping i8x16.add"
    compile := fun p => encodeWasm (mapModuleInstrs (fun i => match i with | .v128AddSat8s => .v128Add8 | x => x) (compileDev p)) },
  { id := "m02_sat8_sub_wrap"
    description := "Replace v128 i8x16.sub_sat_s with wrapping i8x16.sub"
    compile := fun p => encodeWasm (mapModuleInstrs (fun i => match i with | .v128SubSat8s => .v128Sub8 | x => x) (compileDev p)) },
  { id := "m03_sat16_add_wrap"
    description := "Replace v128 i16x8.add_sat_s with wrapping i16x8.add"
    compile := fun p => encodeWasm (mapModuleInstrs (fun i => match i with | .v128AddSat16s => .v128Add16 | x => x) (compileDev p)) },
  { id := "m04_sat16_sub_wrap"
    description := "Replace v128 i16x8.sub_sat_s with wrapping i16x8.sub"
    compile := fun p => encodeWasm (mapModuleInstrs (fun i => match i with | .v128SubSat16s => .v128Sub16 | x => x) (compileDev p)) },
  { id := "m05_sat8_uadd_swap"
    description := "Swap v128 unsigned i8x16.add_sat_u with signed i8x16.add_sat_s"
    compile := fun p => encodeWasm (mapModuleInstrs (fun i => match i with | .v128AddSat8u => .v128AddSat8s | x => x) (compileDev p)) },
  { id := "m06_sat16_usub_swap"
    description := "Swap v128 unsigned i16x8.sub_sat_u with signed i16x8.sub_sat_s"
    compile := fun p => encodeWasm (mapModuleInstrs (fun i => match i with | .v128SubSat16u => .v128SubSat16s | x => x) (compileDev p)) },
  { id := "m07_scratch_leak_to_state"
    description := "1-byte scratch leak: redirect scratch store offset (7424) into state (0)"
    compile := fun p => encodeWasm (mapModuleInstrs (fun i => match i with
      | .i32Store a o => if o == 7424 then .i32Store a 0 else .i32Store a o
      | .i32Store8 a o => if o == 7424 then .i32Store8 a 0 else .i32Store8 a o
      | x => x) (compileDev p)) },
  { id := "m08_output_offset_plus1"
    description := "Off-by-one output segment store offset (6144 -> 6145)"
    compile := fun p => encodeWasm (mapModuleInstrs (fun i => match i with
      | .i32Store a o => if o == 6144 then .i32Store a 6145 else .i32Store a o
      | .i32Store8 a o => if o == 6144 then .i32Store8 a 6145 else .i32Store8 a o
      | x => x) (compileDev p)) },
  { id := "m09_input_offset_plus1"
    description := "Off-by-one input segment load offset (1024 -> 1025)"
    compile := fun p => encodeWasm (mapModuleInstrs (fun i => match i with
      | .i32Load a o => if o == 1024 then .i32Load a 1025 else .i32Load a o
      | .i32Load8u a o => if o == 1024 then .i32Load8u a 1025 else .i32Load8u a o
      | x => x) (compileDev p)) },
  { id := "m10_state_offset_plus1"
    description := "Off-by-one state store offset (+1)"
    compile := fun p => compileDevBytes (mapProgAST id (fun s => match s with
      | .store sl idx ty e => if sl.seg == .state then .store { sl with off := sl.off + 1 } idx ty e else .store sl idx ty e
      | x => x) p) },
  { id := "m11_table_corrupt_byte"
    description := "Corrupt byte 0 of baked table active data segment"
    compile := fun p =>
      let mod := compileDev p
      let segs' := mod.dataSegs.map (fun (off, bs) =>
        match bs with
        | b0 :: rest => (off, (b0 ^^^ 1) :: rest)
        | [] => (off, []))
      encodeWasm { mod with dataSegs := segs' } },
  { id := "m12_loop_drop_body"
    description := "Off-by-one / dropped while-loop body"
    compile := fun p => compileDevBytes (mapProgAST id (fun s => match s with | .whileStmt c _ => .whileStmt c .breakStmt | x => x) p) },
  { id := "m13_if_invert_branch"
    description := "Invert if-statement branches (swap then/else)"
    compile := fun p => compileDevBytes (mapProgAST id (fun s => match s with | .ifStmt c t e => .ifStmt c e t | x => x) p) },
  { id := "m14_match_drop_first_arm"
    description := "Drop first match arm so scrutinee falls through to default"
    compile := fun p => compileDevBytes (mapProgAST id (fun s => match s with | .matchStmt sc (.cons _ _ rest) d => .matchStmt sc rest d | x => x) p) },
  { id := "m15_scalar_add_to_sub"
    description := "Miscompile i32 add as i32 sub"
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .binop .i32 .add a b => .binop .i32 .sub a b | x => x) id p) },
  { id := "m16_scalar_sub_to_add"
    description := "Miscompile i32 sub as i32 add"
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .binop .i32 .sub a b => .binop .i32 .add a b | x => x) id p) },
  { id := "m17_fix16_mul_perturb"
    description := "Perturb fix16 Q8.8 multiply result by +1 ULP"
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .binop .fix16 .mul a b => .binop .fix16 .add (.binop .fix16 .mul a b) (.lit .fix16 1) | x => x) id p) },
  { id := "m18_scalar_div_to_rem"
    description := "Swap Euclidean div with rem"
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .binop ty .div a b => .binop ty .rem a b | x => x) id p) },
  { id := "m19_scalar_lt_to_le"
    description := "Replace strict < comparison with <="
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .binop ty .lt a b => .binop ty .le a b | x => x) id p) },
  { id := "m20_scalar_eq_to_ne"
    description := "Replace == comparison with !="
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .binop ty .eq a b => .binop ty .ne a b | x => x) id p) },
  { id := "m21_band_to_bor"
    description := "Replace bitwise & with bitwise |"
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .binop ty .band a b => .binop ty .bor a b | x => x) id p) },
  { id := "m22_shl_amount_plus1"
    description := "Shift left by (b + 1) instead of b"
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .binop .i32 .shl a b => .binop .i32 .shl a (.binop .i32 .add b (.lit .i32 1)) | x => x) id p) },
  { id := "m23_i8_clamp_drop"
    description := "Drop i8 saturation clamp on i8 add (wrap mod 256)"
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .binop .i8 .add a b => .castE .i8 (.binop .i32 .add (.castE .i32 a) (.castE .i32 b)) | x => x) id p) },
  { id := "m24_v128_swizzle_drop"
    description := "Drop v128 i8x16.swizzle (return first operand unchanged)"
    compile := fun p => compileDevBytes (mapProgAST (fun e => match e with | .laneE .swizzle a _ => a | x => x) id p) },
  { id := "m25_audit_disable_f32_inject"
    description := "Inject forbidden f32.const opcode (must be killed by passesBinaryAudit)"
    compile := fun _ => forbiddenFloatWasm }
]

theorem sabotageMutants_count : sabotageMutants.length = 25 := rfl

/-! ## 6. Multi-Core Persistent Worker Loop & Strict CLI Entrypoint -/

structure WorkerResult where
  tested : Nat
  executed : Nat
  coreSkipped : Nat
  randomRenderableExecuted : Nat
  distinctRandomHashes : List UInt64
  mutatedRejected : Nat
  grammarMask : BitVec 64
  semanticMask : BitVec 64
  totalFuel : UInt64
  failure : Option (DiffFailure × Option CoreProg)

def insertDistinctBounded (xs : List UInt64) (h : UInt64) (cap : Nat := 256) : List UInt64 :=
  if xs.length ≥ cap || xs.contains h then xs else h :: xs

/-- Run a worker over `[seedStart, seedStart + count)` using one persistent
    `wrela-exec` process (guaranteed reaped via `withExecWorker`). -/
def runWorkerSeeds (execPath : String) (seedStart count : Nat) : IO WorkerResult :=
  withExecWorker execPath fun w => do
    let mut tested : Nat := 0
    let mut executed : Nat := 0
    let mut skipped : Nat := 0
    let mut randomExec : Nat := 0
    let mut distinctHashes : List UInt64 := []
    let mut mutatedRejected : Nat := 0
    let mut gMask : BitVec 64 := 0
    let mut sMask : BitVec 64 := 0
    let mut totalFuel : UInt64 := 0
    let mut firstFail : Option (DiffFailure × Option CoreProg) := none

    for offset in [0:count] do
      if firstFail.isNone then
        let seed := seedStart + offset
        let (src, fnName, isRandom) := dstCaseForSeed seed
        let stBs := dstBuf1024 (seed * 31 + 11)
        let inBs := dstBuf1024 (seed * 37 + 19)
        match ← diffSource w src fnName stBs inBs with
        | .ok (didExec, gc, sc, fuel) =>
            tested := tested + 1
            if didExec then
              executed := executed + 1
              if isRandom then
                randomExec := randomExec + 1
                -- Hash canonical (seed=0) rendering of the generated AST so formatting variation cannot spoof distinctness.
                let canonHash := (stateHashBytes (srcBytes (render (genRandomRenderableProg seed) 0))).toNat.toUInt64
                distinctHashes := insertDistinctBounded distinctHashes canonHash
            else
              skipped := skipped + 1
            gMask := gMask ||| gc
            sMask := sMask ||| sc
            totalFuel := totalFuel + fuel
        | .error (reason, prog?) =>
            let shrunk? ← match prog? with
              | some p => some <$> shrinkCounterexample w compileDevBytes true p fnName stBs inBs reason
              | none => pure none
            firstFail := some ({
              seed := seed
              fnName := fnName
              reason := reason
              prog := prog?
              stateBytes := stBs
              inputBytes := inBs
            }, shrunk?)
        -- Hostile mutated invalid byte-string check (every 5th seed)
        if firstFail.isNone && offset % 5 == 0 then
          let pos := pickNat (seed * 41 + 3) (if src.size == 0 then 1 else src.size)
          let bad := mutateByte src pos 0xff
          match compileSourceToWasm bad with
          | none => mutatedRejected := mutatedRejected + 1
          | some wb =>
              if !passesBinaryAudit wb then
                firstFail := some ({
                  seed := seed
                  fnName := fnName
                  reason := "mutated source produced wasm failing passesBinaryAudit"
                  prog := none
                  stateBytes := stBs
                  inputBytes := inBs
                }, none)
    pure {
      tested := tested
      executed := executed
      coreSkipped := skipped
      randomRenderableExecuted := randomExec
      distinctRandomHashes := distinctHashes
      mutatedRejected := mutatedRejected
      grammarMask := gMask
      semanticMask := sMask
      totalFuel := totalFuel
      failure := firstFail
    }

/-- Check whether one sabotage mutant is killed within `seedBudget` seeds. -/
def testSabotageMutant (w : ExecWorker) (m : SabotageMutant) (seedBudget : Nat) :
    IO (Bool × Nat × String) := do
  for s in [0:seedBudget] do
    let (src, fnName, _) := dstCaseForSeed s
    let stBs := dstBuf1024 (s * 31 + 11)
    let inBs := dstBuf1024 (s * 37 + 19)
    match ← diffSource w src fnName stBs inBs m.compile m.auditRequired with
    | .error (reason, _) =>
        return (true, s, reason)
    | .ok _ => pure ()
  return (false, seedBudget, "SURVIVED")

/-- Run the full 25-mutant sabotage suite across parallel persistent workers. -/
def runSabotageSuite (execPath : String) (numWorkers seedBudget : Nat) :
    IO (Nat × List (String × Bool × Nat × String)) := do
  let nWorkers := if numWorkers == 0 then 1 else min numWorkers sabotageMutants.length
  let indexed := sabotageMutants.zip (List.range sabotageMutants.length)
  let mut tasks : List (Task (Except IO.Error (List (String × Bool × Nat × String)))) := []
  for wid in [0:nWorkers] do
    let slice := indexed.filter (fun (_, idx) => idx % nWorkers == wid) |>.map Prod.fst
    let t ← IO.asTask (prio := .dedicated) do
      withExecWorker execPath fun w => do
        let mut out : List (String × Bool × Nat × String) := []
        for m in slice do
          let (killed, seedHit, reason) ← testSabotageMutant w m seedBudget
          out := out ++ [(m.id, killed, seedHit, reason)]
        pure out
    tasks := tasks ++ [t]
  let mut results : List (String × Bool × Nat × String) := []
  for t in tasks do
    match ← IO.wait t with
    | .ok xs => results := results ++ xs
    | .error e => throw e
  let killedCount := (results.filter (fun r => r.2.1)).length
  pure (killedCount, results)

/-- Verify banned manual tuning hints are rejected at parse time in DST. -/
def checkBannedHints : Bool :=
  compileSourceToWasm srcBadUnroll == none &&
  compileSourceToWasm srcBadSlice == none &&
  compileSourceToWasm srcBadBitslice == none &&
  compileSourceToWasm srcBadIncremental == none &&
  compileSourceToWasm srcBadFuseTicks == none

/-- Self-test AST shrinking on a deliberately sabotaged multi-statement program,
    verifying BOTH strict size reduction AND continued failure reproduction with
    the exact same failure category. -/
def selfTestShrink (execPath : String) : IO (Bool × Nat × Nat × String) := do
  let src := srcBytes (
    "@step fn step() -> i32 {\n" ++
    "  let a : i32 = 1;\n" ++
    "  let b : i32 = 2;\n" ++
    "  let c : i32 = 3;\n" ++
    "  let d : i32 = a + b + c + 10;\n" ++
    "  scratch[0] = a;\n" ++
    "  state[0] = d;\n" ++
    "  output[0] = d;\n" ++
    "  return d;\n}\n")
  match oraclePipeline src with
  | none => pure (false, 0, 0, "pipeline failed")
  | some (p, tb) =>
      let prog' : CoreProg := { p with tableBytes := tb }
      let origSz := progSize prog'
      let badCompile := (sabotageMutants.find? (fun m => m.id == "m15_scalar_add_to_sub")).getD
        { id := "", description := "", compile := compileDevBytes }
      withExecWorker execPath fun w => do
        match ← diffProgWithCompiler w badCompile.compile true prog' "step"
            (zeroBytes 1024) (zeroBytes 1024) 400 2000000 with
        | .ok _ => pure (false, origSz, origSz, "initial program did not fail")
        | .error initReason =>
            let shrunk ← shrinkCounterexample w badCompile.compile true prog' "step"
              (zeroBytes 1024) (zeroBytes 1024) initReason
            let shrunkSz := progSize shrunk
            match ← diffProgWithCompiler w badCompile.compile true shrunk "step"
                (zeroBytes 1024) (zeroBytes 1024) 400 2000000 with
            | .ok _ => pure (false, origSz, shrunkSz, "shrunk program no longer fails")
            | .error shrunkReason =>
                let sameCat := failureCategory shrunkReason == failureCategory initReason
                pure (shrunkSz < origSz && sameCat, origSz, shrunkSz, shrunkReason)

structure CliOpts where
  execPath : String := "../target/release/wrela-exec"
  seeds : Nat := 200
  workers : Nat := 4
  seedStart : Nat := 0
  sabotageBudget : Nat := 40
  runSabotage : Bool := true
  runShrinkTest : Bool := true

def parseNatArg (flag val : String) : Except String Nat :=
  match val.toNat? with
  | some n => .ok n
  | none => .error s!"invalid numeric value for {flag}: {val}"

def parseArgs : List String → CliOpts → Except String CliOpts
  | [], opts => .ok opts
  | "--exec" :: p :: rest, opts => parseArgs rest { opts with execPath := p }
  | ["--exec"], _ => .error "missing value for --exec"
  | "--seeds" :: n :: rest, opts => do
      let v ← parseNatArg "--seeds" n
      parseArgs rest { opts with seeds := v }
  | ["--seeds"], _ => .error "missing value for --seeds"
  | "--workers" :: n :: rest, opts => do
      let v ← parseNatArg "--workers" n
      parseArgs rest { opts with workers := v }
  | ["--workers"], _ => .error "missing value for --workers"
  | "--seed-start" :: n :: rest, opts => do
      let v ← parseNatArg "--seed-start" n
      parseArgs rest { opts with seedStart := v }
  | ["--seed-start"], _ => .error "missing value for --seed-start"
  | "--sabotage-budget" :: n :: rest, opts => do
      let v ← parseNatArg "--sabotage-budget" n
      parseArgs rest { opts with sabotageBudget := v }
  | ["--sabotage-budget"], _ => .error "missing value for --sabotage-budget"
  | "--no-sabotage" :: rest, opts => parseArgs rest { opts with runSabotage := false }
  | "--no-shrink-test" :: rest, opts => parseArgs rest { opts with runShrinkTest := false }
  | bad :: _, _ => .error s!"unknown argument: {bad}"

end WrelaSpec.Dst

open WrelaSpec WrelaSpec.Dst in
def main (args : List String) : IO UInt32 := do
  let opts ← match parseArgs args {} with
    | .ok o => pure o
    | .error msg =>
        IO.eprintln s!"USAGE ERROR: {msg}"
        IO.eprintln "usage: wrela-dst [--exec PATH] [--seeds N] [--workers N] [--seed-start N] [--sabotage-budget N] [--no-sabotage] [--no-shrink-test]"
        return 2
  let nWorkers := if opts.workers == 0 then 1 else opts.workers
  if !checkBannedHints then
    IO.eprintln "FAIL: surface syntax lock failed to reject banned tuning hints"
    return 1

  -- 1. Multi-core differential testing against physical-silicon Wasmtime (`wrela-exec`)
  let baseCount := opts.seeds / nWorkers
  let remCount := opts.seeds % nWorkers
  let mut tasks : List (Task (Except IO.Error WorkerResult)) := []
  let mut cursor := opts.seedStart
  for wid in [0:nWorkers] do
    let cnt := baseCount + (if wid < remCount then 1 else 0)
    let start := cursor
    cursor := cursor + cnt
    let t ← IO.asTask (prio := .dedicated) (runWorkerSeeds opts.execPath start cnt)
    tasks := tasks ++ [t]

  let mut totalTested : Nat := 0
  let mut totalExecuted : Nat := 0
  let mut totalSkipped : Nat := 0
  let mut totalRandomExec : Nat := 0
  let mut allRandomHashes : List UInt64 := []
  let mut totalMutRej : Nat := 0
  let mut gMask : BitVec 64 := 0
  let mut sMask : BitVec 64 := 0
  let mut totalFuel : UInt64 := 0
  let mut anyFail : Option (DiffFailure × Option CoreProg) := none

  for t in tasks do
    match ← IO.wait t with
    | .error e =>
        IO.eprintln s!"FAIL: worker error: {e}"
        return 1
    | .ok wr =>
        totalTested := totalTested + wr.tested
        totalExecuted := totalExecuted + wr.executed
        totalSkipped := totalSkipped + wr.coreSkipped
        totalRandomExec := totalRandomExec + wr.randomRenderableExecuted
        for h in wr.distinctRandomHashes do
          allRandomHashes := insertDistinctBounded allRandomHashes h 512
        totalMutRej := totalMutRej + wr.mutatedRejected
        gMask := gMask ||| wr.grammarMask
        sMask := sMask ||| wr.semanticMask
        totalFuel := totalFuel + wr.totalFuel
        if anyFail.isNone && wr.failure.isSome then
          anyFail := wr.failure

  match anyFail with
  | some (f, shrunk?) =>
      let shrunkMsg := match shrunk? with
        | some sp => s!"shrunk progSize={progSize sp}"
        | none => "no shrunk prog"
      IO.eprintln s!"FAIL: seed={f.seed} fn={f.fnName} reason={f.reason} ({shrunkMsg})"
      return 1
  | none => pure ()

  -- 2. Enforce mandatory non-vacuity, semantic, and grammar CovMask gates
  let missingSem := requiredSemanticMask &&& ~~~sMask
  let missingGram := requiredGrammarMask &&& ~~~gMask
  let distinctRand := allRandomHashes.length
  IO.println s!"DST differential: seeds={opts.seeds} tested={totalTested} executed={totalExecuted} skipped={totalSkipped} random_rendered={totalRandomExec} distinct_random={distinctRand} mutated_rejected={totalMutRej} workers={nWorkers} total_wasm_fuel={totalFuel}"
  IO.println s!"DST coverage: semantic=0x{String.ofList (Nat.toDigits 16 sMask.toNat)}/0x1fff grammar=0x{String.ofList (Nat.toDigits 16 gMask.toNat)}/0x7fffff"
  if totalExecuted == 0 then
    IO.eprintln "FAIL: zero differential cases actually executed in Wasmtime"
    return 1
  let minDistinct := min 8 totalRandomExec
  if opts.seeds ≥ 20 && (totalRandomExec == 0 || distinctRand < minDistinct) then
    IO.eprintln s!"FAIL: random renderable generator vacuity gate failed (executed={totalRandomExec}, distinct={distinctRand}, required>={minDistinct})"
    return 1
  if missingSem != 0 then
    IO.eprintln s!"FAIL: missing semantic CovMask bits: 0x{String.ofList (Nat.toDigits 16 missingSem.toNat)}"
    return 1
  if missingGram != 0 then
    IO.eprintln s!"FAIL: missing grammar CovMask bits: 0x{String.ofList (Nat.toDigits 16 missingGram.toNat)}"
    return 1

  -- 3. Self-test AST shrinking
  let shrinkStatus ← if opts.runShrinkTest then do
    let (ok, origSz, shrunkSz, reason) ← selfTestShrink opts.execPath
    IO.println s!"DST shrink self-test: ok={ok} orig_size={origSz} -> shrunk_size={shrunkSz} (reproduced: {reason})"
    if !ok then
      IO.eprintln "FAIL: AST shrink self-test failed to shrink counterexample while preserving failure"
      return 1
    pure "shrink=PASS"
  else
    pure "shrink=SKIPPED"

  -- 4. 25-mutant compiler sabotage suite
  let sabotageStatus ← if opts.runSabotage then do
    let (killed, details) ← runSabotageSuite opts.execPath nWorkers opts.sabotageBudget
    IO.println s!"DST sabotage suite: killed={killed}/{sabotageMutants.length} (budget={opts.sabotageBudget} seeds/mutant)"
    for (mid, ok, hit, reason) in details do
      if !ok then
        IO.eprintln s!"  SURVIVED: {mid} ({reason})"
      else
        IO.println s!"  KILLED  : {mid} at seed={hit} ({reason})"
    if killed != sabotageMutants.length then
      IO.eprintln s!"FAIL: sabotage suite killed {killed}/{sabotageMutants.length} mutants (100% required)"
      return 1
    pure s!"sabotage={killed}/{sabotageMutants.length}"
  else
    pure "sabotage=SKIPPED"

  IO.println s!"DST PASS: differential=PASS covMask=PASS {shrinkStatus} {sabotageStatus}"
  return 0
