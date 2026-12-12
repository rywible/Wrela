/-
  WrelaSpec.Cli — the native `wrela-oracle` executable.

  Subcommands (line-delimited JSON output):
  * `gen --seed N --count K --depth D` (depth ≤ 10000):
    verified generated programs (rendered source,
    `coreCode` = `pairN depth seed`, the Gödel code of
    the seed from which `genRenderableCoreProg depth seed`
    reconstructs the program (the renderable fragment, so
    the emitted source parses back), hex state/input
    buffers)
    for K seeds starting at N. (`encProg` itself is not
    used here: its `pairN` recursion is infeasibly deep
    on decoded programs with large literal fields.)
  * `eval --source F --state S --input I`: the pipeline
    lex → parseWithCov → desugar → elaborateComptime →
    evalStep on the first function; reports the FNV-1a
    `stateHash` (from `Memory`), output-segment bytes,
    and both coverage masks.
  * `parse-check --source F`: the formal rejection oracle
    (accept iff the whole front pipeline succeeds).
  * `verify --source F --wasm M --fn NAME`: audit-decode
    the module, check exact table-byte equality, then
    either recognize a kernel with a kernel-checked
    equivalence proof in `Validate` (mode `proof`), or
    run a 32-case differential suite of core vs Wasm
    execution (mode `differential`, testing only — not a
    proof except on the recognized kernels).
  * `worker`: persistent stdin/stdout loop, one command
    per line (`gen`/`eval`/`parse-check`/`verify` with
    hex-encoded byte arguments, `quit` to exit).

  Exit codes: 0 success, 1 pipeline/audit/verify failure,
  2 usage error.
-/
import WrelaSpec.Validate
import WrelaSpec.Render

namespace WrelaSpec

/-! ## Pure helpers (hex codec, JSON, arguments) -/

/-- Hex digit for a nibble value. -/
def hexDigit (n : Nat) : Char :=
  match n with
  | 0 => '0'
  | 1 => '1'
  | 2 => '2'
  | 3 => '3'
  | 4 => '4'
  | 5 => '5'
  | 6 => '6'
  | 7 => '7'
  | 8 => '8'
  | 9 => '9'
  | 10 => 'a'
  | 11 => 'b'
  | 12 => 'c'
  | 13 => 'd'
  | 14 => 'e'
  | 15 => 'f'
  | _ => '0'

/-- Hex value of a character, if it is a hex digit. -/
def hexDigitVal (c : Char) : Option Nat :=
  if 48 ≤ c.toNat ∧ c.toNat < 58 then some (c.toNat - 48)
  else if 97 ≤ c.toNat ∧ c.toNat < 103 then some (c.toNat - 87)
  else if 65 ≤ c.toNat ∧ c.toNat < 71 then some (c.toNat - 55)
  else none

theorem hexDigitVal_hexDigit (k : Nat) (hk : k < 16) :
    hexDigitVal (hexDigit k) = some k := by
  have hk16 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 ∨ k = 6 ∨
      k = 7 ∨ k = 8 ∨ k = 9 ∨ k = 10 ∨ k = 11 ∨ k = 12 ∨ k = 13 ∨
      k = 14 ∨ k = 15 := by omega
  rcases hk16 with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl |
    rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> decide

/-- Hex-encode bytes (lowercase, two digits per byte). -/
def hexEncode (bs : List UInt8) : String :=
  String.ofList (bs.flatMap
    (fun b => [hexDigit (b.toNat / 16), hexDigit (b.toNat % 16)]))

/-- Fuel-bounded hex decoder over character pairs. -/
def hexDecodePairs : Nat → List Char → Option (List UInt8)
  | _, [] => some []
  | 0, _ :: _ => none
  | fuel + 1, c1 :: c2 :: rest =>
      match hexDigitVal c1, hexDigitVal c2, hexDecodePairs fuel rest with
      | some hi, some lo, some bs =>
          some (UInt8.ofNat (hi * 16 + lo) :: bs)
      | _, _, _ => none
  | _, [_] => none

/-- Hex-decode a string. -/
def hexDecode (s : String) : Option (List UInt8) :=
  hexDecodePairs s.toList.length s.toList

theorem hexDecodePairs_flatMap : ∀ (fuel : Nat) (bs : List UInt8),
    bs.length ≤ fuel →
    hexDecodePairs fuel
        (bs.flatMap (fun b => [hexDigit (b.toNat / 16),
          hexDigit (b.toNat % 16)])) =
      some bs := by
  intro fuel
  induction fuel with
  | zero =>
      intro bs hlen
      cases bs with
      | nil => rfl
      | cons b bs =>
          simp at hlen
  | succ fuel ih =>
      intro bs hlen
      cases bs with
      | nil => rfl
      | cons b bs =>
          have hlen' : bs.length ≤ fuel := by
            simp only [List.length_cons] at hlen
            omega
          have h1 : (b.toNat / 16) < 16 := by
            have hb := UInt8.toNat_lt b
            omega
          have h2 : (b.toNat % 16) < 16 := by
            have hb := UInt8.toNat_lt b
            omega
          simp only [List.flatMap_cons, List.append_assoc]
          show hexDecodePairs (fuel + 1)
              (hexDigit (b.toNat / 16) :: hexDigit (b.toNat % 16) ::
                bs.flatMap (fun b => [hexDigit (b.toNat / 16),
                  hexDigit (b.toNat % 16)])) = _
          unfold hexDecodePairs
          rw [hexDigitVal_hexDigit _ h1, hexDigitVal_hexDigit _ h2,
            ih bs hlen']
          show some (UInt8.ofNat ((b.toNat / 16) * 16 + b.toNat % 16) ::
            bs) = some (b :: bs)
          have hbyte : UInt8.ofNat ((b.toNat / 16) * 16 + b.toNat % 16) =
              b := by
            have hdm : (b.toNat / 16) * 16 + b.toNat % 16 = b.toNat := by
              rw [Nat.mul_comm]
              exact Nat.div_add_mod _ _
            rw [hdm]
            exact UInt8.ofNat_toNat
          rw [hbyte]

theorem hexDecode_hexEncode (bs : List UInt8) :
    hexDecode (hexEncode bs) = some bs := by
  have hlen2 : (bs.flatMap (fun b => [hexDigit (b.toNat / 16),
        hexDigit (b.toNat % 16)])).length = 2 * bs.length := by
    induction bs with
    | nil => rfl
    | cons b bs ih =>
        simp only [List.flatMap_cons, List.length_append,
          List.length_cons, List.length_nil]
        omega
  unfold hexDecode hexEncode
  simp only [String.toList_ofList]
  rw [hlen2]
  exact hexDecodePairs_flatMap _ bs (by omega)

/-- Pad or truncate bytes to exactly `n` bytes. -/
def padTo (n : Nat) (bs : ByteArray) : ByteArray :=
  ofBytesList (List.take n ((byteList bs) ++ List.replicate n 0))

/-- Build full memory from state/input buffers (table is
    installed separately by `withTable`). -/
def memOfBuffers (state input : ByteArray) : Mem :=
  ⟨padTo 1024 state, padTo 1024 input, ofBytesList [],
   padTo 1024 (ofBytesList []),
   ofBytesList (List.replicate 256 0),
   ofBytesList (List.replicate 256 0)⟩

/-- Decimal natural parser (rejects empty/non-digit inputs
    and values with more than 18 digits). -/
def parseNatAux : Nat → List Char → Option Nat
  | _, [] => some 0
  | 0, _ :: _ => none
  | fuel + 1, c :: rest =>
      if h : c.toNat - 48 < 10 ∧ 48 ≤ c.toNat then
        match parseNatAux fuel rest with
        | some v => some ((c.toNat - 48) * 10 ^ rest.length + v)
        | none => none
      else none

def parseNat (s : String) : Option Nat :=
  if s.toList.length ≤ 18 then parseNatAux s.toList.length s.toList
  else none

/-- Escape one character for JSON string output. -/
def escapeJsonChar : Char → List Char
  | '"' => ['\\', '"']
  | '\\' => ['\\', '\\']
  | '\n' => ['\\', 'n']
  | '\r' => ['\\', 'r']
  | '\t' => ['\\', 't']
  | c =>
      if c.toNat < 32 then
        ['\\', 'u', '0', '0', hexDigit (c.toNat / 16),
         hexDigit (c.toNat % 16)]
      else [c]

/-- Escape a string for inclusion in JSON output. -/
def escapeJson (s : String) : String :=
  String.ofList (s.toList.flatMap escapeJsonChar)

/-- `true`/`false` spelled for JSON. -/
def boolStr : Bool → String
  | true => "true"
  | false => "false"

/-- Look up a `--flag value` pair in an argument list. -/
def flagVal : List String → String → Option String
  | [], _ => none
  | [_], _ => none
  | x :: y :: rest, flag =>
      if x == flag then some y else flagVal rest flag

/-- Trim ASCII whitespace (codes ≤ 32) from both ends. -/
def trimSpaces (s : String) : String :=
  String.ofList
    ((s.toList.dropWhile (fun c => c.toNat ≤ 32)).reverse
      |>.dropWhile (fun c => c.toNat ≤ 32) |>.reverse)

/-! ## Pipelines (pure) -/

/-- Full front pipeline: lex → parse (with coverage) →
    desugar → elaborateComptime. -/
def coreProgOf (source : ByteArray) : Option (CoreProg × BitVec 64) :=
  (lex source).bind fun toks =>
    (parseWithCov toks).bind fun (surf, gcov) =>
      (desugar surf).bind fun core =>
        (elaborateComptime core).map (fun p => (p.1, gcov))

/-- The formal rejection oracle: accept iff the whole
    front pipeline succeeds. -/
def parseCheck (source : ByteArray) : Bool :=
  (coreProgOf source).isSome

/-- Result of one `evalStep` run. -/
structure EvalOut where
  stateHash : Nat
  output : List UInt8
  parserCov : Nat
  semanticCov : Nat
  deriving DecidableEq, Repr

/-- Run the first function of the elaborated program on
    the given state/input buffers. -/
def evalPipeline (source state input : ByteArray) (fuel : Nat) :
    Option EvalOut :=
  (coreProgOf source).bind fun (prog, gcov) =>
    (prog.fns.head?).bind fun f =>
      (evalStep prog f.name (withTable prog (memOfBuffers state input))
        fuel).map fun (mem', cov, _) =>
        ⟨(stateHash mem').toNat, byteList (getSeg mem' .output),
         gcov.toNat, cov.toNat⟩

def evalJson (o : EvalOut) : String :=
  "{\"ok\":true,\"stateHash\":" ++ toString o.stateHash ++
  ",\"output\":\"" ++ hexEncode o.output ++
  "\",\"parserCov\":" ++ toString o.parserCov ++
  ",\"semanticCov\":" ++ toString o.semanticCov ++ "}"

/-- One generated case as a JSON line. -/
def genLine (seed depth : Nat) : String :=
  let prog := genCoreProg depth seed
  "{\"seed\":" ++ toString seed ++
  ",\"coreCode\":" ++ toString (pairN depth seed) ++
  ",\"source\":\"" ++ escapeJson (render prog seed) ++
  "\",\"state\":\"" ++ hexEncode (genBuffers seed 1024) ++
  "\",\"input\":\"" ++ hexEncode (genBuffers (seed + 999983) 1024) ++
  "\"}"

/-- Convert a Wasm argument value to a core value. -/
def wvalToVal : WVal → Val
  | .i32 v => .scalar (BitVec.ofNat 128 v.toNat)
  | .i64 v => .scalar (BitVec.ofNat 128 v.toNat)
  | .v128 v => .scalar v

/-- Widened 128-bit form of a Wasm value. -/
def wvalToBits128 : WVal → BitVec 128
  | .i32 v => BitVec.ofNat 128 v.toNat
  | .i64 v => BitVec.ofNat 128 v.toNat
  | .v128 v => v

/-- Build a Wasm argument from buffer bytes (zero-padded). -/
def argFromBytes (ty : WTy) (bs : List UInt8) : WVal :=
  let padded := bs ++ List.replicate 16 0
  match ty with
  | .i32 => .i32 (BitVec.ofNat 32 (WVal.readLE padded 0 4))
  | .i64 => .i64 (BitVec.ofNat 64 (WVal.readLE padded 0 8))
  | .v128 => .v128 (BitVec.ofNat 128 (WVal.readLE padded 0 16))

/-- 32-case differential execution suite: core vs audit
    Wasm on generated edge-biased inputs. -/
def differentialCheck (prog : CoreProg) (mod : AuditModule)
    (fn : String) : Bool :=
  match lookupFn prog fn with
  | none => false
  | some _ =>
    match (mod.exports.find? (fun e => e.1 == fn)).map Prod.snd with
    | none => false
    | some fi =>
      match funcSig mod fi with
      | none => false
      | some (params, _) =>
        (List.range 32).all fun i =>
          let buf := genBuffers (777000 + i) 64
          let wargs := (params.zipIdx).map
            (fun p => argFromBytes p.1 (buf.drop (p.2 * 16)))
          let cargs := wargs.map wvalToVal
          match evalPure prog fn cargs (withTable prog emptyMem)
              100000,
              evalWasmCall mod fn wargs 100000 with
          | none, none => false
          | some (.scalar bits), some (vals, _) =>
              (vals.map wvalToBits128) == [bits]
          | _, _ => false

/- Structural equality on core expressions (for kernel
    recognition; avoids the `pairN`-based `encFn`, whose
    recursion depth is the encoded value). -/
mutual
def exprEq : CoreExpr → CoreExpr → Bool
  | .lit t1 v1, .lit t2 v2 => decide (t1 = t2) && decide (v1 = v2)
  | .var a, .var b => a == b
  | .binop t1 o1 a1 b1, .binop t2 o2 a2 b2 =>
      decide (t1 = t2) && decide (o1 = o2) && exprEq a1 a2 && exprEq b1 b2
  | .unop t1 o1 a1, .unop t2 o2 a2 =>
      decide (t1 = t2) && decide (o1 = o2) && exprEq a1 a2
  | .loadE s1 i1 t1, .loadE s2 i2 t2 =>
      decide (s1 = s2) && exprEq i1 i2 && decide (t1 = t2)
  | .sizeOfE t1, .sizeOfE t2 => decide (t1 = t2)
  | .alignOfE t1, .alignOfE t2 => decide (t1 = t2)
  | .offsetOfE f1 i1, .offsetOfE f2 i2 =>
      decide (f1 = f2) && decide (i1 = i2)
  | .laneE o1 a1 b1, .laneE o2 a2 b2 =>
      decide (o1 = o2) && exprEq a1 a2 && exprEq b1 b2
  | .castE t1 a1, .castE t2 a2 =>
      decide (t1 = t2) && exprEq a1 a2
  | .enumMk t1 g1 p1, .enumMk t2 g2 p2 =>
      decide (t1 = t2) && decide (g1 = g2) && exprEq p1 p2
  | .structMk t1 f1, .structMk t2 f2 =>
      decide (t1 = t2) && exprListEq f1 f2
  | _, _ => false
def exprListEq : ExprList → ExprList → Bool
  | .nil, .nil => true
  | .cons a1 l1, .cons a2 l2 => exprEq a1 a2 && exprListEq l1 l2
  | _, _ => false
end

/- Structural equality on core statements. -/
mutual
def stmtEq : CoreStmt → CoreStmt → Bool
  | .skip, .skip => true
  | .seq a1 b1, .seq a2 b2 => stmtEq a1 a2 && stmtEq b1 b2
  | .assign n1 e1, .assign n2 e2 => n1 == n2 && exprEq e1 e2
  | .store s1 i1 t1 e1, .store s2 i2 t2 e2 =>
      decide (s1 = s2) && exprEq i1 i2 && decide (t1 = t2) &&
        exprEq e1 e2
  | .callStmt f1 a1 r1, .callStmt f2 a2 r2 =>
      f1 == f2 && exprListEq a1 a2 && r1 == r2
  | .assignComptime n1 f1 a1, .assignComptime n2 f2 a2 =>
      n1 == n2 && f1 == f2 && exprListEq a1 a2
  | .comptimeFor v1 lo1 hi1 b1, .comptimeFor v2 lo2 hi2 b2 =>
      v1 == v2 && decide (lo1 = lo2) && decide (hi1 = hi2) &&
        stmtEq b1 b2
  | .bakeLut o1 v1, .bakeLut o2 v2 =>
      decide (o1 = o2) && exprListEq v1 v2
  | .ifStmt c1 t1 e1, .ifStmt c2 t2 e2 =>
      exprEq c1 c2 && stmtEq t1 t2 && stmtEq e1 e2
  | .whileStmt c1 b1, .whileStmt c2 b2 =>
      exprEq c1 c2 && stmtEq b1 b2
  | .matchStmt s1 a1 d1, .matchStmt s2 a2 d2 =>
      exprEq s1 s2 && armListEq a1 a2 && stmtEq d1 d2
  | .breakStmt, .breakStmt => true
  | .catchBreak b1 o1, .catchBreak b2 o2 =>
      stmtEq b1 b2 && stmtEq o1 o2
  | .returnStmt e1, .returnStmt e2 => exprEq e1 e2
  | _, _ => false
def armListEq : ArmList → ArmList → Bool
  | .nil, .nil => true
  | .cons t1 b1 r1, .cons t2 b2 r2 =>
      decide (t1 = t2) && stmtEq b1 b2 && armListEq r1 r2
  | _, _ => false
end

/-- Locals the desugarer always adds (`__call_void` and
    the `__comptime_flag` family); ignored by `fnEqCore`
    so kernel recognition matches desugared source. -/
def stripDesugarLocals (ls : List (String × Ty)) : List (String × Ty) :=
  ls.filter (fun p =>
    !(p.1 == "__call_void") &&
    !(p.1.toList.take 15 == "__comptime_flag".toList))

/-- Structural equality on core functions. -/
def fnEqCore (a b : CoreFn) : Bool :=
  a.name == b.name && decide (a.kind = b.kind) &&
    decide (a.isComptime = b.isComptime) &&
    decide (a.params = b.params) &&
    decide (stripDesugarLocals a.locals = stripDesugarLocals b.locals) &&
    decide (a.slices = b.slices) && stmtEq a.body b.body &&
    decide (a.retTy = b.retTy)

/-- Recognize a kernel whose equivalence is proved in
    `Validate` (module and core function both match the
    kernel definitions exactly, via the generator's
    `encFn` code for the core function). -/
def proofRecognized (prog : CoreProg) (mod : AuditModule)
    (fn : String) : Bool :=
  let encEq (expected : CoreFn) : Bool :=
    match lookupFn prog fn with
    | some f => fnEqCore f expected
    | none => false
  match fn with
  | "rev" => mod == revWasmMod && encEq revFn
  | "lookup" => mod == lookupWasmMod && encEq lookupKernelFn
  | "e8pMask" => mod == e8pWasmMod && encEq e8pFn
  | "sdf" => mod == sdfWasmMod && encEq sdfFn
  | "sel" => mod == selWasmMod && encEq selFn
  | "clamp" =>
      mod == clampWasmMod (BitVec.ofInt 32 (-100))
          (BitVec.ofInt 32 100) &&
        encEq (clampFn (BitVec.ofInt 32 (-100)) (BitVec.ofInt 32 100))
  | _ => false

/-- Drop trailing zero bytes (core tables are zero-padded
    to 4096 bytes; Wasm segments are not). -/
def trimTrailingZeros (bs : List UInt8) : List UInt8 :=
  bs.reverse.dropWhile (fun b => b == 0) |>.reverse

/-- The exact data-segment list a module must carry for
    this program: the baked table bytes (zero-trimmed) as
    a single segment at offset 0, or no segments when the
    trimmed table is empty. -/
def expectedTableSegs (prog : CoreProg) :
    List (Nat × List UInt8) :=
  let trimmed := trimTrailingZeros (byteList prog.tableBytes)
  if trimmed == [] then [] else [(0, trimmed)]

/-- Translation validation: audit-decode, exact table
    check, then proof-recognition (exit 0 only on the
    proof path) or the differential suite (exit 1 either
    way: differential agreement is testing, not a proof). -/
def verifyPipeline (source wasm : ByteArray) (fn : String) :
    Bool × String :=
  match decodeAuditWasm wasm with
  | none => (false, "audit-reject")
  | some mod =>
    match coreProgOf source with
    | none => (false, "core-reject")
    | some (prog, _) =>
      if mod.dataSegs != expectedTableSegs prog then
        (false, "table-mismatch")
      else if proofRecognized prog mod fn then
        (true, "proof")
      else if differentialCheck prog mod fn then
        (false, "differential-only")
      else
        (false, "differential-mismatch")

/-! ## IO layer -/

def readFileBytes (path : String) : IO (Option ByteArray) := do
  try
    return some (← IO.FS.readBinFile path)
  catch _ =>
    return none

def usage (cmd : String) : IO UInt32 := do
  IO.eprintln ("usage: wrela-oracle " ++ cmd)
  IO.Process.exit 2

def genCmd (args : List String) : IO UInt32 := do
  match flagVal args "--seed" >>= parseNat,
      flagVal args "--count" >>= parseNat,
      flagVal args "--depth" >>= parseNat with
  | some seed, some count, some depth =>
      if 10000 < depth then
        usage "gen --seed N --count K --depth D (depth ≤ 10000)"
      else do
      (List.range count).forM
        (fun i => IO.println (genLine (seed + i) depth))
      return 0
  | _, _, _ => usage "gen --seed N --count K --depth D"

def evalCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--state",
      flagVal args "--input" with
  | some sp, some stp, some ip => do
      let s ← readFileBytes sp
      let st ← readFileBytes stp
      let ib ← readFileBytes ip
      match s, st, ib with
      | some source, some state, some input => do
          let fuel := match flagVal args "--fuel" with
            | none => comptimeFuel
            | some fs => (parseNat fs).getD comptimeFuel
          match evalPipeline source state input fuel with
          | some out =>
              IO.println (evalJson out)
              return 0
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"pipeline\"}"
              IO.Process.exit 1
      | _, _, _ => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
  | _, _, _ =>
      usage "eval --source F --state S --input I [--fuel N]"

def parseCheckCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some sp => do
      match ← readFileBytes sp with
      | some source =>
          let ok := parseCheck source
          IO.println ("{\"ok\":" ++ boolStr ok ++ "}")
          IO.Process.exit (if ok then 0 else 1)
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
  | none => usage "parse-check --source F"

def verifyCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--wasm",
      flagVal args "--fn" with
  | some sp, some wp, some fn => do
      let s ← readFileBytes sp
      let w ← readFileBytes wp
      match s, w with
      | some source, some wasm => do
          let (ok, mode) := verifyPipeline source wasm fn
          IO.println ("{\"ok\":" ++ boolStr ok ++ ",\"mode\":\"" ++
            mode ++ "\",\"fn\":\"" ++ escapeJson fn ++ "\"}")
          IO.Process.exit (if ok then 0 else 1)
      | _, _ => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
  | _, _, _ => usage "verify --source F --wasm M --fn NAME"

/-- One worker command line: returns the output lines. -/
def workerStep (tokens : List String) : Option (List String) :=
  match tokens with
  | [] => none
  | ["quit"] => none
  | "gen" :: seedS :: countS :: depthS :: _ =>
      match parseNat seedS, parseNat countS, parseNat depthS with
      | some seed, some count, some depth =>
          if 10000 < depth then
            some ["{\"ok\":false,\"error\":\"bad-args\"}"]
          else
            some ((List.range count).map (fun i => genLine (seed + i) depth))
      | _, _, _ => some ["{\"ok\":false,\"error\":\"bad-args\"}"]
  | "eval" :: hs :: ht :: hi :: _ =>
      match hexDecode hs, hexDecode ht, hexDecode hi with
      | some src, some st, some ib =>
          match evalPipeline (ofBytesList src) (ofBytesList st)
              (ofBytesList ib) comptimeFuel with
          | some out => some [evalJson out]
          | none => some ["{\"ok\":false,\"stage\":\"pipeline\"}"]
      | _, _, _ => some ["{\"ok\":false,\"stage\":\"hex\"}"]
  | "parse-check" :: hx :: _ =>
      match hexDecode hx with
      | some bs =>
          some ["{\"ok\":" ++
            boolStr (parseCheck (ofBytesList bs)) ++ "}"]
      | none => some ["{\"ok\":false,\"stage\":\"hex\"}"]
  | "verify" :: hs :: hw :: fn :: _ =>
      match hexDecode hs, hexDecode hw with
      | some src, some wasm =>
          let (ok, mode) := verifyPipeline (ofBytesList src)
            (ofBytesList wasm) fn
          some ["{\"ok\":" ++ boolStr ok ++ ",\"mode\":\"" ++ mode ++
            "\",\"fn\":\"" ++ escapeJson fn ++ "\"}"]
      | _, _ => some ["{\"ok\":false,\"stage\":\"hex\"}"]
  | _ => some ["{\"ok\":false,\"error\":\"bad-command\"}"]

def workerLoop : IO UInt32 := do
  let stdin ← IO.getStdin
  let mut done := false
  while !done do
    let line ← stdin.getLine
    let tokens := ((trimSpaces line).splitOn " ").filter
      (fun s => 0 < s.length)
    match workerStep tokens with
    | none => done := true
    | some lines => lines.forM (fun l => IO.println l)
  return 0

def cliMain (args : List String) : IO UInt32 :=
  match args with
  | "gen" :: rest => genCmd rest
  | "eval" :: rest => evalCmd rest
  | "parse-check" :: rest => parseCheckCmd rest
  | "verify" :: rest => verifyCmd rest
  | "worker" :: _ => workerLoop
  | _ => usage "<gen|eval|parse-check|verify|worker> [options]"

theorem hexEncode_example : hexEncode [171, 5] = "ab05" := by
  decide

theorem parseNat_example : parseNat "4096" = some 4096 := by
  decide

end WrelaSpec

/-- Executable entry point (top-level `main`). -/
def main (args : List String) : IO UInt32 :=
  WrelaSpec.cliMain args
