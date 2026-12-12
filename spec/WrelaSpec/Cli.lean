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
def evalPipeline (source state input : ByteArray) (fuel : Nat)
    (fnName : Option String) : Option EvalOut :=
  match coreProgOf source with
  | none => none
  | some (prog, gcov) =>
    match (match fnName with
           | some n => lookupFn prog n
           | none => prog.fns.head?) with
    | none => none
    | some f =>
      (evalStep prog f.name (withTable prog (memOfBuffers state input))
        fuel).map (fun (mem', cov, _) =>
        ⟨(stateHash mem').toNat, byteList (getSeg mem' .output),
         gcov.toNat, cov.toNat⟩)

def evalJson (o : EvalOut) : String :=
  "{\"ok\":true,\"stateHash\":" ++ toString o.stateHash ++
  ",\"output\":\"" ++ hexEncode o.output ++
  "\",\"parserCov\":" ++ toString o.parserCov ++
  ",\"semanticCov\":" ++ toString o.semanticCov ++ "}"

/-! ## Structural `CoreProg` serializer (for `coreCode`)

    Format (all multi-byte integers via `serNat`, a
    7-bit-group varint with continuation bit, fuel-capped
    at 20 bytes): tags are single bytes documented per
    constructor below. This replaces `encProg`, whose
    `pairN` recursion depth equals the encoded values
    and overflows the native stack on decoded programs;
    here recursion depth is AST depth. -/

/-- Varint encoding with fuel (20 bytes cover < 2^140). -/
def serNatAux : Nat → Nat → List UInt8
  | 0, _ => [255]
  | fuel + 1, n =>
      if n < 128 then [UInt8.ofNat n]
      else UInt8.ofNat (128 + n % 128) :: serNatAux fuel (n / 128)

def serNat (n : Nat) : List UInt8 := serNatAux 20 n

/-- Length-prefixed string encoding (char codes). -/
def serStr (s : String) : List UInt8 :=
  serNat s.toList.length ++
    s.toList.map (fun c => UInt8.ofNat c.toNat)

def serSeg : Segment → List UInt8
  | .state => [0]
  | .input => [1]
  | .table => [2]
  | .output => [3]
  | .evalSeg => [4]
  | .scratch => [5]

def serSliceRef (s : SliceRef) : List UInt8 :=
  serSeg s.seg ++ serNat s.off ++ serNat s.len ++
    [if s.isMut then 1 else 0]

/- Type tags: i8=1 u8=2 i16=3 u16=4 i32=5 i64=6 fix16=7
   q15=8 q12=9 bam16=10 v128=11 void=12 structTy=13
   enumTy=14 sliceTy=15. -/
mutual
def serTy : Ty → List UInt8
  | .i8 => [1]
  | .u8 => [2]
  | .i16 => [3]
  | .u16 => [4]
  | .i32 => [5]
  | .i64 => [6]
  | .fix16 => [7]
  | .q15 => [8]
  | .q12 => [9]
  | .bam16 => [10]
  | .v128 => [11]
  | .void => [12]
  | .structTy fs => 13 :: serTyList fs
  | .enumTy n ps => 14 :: serNat n ++ serTyList ps
  | .sliceTy e m => 15 :: serTy e ++ [if m then 1 else 0]
def serTyList : TyList → List UInt8
  | .nil => [0]
  | .cons t ts => 1 :: serTy t ++ serTyList ts
end

/-- Binary op tags start at 1 in declaration order. -/
def serBinOp : BinOp → UInt8
  | .add => 1 | .sub => 2 | .mul => 3 | .div => 4 | .rem => 5
  | .band => 6 | .bor => 7 | .bxor => 8 | .shl => 9 | .shr => 10
  | .eq => 11 | .ne => 12 | .lt => 13 | .gt => 14 | .le => 15
  | .ge => 16

def serUnOp : UnOp → UInt8
  | .neg => 1 | .bnot => 2 | .lnot => 3

/-- Lane op tags start at 1 in declaration order;
    extract/insert carry a lane index. -/
def serLaneOp : LaneOp → List UInt8
  | .satAdd8 => [1] | .satSub8 => [2] | .satAdd16 => [3]
  | .satSub16 => [4] | .satUAdd8 => [5] | .satUSub8 => [6]
  | .satUAdd16 => [7] | .satUSub16 => [8] | .swizzle => [9]
  | .dotI16 => [10] | .popcnt8 => [11] | .splat8 => [12]
  | .splat16 => [13] | .shl8 => [14] | .shr8 => [15]
  | .shl16 => [16] | .shr16 => [17] | .shrS8 => [18]
  | .shrS16 => [19]
  | .extract8 i => 20 :: serNat i
  | .extract16 i => 21 :: serNat i
  | .insert8 i => 22 :: serNat i
  | .insert16 i => 23 :: serNat i

/- Expression tags: lit=1 var=2 binop=3 unop=4 loadE=5
   sizeOfE=6 alignOfE=7 offsetOfE=8 laneE=9 castE=10
   enumMk=11 structMk=12. -/
mutual
def serExpr : CoreExpr → List UInt8
  | .lit t v => 1 :: serTy t ++ serNat v.toNat
  | .var n => 2 :: serStr n
  | .binop t o a b =>
      3 :: serTy t ++ [serBinOp o] ++ serExpr a ++ serExpr b
  | .unop t o a => 4 :: serTy t ++ [serUnOp o] ++ serExpr a
  | .loadE s i t => 5 :: serSeg s ++ serExpr i ++ serTy t
  | .sizeOfE t => 6 :: serTy t
  | .alignOfE t => 7 :: serTy t
  | .offsetOfE fs i => 8 :: serTyList fs ++ serNat i
  | .laneE o a b => 9 :: serLaneOp o ++ serExpr a ++ serExpr b
  | .castE t a => 10 :: serTy t ++ serExpr a
  | .enumMk t g p => 11 :: serTy t ++ serNat g ++ serExpr p
  | .structMk t fs => 12 :: serTy t ++ serExprList fs
def serExprList : ExprList → List UInt8
  | .nil => [0]
  | .cons e es => 1 :: serExpr e ++ serExprList es
end

/- Statement tags: skip=1 seq=2 assign=3 store=4
   callStmt=5 assignComptime=6 comptimeFor=7 bakeLut=8
   ifStmt=9 whileStmt=10 matchStmt=11 breakStmt=12
   catchBreak=13 returnStmt=14. -/
mutual
def serStmt : CoreStmt → List UInt8
  | .skip => [1]
  | .seq a b => 2 :: serStmt a ++ serStmt b
  | .assign n e => 3 :: serStr n ++ serExpr e
  | .store s i t e =>
      4 :: serSliceRef s ++ serExpr i ++ serTy t ++ serExpr e
  | .callStmt f args r =>
      5 :: serStr f ++ serExprList args ++ serStr r
  | .assignComptime n f args =>
      6 :: serStr n ++ serStr f ++ serExprList args
  | .comptimeFor v lo hi b =>
      7 :: serStr v ++ serNat lo ++ serNat hi ++ serStmt b
  | .bakeLut off vals => 8 :: serNat off ++ serExprList vals
  | .ifStmt c t e => 9 :: serExpr c ++ serStmt t ++ serStmt e
  | .whileStmt c b => 10 :: serExpr c ++ serStmt b
  | .matchStmt s arms d =>
      11 :: serExpr s ++ serArmList arms ++ serStmt d
  | .breakStmt => [12]
  | .catchBreak b o => 13 :: serStmt b ++ serStmt o
  | .returnStmt e => 14 :: serExpr e
def serArmList : ArmList → List UInt8
  | .nil => [0]
  | .cons t b rest => 1 :: serNat t ++ serStmt b ++ serArmList rest
end

def serKind : FnKind → UInt8
  | .pure => 0 | .step => 1 | .observe => 2 | .evalFn => 3
  | .init => 4

def serNamedTys (ps : List (String × Ty)) : List UInt8 :=
  serNat ps.length ++
    ps.flatMap (fun p => serStr p.1 ++ serTy p.2)

/-- Serialize a whole core program. -/
def serProg (p : CoreProg) : List UInt8 :=
  serNat p.fns.length ++
    p.fns.flatMap (fun f =>
      serStr f.name ++ [serKind f.kind] ++
      [if f.isComptime then 1 else 0] ++
      serNamedTys f.params ++ serNamedTys f.locals ++
      serNat f.slices.length ++
      f.slices.flatMap serSliceRef ++
      serStmt f.body ++ serTy f.retTy) ++
    serNat (byteList p.tableBytes).length ++ byteList p.tableBytes

/-- Retry seed search for a non-empty generated program:
    odd seeds decode to non-zero function counts far more
    reliably (even seeds give `(unpairN seed).1 = 0`). -/
def findGenSeedAux : Nat → Nat → Nat → Nat
  | 0, _, seed => seed
  | fuel + 1, depth, seed =>
      if 0 < (genCoreProg depth seed).fns.length then seed
      else findGenSeedAux fuel depth (seed + 2)

/-- One generated case as a JSON line. -/
def genLine (seed depth : Nat) : String :=
  let used := findGenSeedAux 8 depth (2 * seed + 1)
  let prog := genCoreProg depth used
  "{\"seed\":" ++ toString used ++
  ",\"coreCode\":\"" ++ hexEncode (serProg prog) ++
  "\",\"source\":\"" ++ escapeJson (render prog used) ++
  "\",\"state\":\"" ++ hexEncode (genBuffers used 1024) ++
  "\",\"input\":\"" ++ hexEncode (genBuffers (used + 999983) 1024) ++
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
          let rawArgs := (params.zipIdx).map
            (fun p => argFromBytes p.1 (buf.drop (p.2 * 16)))
          let wargs :=
            if fn == "lookup" || fn == "e8pMask" then
              match rawArgs with
              | .i32 v :: rest =>
                  .i32 (BitVec.ofNat 32 (v.toNat % 16)) :: rest
              | other => other
            else rawArgs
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
  | .unop t1 .neg (.lit tl vl), .lit t2 v2 =>
      decide (t1 = t2) && decide (t1 = tl) &&
        decide (satSub t1 0 vl = v2)
  | .lit t1 v1, .unop t2 .neg (.lit tl vl) =>
      decide (t1 = t2) && decide (t2 = tl) &&
        decide (satSub t2 0 vl = v1)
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
  | "sel" =>
      mod == selWasmMod && encEq selFn &&
        (match lookupFn prog "bump" with
         | some f => fnEqCore f bumpFn
         | none => false)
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
          match evalPipeline source state input fuel
              (flagVal args "--fn") with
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
      usage "eval --source F --state S --input I [--fuel N] [--fn NAME]"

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
  | [] => some []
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
              (ofBytesList ib) comptimeFuel none with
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
  let stdout ← IO.getStdout
  let mut done := false
  let mut line ← stdin.getLine
  while !done do
    if line == "" then
      -- Blank line or EOF: peek once more; two consecutive
      -- empty reads are treated as EOF (getLine at EOF
      -- keeps returning "").
      line := ← stdin.getLine
      if line == "" then
        done := true
    if !done then
      let tokens := ((trimSpaces line).splitOn " ").filter
        (fun s => 0 < s.length)
      match workerStep tokens with
      | none => done := true
      | some lines =>
          lines.forM (fun l => IO.println l)
          stdout.flush
      line := ← stdin.getLine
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
