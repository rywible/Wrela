/-
  WrelaSpec.Cli — the native `wrela-oracle` executable.

  Subcommands (line-delimited JSON output):
  * `gen --seed N --count K --depth D` (depth ≤ 10000):
    checker-sound generated programs (`genCoreProg`;
    rendered source parses back only inside the Phase 4
    round-trip fragment — see README limitations),
    `coreCode` = hex of the structural `serProg`
    serialization (inverse `deserProg` in-tree; `encProg`
    is not used because its `pairN` recursion is
    infeasibly deep on decoded programs), and hex
    state/input buffers, for K seeds starting at N.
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
import WrelaSpec.CompileProd
import WrelaSpec.Schedules
import WrelaSpec.LandauerGodel
import WrelaSpec.CompileWgsl
import WrelaSpec.DeclRender
import WrelaSpec.DeclCheck
import WrelaSpec.DeclLower
import WrelaSpec.DeclPipeline
import WrelaSpec.DeclGodel
import WrelaSpec.DeclSimd
import WrelaSpec.DeclVerify
import WrelaSpec.DeclAD
import WrelaLang
import WrelaIR
import WrelaBackends
import WrelaVerify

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
      if x == flag then some y else flagVal (y :: rest) flag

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
      if 0 < (genRenderableCoreProg depth seed).fns.length then seed
      else findGenSeedAux fuel depth (seed + 2)

/-! ## `serProg` deserializer (inverse of the serializer
    above; no round-trip theorem is claimed) -/

def deserNatAux : Nat → List UInt8 → Option (Nat × List UInt8)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, b :: bs =>
      if b.toNat < 128 then some (b.toNat, bs)
      else
        match deserNatAux fuel bs with
        | some (v, rest) => some ((b.toNat - 128) + 128 * v, rest)
        | none => none

def deserNat (bs : List UInt8) : Option (Nat × List UInt8) :=
  deserNatAux 20 bs

def deserStr (bs : List UInt8) : Option (String × List UInt8) :=
  match deserNat bs with
  | some (len, rest) =>
      if len ≤ rest.length then
        some (String.ofList
          ((rest.take len).map (fun b => Char.ofNat b.toNat)),
          rest.drop len)
      else none
  | none => none

def deserSeg : List UInt8 → Option (Segment × List UInt8)
  | [] => none
  | b :: bs =>
      match b.toNat with
      | 0 => some (.state, bs)
      | 1 => some (.input, bs)
      | 2 => some (.table, bs)
      | 3 => some (.output, bs)
      | 4 => some (.evalSeg, bs)
      | 5 => some (.scratch, bs)
      | _ => none

def deserSliceRef : List UInt8 → Option (SliceRef × List UInt8)
  | [] => none
  | bs =>
    match deserSeg bs with
    | none => none
    | some (seg, r1) =>
      match deserNat r1 with
      | none => none
      | some (off, r2) =>
        match deserNat r2 with
        | none => none
        | some (len, mb :: r4) =>
            some (⟨seg, off, len, mb.toNat != 0⟩, r4)
        | some (_, []) => none

mutual
def deserTy : Nat → List UInt8 → Option (Ty × List UInt8)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, b :: bs =>
      match b.toNat with
      | 1 => some (.i8, bs)
      | 2 => some (.u8, bs)
      | 3 => some (.i16, bs)
      | 4 => some (.u16, bs)
      | 5 => some (.i32, bs)
      | 6 => some (.i64, bs)
      | 7 => some (.fix16, bs)
      | 8 => some (.q15, bs)
      | 9 => some (.q12, bs)
      | 10 => some (.bam16, bs)
      | 11 => some (.v128, bs)
      | 12 => some (.void, bs)
      | 13 => match deserTyList fuel bs with
              | some (fs, r) => some (.structTy fs, r)
              | none => none
      | 14 => match deserNat bs with
              | some (n, r) =>
                  match deserTyList fuel r with
                  | some (ps, r2) => some (.enumTy n ps, r2)
                  | none => none
              | none => none
      | 15 => match deserTy fuel bs with
              | some (e, mb :: r) =>
                  some (.sliceTy e (mb.toNat != 0), r)
              | _ => none
      | _ => none
def deserTyList : Nat → List UInt8 → Option (TyList × List UInt8)
  | _, [] => none
  | _, 0 :: bs => some (.nil, bs)
  | fuel + 1, 1 :: bs =>
      match deserTy fuel bs with
      | some (t, r) =>
          match deserTyList fuel r with
          | some (ts, r2) => some (.cons t ts, r2)
          | none => none
      | none => none
  | _, _ => none
end

def deserBinOp : UInt8 → Option BinOp
  | 1 => some .add | 2 => some .sub | 3 => some .mul
  | 4 => some .div | 5 => some .rem | 6 => some .band
  | 7 => some .bor | 8 => some .bxor | 9 => some .shl
  | 10 => some .shr | 11 => some .eq | 12 => some .ne
  | 13 => some .lt | 14 => some .gt | 15 => some .le
  | 16 => some .ge
  | _ => none

def deserUnOp : UInt8 → Option UnOp
  | 1 => some .neg | 2 => some .bnot | 3 => some .lnot
  | _ => none

def deserLaneOp : List UInt8 → Option (LaneOp × List UInt8)
  | [] => none
  | b :: bs =>
      match b.toNat with
      | 1 => some (.satAdd8, bs)
      | 2 => some (.satSub8, bs)
      | 3 => some (.satAdd16, bs)
      | 4 => some (.satSub16, bs)
      | 5 => some (.satUAdd8, bs)
      | 6 => some (.satUSub8, bs)
      | 7 => some (.satUAdd16, bs)
      | 8 => some (.satUSub16, bs)
      | 9 => some (.swizzle, bs)
      | 10 => some (.dotI16, bs)
      | 11 => some (.popcnt8, bs)
      | 12 => some (.splat8, bs)
      | 13 => some (.splat16, bs)
      | 14 => some (.shl8, bs)
      | 15 => some (.shr8, bs)
      | 16 => some (.shl16, bs)
      | 17 => some (.shr16, bs)
      | 18 => some (.shrS8, bs)
      | 19 => some (.shrS16, bs)
      | 20 => match deserNat bs with
              | some (i, r) => some (.extract8 i, r)
              | none => none
      | 21 => match deserNat bs with
              | some (i, r) => some (.extract16 i, r)
              | none => none
      | 22 => match deserNat bs with
              | some (i, r) => some (.insert8 i, r)
              | none => none
      | 23 => match deserNat bs with
              | some (i, r) => some (.insert16 i, r)
              | none => none
      | _ => none

mutual
def deserExpr : Nat → List UInt8 → Option (CoreExpr × List UInt8)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, b :: bs =>
      match b.toNat with
      | 1 => match deserTy fuel bs with
             | some (t, r) =>
                 match deserNat r with
                 | some (v, r2) =>
                     some (.lit t (BitVec.ofNat 128 v), r2)
                 | none => none
             | none => none
      | 2 => match deserStr bs with
             | some (n, r) => some (.var n, r)
             | none => none
      | 3 => match deserTy fuel bs with
             | some (t, o :: r) =>
                 match deserBinOp o with
                 | some op =>
                     match deserExpr fuel r with
                     | some (a, r2) =>
                         match deserExpr fuel r2 with
                         | some (b2, r3) => some (.binop t op a b2, r3)
                         | none => none
                     | none => none
                 | none => none
             | _ => none
      | 4 => match deserTy fuel bs with
             | some (t, o :: r) =>
                 match deserUnOp o with
                 | some op =>
                     match deserExpr fuel r with
                     | some (a, r2) => some (.unop t op a, r2)
                     | none => none
                 | none => none
             | _ => none
      | 5 => match deserSeg bs with
             | some (s, r) =>
                 match deserExpr fuel r with
                 | some (i, r2) =>
                     match deserTy fuel r2 with
                     | some (t, r3) => some (.loadE s i t, r3)
                     | none => none
                 | none => none
             | none => none
      | 6 => match deserTy fuel bs with
             | some (t, r) => some (.sizeOfE t, r)
             | none => none
      | 7 => match deserTy fuel bs with
             | some (t, r) => some (.alignOfE t, r)
             | none => none
      | 8 => match deserTyList fuel bs with
             | some (fs, r) =>
                 match deserNat r with
                 | some (i, r2) => some (.offsetOfE fs i, r2)
                 | none => none
             | none => none
      | 9 => match deserLaneOp bs with
             | some (o, r) =>
                 match deserExpr fuel r with
                 | some (a, r2) =>
                     match deserExpr fuel r2 with
                     | some (b2, r3) => some (.laneE o a b2, r3)
                     | none => none
                 | none => none
             | none => none
      | 10 => match deserTy fuel bs with
              | some (t, r) =>
                  match deserExpr fuel r with
                  | some (a, r2) => some (.castE t a, r2)
                  | none => none
              | none => none
      | 11 => match deserTy fuel bs with
              | some (t, r) =>
                  match deserNat r with
                  | some (g, r2) =>
                      match deserExpr fuel r2 with
                      | some (p, r3) => some (.enumMk t g p, r3)
                      | none => none
                  | none => none
              | none => none
      | 12 => match deserTy fuel bs with
              | some (t, r) =>
                  match deserExprList fuel r with
                  | some (fs, r2) => some (.structMk t fs, r2)
                  | none => none
              | none => none
      | _ => none
def deserExprList : Nat → List UInt8 →
    Option (ExprList × List UInt8)
  | _, [] => none
  | _, 0 :: bs => some (.nil, bs)
  | fuel + 1, 1 :: bs =>
      match deserExpr fuel bs with
      | some (e, r) =>
          match deserExprList fuel r with
          | some (es, r2) => some (.cons e es, r2)
          | none => none
      | none => none
  | _, _ => none
end

mutual
def deserStmt : Nat → List UInt8 → Option (CoreStmt × List UInt8)
  | 0, _ => none
  | _, [] => none
  | fuel + 1, b :: bs =>
      match b.toNat with
      | 1 => some (.skip, bs)
      | 2 => match deserStmt fuel bs with
             | some (a, r) =>
                 match deserStmt fuel r with
                 | some (b2, r2) => some (.seq a b2, r2)
                 | none => none
             | none => none
      | 3 => match deserStr bs with
             | some (n, r) =>
                 match deserExpr fuel r with
                 | some (e, r2) => some (.assign n e, r2)
                 | none => none
             | none => none
      | 4 => match deserSliceRef bs with
             | some (s, r) =>
                 match deserExpr fuel r with
                 | some (i, r2) =>
                     match deserTy fuel r2 with
                     | some (t, r3) =>
                         match deserExpr fuel r3 with
                         | some (e, r4) => some (.store s i t e, r4)
                         | none => none
                     | none => none
                 | none => none
             | none => none
      | 5 => match deserStr bs with
             | some (f, r) =>
                 match deserExprList fuel r with
                 | some (args, r2) =>
                     match deserStr r2 with
                     | some (res, r3) => some (.callStmt f args res, r3)
                     | none => none
                 | none => none
             | none => none
      | 6 => match deserStr bs with
             | some (n, r) =>
                 match deserStr r with
                 | some (f, r2) =>
                     match deserExprList fuel r2 with
                     | some (args, r3) =>
                         some (.assignComptime n f args, r3)
                     | none => none
                 | none => none
             | none => none
      | 7 => match deserStr bs with
             | some (v, r) =>
                 match deserNat r with
                 | some (lo, r2) =>
                     match deserNat r2 with
                     | some (hi, r3) =>
                         match deserStmt fuel r3 with
                         | some (b2, r4) =>
                             some (.comptimeFor v lo hi b2, r4)
                         | none => none
                     | none => none
                 | none => none
             | none => none
      | 8 => match deserNat bs with
             | some (off, r) =>
                 match deserExprList fuel r with
                 | some (vals, r2) => some (.bakeLut off vals, r2)
                 | none => none
             | none => none
      | 9 => match deserExpr fuel bs with
             | some (c, r) =>
                 match deserStmt fuel r with
                 | some (t, r2) =>
                     match deserStmt fuel r2 with
                     | some (e, r3) => some (.ifStmt c t e, r3)
                     | none => none
                 | none => none
             | none => none
      | 10 => match deserExpr fuel bs with
              | some (c, r) =>
                  match deserStmt fuel r with
                  | some (b2, r2) => some (.whileStmt c b2, r2)
                  | none => none
              | none => none
      | 11 => match deserExpr fuel bs with
              | some (s, r) =>
                  match deserArmList fuel r with
                  | some (arms, r2) =>
                      match deserStmt fuel r2 with
                      | some (d, r3) => some (.matchStmt s arms d, r3)
                      | none => none
                  | none => none
              | none => none
      | 12 => some (.breakStmt, bs)
      | 13 => match deserStmt fuel bs with
              | some (b2, r) =>
                  match deserStmt fuel r with
                  | some (o, r2) => some (.catchBreak b2 o, r2)
                  | none => none
              | none => none
      | 14 => match deserExpr fuel bs with
              | some (e, r) => some (.returnStmt e, r)
              | none => none
      | _ => none
def deserArmList : Nat → List UInt8 → Option (ArmList × List UInt8)
  | _, [] => none
  | _, 0 :: bs => some (.nil, bs)
  | fuel + 1, 1 :: bs =>
      match deserNat bs with
      | some (t, r) =>
          match deserStmt fuel r with
          | some (b2, r2) =>
              match deserArmList fuel r2 with
              | some (rest, r3) => some (.cons t b2 rest, r3)
              | none => none
          | none => none
      | none => none
  | _, _ => none
end

def deserKind : UInt8 → Option FnKind
  | 0 => some .pure | 1 => some .step | 2 => some .observe
  | 3 => some .evalFn | 4 => some .init
  | _ => none

def deserNamedTysAux : Nat → List UInt8 →
    Option (List (String × Ty) × List UInt8)
  | 0, bs => some ([], bs)
  | fuel + 1, bs =>
      match deserStr bs with
      | some (n, r) =>
          match deserTy (bs.length + 1) r with
          | some (t, r2) =>
              match deserNamedTysAux fuel r2 with
              | some (rest, r3) => some ((n, t) :: rest, r3)
              | none => none
          | none => none
      | none => none

def deserNamedTys (bs : List UInt8) :
    Option (List (String × Ty) × List UInt8) :=
  match deserNat bs with
  | some (n, r) => deserNamedTysAux n r
  | none => none

def deserSliceListAux : Nat → List UInt8 →
    Option (List SliceRef × List UInt8)
  | 0, bs => some ([], bs)
  | fuel + 1, bs =>
      match deserSliceRef bs with
      | some (s, r) =>
          match deserSliceListAux fuel r with
          | some (rest, r2) => some (s :: rest, r2)
          | none => none
      | none => none

def deserFn (bs : List UInt8) : Option (CoreFn × List UInt8) :=
  match deserStr bs with
  | none => none
  | some (name, k :: r1) =>
    match deserKind k with
    | none => none
    | some kind =>
      match r1 with
      | comp :: r2 =>
        match deserNamedTys r2 with
        | some (params, r3) =>
          match deserNamedTys r3 with
          | some (locals, r4) =>
            match deserNat r4 with
            | some (ns, r5) =>
              match deserSliceListAux ns r5 with
              | some (slices, r6) =>
                match deserStmt (bs.length + 1) r6 with
                | some (body, r7) =>
                  match deserTy (bs.length + 1) r7 with
                  | some (retTy, r8) =>
                      some (⟨name, kind, comp.toNat != 0, params,
                        locals, slices, body, retTy⟩, r8)
                  | none => none
                | none => none
              | none => none
            | none => none
          | none => none
        | none => none
      | [] => none
  | some (_, []) => none

def deserFnListAux : Nat → List UInt8 →
    Option (List CoreFn × List UInt8)
  | 0, bs => some ([], bs)
  | fuel + 1, bs =>
      match deserFn bs with
      | some (f, r) =>
          match deserFnListAux fuel r with
          | some (rest, r2) => some (f :: rest, r2)
          | none => none
      | none => none

/-- Deserialize a `CoreProg` from `serProg` bytes
    (inverse construction; no round-trip theorem). -/
def deserProg (bs : List UInt8) : Option CoreProg :=
  match deserNat bs with
  | none => none
  | some (n, r) =>
    match deserFnListAux n r with
    | none => none
    | some (fns, r2) =>
      match deserNat r2 with
      | none => none
      | some (tblen, r3) =>
        if tblen ≤ r3.length then
          some ⟨fns, ofBytesList (r3.take tblen)⟩
        else none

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

def hasFlag (args : List String) (flag : String) : Bool :=
  args.any (fun a => a == flag)

def layoutJson (L : MemoryLayout) : String :=
  "{\"stateBytes\":" ++ toString L.stateBytes ++
  ",\"inputBytes\":" ++ toString L.inputBytes ++
  ",\"tableBytes\":" ++ toString L.tableBytes ++
  ",\"outputBytes\":" ++ toString L.outputBytes ++
  ",\"evalBytes\":" ++ toString L.evalBytes ++
  ",\"scratchBytes\":" ++ toString L.scratchBytes ++ "}"

def tunePassJson (p : TunePass) : String :=
  match p.arg with
  | none => "{\"name\":\"" ++ escapeJson p.name ++ "\"}"
  | some n => "{\"name\":\"" ++ escapeJson p.name ++ "\",\"arg\":" ++ toString n ++ "}"

def tuneEntryJson (e : TuneEntry) : String :=
  "{\"target\":\"" ++ escapeJson e.target ++
  "\",\"passes\":[" ++ String.intercalate "," (e.passes.map tunePassJson) ++ "]}"

def tuneDeclsJson (ts : List TuneDecl) : String :=
  "[" ++ String.intercalate "," (ts.map fun td =>
    "{\"name\":\"" ++ escapeJson td.name ++
    "\",\"entries\":[" ++ String.intercalate "," (td.entries.map tuneEntryJson) ++ "]}") ++ "]"

/-- Render a list of strings as a JSON string array. -/
def jsonStrArray (xs : List String) : String :=
  "[" ++ String.intercalate "," (xs.map (fun s => "\"" ++ escapeJson s ++ "\"")) ++ "]"

/-- Render `LowerTags` metadata as JSON for Phase 25 automatic `wrela-tune` dispatch. -/
def lowerTagsJson (t : LowerTags) : String :=
  "{\"worldName\":\"" ++ escapeJson t.worldName ++
  "\",\"shapes\":" ++ jsonStrArray t.shapes ++
  ",\"cortices\":" ++ jsonStrArray t.cortices ++
  ",\"dynamics\":" ++ jsonStrArray t.dynamics ++
  ",\"laws\":" ++ jsonStrArray t.laws ++
  ",\"probes\":" ++ jsonStrArray t.probes ++
  ",\"steps\":" ++ jsonStrArray t.steps ++
  ",\"localityRadius\":" ++ toString t.localityRadius ++
  ",\"landauerRewind\":" ++ boolStr t.landauerRewind ++
  ",\"parallelCommutative\":" ++ boolStr t.parallelCommutative ++ "}"

def compileCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "compile --source F [--out W] [--wgsl-out G] [--trace T | --trace-file TF | --target wasm|wgsl|both|CPU [--kernel K]] [--entry E] [--strict-prod] [--hot-kernel K1,K2] [--internal-core-ir]"
  | some sp => do
      let strictProd := hasFlag args "--strict-prod"
      let internalCoreIr := hasFlag args "--internal-core-ir"
      let hotKernels : List String :=
        match flagVal args "--hot-kernel" with
        | none => []
        | some s => (s.splitOn ",").filter (fun nm => !nm.isEmpty)
      let s ← readFileBytes sp
      match s with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some source => do
          let targetFlag := flagVal args "--target"
          let isBackendTarget := match targetFlag with
            | none | some "wasm" | some "wgsl" | some "both" => true
            | _ => false
          if !internalCoreIr then do
            -- Phase 25 default: strictly declarative `.Wrela 2.0` surface only.
            if !isBackendTarget || (flagVal args "--kernel").isSome then do
              IO.println "{\"ok\":false,\"stage\":\"args\",\"hint\":\"CPU --target/--kernel schedules require --internal-core-ir\"}"
              IO.Process.exit 1
            let traceOpt ←
              match flagVal args "--trace", flagVal args "--trace-file" with
              | some tStr, _ =>
                  match parseRewriteTrace tStr with
                  | some tr => pure (some tr)
                  | none => pure none
              | none, some tf => do
                  match ← readFileBytes tf with
                  | none => pure none
                  | some bs =>
                      let txt := String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))
                      pure (parseRewriteTrace txt)
              | none, none => pure (some [])
            match traceOpt with
            | none => do
                IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
                IO.Process.exit 1
            | some tr => do
                match compileDeclSource source tr strictProd hotKernels with
                | none => do
                    IO.println ("{\"ok\":false,\"stage\":\"decl-compile\",\"strictProd\":" ++
                      boolStr strictProd ++
                      ",\"hint\":\"declarative .Wrela 2.0 required by default; pass --internal-core-ir for raw CoreAST\"}")
                    IO.Process.exit 1
                | some out => do
                    let tgtStr := targetFlag.getD "wasm"
                    let modeStr := match out.mode with
                      | .optimized => "optimized"
                      | .fallbackDev => "fallback_dev"
                    let entryFn := (flagVal args "--entry").getD "step_world"
                    let wgslText := emitWgslText out.wgsl entryFn
                    let bs := byteList out.wasm
                    let wgslAudited := wgslZeroFloatAudit out.wgsl
                    let mut extra := ""
                    if tgtStr == "wgsl" then do
                      match flagVal args "--wgsl-out", flagVal args "--out" with
                      | some gp, _ =>
                          IO.FS.writeFile gp wgslText
                          extra := ",\"out\":\"" ++ escapeJson gp ++ "\",\"wgslOut\":\"" ++ escapeJson gp ++ "\""
                      | none, some op =>
                          IO.FS.writeFile op wgslText
                          extra := ",\"out\":\"" ++ escapeJson op ++ "\",\"wgslOut\":\"" ++ escapeJson op ++ "\""
                      | none, none =>
                          extra := ",\"wgsl\":\"" ++ escapeJson wgslText ++ "\""
                    else if tgtStr == "both" then do
                      let wasmField ← match flagVal args "--out" with
                        | some op => do
                            IO.FS.writeBinFile op out.wasm
                            pure (",\"out\":\"" ++ escapeJson op ++ "\"")
                        | none => pure (",\"wasmHex\":\"" ++ hexEncode bs ++ "\"")
                      let wgslField ← match flagVal args "--wgsl-out" with
                        | some gp => do
                            IO.FS.writeFile gp wgslText
                            pure (",\"wgslOut\":\"" ++ escapeJson gp ++ "\"")
                        | none => pure (",\"wgsl\":\"" ++ escapeJson wgslText ++ "\"")
                      extra := wasmField ++ wgslField
                    else do
                      let wasmField ← match flagVal args "--out" with
                        | some op => do
                            IO.FS.writeBinFile op out.wasm
                            pure (",\"out\":\"" ++ escapeJson op ++ "\"")
                        | none => pure (",\"wasmHex\":\"" ++ hexEncode bs ++ "\"")
                      let wgslField ← match flagVal args "--wgsl-out" with
                        | some gp => do
                            IO.FS.writeFile gp wgslText
                            pure (",\"wgslOut\":\"" ++ escapeJson gp ++ "\"")
                        | none => pure ""
                      extra := wasmField ++ wgslField
                    IO.println ("{\"ok\":true,\"surface\":\"declarative\",\"world\":\"" ++
                      escapeJson out.worldName ++ "\",\"target\":\"" ++ escapeJson tgtStr ++
                      "\",\"mode\":\"" ++ modeStr ++ "\",\"entryFn\":\"" ++ escapeJson entryFn ++
                      "\",\"layout\":" ++ layoutJson out.layout ++
                      ",\"wasmBytes\":" ++ toString bs.length ++
                      ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                      ",\"wgslZeroFloatAudit\":" ++ boolStr wgslAudited ++
                      ",\"tags\":" ++ lowerTagsJson out.tags ++
                      ",\"tunes\":" ++ tuneDeclsJson out.tunes ++ extra ++ "}")
                    return 0
          -- Explicit `--internal-core-ir` opt-in: Phase 1–21 imperative CoreAST path.
          let hasTrace := (flagVal args "--trace").isSome || (flagVal args "--trace-file").isSome
          let hasTarget := (flagVal args "--target").isSome
          let hasKernel := (flagVal args "--kernel").isSome
          if (hasTarget && hasTrace) || (hasKernel && !hasTarget) then do
            IO.println "{\"ok\":false,\"stage\":\"args\"}"
            IO.Process.exit 1
          -- Optional explicit Lean per-target schedule lookup (`--target <cpu> --kernel <name>`).
          let targetRes ←
            match flagVal args "--target" with
            | none => pure (some (none : Option (CpuTarget × String)))
            | some tName =>
                match CpuTarget.ofString tName, flagVal args "--kernel" with
                | some tgt, some kn => pure (some (some (tgt, kn)))
                | _, _ => pure none
          match targetRes with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"target-parse\"}"
              IO.Process.exit 1
          | some (some (tgt, kn)) => do
              let outOpt :=
                match oraclePipeline source with
                | none => none
                | some (prog, tableBytes) =>
                    compileWithSchedule { prog with tableBytes := tableBytes }
                      defaultTargetSchedules tgt kn strictProd
              match outOpt with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"compile\",\"target\":\"" ++
                    escapeJson tgt.name ++ "\",\"kernel\":\"" ++ escapeJson kn ++
                    "\",\"strictProd\":" ++ boolStr strictProd ++ "}")
                  IO.Process.exit 1
              | some out => do
                  let modeStr := match out.mode with
                    | .optimized => "optimized"
                    | .fallbackDev => "fallback_dev"
                  let bs := byteList out.wasm
                  match flagVal args "--out" with
                  | some outPath => do
                      IO.FS.writeBinFile outPath out.wasm
                      IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeStr ++
                        "\",\"target\":\"" ++ escapeJson tgt.name ++
                        "\",\"kernel\":\"" ++ escapeJson kn ++
                        "\",\"wasmBytes\":" ++ toString bs.length ++
                        ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                      return 0
                  | none => do
                      IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeStr ++
                        "\",\"target\":\"" ++ escapeJson tgt.name ++
                        "\",\"kernel\":\"" ++ escapeJson kn ++
                        "\",\"wasmBytes\":" ++ toString bs.length ++
                        ",\"wasmHex\":\"" ++ hexEncode bs ++ "\"}")
                      return 0
          | some none => do
              let traceOpt ←
                match flagVal args "--trace", flagVal args "--trace-file" with
                | some tStr, _ =>
                    match parseRewriteTrace tStr with
                    | some tr => pure (some (some tr))
                    | none => pure none
                | none, some tf => do
                    match ← readFileBytes tf with
                    | none => pure none
                    | some bs =>
                        let txt := String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))
                        match parseRewriteTrace txt with
                        | some tr => pure (some (some tr))
                        | none => pure none
                | none, none => pure (some none)
              match traceOpt with
              | none => do
                  IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
                  IO.Process.exit 1
              | some tr? => do
                  match compileSourceProd source tr? strictProd hotKernels with
                  | none => do
                      IO.println ("{\"ok\":false,\"stage\":\"compile\",\"strictProd\":" ++
                        boolStr strictProd ++ "}")
                      IO.Process.exit 1
                  | some out => do
                      let modeStr := match out.mode with
                        | .optimized => "optimized"
                        | .fallbackDev => "fallback_dev"
                      let bs := byteList out.wasm
                      match flagVal args "--out" with
                      | some outPath => do
                          IO.FS.writeBinFile outPath out.wasm
                          IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeStr ++
                            "\",\"wasmBytes\":" ++ toString bs.length ++
                            ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                          return 0
                      | none => do
                          IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeStr ++
                            "\",\"wasmBytes\":" ++ toString bs.length ++
                            ",\"wasmHex\":\"" ++ hexEncode bs ++ "\"}")
                          return 0

def exportRulesCmd : IO UInt32 := do
  IO.println exportRewriteCatalogJson
  return 0

def exportRvsdgCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "export-rvsdg --source F [--internal-core-ir]"
  | some sp => do
      let internalCoreIr := hasFlag args "--internal-core-ir"
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some source => do
          if !internalCoreIr then do
            match declLex source with
            | none => do
                IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
                IO.Process.exit 1
            | some toks => do
                match declParse toks with
                | none => do
                    IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
                    IO.Process.exit 1
                | some (prog, _) => do
                    match lowerDecl prog with
                    | none => do
                        IO.println "{\"ok\":false,\"stage\":\"lower-decl\"}"
                        IO.Process.exit 1
                    | some res => do
                        let baseJson := exportRvsdgJson (lowerProg res.core)
                        let metaJson :=
                          ",\"declMeta\":{\"world\":\"" ++ escapeJson prog.name ++
                          "\",\"layout\":" ++ layoutJson res.layout ++
                          ",\"tags\":" ++ lowerTagsJson res.tags ++
                          ",\"tunes\":" ++ tuneDeclsJson (extractTuneDecls prog) ++ "}}"
                        let cs := baseJson.toList
                        let trimmed := if baseJson.endsWith "}" then String.ofList cs.dropLast else baseJson
                        IO.println (trimmed ++ metaJson)
                        return 0
          else do
            match oraclePipeline source with
            | none => do
                IO.println "{\"ok\":false,\"stage\":\"pipeline\"}"
                IO.Process.exit 1
            | some (prog, tableBytes) => do
                let prog' := { prog with tableBytes := tableBytes }
                IO.println (exportRvsdgJson (lowerProg prog'))
                return 0

/-- Format a 64-bit unsigned integer as 16 lowercase hex digits. -/
def hexU64 (n : Nat) : String :=
  let rec go (k : Nat) (v : Nat) (acc : List Char) : List Char :=
    match k with
    | 0 => acc
    | k' + 1 => go k' (v / 16) (hexDigit (v % 16) :: acc)
  String.ofList (go 16 n [])

/-- One worker command line: returns the output lines. -/
def workerStep (tokens : List String) : Option (List String) :=
  match tokens with
  | [] => some []
  | ["quit"] => none
  | ["export-rules"] => some [exportRewriteCatalogJson]
  | "compile" :: hs :: strictS :: rest =>
      match hexDecode hs with
      | some src =>
          let strictProd := strictS == "strict" || strictS == "true" || strictS == "1"
          let trOpt : Option (Option RewriteTrace) :=
            match rest.head? with
            | none => some none
            | some "-" => some none
            | some trStr => (parseRewriteTrace trStr).map some
          let hotKernels : List String :=
            match rest[1]? with
            | none => []
            | some "-" => []
            | some hkStr => (hkStr.splitOn ",").filter (fun nm => !nm.isEmpty)
          let internalCoreIr := match rest[2]? with
            | some "core" | some "--internal-core-ir" => true
            | _ => false
          match trOpt with
          | none => some ["{\"ok\":false,\"stage\":\"trace-parse\"}"]
          | some tr? =>
              if internalCoreIr then
                match compileSourceProd (ofBytesList src) tr? strictProd hotKernels with
                | none => some ["{\"ok\":false,\"stage\":\"compile\",\"strictProd\":" ++ boolStr strictProd ++ "}"]
                | some out =>
                    let modeStr := match out.mode with | .optimized => "optimized" | .fallbackDev => "fallback_dev"
                    let bs := byteList out.wasm
                    some ["{\"ok\":true,\"surface\":\"internal_core_ir\",\"mode\":\"" ++ modeStr ++ "\",\"wasmBytes\":" ++
                      toString bs.length ++ ",\"wasmHex\":\"" ++ hexEncode bs ++ "\"}"]
              else
                match compileDeclSource (ofBytesList src) (tr?.getD []) strictProd hotKernels with
                | none => some ["{\"ok\":false,\"stage\":\"decl-compile\",\"strictProd\":" ++ boolStr strictProd ++ "}"]
                | some out =>
                    let modeStr := match out.mode with | .optimized => "optimized" | .fallbackDev => "fallback_dev"
                    let bs := byteList out.wasm
                    some ["{\"ok\":true,\"surface\":\"declarative\",\"world\":\"" ++ escapeJson out.worldName ++
                      "\",\"mode\":\"" ++ modeStr ++ "\",\"layout\":" ++ layoutJson out.layout ++
                      ",\"wasmBytes\":" ++ toString bs.length ++ ",\"wasmHex\":\"" ++ hexEncode bs ++
                      "\",\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit out.wgsl) ++ "}"]
      | none => some ["{\"ok\":false,\"stage\":\"hex\"}"]
  | "gen" :: seedS :: countS :: depthS :: _ =>
      match parseNat seedS, parseNat countS, parseNat depthS with
      | some seed, some count, some depth =>
          if 10000 < depth then
            some ["{\"ok\":false,\"error\":\"bad-args\"}"]
          else
            some ((List.range count).map (fun i => genLine (seed + i) depth))
      | _, _, _ => some ["{\"ok\":false,\"error\":\"bad-args\"}"]
  | "eval" :: hs :: ht :: hi :: rest =>
      match hexDecode hs, hexDecode ht, hexDecode hi with
      | some src, some st, some ib =>
          let fnName := rest.head?
          let fuel := match rest[1]? with
            | some fs => (parseNat fs).getD comptimeFuel
            | none => comptimeFuel
          match evalPipeline (ofBytesList src) (ofBytesList st)
              (ofBytesList ib) fuel fnName with
          | some out => some [evalJson out]
          | none => some ["{\"ok\":false,\"stage\":\"pipeline\"}"]
      | _, _, _ => some ["{\"ok\":false,\"stage\":\"hex\"}"]
  | "parse-check" :: hx :: _ =>
      match hexDecode hx with
      | some bs =>
          some ["{\"ok\":" ++
            boolStr (parseCheck (ofBytesList bs)) ++ "}"]
      | none => some ["{\"ok\":false,\"stage\":\"hex\"}"]
  | "lower-decl" :: hs :: hst :: hin :: ticksS :: _ =>
      match hexDecode hs, hexDecode hst, hexDecode hin, parseNat ticksS with
      | some srcBs, some stBs, some inBs, some nTicks =>
          let ticks := if nTicks == 0 then 1 else nTicks
          match declLex (ofBytesList srcBs) with
          | none => some ["{\"ok\":false,\"stage\":\"decl-lex\"}"]
          | some toks =>
              match declParse toks with
              | none => some ["{\"ok\":false,\"stage\":\"decl-parse\"}"]
              | some (prog, _) =>
                  match lowerDecl prog with
                  | none =>
                      let rep := checkDeclProgReport prog
                      some ["{\"ok\":false,\"stage\":\"lower-decl\",\"firstFailure\":\"" ++
                        escapeJson rep.firstFailure ++ "\"}"]
                  | some res =>
                      let L := res.layout
                      let base := withTableLayout L res.core (defaultMemLayout L)
                      let stPadded := (stBs ++ List.replicate L.stateBytes 0).take L.stateBytes
                      let inPadded := (inBs ++ List.replicate L.inputBytes 0).take L.inputBytes
                      let m0 : Mem :=
                        { base with
                          state := ofBytesList stPadded
                          input := ofBytesList inPadded }
                      let fuel := Nat.max 16384 (L.stateBytes * 2)
                      let rec runTicks (k : Nat) (mD mC mW : Mem) (vD vC vW : Val) :
                          Option (Mem × Mem × Mem × Val × Val × Val) :=
                        match k with
                        | 0 => some (mD, mC, mW, vD, vC, vW)
                        | k' + 1 =>
                            match evalDeclStep prog mD,
                                  evalStep res.core "step_world" mC fuel,
                                  evalWgslStep res.wgsl "step_world" mW fuel with
                            | some (mD', vD'), some (mC', _, vC'), some (mW', vW') =>
                                runTicks k' mD' mC' mW' (.scalar vD') vC' vW'
                            | _, _, _ => none
                      let wasmBytes := compileDevLayoutBytes L false res.core
                      let wgslText := emitWgslText res.wgsl "step_world"
                      match runTicks ticks m0 m0 m0 .voidVal .voidVal .voidVal with
                      | none => some ["{\"ok\":false,\"stage\":\"eval-ticks\"}"]
                      | some (mD, mC, mW, vD, vC, vW) =>
                          let hD := (stateHash mD).toNat
                          let hC := (stateHash mC).toNat
                          let hW := (stateHash mW).toNat
                          let oD := hexEncode (byteList mD.output)
                          let oC := hexEncode (byteList mC.output)
                          let oW := hexEncode (byteList mW.output)
                          let rD := match vD with | .scalar b => b.toNat | _ => 0
                          let rC := match vC with | .scalar b => b.toNat | _ => 0
                          let rW := match vW with | .scalar b => b.toNat | _ => 0
                          let matchDC := (hD == hC) && (oD == oC) && (rD == rC)
                          let matchCW := (hC == hW) && (oC == oW) && (rC == rW)
                          some ["{\"ok\":true,\"world\":\"" ++ escapeJson prog.name ++
                            "\",\"layout\":{\"stateBytes\":" ++ toString L.stateBytes ++
                            ",\"inputBytes\":" ++ toString L.inputBytes ++
                            ",\"tableBytes\":" ++ toString L.tableBytes ++
                            ",\"outputBytes\":" ++ toString L.outputBytes ++
                            ",\"evalBytes\":" ++ toString L.evalBytes ++
                            ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                            "},\"tableHex\":\"" ++ hexEncode (byteList m0.table) ++
                            "\",\"wasmHex\":\"" ++ hexEncode (byteList wasmBytes) ++
                            "\",\"wgsl\":\"" ++ escapeJson wgslText ++
                            "\",\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit res.wgsl) ++
                            ",\"directLowerable\":" ++ boolStr (progDirectLowerable res.slotMap prog) ++
                            ",\"ticks\":" ++ toString ticks ++
                            ",\"declStateHash\":\"" ++ hexU64 hD ++
                            "\",\"coreStateHash\":\"" ++ hexU64 hC ++
                            "\",\"wgslStateHash\":\"" ++ hexU64 hW ++
                            "\",\"declOutputHex\":\"" ++ oD ++
                            "\",\"coreOutputHex\":\"" ++ oC ++
                            "\",\"wgslOutputHex\":\"" ++ oW ++
                            "\",\"declRet\":" ++ toString rD ++
                            ",\"coreRet\":" ++ toString rC ++
                            ",\"wgslRet\":" ++ toString rW ++
                            ",\"declMatchesCore\":" ++ boolStr matchDC ++
                            ",\"coreMatchesWgsl\":" ++ boolStr matchCW ++ "}"]
      | _, _, _, _ => some ["{\"ok\":false,\"stage\":\"hex\"}"]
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

def godelCheckCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--trace" with
  | some sp, some trStr => do
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some source => do
          match oraclePipeline source with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"pipeline\"}"
              IO.Process.exit 1
          | some (prog, tableBytes) => do
              let cur : CoreProg := { prog with tableBytes := tableBytes }
              match parseRewriteTrace trStr with
              | none => do
                  IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
                  IO.Process.exit 1
              | some tr => do
                  let fg := (flagVal args "--floor-guard").getD ""
                  let en := (flagVal args "--entry").getD ""
                  let ec := (flagVal args "--energy-fn").getD ""
                  let maxE := ((flagVal args "--max-erased").bind parseNat).getD 0
                  let constraint : LayerAConstraint :=
                    { floorGuardFn := fg
                      entryFn := en
                      requireFloorBeforeOutput := fg != ""
                      energyConservedFn := ec
                      maxErasedBits := maxE
                      requiredTablePrefix := [] }
                  match godelSwitchCheck cur tr constraint with
                  | none => do
                      IO.println "{\"ok\":false,\"stage\":\"godel-reject\"}"
                      IO.Process.exit 1
                  | some cand => do
                      let wasm := compileDevLayoutBytes MemoryLayout.defaultMicro true cand
                      let bs := byteList wasm
                      match flagVal args "--out" with
                      | some outPath => do
                          IO.FS.writeBinFile outPath wasm
                          IO.println ("{\"ok\":true,\"mode\":\"godel_verified\",\"wasmBytes\":" ++
                            toString bs.length ++ ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                          return 0
                      | none => do
                          IO.println ("{\"ok\":true,\"mode\":\"godel_verified\",\"wasmBytes\":" ++
                            toString bs.length ++ ",\"wasmHex\":\"" ++ hexEncode bs ++ "\"}")
                          return 0
  | _, _ => usage "godel-check --source F --trace TR [--floor-guard G] [--entry E] [--energy-fn M] [--max-erased N] [--out W]"

def compileWgslCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "compile-wgsl --source F [--entry E] [--trace TR | --trace-file TF] [--strict-prod] [--hot-kernel K1,K2] [--out W] [--internal-core-ir]"
  | some sp => do
      let internalCoreIr := hasFlag args "--internal-core-ir"
      let strictProd := hasFlag args "--strict-prod"
      let hotKernels : List String :=
        match flagVal args "--hot-kernel" with
        | none => []
        | some s => (s.splitOn ",").filter (fun nm => !nm.isEmpty)
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some source => do
          if !internalCoreIr then do
            let traceStrOpt ←
              match flagVal args "--trace-file" with
              | some tfp => do
                  match ← readFileBytes tfp with
                  | some bs => pure (some (String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))))
                  | none => do
                      IO.println "{\"ok\":false,\"stage\":\"trace-io\"}"
                      IO.Process.exit 1
              | none => pure (flagVal args "--trace")
            let tr ← match traceStrOpt with
              | none => pure []
              | some trStr =>
                  match parseRewriteTrace trStr with
                  | some t => pure t
                  | none => do
                      IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
                      IO.Process.exit 1
            match compileDeclSource source tr strictProd hotKernels with
            | none => do
                IO.println ("{\"ok\":false,\"stage\":\"decl-compile-wgsl\",\"strictProd\":" ++
                  boolStr strictProd ++
                  ",\"hint\":\"declarative .Wrela 2.0 required by default; pass --internal-core-ir for raw CoreAST\"}")
                IO.Process.exit 1
            | some out => do
                let sh := out.wgsl
                let entryFnReq := (flagVal args "--entry").getD ""
                let resolvedEntry := if !entryFnReq.isEmpty then entryFnReq else "step_world"
                let wgslText := emitWgslText sh resolvedEntry
                let audited := wgslZeroFloatAudit sh
                let modeStr := match out.mode with | .optimized => "optimized" | .fallbackDev => "fallback_dev"
                match flagVal args "--out" with
                | some outPath => do
                    IO.FS.writeFile outPath wgslText
                    IO.println ("{\"ok\":true,\"surface\":\"declarative\",\"world\":\"" ++
                      escapeJson out.worldName ++ "\",\"mode\":\"" ++ modeStr ++
                      "\",\"layout\":" ++ layoutJson out.layout ++
                      ",\"wgslZeroFloatAudit\":" ++ boolStr audited ++
                      ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                      "\",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                      ",\"fnCount\":" ++ toString sh.fns.length ++
                      ",\"bindings\":" ++ toString sh.bindings.length ++
                      ",\"tags\":" ++ lowerTagsJson out.tags ++
                      ",\"tunes\":" ++ tuneDeclsJson out.tunes ++
                      ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                    return 0
                | none => do
                    IO.println ("{\"ok\":true,\"surface\":\"declarative\",\"world\":\"" ++
                      escapeJson out.worldName ++ "\",\"mode\":\"" ++ modeStr ++
                      "\",\"layout\":" ++ layoutJson out.layout ++
                      ",\"wgslZeroFloatAudit\":" ++ boolStr audited ++
                      ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                      "\",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                      ",\"fnCount\":" ++ toString sh.fns.length ++
                      ",\"bindings\":" ++ toString sh.bindings.length ++
                      ",\"tags\":" ++ lowerTagsJson out.tags ++
                      ",\"tunes\":" ++ tuneDeclsJson out.tunes ++
                      ",\"wgsl\":\"" ++ escapeJson wgslText ++ "\"}")
                    return 0
          match oraclePipeline source with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"pipeline\"}"
              IO.Process.exit 1
          | some (prog, tableBytes) => do
              let cur : CoreProg := { prog with tableBytes := tableBytes }
              let traceStrOpt ←
                match flagVal args "--trace-file" with
                | some tfp => do
                    match ← readFileBytes tfp with
                    | some bs => pure (some (String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))))
                    | none => do
                        IO.println "{\"ok\":false,\"stage\":\"trace-io\"}"
                        IO.Process.exit 1
                | none => pure (flagVal args "--trace")
              let finalProg ←
                match traceStrOpt with
                | none => pure cur
                | some trStr =>
                    match parseRewriteTrace trStr with
                    | none => do
                        IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
                        IO.Process.exit 1
                    | some tr =>
                        match replayRewrites (lowerProg cur) tr with
                        | none => do
                            IO.println "{\"ok\":false,\"stage\":\"trace-replay\"}"
                            IO.Process.exit 1
                        | some r' =>
                            let cand := { liftProg r' with tableBytes := tableBytes }
                            match compileProdLayout MemoryLayout.defaultMicro cur (some (cand, tr)) true [] with
                            | some out => pure out.core
                            | none => do
                                IO.println "{\"ok\":false,\"stage\":\"prod-reject\"}"
                                IO.Process.exit 1
              match compileWgsl finalProg with
              | none => do
                  IO.println "{\"ok\":false,\"stage\":\"compile-wgsl\"}"
                  IO.Process.exit 1
              | some sh => do
                  let entryFnReq := (flagVal args "--entry").getD ""
                  let resolvedEntry :=
                    if !entryFnReq.isEmpty then entryFnReq
                    else match sh.fns.find? (fun f => f.kind == .step) with
                      | some f => f.name
                      | none => match sh.fns.head? with
                        | some f => f.name
                        | none => ""
                  let wgslText := emitWgslText sh resolvedEntry
                  let audited := wgslZeroFloatAudit sh
                  match flagVal args "--out" with
                  | some outPath => do
                      IO.FS.writeFile outPath wgslText
                      IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"wgslZeroFloatAudit\":" ++ boolStr audited ++
                        ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                        "\",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                        ",\"fnCount\":" ++ toString sh.fns.length ++
                        ",\"bindings\":" ++ toString sh.bindings.length ++
                        ",\"out\":\"" ++ escapeJson outPath ++ "\"}")
                      return 0
                  | none => do
                      IO.println ("{\"ok\":true,\"surface\":\"internal_core_ir\",\"wgslZeroFloatAudit\":" ++ boolStr audited ++
                        ",\"entryFn\":\"" ++ escapeJson resolvedEntry ++
                        "\",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                        ",\"fnCount\":" ++ toString sh.fns.length ++
                        ",\"bindings\":" ++ toString sh.bindings.length ++
                        ",\"wgsl\":\"" ++ escapeJson wgslText ++ "\"}")
                      return 0

/-- Phase 22: declarative `.Wrela 2.0` front-end parser CLI (`parse-decl --source F`). -/
def parseDeclCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "parse-decl --source F"
  | some sp => do
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some bs => do
          match declLex bs with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              IO.Process.exit 1
          | some toks => do
              match declParse toks with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"decl-parse\",\"tokenCount\":" ++ toString toks.length ++ "}")
                  IO.Process.exit 1
              | some (prog, mask) => do
                  let cov := mask &&& declAllGrammarBits
                  let full := cov == declAllGrammarBits
                  IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson prog.name ++
                    "\",\"items\":" ++ toString prog.items.length ++
                    ",\"tokens\":" ++ toString toks.length ++
                    ",\"covMask\":\"0x" ++ hexU64 cov.toNat ++
                    "\",\"fullCoverage\":" ++ boolStr full ++ "}")
                  return 0

/-- Phase 22: hostile-rendering round-trip & grammar-coverage batch verifier
    (`decl-gen-cov --seed N --count K [--emit-source P]`). -/
def declGenCovCmd (args : List String) : IO UInt32 := do
  let startSeed := (flagVal args "--seed").bind parseNat |>.getD 0
  let count := (flagVal args "--count").bind parseNat |>.getD 1
  match flagVal args "--emit-source" with
  | some outPath => do
      let bs := declRenderBytes (declGenProg startSeed) startSeed
      IO.FS.writeBinFile outPath bs
  | none => pure ()
  match declGenBatchCov startSeed count with
  | none => do
      IO.println "{\"ok\":false,\"stage\":\"decl-gen-roundtrip\"}"
      IO.Process.exit 1
  | some (mask, okCount) => do
      let cov := mask &&& declAllGrammarBits
      let full := cov == declAllGrammarBits
      IO.println ("{\"ok\":" ++ boolStr (okCount == count) ++
        ",\"startSeed\":" ++ toString startSeed ++
        ",\"count\":" ++ toString okCount ++
        ",\"covMask\":\"0x" ++ hexU64 cov.toNat ++
        "\",\"expectedMask\":\"0x" ++ hexU64 declAllGrammarBits.toNat ++
        "\",\"fullCoverage\":" ++ boolStr full ++ "}")
      if okCount == count && full then return 0 else IO.Process.exit 1

/-- Phase 23: declarative `.Wrela 2.0` static type, index-set, clock, shear, flux,
    SOAC, capacity, and locality checker CLI (`check-decl --source F`). -/
def checkDeclCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "check-decl --source F"
  | some sp => do
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some bs => do
          match declLex bs with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              IO.Process.exit 1
          | some toks => do
              match declParse toks with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"decl-parse\",\"tokenCount\":" ++ toString toks.length ++ "}")
                  IO.Process.exit 1
              | some (prog, _) => do
                  let rep := checkDeclProgReport prog
                  IO.println ("{\"ok\":" ++ boolStr rep.ok ++
                    ",\"world\":\"" ++ escapeJson prog.name ++
                    "\",\"envOk\":" ++ boolStr rep.envOk ++
                    ",\"indexBoundsOk\":" ++ boolStr rep.indexBoundsOk ++
                    ",\"stepPurityOk\":" ++ boolStr rep.stepPurityOk ++
                    ",\"clocksOk\":" ++ boolStr rep.clocksOk ++
                    ",\"shearOk\":" ++ boolStr rep.shearOk ++
                    ",\"fluxOk\":" ++ boolStr rep.fluxOk ++
                    ",\"soacOk\":" ++ boolStr rep.soacOk ++
                    ",\"poolChannelOk\":" ++ boolStr rep.poolChannelOk ++
                    ",\"plasticityOk\":" ++ boolStr rep.plasticityOk ++
                    ",\"localityOk\":" ++ boolStr rep.localityOk ++
                    ",\"inferredLocality\":" ++ toString rep.inferredLocality ++
                    ",\"firstFailure\":\"" ++ escapeJson rep.firstFailure ++ "\"}")
                  if rep.ok then return 0 else IO.Process.exit 1

/-- Render `DeclSlotMap` allocated segment byte offsets as JSON so callers never hardcode offsets. -/
def slotMapJson (sm : DeclSlotMap) : String :=
  let fieldsJ := "[" ++ String.intercalate "," (sm.fields.map fun fs =>
    "{\"name\":\"" ++ escapeJson fs.name ++ "\",\"off\":" ++ toString fs.off ++
    ",\"card\":" ++ toString fs.card ++ ",\"bytes\":" ++ toString fs.bytes ++
    ",\"initVal\":" ++ toString fs.initVal ++ "}") ++ "]"
  let entJ := "[" ++ String.intercalate "," (sm.entityFields.map fun efs =>
    "{\"entity\":\"" ++ escapeJson efs.entityName ++ "\",\"field\":\"" ++ escapeJson efs.fieldName ++
    "\",\"off\":" ++ toString efs.off ++ ",\"card\":" ++ toString efs.card ++
    ",\"bytes\":" ++ toString efs.bytes ++ "}") ++ "]"
  let poolsJ := "[" ++ String.intercalate "," (sm.pools.map fun ps =>
    "{\"name\":\"" ++ escapeJson ps.name ++ "\",\"countOff\":" ++ toString ps.countOff ++
    ",\"activeOff\":" ++ toString ps.activeOff ++ ",\"dataOff\":" ++ toString ps.dataOff ++
    ",\"maxCap\":" ++ toString ps.maxCap ++ "}") ++ "]"
  let chansJ := "[" ++ String.intercalate "," (sm.channels.map fun cs =>
    "{\"name\":\"" ++ escapeJson cs.name ++ "\",\"headOff\":" ++ toString cs.headOff ++
    ",\"dataOff\":" ++ toString cs.dataOff ++ ",\"cap\":" ++ toString cs.cap ++
    ",\"isOutput\":" ++ boolStr (cs.dir == .output) ++ "}") ++ "]"
  let corticesJ := "[" ++ String.intercalate "," (sm.cortices.map fun cs =>
    "{\"name\":\"" ++ escapeJson cs.name ++ "\",\"stateOff\":" ++ toString cs.stateOff ++
    ",\"tableOff\":" ++ toString cs.tableOff ++ "}") ++ "]"
  let shapesJ := "[" ++ String.intercalate "," (sm.shapes.map fun ss =>
    "{\"name\":\"" ++ escapeJson ss.name ++ "\",\"tableOff\":" ++ toString ss.tableOff ++ "}") ++ "]"
  "{\"usedStateBytes\":" ++ toString sm.usedStateBytes ++
  ",\"fields\":" ++ fieldsJ ++
  ",\"entityFields\":" ++ entJ ++
  ",\"pools\":" ++ poolsJ ++
  ",\"channels\":" ++ chansJ ++
  ",\"cortices\":" ++ corticesJ ++
  ",\"shapes\":" ++ shapesJ ++ "}"

/-- Phase 24: certified declarative lowering CLI
    (`lower-decl --source F [--emit-wasm P] [--emit-wgsl P] [--emit-tags P]
      [--eval-state HEX] [--eval-input HEX] [--ticks N] [--fuel N] [--eval-fn NAME]`). -/
def lowerDeclCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "lower-decl --source F [--emit-wasm P] [--emit-wgsl P] [--emit-tags P] [--eval-state HEX] [--eval-input HEX] [--ticks N] [--fuel N] [--eval-fn NAME]"
  | some sp => do
      match ← readFileBytes sp with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          IO.Process.exit 1
      | some bs => do
          match declLex bs with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              IO.Process.exit 1
          | some toks => do
              match declParse toks with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"decl-parse\",\"tokenCount\":" ++ toString toks.length ++ "}")
                  IO.Process.exit 1
              | some (prog, _) => do
                  match lowerDecl prog with
                  | none => do
                      let rep := checkDeclProgReport prog
                      IO.println ("{\"ok\":false,\"stage\":\"lower-decl\",\"world\":\"" ++
                        escapeJson prog.name ++ "\",\"firstFailure\":\"" ++
                        escapeJson rep.firstFailure ++ "\"}")
                      IO.Process.exit 1
                  | some res => do
                      let L := res.layout
                      let wasmBytes := compileDevLayoutBytes L false res.core
                      let wgslText := emitWgslText res.wgsl "step_world"
                      let tagsStr := lowerTagsJson res.tags
                      let smStr := slotMapJson res.slotMap
                      match flagVal args "--emit-wasm" with
                      | some wp => IO.FS.writeBinFile wp wasmBytes
                      | none => pure ()
                      match flagVal args "--emit-wgsl" with
                      | some gp => IO.FS.writeFile gp wgslText
                      | none => pure ()
                      match flagVal args "--emit-tags" with
                      | some tp => IO.FS.writeFile tp tagsStr
                      | none => pure ()
                      let fnNames := res.core.fns.map CoreFn.name
                      let wantEval := (flagVal args "--eval-state").isSome ||
                        (flagVal args "--eval-input").isSome ||
                        (flagVal args "--ticks").isSome ||
                        (flagVal args "--fuel").isSome ||
                        (flagVal args "--eval-fn").isSome
                      let mut evalExtra := ""
                      if wantEval then
                        let stBs ← match flagVal args "--eval-state" with
                          | none => pure []
                          | some hx =>
                              match hexDecode hx with
                              | some xs => pure xs
                              | none => do
                                  IO.println "{\"ok\":false,\"stage\":\"hex\",\"flag\":\"--eval-state\"}"
                                  IO.Process.exit 1
                        let inBs ← match flagVal args "--eval-input" with
                          | none => pure []
                          | some hx =>
                              match hexDecode hx with
                              | some xs => pure xs
                              | none => do
                                  IO.println "{\"ok\":false,\"stage\":\"hex\",\"flag\":\"--eval-input\"}"
                                  IO.Process.exit 1
                        let fuel ← match flagVal args "--fuel" with
                          | none => pure (Nat.max 16384 (L.stateBytes * 2))
                          | some fs =>
                              match parseNat fs with
                              | some n => pure (if n == 0 then 1 else n)
                              | none => do
                                  IO.println "{\"ok\":false,\"stage\":\"fuel\"}"
                                  IO.Process.exit 1
                        let nTicks ← match flagVal args "--ticks" with
                          | none => pure 1
                          | some ts =>
                              match parseNat ts with
                              | some n => pure (if n == 0 then 1 else n)
                              | none => do
                                  IO.println "{\"ok\":false,\"stage\":\"ticks\"}"
                                  IO.Process.exit 1
                        let base := withTableLayout L res.core (defaultMemLayout L)
                        let stPadded := (stBs ++ List.replicate L.stateBytes 0).take L.stateBytes
                        let inPadded := (inBs ++ List.replicate L.inputBytes 0).take L.inputBytes
                        let m0 : Mem :=
                          { base with
                            state := ofBytesList stPadded
                            input := ofBytesList inPadded }
                        match flagVal args "--eval-fn" with
                        | some fnName =>
                            match evalStep res.core fnName m0 fuel with
                            | none => do
                                IO.println ("{\"ok\":false,\"stage\":\"eval-fn\",\"fn\":\"" ++ escapeJson fnName ++ "\"}")
                                IO.Process.exit 1
                            | some (m1, _, rv) =>
                                let h0 := (stateHash m0).toNat
                                let h1 := (stateHash m1).toNat
                                let o0 := hexEncode (byteList m0.output)
                                let o1 := hexEncode (byteList m1.output)
                                let rNat := match rv with | .scalar b => b.toNat | _ => 0
                                evalExtra := ",\"evalFn\":\"" ++ escapeJson fnName ++
                                  "\",\"fuel\":" ++ toString fuel ++
                                  ",\"stateHashBefore\":\"" ++ hexU64 h0 ++
                                  "\",\"stateHashAfter\":\"" ++ hexU64 h1 ++
                                  "\",\"outputBefore\":\"" ++ o0 ++
                                  "\",\"outputAfter\":\"" ++ o1 ++
                                  "\",\"nonInterfering\":" ++ boolStr ((h0 == h1) && (o0 == o1)) ++
                                  ",\"ret\":" ++ toString rNat
                        | none =>
                            let rec runTicks (k : Nat) (mD mC mW : Mem) (vD vC vW : Val) :
                                Option (Mem × Mem × Mem × Val × Val × Val) :=
                              match k with
                              | 0 => some (mD, mC, mW, vD, vC, vW)
                              | k' + 1 =>
                                  match evalDeclStep prog mD,
                                        evalStep res.core "step_world" mC fuel,
                                        evalWgslStep res.wgsl "step_world" mW fuel with
                                  | some (mD', vD'), some (mC', _, vC'), some (mW', vW') =>
                                      runTicks k' mD' mC' mW' (.scalar vD') vC' vW'
                                  | _, _, _ => none
                            match runTicks nTicks m0 m0 m0 .voidVal .voidVal .voidVal with
                            | none => do
                                IO.println "{\"ok\":false,\"stage\":\"eval-ticks\"}"
                                IO.Process.exit 1
                            | some (mD, mC, mW, vD, vC, vW) =>
                                let hD := (stateHash mD).toNat
                                let hC := (stateHash mC).toNat
                                let hW := (stateHash mW).toNat
                                let oD := hexEncode (byteList mD.output)
                                let oC := hexEncode (byteList mC.output)
                                let oW := hexEncode (byteList mW.output)
                                let rD := match vD with | .scalar b => b.toNat | _ => 0
                                let rC := match vC with | .scalar b => b.toNat | _ => 0
                                let rW := match vW with | .scalar b => b.toNat | _ => 0
                                evalExtra := ",\"ticks\":" ++ toString nTicks ++
                                  ",\"fuel\":" ++ toString fuel ++
                                  ",\"declStateHash\":\"" ++ hexU64 hD ++
                                  "\",\"coreStateHash\":\"" ++ hexU64 hC ++
                                  "\",\"wgslStateHash\":\"" ++ hexU64 hW ++
                                  "\",\"declOutputHex\":\"" ++ oD ++
                                  "\",\"coreOutputHex\":\"" ++ oC ++
                                  "\",\"wgslOutputHex\":\"" ++ oW ++
                                  "\",\"declRet\":" ++ toString rD ++
                                  ",\"coreRet\":" ++ toString rC ++
                                  ",\"wgslRet\":" ++ toString rW ++
                                  ",\"declMatchesCore\":" ++ boolStr ((hD == hC) && (oD == oC) && (rD == rC)) ++
                                  ",\"coreMatchesWgsl\":" ++ boolStr ((hC == hW) && (oC == oW) && (rC == rW))
                      IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson prog.name ++
                        "\",\"layout\":{\"stateBytes\":" ++ toString L.stateBytes ++
                        ",\"inputBytes\":" ++ toString L.inputBytes ++
                        ",\"tableBytes\":" ++ toString L.tableBytes ++
                        ",\"outputBytes\":" ++ toString L.outputBytes ++
                        ",\"evalBytes\":" ++ toString L.evalBytes ++
                        ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                        "},\"wasmBytes\":" ++ toString (byteList wasmBytes).length ++
                        ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                        ",\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit res.wgsl) ++
                        ",\"directLowerable\":" ++ boolStr (progDirectLowerable res.slotMap prog) ++
                        ",\"wgslTaskPhases\":" ++ toString (extractDeclWgslTaskPhases res.slotMap prog).length ++
                        ",\"fns\":" ++ jsonStrArray fnNames ++
                        ",\"slotMap\":" ++ smStr ++
                        ",\"tags\":" ++ tagsStr ++ evalExtra ++ "}")
                      return 0

/-- Render `BundleManifest` as JSON for `crates/wrela-web`. -/
def bundleManifestJson (m : BundleManifest) : String :=
  let streamsJ := "[" ++ String.intercalate "," (m.opfsStreams.map fun s =>
    "{\"name\":\"" ++ escapeJson s.name ++ "\",\"maxBytes\":" ++ toString s.maxBytes ++
    ",\"persistent\":" ++ boolStr s.persistent ++ "}") ++ "]"
  "{\"bundleName\":\"" ++ escapeJson m.bundleName ++
  "\",\"worldName\":\"" ++ escapeJson m.worldName ++
  "\",\"budgetBytes\":" ++ toString m.budgetBytes ++
  ",\"bundleBytes\":" ++ toString m.bundleBytes ++
  ",\"growSecs\":" ++ toString m.growSecs ++
  ",\"growClock\":\"" ++ escapeJson m.growClock ++
  "\",\"primerPath\":\"" ++ escapeJson m.primerPath ++
  "\",\"lineageEvery\":" ++ toString m.lineageEvery ++
  ",\"seedUrlFormat\":\"" ++ escapeJson m.seedUrlFormat ++
  "\",\"wasmBytes\":" ++ toString m.wasmBytes ++
  ",\"wgslBytes\":" ++ toString m.wgslBytes ++
  ",\"safariRamCapBytes\":" ++ toString m.safariRamCapBytes ++
  ",\"opfsStreams\":" ++ streamsJ ++ "}"

/-- Phase 26: browser `SeedBundle` lowering & compile-time `< 2 MB` budget enforcement
    (`lower-bundle --source F [--payload-bytes N] [--trace T | --trace-file TF]
      [--strict-prod] [--hot-kernel K1,K2] [--out W] [--wgsl-out G] [--entry E]`). -/
def lowerBundleCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "lower-bundle --source F [--payload-bytes N] [--trace T | --trace-file TF] [--strict-prod] [--out W] [--wgsl-out G]"
  | some sp => do
      let strictProd := hasFlag args "--strict-prod"
      let hotKernels : List String :=
        match flagVal args "--hot-kernel" with
        | none => []
        | some s => (s.splitOn ",").filter (fun nm => !nm.isEmpty)
      let payloadBytes ←
        match flagVal args "--payload-bytes" with
        | none => pure 0
        | some ps =>
            match parseNat ps with
            | some n => pure n
            | none => do
                IO.println "{\"ok\":false,\"stage\":\"args\",\"flag\":\"--payload-bytes\"}"
                IO.Process.exit 1
      let traceOpt ←
        match flagVal args "--trace", flagVal args "--trace-file" with
        | some tStr, _ => pure (parseRewriteTrace tStr)
        | none, some tf => do
            match ← readFileBytes tf with
            | none => pure none
            | some bs =>
                let txt := String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))
                pure (parseRewriteTrace txt)
        | none, none => pure (some [])
      match traceOpt with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
          IO.Process.exit 1
      | some tr => do
          match ← readFileBytes sp with
          | none => do
              IO.println "{\"ok\":false,\"stage\":\"io\"}"
              IO.Process.exit 1
          | some bs => do
              match lowerBundleSource bs tr strictProd payloadBytes hotKernels with
              | none => do
                  IO.println ("{\"ok\":false,\"stage\":\"lower-bundle\",\"payloadBytes\":" ++
                    toString payloadBytes ++ ",\"maxBudgetBytes\":" ++
                    toString maxSeedBundleBudgetBytes ++ "}")
                  IO.Process.exit 1
              | some (out, man) => do
                  let entryFn := (flagVal args "--entry").getD "step_world"
                  let wgslText := emitWgslText out.wgsl entryFn
                  match flagVal args "--out" with
                  | some wp => IO.FS.writeBinFile wp out.wasm
                  | none => pure ()
                  match flagVal args "--wgsl-out" with
                  | some gp => IO.FS.writeFile gp wgslText
                  | none => pure ()
                  let modeStr := match out.mode with
                    | .optimized => "optimized"
                    | .fallbackDev => "fallback_dev"
                  let L := out.layout
                  IO.println ("{\"ok\":true,\"mode\":\"" ++ modeStr ++
                    "\",\"world\":\"" ++ escapeJson out.worldName ++
                    "\",\"layout\":{\"stateBytes\":" ++ toString L.stateBytes ++
                    ",\"inputBytes\":" ++ toString L.inputBytes ++
                    ",\"tableBytes\":" ++ toString L.tableBytes ++
                    ",\"outputBytes\":" ++ toString L.outputBytes ++
                    ",\"evalBytes\":" ++ toString L.evalBytes ++
                    ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                    "},\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit out.wgsl) ++
                    ",\"manifest\":" ++ bundleManifestJson { man with wgslBytes := wgslText.utf8ByteSize } ++
                    ",\"tags\":" ++ lowerTagsJson out.tags ++ "}")
                  return 0

/-- Phase 26: declarative proof-carrying Gödel Machine check
    (`decl-godel-check --source F --cand C [--trace T | --trace-file TF]
      [--strict-prod] [--hot-kernel K1,K2] [--floor-guard G] [--energy-fn E]
      [--max-erased N] [--out W] [--wgsl-out G] [--entry E]`). -/
def declGodelCheckCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--cand" with
  | some curPath, some candPath => do
      let strictProd := hasFlag args "--strict-prod"
      let hotKernels : List String :=
        match flagVal args "--hot-kernel" with
        | none => []
        | some s => (s.splitOn ",").filter (fun nm => !nm.isEmpty)
      let floorGuard := (flagVal args "--floor-guard").getD ""
      let energyFn := (flagVal args "--energy-fn").getD ""
      let entryFn := (flagVal args "--entry").getD "step_world"
      let maxErased ←
        match flagVal args "--max-erased" with
        | none => pure 0
        | some ns =>
            match parseNat ns with
            | some n => pure n
            | none => do
                IO.println "{\"ok\":false,\"stage\":\"args\",\"flag\":\"--max-erased\"}"
                IO.Process.exit 1
      let traceOpt ←
        match flagVal args "--trace", flagVal args "--trace-file" with
        | some tStr, _ => pure (parseRewriteTrace tStr)
        | none, some tf => do
            match ← readFileBytes tf with
            | none => pure none
            | some bs =>
                let txt := String.ofList ((byteList bs).map (fun b => Char.ofNat b.toNat))
                pure (parseRewriteTrace txt)
        | none, none => pure (some [])
      match traceOpt with
      | none => do
          IO.println "{\"ok\":false,\"stage\":\"trace-parse\"}"
          IO.Process.exit 1
      | some tr => do
          match ← readFileBytes curPath, ← readFileBytes candPath with
          | some curBs, some candBs => do
              let layerA : LayerAConstraint :=
                { floorGuardFn := floorGuard
                  entryFn := entryFn
                  requireFloorBeforeOutput := !floorGuard.isEmpty
                  energyConservedFn := energyFn
                  maxErasedBits := maxErased
                  requiredTablePrefix := [] }
              match declGodelSwitchSource curBs candBs tr strictProd layerA hotKernels with
              | none => do
                  IO.println "{\"ok\":false,\"stage\":\"decl-godel-check\"}"
                  IO.Process.exit 1
              | some gout => do
                  let wgslText := emitWgslText gout.candOut.wgsl entryFn
                  match flagVal args "--out" with
                  | some wp => IO.FS.writeBinFile wp gout.candOut.wasm
                  | none => pure ()
                  match flagVal args "--wgsl-out" with
                  | some gp => IO.FS.writeFile gp wgslText
                  | none => pure ()
                  let modeStr := match gout.candOut.mode with
                    | .optimized => "optimized"
                    | .fallbackDev => "fallback_dev"
                  let L := gout.candOut.layout
                  let fnNames := gout.candOut.core.fns.map CoreFn.name
                  IO.println ("{\"ok\":true,\"mode\":\"" ++ modeStr ++
                    "\",\"world\":\"" ++ escapeJson gout.candOut.worldName ++
                    "\",\"layoutPreserved\":" ++ boolStr gout.layoutPreserved ++
                    ",\"lawsPreserved\":" ++ boolStr gout.lawsPreserved ++
                    ",\"tuneOnlyMutation\":" ++ boolStr gout.tuneOnlyMutation ++
                    ",\"layout\":{\"stateBytes\":" ++ toString L.stateBytes ++
                    ",\"inputBytes\":" ++ toString L.inputBytes ++
                    ",\"tableBytes\":" ++ toString L.tableBytes ++
                    ",\"outputBytes\":" ++ toString L.outputBytes ++
                    ",\"evalBytes\":" ++ toString L.evalBytes ++
                    ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                    "},\"wasmBytes\":" ++ toString (byteList gout.candOut.wasm).length ++
                    ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                    ",\"wgslZeroFloatAudit\":" ++ boolStr (wgslZeroFloatAudit gout.candOut.wgsl) ++
                    ",\"fns\":" ++ jsonStrArray fnNames ++
                    ",\"tags\":" ++ lowerTagsJson gout.candOut.tags ++ "}")
                  return 0
          | _, _ => do
              IO.println "{\"ok\":false,\"stage\":\"io\"}"
              IO.Process.exit 1
  | _, _ => usage "decl-godel-check --source F --cand C [--trace T | --trace-file TF] [--strict-prod] [--out W] [--wgsl-out G]"

/-- Parse a signed decimal integer string (supporting optional leading `-`). -/
private def parseIntCli (s : String) : Option Int :=
  match s.toList with
  | '-' :: rest =>
      if rest.isEmpty then none
      else (parseNat (String.ofList rest)).map (fun n => -(Int.ofNat n))
  | _ => (parseNat s).map Int.ofNat

/-- Construct the exact masked `i32` LHS and RHS `RvsdgExpr` pair for a GPU miner
    candidate `(lhsOp, lhsImm, rhsMode, rhsImm, auxImm)`. -/
private def buildGpuCandidateExprs (lhsOp : Nat) (lhsImm : Int)
    (rhsMode : Nat) (rhsImm auxImm : Int) : Option (RvsdgExpr × RvsdgExpr) :=
  let toI32BV (z : Int) : BitVec 128 := Val.maskToWidth 32 (BitVec.ofInt 128 z)
  let mx : RvsdgExpr := .binop .i32 .band (.var "x") (.lit .i32 (BitVec.ofNat 128 0xffffffff))
  let litL : RvsdgExpr := .lit .i32 (toI32BV lhsImm)
  let litR : RvsdgExpr := .lit .i32 (toI32BV rhsImm)
  let litA : RvsdgExpr := .lit .i32 (toI32BV auxImm)
  let lhsOpt : Option RvsdgExpr :=
    match lhsOp with
    | 0 => some (.binop .i32 .add mx litL)
    | 1 => some (.binop .i32 .sub mx litL)
    | 2 => some (.binop .i32 .mul mx litL)
    | 3 => some (.binop .i32 .bxor mx litL)
    | 4 => some (.binop .i32 .band mx litL)
    | 5 => some (.binop .i32 .bor mx litL)
    | 6 => some (.binop .i32 .shl mx litL)
    | 7 => some (.binop .i32 .bxor (.binop .i32 .bxor mx litL) litL)
    | 8 => some (.binop .i32 .band (.binop .i32 .band mx litL) litA)
    | 9 => some (.binop .i32 .bxor mx mx)
    | 10 => some (.binop .i32 .sub mx mx)
    | 11 => some (.binop .i32 .mul litL mx)
    | _ => none
  let rhsOpt : Option RvsdgExpr :=
    match rhsMode with
    | 0 => some mx
    | 1 => some litR
    | 2 => some (.binop .i32 .shl mx litR)
    | 3 => some (.binop .i32 .band mx litR)
    | 4 => some (.binop .i32 .bxor mx litR)
    | 5 => some (.binop .i32 .band mx (.lit .i32 (Val.maskToWidth 32 (toI32BV lhsImm &&& toI32BV auxImm))))
    | _ => none
  match lhsOpt, rhsOpt with
  | some lhs, some rhs => some (lhs, rhs)
  | _, _ => none

/-- Evaluate an `RvsdgExpr` in Lean's exact semantics on a single `i32` input `x`. -/
private def evalI32CandidateInLean (e : RvsdgExpr) (x : Int) : Option Int :=
  let emptyMem : Mem :=
    { state := ByteArray.empty, input := ByteArray.empty, table := ByteArray.empty,
      output := ByteArray.empty, evalSeg := ByteArray.empty, scratch := ByteArray.empty }
  let env : Env := [("x", .scalar (Val.maskToWidth 32 (BitVec.ofInt 128 x)))]
  match evalRvsdgExpr .step [] env emptyMem e with
  | some (.scalar bv, _) => some (Val.toIntOf .i32 bv)
  | _ => none

/-- Phase 29 Lean 4 candidate certification command:
    `wrela-oracle certify-candidate --lhs-op N --lhs-imm Z --rhs-mode N --rhs-imm Z --aux-imm Z`
    Uses Lean's kernel-proved `applyTier1` across `tier1RuleCatalog` to certify whether a
    proved `Tier1Rule` rewrites `lhs` directly to `rhs`. On rejection, runs Lean's own
    `evalRvsdgExpr` over adversarial boundary probes to emit a Lean-evaluated counterexample! -/
def certifyCandidateCmd (args : List String) : IO UInt32 := do
  match flagVal args "--lhs-op", flagVal args "--lhs-imm",
        flagVal args "--rhs-mode", flagVal args "--rhs-imm", flagVal args "--aux-imm" with
  | some opS, some limS, some rmS, some rimS, some auxS =>
      match parseNat opS, parseIntCli limS, parseNat rmS, parseIntCli rimS, parseIntCli auxS with
      | some lhsOp, some lhsImm, some rhsMode, some rhsImm, some auxImm =>
          match buildGpuCandidateExprs lhsOp lhsImm rhsMode rhsImm auxImm with
          | none =>
              IO.println "{\"ok\":false,\"certified\":false,\"reason\":\"invalid candidate encoding\"}"
              return 1
          | some (lhs, rhs) =>
              -- Check whether ANY kernel-proved Tier1Rule transforms `lhs` directly into `rhs`
              let hit := tier1RuleCatalog.find? (fun entry =>
                match applyTier1 entry.2.1 lhs with
                | some out => out == rhs
                | none => false)
              match hit with
              | some entry =>
                  let guard := tier1RuleGuard entry.2.1
                  IO.println ("{\"ok\":true,\"certified\":true,\"rule\":\"" ++ escapeJson entry.1 ++
                    "\",\"lhs\":\"" ++ escapeJson entry.2.2.1 ++
                    "\",\"rhs\":\"" ++ escapeJson entry.2.2.2 ++
                    "\",\"guard\":\"" ++ escapeJson guard ++ "\"}")
                  return 0
              | none =>
                  -- Rejected by Lean kernel: find a Lean-evaluated counterexample where `evalRvsdgExpr` diverges
                  let probes : List Int :=
                    [1073741825, 1073741824, 2147483647, -2147483648, -2147483647,
                     -1073741825, 1001, 2147483646, -1, 0, 1, 2]
                  let cexOpt := probes.findSome? (fun px =>
                    match evalI32CandidateInLean lhs px, evalI32CandidateInLean rhs px with
                    | some lv, some rv => if lv != rv then some (px, lv, rv) else none
                    | _, _ => none)
                  match cexOpt with
                  | some (px, lv, rv) =>
                      let reason :=
                        "Lean kernel applyTier1 rejected candidate; Lean evalRvsdgExpr diverged at x=" ++
                        toString px ++ " (lhs=" ++ toString lv ++ ", rhs=" ++ toString rv ++ ")"
                      IO.println ("{\"ok\":true,\"certified\":false,\"cexX\":" ++ toString px ++
                        ",\"lhsVal\":" ++ toString lv ++ ",\"rhsVal\":" ++ toString rv ++
                        ",\"reason\":\"" ++ escapeJson reason ++ "\"}")
                      return 0
                  | none =>
                      let reason := "Lean kernel applyTier1 rejected candidate: no certified Tier1Rule proves lhs -> rhs"
                      IO.println ("{\"ok\":true,\"certified\":false,\"cexX\":null,\"lhsVal\":null,\"rhsVal\":null,\"reason\":\"" ++
                        escapeJson reason ++ "\"}")
                      return 0
      | _, _, _, _, _ => usage "certify-candidate --lhs-op N --lhs-imm Z --rhs-mode N --rhs-imm Z --aux-imm Z"
  | _, _, _, _, _ => usage "certify-candidate --lhs-op N --lhs-imm Z --rhs-mode N --rhs-imm Z --aux-imm Z"

/-- Build a concrete masked `i32` witness expression for an `i32` Tier1Rule so
    `promoteDefectCombinator` (via `godelSwitchCheck`) can genuinely replay & certify it. -/
private def i32WitnessExprForRule (r : Tier1Rule) : Option CoreExpr :=
  let mx : CoreExpr := .binop .i32 .band (.var "x") (.lit .i32 (BitVec.ofNat 128 0xffffffff))
  let k : CoreExpr := .lit .i32 (BitVec.ofNat 128 0x09249249)
  match r with
  | .addI32ZeroR => some (.binop .i32 .add mx (.lit .i32 0))
  | .addI32ZeroL => some (.binop .i32 .add (.lit .i32 0) mx)
  | .subI32ZeroR => some (.binop .i32 .sub mx (.lit .i32 0))
  | .mulI32OneR => some (.binop .i32 .mul mx (.lit .i32 1))
  | .mulI32OneL => some (.binop .i32 .mul (.lit .i32 1) mx)
  | .xorI32ZeroR => some (.binop .i32 .bxor mx (.lit .i32 0))
  | .orI32ZeroR => some (.binop .i32 .bor mx (.lit .i32 0))
  | .shlI32Zero => some (.binop .i32 .shl mx (.lit .i32 0))
  | .xorI32CancelR => some (.binop .i32 .bxor (.binop .i32 .bxor mx k) k)
  | .xorSelf => some (.binop .i32 .bxor mx mx)
  | .subSelf => some (.binop .i32 .sub mx mx)
  | .andZeroR => some (.binop .i32 .band mx (.lit .i32 0))
  | .fix16MulZeroR => some (.binop .i32 .mul mx (.lit .i32 0))
  | .andMaskFold => some (.binop .i32 .band (.binop .i32 .band mx (.lit .i32 255)) (.lit .i32 15))
  | _ => none

/-- Phase 29 DreamCoder combinator promotion command:
    `wrela-oracle promote-combinator --name NAME --rules r1,r2,...`
    Verifies every rule is a certified `i32` Tier1Rule and runs Lean's real
    `promoteDefectCombinator` (`godelSwitchCheck`) on a witness `CoreProg`! -/
def promoteCombinatorCmd (args : List String) : IO UInt32 := do
  match flagVal args "--name", flagVal args "--rules" with
  | some name, some rulesCsv =>
      if name.isEmpty || rulesCsv.isEmpty then
        IO.println "{\"ok\":false,\"promoted\":false,\"reason\":\"empty name or rules\"}"
        return 1
      let ruleNames := (rulesCsv.splitOn ",").filter (fun s => !s.isEmpty)
      let pairsOpt := ruleNames.mapM (fun rn =>
        match tier1RuleOfName rn with
        | none => none
        | some r => (i32WitnessExprForRule r).map (fun ex => (r, ex)))
      match pairsOpt with
      | none =>
          IO.println "{\"ok\":false,\"promoted\":false,\"reason\":\"unknown or non-i32 rule in combinator\"}"
          return 1
      | some pairs =>
          -- Build sequential statements `y = witness_0; y = witness_1; ...; return y`
          let body : CoreStmt :=
            pairs.foldr (fun (_, ex) acc => .seq (.assign "y" ex) acc) (.returnStmt (.var "y"))
          let fn : CoreFn :=
            { name := "combinator_witness", kind := .step, isComptime := false,
              params := [("x", .i32)], locals := [("y", .i32)], slices := [],
              retTy := .i32, body := body }
          let prog : CoreProg := { fns := [fn], tableBytes := ByteArray.empty }
          -- Build RewriteTrace targeting each `assign "y" witness_k` at `seqR^k / seqL`
          let rec mkSteps (idx : Nat) (ps : List (Tier1Rule × CoreExpr)) : RewriteTrace :=
            match ps with
            | [] => []
            | (r, _) :: rest =>
                let rPath := List.replicate idx RegionPathStep.seqR ++ [RegionPathStep.seqL]
                RewriteStep.tier1 0 rPath 0 [] r :: mkSteps (idx + 1) rest
          let trace := mkSteps 0 pairs
          let comb : SleepDefectCombinator :=
            { name := name, macroTrace := trace, expectedMinReduction := pairs.length }
          let layerA : LayerAConstraint :=
            { floorGuardFn := "", entryFn := "combinator_witness",
              requireFloorBeforeOutput := false, energyConservedFn := "",
              maxErasedBits := 0, requiredTablePrefix := [] }
          match promoteDefectCombinator prog comb layerA with
          | some _ =>
              IO.println ("{\"ok\":true,\"promoted\":true,\"name\":\"" ++ escapeJson name ++
                "\",\"steps\":" ++ toString trace.length ++
                ",\"verifiedRules\":" ++ jsonStrArray ruleNames ++ "}")
              return 0
          | none =>
              IO.println "{\"ok\":false,\"promoted\":false,\"reason\":\"promoteDefectCombinator rejected combinator\"}"
              return 1
  | _, _ => usage "promote-combinator --name NAME --rules r1,r2,..."

/-- Phase 30 certified polyhedral time-skewed GPU stencil tiling checker & WGSL emitter:
    `wrela-oracle check-poly-tile --gx N --gy N --gz N --tx N --ty N --tz N --r N --k N --halo N --wc Z --wn Z --shift N --sx N --sy N --sz N --bufs N [--wgsl-out F]` -/
def checkPolyTileCmd (args : List String) : IO UInt32 := do
  let natFlag (k : String) (dflt : Option Nat := none) : Option Nat :=
    match flagVal args k with
    | some s => parseNat s
    | none => dflt
  let intFlag (k : String) (dflt : Int) : Option Int :=
    match flagVal args k with
    | some s => parseIntCli s
    | none => some dflt
  match natFlag "--gx", natFlag "--gy", natFlag "--gz",
        natFlag "--tx", natFlag "--ty", natFlag "--tz",
        natFlag "--r", natFlag "--k", natFlag "--halo",
        intFlag "--wc" 2, intFlag "--wn" 1, natFlag "--shift" (some 3),
        natFlag "--sx", natFlag "--sy", natFlag "--sz", natFlag "--bufs" (some 2) with
  | some gx, some gy, some gz, some tx, some ty, some tz,
    some r, some k, some halo, some wc, some wn, some sh,
    some sx, some sy, some sz, some bufs =>
      let cert : PolyTileCert :=
        { gridX := gx, gridY := gy, gridZ := gz,
          tileX := tx, tileY := ty, tileZ := tz,
          haloRadius := r, temporalDepth := k, declaredHalo := halo,
          stencilWeightCenter := wc, stencilWeightNbr := wn, stencilShift := sh,
          outputTileStrideX := sx, outputTileStrideY := sy, outputTileStrideZ := sz,
          numStorageBuffers := bufs }
      let sram := polyTileSharedBytes cert
      let wgs := polyTotalWorkgroups cert
      let wgX := polyGridWgs cert.gridX cert.tileX
      let wgY := polyGridWgs cert.gridY cert.tileY
      let wgZ := polyGridWgs cert.gridZ cert.tileZ
      let progOk ←
        match flagVal args "--source" with
        | none => pure true
        | some sp => do
            match ← readFileBytes sp with
            | none => pure false
            | some bs =>
                match declLex bs with
                | none => pure false
                | some toks =>
                    match declParse toks with
                    | none => pure false
                    | some (p, _) => pure (checkPolyTileCertForProg p cert)
      let ok := progOk && checkPolyTileCert cert
      if ok then
        match compilePolyTiledWgslShader MemoryLayout.defaultMicro cert, emitPolyTiledWgsl cert with
        | some sh, some wgsl =>
            let zf := wgslZeroFloatAudit sh && wgslTextZeroFloatAudit wgsl
            if !zf then
              IO.println "{\"ok\":false,\"accepted\":false,\"reason\":\"zero-float audit failed\"}"
              return 1
            match flagVal args "--wgsl-out" with
            | some outP => IO.FS.writeFile outP wgsl
            | none => pure ()
            IO.println ("{\"ok\":true,\"accepted\":true,\"zeroFloat\":true,\"sharedBytes\":" ++ toString sram ++
              ",\"totalWorkgroups\":" ++ toString wgs ++
              ",\"wgX\":" ++ toString wgX ++ ",\"wgY\":" ++ toString wgY ++ ",\"wgZ\":" ++ toString wgZ ++
              ",\"wgslBytes\":" ++ toString wgsl.utf8ByteSize ++ "}")
            return 0
        | _, _ =>
            IO.println "{\"ok\":false,\"accepted\":false,\"reason\":\"emitPolyTiledWgsl failed\"}"
            return 1
      else
        IO.println ("{\"ok\":true,\"accepted\":false,\"sharedBytes\":" ++ toString sram ++
          ",\"totalWorkgroups\":" ++ toString wgs ++
          ",\"reason\":\"checkPolyTileCert rejected certificate (halo/stride/SRAM/program/budget violation)\"}")
        return 1
  | _, _, _, _, _, _, _, _, _, _, _, _, _, _, _, _ =>
      usage "check-poly-tile --gx N --gy N --gz N --tx N --ty N --tz N --r N --k N --halo N --sx N --sy N --sz N [--wc Z] [--wn Z] [--shift N] [--bufs N] [--source F] [--wgsl-out F]"

/-- Phase 30 rich-type SoA ABI inspector (runs `checkDeclProg` via `buildRichAbi`):
    `wrela-oracle check-decl-abi --source F` -/
def checkDeclAbiCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | none => usage "check-decl-abi --source F"
  | some path =>
      match ← readFileBytes path with
      | none =>
          IO.println "{\"ok\":false,\"stage\":\"io\"}"
          return 1
      | some bs =>
          match declLex bs with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              return 1
          | some toks =>
              match declParse toks with
              | none =>
                  IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
                  return 1
              | some (p, _) =>
                  match buildRichAbi p with
                  | none =>
                      IO.println "{\"ok\":false,\"stage\":\"abi-layout\"}"
                      return 1
                  | some (abi, L) =>
                      let segName : Segment → String
                        | .state => "state"
                        | .input => "input"
                        | .table => "table"
                        | .output => "output"
                        | .evalSeg => "eval"
                        | .scratch => "scratch"
                      let colsJson := abi.columns.map (fun c =>
                        "{\"name\":\"" ++ escapeJson c.colName ++
                        "\",\"seg\":\"" ++ segName c.seg ++
                        "\",\"elemBytes\":" ++ toString c.elemBytes ++
                        ",\"card\":" ++ toString c.card ++
                        ",\"off\":" ++ toString c.off ++
                        ",\"bytes\":" ++ toString c.bytes ++ "}")
                      IO.println ("{\"ok\":true,\"validLayout\":" ++ boolStr L.valid ++
                        ",\"stateBytes\":" ++ toString L.stateBytes ++
                        ",\"inputBytes\":" ++ toString L.inputBytes ++
                        ",\"outputBytes\":" ++ toString L.outputBytes ++
                        ",\"usedStateBytes\":" ++ toString abi.usedStateBytes ++
                        ",\"usedInputBytes\":" ++ toString abi.usedInputBytes ++
                        ",\"usedOutputBytes\":" ++ toString abi.usedOutputBytes ++
                        ",\"columnCount\":" ++ toString abi.columns.length ++
                        ",\"columns\":[" ++ String.intercalate "," colsJson ++ "]}")
                      return 0

/-- Phase 30 parallel `@workgroup_size(256)` WGSL emitter:
    `wrela-oracle compile-par-wgsl --kind shear|flux|reduce|reduce-final --card N --dst-word W [--src-word W] [--edges M] [--op add|xor|add-src|xor-src|and|or|min|max|sub] [--const N] [--shift N] [--wgsl-out F]` -/
def compileParWgslCmd (args : List String) : IO UInt32 := do
  let kindStr := (flagVal args "--kind").getD ""
  let card := (flagVal args "--card").bind parseNat
  let dstWord := (flagVal args "--dst-word").bind parseNat
  let srcWord := ((flagVal args "--src-word").bind parseNat).getD 0
  let constVal := ((flagVal args "--const").bind parseNat).getD 1
  let shiftVal := ((flagVal args "--shift").bind parseNat).getD 4
  let opStr := (flagVal args "--op").getD "add"
  let parseSoac : String → Option SoacOp
    | "add" => some .add
    | "xor" => some .xor
    | "and" => some .bitAnd
    | "or" => some .bitOr
    | "min" => some .min
    | "max" => some .max
    | "sub" => some .sub
    | _ => none
  match card, dstWord with
  | some n, some dWord =>
      if kindStr == "reduce-final" then
        match parseSoac opStr with
        | none =>
            IO.println "{\"ok\":false,\"reason\":\"invalid --op for reduce-final\"}"
            return 1
        | some op =>
            match emitParReduceFinalWgsl op n srcWord dWord with
            | none =>
                IO.println "{\"ok\":true,\"accepted\":false,\"reason\":\"emitParReduceFinalWgsl rejected op or numPartials\"}"
                return 2
            | some wgsl =>
                if !wgslTextZeroFloatAudit wgsl then
                  IO.println "{\"ok\":false,\"accepted\":false,\"reason\":\"zero-float text audit failed\"}"
                  return 1
                match flagVal args "--wgsl-out" with
                | some outP => IO.FS.writeFile outP wgsl
                | none => pure ()
                IO.println ("{\"ok\":true,\"accepted\":true,\"zeroFloat\":true,\"wgslBytes\":" ++
                  toString wgsl.utf8ByteSize ++ "}")
                return 0
      else
        let pass? : Option ParWgslPass :=
          match kindStr with
          | "shear" =>
              match opStr with
              | "add" => some (.forEachShear dWord n (.addConst (UInt32.ofNat constVal)))
              | "xor" => some (.forEachShear dWord n (.xorConst (UInt32.ofNat constVal)))
              | "add-src" => some (.forEachShear dWord n (.addFromSrc srcWord))
              | "xor-src" => some (.forEachShear dWord n (.xorFromSrc srcWord))
              | _ => none
          | "flux" =>
              let edgeCount := ((flagVal args "--edges").bind parseNat).getD n
              let modN := if n == 0 then 1 else n
              let edges := (List.range edgeCount).map (fun i => (i % modN, (i + 1) % modN))
              some (.forEdgeFlux dWord n edges shiftVal)
          | "reduce" =>
              (parseSoac opStr).map (fun op => .treeReduce op (UInt32.ofNat constVal) srcWord n dWord)
          | _ => none
        match pass? with
        | none =>
            IO.println "{\"ok\":false,\"reason\":\"invalid --kind or --op\"}"
            return 1
        | some pass =>
            let numPartials := (n + 255) / 256
            let needWords := max (max (dWord + n) (srcWord + n)) (dWord + numPartials)
            let stateBytes := alignUpPageAbi (max (needWords * 4 + 64) 65536)
            let L : MemoryLayout :=
              { stateBytes := stateBytes, inputBytes := 65536, tableBytes := 65536,
                outputBytes := 65536, evalBytes := 65536, scratchBytes := stateBytes }
            let sched : ParWgslSchedule := { layout := L, passes := [pass] }
            match parScheduleToWgslShader sched, emitParPassWgsl pass with
            | some sh, some wgsl =>
                let zf := wgslZeroFloatAudit sh && wgslTextZeroFloatAudit wgsl
                if !zf then
                  IO.println "{\"ok\":false,\"accepted\":false,\"reason\":\"zero-float audit failed\"}"
                  return 1
                match flagVal args "--wgsl-out" with
                | some outP => IO.FS.writeFile outP wgsl
                | none => pure ()
                IO.println ("{\"ok\":true,\"accepted\":true,\"zeroFloat\":true,\"fnCount\":" ++
                  toString sh.fns.length ++ ",\"wgslBytes\":" ++ toString wgsl.utf8ByteSize ++ "}")
                return 0
            | _, _ =>
                IO.println "{\"ok\":true,\"accepted\":false,\"reason\":\"checkParWgslSchedule or emitParPassWgsl rejected pass\"}"
                return 2
  | _, _ =>
      usage "compile-par-wgsl --kind shear|flux|reduce|reduce-final --card N --dst-word W [--src-word W] [--edges M] [--op add|xor|add-src|xor-src|and|or|min|max|sub] [--const N] [--shift N] [--wgsl-out F]"

/-- Phase 30 certified `v128` SIMD vs scalar `AuditWasm` compiler (ALL 4 ops: `add-const`,
    `add-src`, `xor-const`, `xor-src` across `i32x4`, `i16x8`, `i8x16`; strictly rejects
    overlapping `dstOff`/`srcOff` on `src`-reading ops):
    `wrela-oracle compile-simd-loop --width i32x4|i16x8|i8x16 --op add-const|add-src|xor-const|xor-src --card N --dst-off B --src-off B [--const N] --scalar-out F --simd-out F` -/
def compileSimdLoopCmd (args : List String) : IO UInt32 := do
  let wStr := (flagVal args "--width").getD "i32x4"
  let opStr := (flagVal args "--op").getD "xor-const"
  let card := (flagVal args "--card").bind parseNat
  let dstOff := (flagVal args "--dst-off").bind parseNat
  let srcOff := (flagVal args "--src-off").bind parseNat
  let cVal := ((flagVal args "--const").bind parseNat).getD 0x5A5A5A5A
  let scalarOut := flagVal args "--scalar-out"
  let simdOut := flagVal args "--simd-out"
  let w? : Option VecLaneWidth :=
    match wStr with
    | "i32x4" => some .i32x4
    | "i16x8" => some .i16x8
    | "i8x16" => some .i8x16
    | _ => none
  let op? : Option SimdLoopOp :=
    match opStr with
    | "add-const" => some (.wrapAddConst cVal)
    | "add-src" => some .wrapAddSrc
    | "xor-const" => some (.xorConst cVal)
    | "xor-src" => some .xorSrc
    | _ => none
  match w?, op?, card, dstOff, srcOff, scalarOut, simdOut with
  | some w, some op, some n, some dOff, some sOff, some scP, some smP =>
      let loop : SoaVecLoop := { width := w, op := op, dstOff := dOff, srcOff := sOff, card := n }
      let need := max (dOff + n * w.elemBytes) (sOff + n * w.elemBytes)
      let stateBytes := alignUpPageAbi (max (need + 64) 65536)
      let L : MemoryLayout :=
        { stateBytes := stateBytes, inputBytes := 65536, tableBytes := 65536,
          outputBytes := 65536, evalBytes := 65536, scratchBytes := stateBytes }
      match emitSimdAuditPair L loop with
      | none =>
          IO.println "{\"ok\":true,\"accepted\":false,\"stage\":\"emit-simd-audit\",\"reason\":\"overlapping dst/src or out-of-bounds loop rejected\"}"
          return 2
      | some (scMod, smMod) =>
          let scBytes := encodeWasm scMod
          let smBytes := encodeWasm smMod
          IO.FS.writeBinFile scP scBytes
          IO.FS.writeBinFile smP smBytes
          IO.println ("{\"ok\":true,\"accepted\":true,\"width\":\"" ++ wStr ++
            "\",\"op\":\"" ++ opStr ++
            "\",\"card\":" ++ toString n ++
            ",\"scalarIters\":" ++ toString n ++
            ",\"simdIters\":" ++ toString (vecLoopIterations loop) ++
            ",\"stateBytes\":" ++ toString L.stateBytes ++
            ",\"scalarWasmBytes\":" ++ toString scBytes.size ++
            ",\"simdWasmBytes\":" ++ toString smBytes.size ++ "}")
          return 0
  | _, _, _, _, _, _, _ =>
      usage "compile-simd-loop --width i32x4|i16x8|i8x16 --op add-const|add-src|xor-const|xor-src --card N --dst-off B --src-off B [--const N] --scalar-out F --simd-out F"

/-- Simple total JSON value AST for `check-law-cert` certificate parsing (zero `partial`). -/
private inductive MiniJson where
  | str (s : String)
  | num (n : Int)
  | arr (xs : List MiniJson)
  | obj (kvs : List (String × MiniJson))
  deriving Repr

private def skipWsChars : List Char → List Char
  | ' ' :: cs | '\n' :: cs | '\r' :: cs | '\t' :: cs => skipWsChars cs
  | cs => cs

private def parseJsonStringChars : Nat → List Char → List Char → Option (String × List Char)
  | 0, _, _ => none
  | _ + 1, [], _ => none
  | _ + 1, '"' :: rest, acc => some (String.ofList acc.reverse, rest)
  | f + 1, '\\' :: '"' :: rest, acc => parseJsonStringChars f rest ('"' :: acc)
  | f + 1, '\\' :: '\\' :: rest, acc => parseJsonStringChars f rest ('\\' :: acc)
  | f + 1, '\\' :: '/' :: rest, acc => parseJsonStringChars f rest ('/' :: acc)
  | f + 1, '\\' :: 'b' :: rest, acc => parseJsonStringChars f rest (Char.ofNat 8 :: acc)
  | f + 1, '\\' :: 'f' :: rest, acc => parseJsonStringChars f rest (Char.ofNat 12 :: acc)
  | f + 1, '\\' :: 'n' :: rest, acc => parseJsonStringChars f rest ('\n' :: acc)
  | f + 1, '\\' :: 'r' :: rest, acc => parseJsonStringChars f rest ('\r' :: acc)
  | f + 1, '\\' :: 't' :: rest, acc => parseJsonStringChars f rest ('\t' :: acc)
  | _ + 1, '\\' :: _, _ => none
  | f + 1, c :: rest, acc => parseJsonStringChars f rest (c :: acc)

private def parseJsonNumChars : List Char → List Char → String × List Char
  | c :: rest, acc =>
      if c == '-' || (c ≥ '0' && c ≤ '9') then parseJsonNumChars rest (c :: acc)
      else (String.ofList acc.reverse, c :: rest)
  | [], acc => (String.ofList acc.reverse, [])

private def parseMiniJson : Nat → List Char → Option (MiniJson × List Char)
  | 0, _ => none
  | f + 1, cs =>
      match skipWsChars cs with
      | '"' :: rest =>
          (parseJsonStringChars (f + 1) rest []).map fun (s, r) => (.str s, r)
      | '[' :: rest =>
          match skipWsChars rest with
          | ']' :: r => some (.arr [], r)
          | cs0 =>
              let rec goArr : Nat → List Char → List MiniJson → Option (List MiniJson × List Char)
                | 0, _, _ => none
                | k + 1, cs1, acc =>
                    match parseMiniJson f cs1 with
                    | none => none
                    | some (v, r1) =>
                        match skipWsChars r1 with
                        | ',' :: r2 => goArr k (skipWsChars r2) (v :: acc)
                        | ']' :: r2 => some ((v :: acc).reverse, r2)
                        | _ => none
              (goArr (f + 1) cs0 []).map fun (xs, r) => (.arr xs, r)
      | '{' :: rest =>
          match skipWsChars rest with
          | '}' :: r => some (.obj [], r)
          | cs0 =>
              let rec goObj : Nat → List Char → List (String × MiniJson) → Option (List (String × MiniJson) × List Char)
                | 0, _, _ => none
                | k + 1, cs1, acc =>
                    match skipWsChars cs1 with
                    | '"' :: r0 =>
                        match parseJsonStringChars (f + 1) r0 [] with
                        | none => none
                        | some (key, r1) =>
                            match skipWsChars r1 with
                            | ':' :: r2 =>
                                match parseMiniJson f r2 with
                                | none => none
                                | some (v, r3) =>
                                    match skipWsChars r3 with
                                    | ',' :: r4 => goObj k r4 ((key, v) :: acc)
                                    | '}' :: r4 => some (((key, v) :: acc).reverse, r4)
                                    | _ => none
                            | _ => none
                    | _ => none
              (goObj (f + 1) cs0 []).map fun (kvs, r) => (.obj kvs, r)
      | cs1 =>
          let (numS, r) := parseJsonNumChars cs1 []
          if numS.isEmpty then none
          else (parseIntCli numS).map fun n => (.num n, r)

private def mjField (j : MiniJson) (k : String) : Option MiniJson :=
  match j with
  | .obj kvs => (kvs.find? (fun pr => pr.1 == k)).map Prod.snd
  | _ => none

private def mjStr : MiniJson → Option String | .str s => some s | _ => none
private def mjInt : MiniJson → Option Int | .num n => some n | _ => none
private def mjNat (j : MiniJson) : Option Nat :=
  (mjInt j).bind fun z => if z ≥ 0 then some z.toNat else none

private def mjIntList : MiniJson → Option (List Int)
  | .arr xs => xs.mapM mjInt
  | _ => none

private def mjIntMat : MiniJson → Option (List (List Int))
  | .arr rows => rows.mapM mjIntList
  | _ => none

private def mjAffTerm (j : MiniJson) : Option AffTerm := do
  let cs ← (mjField j "coeffs").bind mjIntList
  let b ← (mjField j "bias").bind mjInt
  return (cs, b)

private def mjStepCert (j : MiniJson) : Option (List Int × Int) := do
  let ws ← (mjField j "weights").bind mjIntList
  let d ← (mjField j "denom").bind mjInt
  return (ws, d)

def parseLawCertJson (s : String) : Option (String × InductiveLawCert) := do
  let (j, rest) ← parseMiniJson (s.length + 64) s.toList
  if !(skipWsChars rest).isEmpty then none
  let fam ← (mjField j "family").bind mjStr
  match fam with
  | "flux_conservation" =>
      let fn ← (mjField j "fieldName").bind mjStr
      let es ← (mjField j "expectedSum").bind mjNat
      return (fam, .fluxConservation { fieldName := fn, expectedSum := es })
  | "farkas" =>
      let dim ← (mjField j "dim").bind mjNat
      let invArr ← match mjField j "invs" with | some (.arr xs) => some xs | _ => none
      let invs ← invArr.mapM mjAffTerm
      let stepMat ← (mjField j "stepMat").bind mjIntMat
      let stepBias ← (mjField j "stepBias").bind mjIntList
      let law ← (mjField j "law").bind mjAffTerm
      let initState ← (mjField j "initState").bind mjIntList
      let scArr ← match mjField j "stepCerts" with | some (.arr xs) => some xs | _ => none
      let stepCerts ← scArr.mapM mjStepCert
      let lawWeights ← (mjField j "lawWeights").bind mjIntList
      let lawDenom ← (mjField j "lawDenom").bind mjInt
      return (fam, .farkasAffine
        { dim, invs, stepMat, stepBias, law, initState, stepCerts, lawWeights, lawDenom })
  | "sos" =>
      let dim ← (mjField j "dim").bind mjNat
      let P ← (mjField j "P").bind mjIntMat
      let boundV ← (mjField j "boundV").bind mjInt
      let T ← (mjField j "T").bind mjIntMat
      let Q ← (mjField j "Q").bind mjIntMat
      let boundL ← (mjField j "boundL").bind mjInt
      let z0 ← (mjField j "z0").bind mjIntList
      let stepDenom ← (mjField j "stepDenom").bind mjInt
      let stepDiag ← (mjField j "stepDiag").bind mjIntList
      let stepCols ← (mjField j "stepCols").bind mjIntMat
      let lawDenom ← (mjField j "lawDenom").bind mjInt
      let lawScale ← (mjField j "lawScale").bind mjInt
      let lawDiag ← (mjField j "lawDiag").bind mjIntList
      let lawCols ← (mjField j "lawCols").bind mjIntMat
      return (fam, .sosLyapunov
        { dim, P, boundV, T, Q, boundL, z0,
          stepDenom, stepDiag, stepCols, lawDenom, lawScale, lawDiag, lawCols })
  | _ => none

/-- Phase 31 compile-time inductive `law` certificate checker:
    `wrela-oracle check-law-cert --source F --law L (--cert-json J | --cert-file P)` -/
def checkLawCertCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source", flagVal args "--law" with
  | some srcPath, some lawName =>
      let certStr? : Option String ← match flagVal args "--cert-json", flagVal args "--cert-file" with
        | some s, _ => pure (some s)
        | none, some p =>
            let s ← IO.FS.readFile p
            pure (some s)
        | none, none => pure none
      match certStr? with
      | none => usage "check-law-cert --source F --law L (--cert-json J | --cert-file P)"
      | some certStr =>
          let bs ← IO.FS.readBinFile srcPath
          match declLex bs with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
              return 1
          | some toks =>
              match declParse toks with
              | none =>
                  IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
                  return 1
              | some (prog, _) =>
                  match parseLawCertJson certStr with
                  | none =>
                      IO.println "{\"ok\":false,\"accepted\":false,\"stage\":\"cert-parse\"}"
                      return 1
                  | some (fam, cert) =>
                      let accepted := checkInductiveLawCert prog lawName cert
                      let elidedCount :=
                        if accepted then (elideProvedLaw prog lawName cert).items.length
                        else prog.items.length
                      IO.println ("{\"ok\":true,\"accepted\":" ++ boolStr accepted ++
                        ",\"world\":\"" ++ escapeJson prog.name ++
                        "\",\"law\":\"" ++ escapeJson lawName ++
                        "\",\"family\":\"" ++ escapeJson fam ++
                        "\",\"origItems\":" ++ toString prog.items.length ++
                        ",\"elidedItems\":" ++ toString elidedCount ++ "}")
                      return (if accepted then 0 else 2)
  | _, _ =>
      usage "check-law-cert --source F --law L (--cert-json J | --cert-file P)"

private def intListJsonCli (xs : List Int) : String :=
  "[" ++ String.intercalate "," (xs.map toString) ++ "]"

private def intMatJsonCli (m : List (List Int)) : String :=
  "[" ++ String.intercalate "," (m.map intListJsonCli) ++ "]"

def declLawProblemJson : DeclLawProblem → String
  | .farkas lawName dim stepMat stepBias initState (lawCoeffs, lawBias) =>
      "{\"kind\":\"farkas\",\"law\":\"" ++ escapeJson lawName ++
      "\",\"dim\":" ++ toString dim ++
      ",\"stepMat\":" ++ intMatJsonCli stepMat ++
      ",\"stepBias\":" ++ intListJsonCli stepBias ++
      ",\"initState\":" ++ intListJsonCli initState ++
      ",\"lawCoeffs\":" ++ intListJsonCli lawCoeffs ++
      ",\"lawBias\":" ++ toString lawBias ++ "}"
  | .sos lawName dim T z0 Q boundL =>
      "{\"kind\":\"sos\",\"law\":\"" ++ escapeJson lawName ++
      "\",\"dim\":" ++ toString dim ++
      ",\"T\":" ++ intMatJsonCli T ++
      ",\"z0\":" ++ intListJsonCli z0 ++
      ",\"Q\":" ++ intMatJsonCli Q ++
      ",\"boundL\":" ++ toString boundL ++ "}"

/-- Phase 31 automatic static `law` prover for `.Wrela 2.0` worlds:
    `wrela-oracle prove-laws --source F` -/
def proveLawsCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      let bs ← IO.FS.readBinFile srcPath
      match declLex bs with
      | none =>
          IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
          return 1
      | some toks =>
          match declParse toks with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
              return 1
          | some (prog, _) =>
              if !checkDeclProg prog then
                IO.println "{\"ok\":false,\"stage\":\"check-decl\"}"
                return 1
              else
                let results := autoProveFluxLaws prog
                let provedNames := results.filterMap fun (nm, c?) =>
                  if c?.isSome then some nm else none
                let problems := (extractLawProblems prog).filter fun pr =>
                  let nm := match pr with | .farkas n .. => n | .sos n .. => n
                  !provedNames.contains nm
                let lawObjs := results.map fun (nm, cert?) =>
                  match cert? with
                  | some c =>
                      "{\"law\":\"" ++ escapeJson nm ++
                      "\",\"proved\":true,\"status\":\"PROVED ∀ t ∈ ℕ\",\"family\":\"flux_conservation\"" ++
                      ",\"fieldName\":\"" ++ escapeJson c.fieldName ++
                      "\",\"expectedSum\":" ++ toString c.expectedSum ++ "}"
                  | none =>
                      "{\"law\":\"" ++ escapeJson nm ++
                      "\",\"proved\":false,\"status\":\"RUNTIME-DST\"}"
                let provedCnt := (results.filter (fun r => r.2.isSome)).length
                IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson prog.name ++
                  "\",\"totalLaws\":" ++ toString results.length ++
                  ",\"provedLaws\":" ++ toString provedCnt ++
                  ",\"laws\":[" ++ String.intercalate "," lawObjs ++
                  "],\"lawProblems\":[" ++ String.intercalate "," (problems.map declLawProblemJson) ++ "]}")
                return 0
  | none =>
      usage "prove-laws --source F"

/-- Phase 31 certified $O(1)$-memory reversible adjoint compiler:
    `wrela-oracle lower-adjoint --source F [--loss P] [--out W] [--wgsl-out G]` -/
def lowerAdjointCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      let lossProbe? := flagVal args "--loss"
      let bs ← IO.FS.readBinFile srcPath
      match declLex bs with
      | none =>
          IO.println "{\"ok\":false,\"stage\":\"decl-lex\"}"
          return 1
      | some toks =>
          match declParse toks with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"decl-parse\"}"
              return 1
          | some (prog, _) =>
              match lowerReversibleAdjointAuto prog lossProbe? with
              | none =>
                  IO.println "{\"ok\":true,\"accepted\":false,\"stage\":\"lower-adjoint\",\"reason\":\"world or requested loss probe is not in certified reversible linear/affine AD fragment\"}"
                  return 2
              | some (L, adProg, cp) =>
                  let wasmBytes := compileDevLayoutBytes L false cp
                  match compileWgslLayout L cp with
                  | some wgslShader =>
                      let wasmAudit := passesBinaryAudit wasmBytes
                      let wgslText := emitWgslText wgslShader "step_adjoint"
                      let wgslAudit := wgslZeroFloatAudit wgslShader && wgslTextZeroFloatAudit wgslText
                      if !wasmAudit || !wgslAudit then
                        IO.println "{\"ok\":false,\"accepted\":false,\"stage\":\"audit-adjoint\"}"
                        return 1
                      else
                        match flagVal args "--out" with
                        | some outP => IO.FS.writeBinFile outP wasmBytes
                        | none => pure ()
                        match flagVal args "--wgsl-out" with
                        | some wgslP => IO.FS.writeFile wgslP wgslText
                        | none => pure ()
                        let intArrJson (xs : List Int) : String :=
                          "[" ++ String.intercalate "," (xs.map toString) ++ "]"
                        IO.println ("{\"ok\":true,\"accepted\":true,\"world\":\"" ++ escapeJson prog.name ++
                          "\",\"nState\":" ++ toString adProg.nState ++
                          ",\"nParam\":" ++ toString adProg.nParam ++
                          ",\"opsCount\":" ++ toString adProg.ops.length ++
                          ",\"initState\":" ++ intArrJson adProg.initState ++
                          ",\"initParams\":" ++ intArrJson adProg.initParams ++
                          ",\"lossWeights\":" ++ intArrJson adProg.lossWeights ++
                          ",\"stateBytes\":" ++ toString L.stateBytes ++
                          ",\"inputBytes\":" ++ toString L.inputBytes ++
                          ",\"tableBytes\":" ++ toString L.tableBytes ++
                          ",\"outputBytes\":" ++ toString L.outputBytes ++
                          ",\"evalBytes\":" ++ toString L.evalBytes ++
                          ",\"scratchBytes\":" ++ toString L.scratchBytes ++
                          ",\"wasmBytes\":" ++ toString wasmBytes.size ++
                          ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                          ",\"passesBinaryAudit\":true,\"wgslZeroFloatAudit\":true}")
                        return 0
                  | none =>
                      IO.println "{\"ok\":false,\"accepted\":false,\"stage\":\"compile-adjoint\"}"
                      return 1
  | none =>
      usage "lower-adjoint --source F [--loss P] [--out W] [--wgsl-out G]"

/-- Format a `WrelaCore.Diag` as JSON (`code`, `byteStart`, `byteEnd`, `message`). -/
def diagJsonCli (d : WrelaCore.Diag) : String :=
  "{\"code\":\"" ++ escapeJson d.code ++
  "\",\"byteStart\":" ++ toString d.span.byteStart ++
  ",\"byteEnd\":" ++ toString d.span.byteEnd ++
  ",\"message\":\"" ++ escapeJson d.message ++ "\"}"

/-- Format a resolved `WrelaLang.Topology` entry as JSON. -/
def topoEntryJsonCli (entry : String × WrelaLang.Topology) : String :=
  "{\"name\":\"" ++ escapeJson entry.1 ++
  "\",\"card\":" ++ toString entry.2.space.card ++
  ",\"wf\":" ++ (if entry.2.space.wf then "true" else "false") ++ "}"

/-- Parse all repeatable `--dep KEY=PATH` pairs from CLI arguments. -/
def collectDepFlags : List String → List (String × String)
  | [] => []
  | "--dep" :: spec :: rest =>
      match spec.splitOn "=" with
      | [k, v] => (k, v) :: collectDepFlags rest
      | _ => collectDepFlags rest
  | _ :: rest => collectDepFlags rest

/-- Phase 34 spanned parser + bidirectional elaborator CLI command:
    `wrela-oracle check-v2 --source F` -/
def checkV2Cmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      let bs ← IO.FS.readBinFile srcPath
      match WrelaLang.declSpanParse bs with
      | .error d =>
          IO.println ("{\"ok\":false,\"stage\":\"parse\",\"diag\":" ++ diagJsonCli d ++ "}")
          return 1
      | .ok (prog, cov) =>
          match WrelaLang.elabDeclProg prog with
          | .error d =>
              IO.println ("{\"ok\":false,\"stage\":\"elab\",\"diag\":" ++ diagJsonCli d ++ "}")
              return 1
          | .ok tp =>
              let topoJsons := tp.env.topologies.map topoEntryJsonCli
              IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson tp.name ++
                "\",\"covMask\":" ++ toString cov.toNat ++
                ",\"topologies\":[" ++ String.intercalate "," topoJsons ++ "]" ++
                ",\"steps\":" ++ toString tp.steps.length ++
                ",\"dynamics\":" ++ toString tp.dynamics.length ++
                ",\"laws\":" ++ toString tp.laws.length ++
                ",\"probes\":" ++ toString tp.probes.length ++
                ",\"tests\":" ++ toString tp.tests.length ++ "}")
              return 0
  | none =>
      usage "check-v2 --source F"

/-- Phase 34 multi-file module monomorphization + bidirectional elaboration command:
    `wrela-oracle check-module --source F [--dep PATH=FILE ...]` -/
def checkModuleCmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      let rootBs ← IO.FS.readBinFile srcPath
      match WrelaLang.declSpanParseUnit srcPath rootBs with
      | .error d =>
          IO.println ("{\"ok\":false,\"stage\":\"parse\",\"diag\":" ++ diagJsonCli d ++ "}")
          return 1
      | .ok (rootUnit, cov) =>
          let deps := collectDepFlags args
          let mut units : List WrelaLang.SourceUnit := [rootUnit]
          for (depKey, depPath) in deps do
            let depBs ← IO.FS.readBinFile depPath
            match WrelaLang.declSpanParseUnit depKey depBs with
            | .error d =>
                IO.println ("{\"ok\":false,\"stage\":\"parse\",\"dep\":\"" ++ escapeJson depKey ++
                  "\",\"diag\":" ++ diagJsonCli d ++ "}")
                return 1
            | .ok (depUnit, _) =>
                units := units ++ [depUnit]
          let graph : WrelaLang.ModuleGraph := { entryPath := srcPath, units := units }
          match WrelaLang.monomorphizeWorld graph with
          | .error d =>
              IO.println ("{\"ok\":false,\"stage\":\"module\",\"diag\":" ++ diagJsonCli d ++ "}")
              return 1
          | .ok closedProg =>
              match WrelaLang.elabDeclProg closedProg with
              | .error d =>
                  IO.println ("{\"ok\":false,\"stage\":\"elab\",\"diag\":" ++ diagJsonCli d ++ "}")
                  return 1
              | .ok tp =>
                  let topoJsons := tp.env.topologies.map topoEntryJsonCli
                  IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson tp.name ++
                    "\",\"covMask\":" ++ toString cov.toNat ++
                    ",\"items\":" ++ toString closedProg.items.length ++
                    ",\"topologies\":[" ++ String.intercalate "," topoJsons ++ "]" ++
                    ",\"steps\":" ++ toString tp.steps.length ++
                    ",\"dynamics\":" ++ toString tp.dynamics.length ++
                    ",\"laws\":" ++ toString tp.laws.length ++
                    ",\"probes\":" ++ toString tp.probes.length ++
                    ",\"tests\":" ++ toString tp.tests.length ++ "}")
                  return 0
  | none =>
      usage "check-module --source F [--dep KEY=FILE ...]"

/-- Format a `WrelaLang.DeclVal` as deterministic JSON. -/
private def declValToJsonCli : Nat → WrelaLang.DeclVal → String
  | 0, _ => "null"
  | f + 1, v => match v with
      | .intV z => toString z
      | .boolV b => if b then "true" else "false"
      | .vec3V x y z => s!"[{x},{y},{z}]"
      | .fiber8V ls => "[" ++ String.intercalate "," (ls.map toString) ++ "]"
      | .leech24V ls => "[" ++ String.intercalate "," (ls.map toString) ++ "]"
      | .hv4kV ws => "{\"hv4k_words\":" ++ toString ws.length ++ ",\"popcnt\":" ++ toString (WrelaLang.hv4kPopcnt ws) ++ "}"
      | .recordV fs => "{" ++ String.intercalate "," (fs.map fun (k, fv) => "\"" ++ escapeJson k ++ "\":" ++ declValToJsonCli f fv) ++ "}"
      | .enumV tag pay? =>
          match pay? with
          | none => "{\"tag\":" ++ toString tag ++ "}"
          | some p => "{\"tag\":" ++ toString tag ++ ",\"payload\":" ++ declValToJsonCli f p ++ "}"
      | .arrayV xs => "[" ++ String.intercalate "," (xs.map (declValToJsonCli f)) ++ "]"

/-- Parse, monomorphize (if `--dep` flags are present), and elaborate a `.Wrela 2.0` world. -/
private def loadAndElabV2Cli (srcPath : String) (args : List String) :
    IO (Except String WrelaLang.TypedDeclProg) := do
  let rootBs ← IO.FS.readBinFile srcPath
  let deps := collectDepFlags args
  let progRes : Except String WrelaLang.DeclProg ←
    if deps.isEmpty then
      match WrelaLang.declSpanParse rootBs with
      | .error d => pure (.error ("{\"ok\":false,\"stage\":\"parse\",\"diag\":" ++ diagJsonCli d ++ "}"))
      | .ok (p, _) => pure (.ok p)
    else
      match WrelaLang.declSpanParseUnit srcPath rootBs with
      | .error d => pure (.error ("{\"ok\":false,\"stage\":\"parse\",\"diag\":" ++ diagJsonCli d ++ "}"))
      | .ok (rootUnit, _) => do
          let mut units : List WrelaLang.SourceUnit := [rootUnit]
          let mut err? : Option String := none
          for (depKey, depPath) in deps do
            if err?.isNone then
              let depBs ← IO.FS.readBinFile depPath
              match WrelaLang.declSpanParseUnit depKey depBs with
              | .error d =>
                  err? := some ("{\"ok\":false,\"stage\":\"parse\",\"dep\":\"" ++ escapeJson depKey ++
                    "\",\"diag\":" ++ diagJsonCli d ++ "}")
              | .ok (depUnit, _) =>
                  units := units ++ [depUnit]
          match err? with
          | some e => pure (.error e)
          | none =>
              let graph : WrelaLang.ModuleGraph := { entryPath := srcPath, units := units }
              match WrelaLang.monomorphizeWorld graph with
              | .error d => pure (.error ("{\"ok\":false,\"stage\":\"module\",\"diag\":" ++ diagJsonCli d ++ "}"))
              | .ok closedProg => pure (.ok closedProg)
  match progRes with
  | .error e => return .error e
  | .ok prog =>
      match WrelaLang.elabDeclProg prog with
      | .error d => return .error ("{\"ok\":false,\"stage\":\"elab\",\"diag\":" ++ diagJsonCli d ++ "}")
      | .ok tp => return .ok tp

/-- Phase 35 `SoaLayout` + `CartridgeManifest` (with live `WrelaCore.Codec` round-trip check):
    `wrela-oracle manifest-v2 --source F [--dep KEY=FILE ...]` -/
def manifestV2Cmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      match ← loadAndElabV2Cli srcPath args with
      | .error errJson =>
          IO.println errJson
          return 1
      | .ok tp =>
          match WrelaLang.buildSoaLayout tp with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"layout\",\"message\":\"buildSoaLayout failed\"}"
              return 1
          | some lay =>
              let cm := WrelaLang.buildCartridgeManifest tp lay
              let encoded := WrelaLang.cartridgeManifestCodec.encode cm
              let rtOk := match WrelaLang.cartridgeManifestCodec.decode encoded 0 with
                | some (cm', consumed) => cm' == cm && consumed == encoded.size
                | none => false
              IO.println ("{\"ok\":true,\"codecBytes\":" ++ toString encoded.size ++
                ",\"codecRoundtrip\":" ++ (if rtOk then "true" else "false") ++
                ",\"manifest\":" ++ cm.toJson ++ "}")
              return 0
  | none =>
      usage "manifest-v2 --source F [--dep KEY=FILE ...]"

/-- Phase 35 honest reference evaluator `DeclEval` + `evalExactFrame`:
    `wrela-oracle eval-v2 --source F [--dep KEY=FILE ...] [--ticks N] [--frame-w W --frame-h H]` -/
def evalV2Cmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      match ← loadAndElabV2Cli srcPath args with
      | .error errJson =>
          IO.println errJson
          return 1
      | .ok tp =>
          match WrelaLang.buildSoaLayout tp with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"layout\",\"message\":\"buildSoaLayout failed\"}"
              return 1
          | some lay =>
              let ticks := (flagVal args "--ticks").bind String.toNat? |>.getD 1
              let mut mem := WrelaLang.initDeclMem tp lay
              let mut lastHash := WrelaCore.stateHash mem
              for _ in List.range ticks do
                let (m', h') := WrelaLang.evalDeclStep tp lay mem
                mem := m'
                lastHash := h'
              let probes := WrelaLang.evalProbes tp lay mem
              let laws := WrelaLang.evalLaws tp lay mem
              let probesJson := "{" ++ String.intercalate "," (probes.map fun (k, v) =>
                "\"" ++ escapeJson k ++ "\":" ++ declValToJsonCli 32 v) ++ "}"
              let lawsJson := "{" ++ String.intercalate "," (laws.map fun (k, b) =>
                "\"" ++ escapeJson k ++ "\":" ++ (if b then "true" else "false")) ++ "}"
              let fw := (flagVal args "--frame-w").bind String.toNat? |>.getD 0
              let fh := (flagVal args "--frame-h").bind String.toNat? |>.getD 0
              let frameJson :=
                if fw > 0 && fh > 0 then
                  let fr := WrelaLang.evalExactFrame tp mem WrelaLang.Pga16Motor.identity fw fh
                  ",\"frame\":{\"width\":" ++ toString fr.width ++
                  ",\"height\":" ++ toString fr.height ++
                  ",\"rgbBytes\":" ++ toString fr.rgb.length ++
                  ",\"frameHash\":" ++ toString fr.frameHash.toNat ++ "}"
                else ""
              IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson tp.name ++
                "\",\"ticks\":" ++ toString ticks ++
                ",\"stateHash\":" ++ toString lastHash.toNat ++
                ",\"probes\":" ++ probesJson ++
                ",\"laws\":" ++ lawsJson ++ frameJson ++ "}")
              return 0
  | none =>
      usage "eval-v2 --source F [--dep KEY=FILE ...] [--ticks N] [--frame-w W --frame-h H]"

private def spaceKindNameCli : WrelaLang.SpaceKind → String
  | .fin _ => "fin"
  | .grid2d _ _ => "grid2d"
  | .morton2d _ => "morton2d"
  | .grid3d _ _ _ => "grid3d"
  | .morton3d _ => "morton3d"
  | .prod _ _ => "prod"

private def spaceGridDimsJsonCli : WrelaLang.SpaceKind → String
  | .fin n => "[" ++ toString (max 1 n) ++ ",1,1]"
  | .grid2d nx ny => "[" ++ toString (max 1 nx) ++ "," ++ toString (max 1 ny) ++ ",1]"
  | .morton2d s => "[" ++ toString (max 1 s) ++ "," ++ toString (max 1 s) ++ ",1]"
  | .grid3d nx ny nz => "[" ++ toString (max 1 nx) ++ "," ++ toString (max 1 ny) ++ "," ++ toString (max 1 nz) ++ "]"
  | .morton3d s => "[" ++ toString (max 1 s) ++ "," ++ toString (max 1 s) ++ "," ++ toString (max 1 s) ++ "]"
  | .prod a b => "[" ++ toString (max 1 (WrelaIR.spaceCard a)) ++ "," ++ toString (max 1 (WrelaIR.spaceCard b)) ++ ",1]"

private def boundaryModeNameCli : WrelaLang.BoundaryMode → String
  | .clamp => "clamp"
  | .wrap => "wrap"
  | .zero => "zero"

private def parStmtIsObserveCli : Nat → WrelaIR.ParStmt → Bool
  | 0, _ => false
  | _, .parMap _ _ _ _ (.observePixel ..) => true
  | f + 1, .parSpeculate fast _ exact _ => parStmtIsObserveCli f fast || parStmtIsObserveCli f exact
  | f + 1, .clockGate _ body => body.any (parStmtIsObserveCli f)
  | _, _ => false

/-- Summarize one `WrelaIR.ParStmt` as structured JSON for syntax-blind Rust `ParIR` dispatch,
    emitting exact `spaceKind`, `gridDims: [gx, gy, gz]`, `boundary`, and `isObserve`. -/
private def parStmtSummaryJsonCli : Nat → WrelaIR.ParStmt → String
  | 0, _ => "{\"kind\":\"nested\"}"
  | f + 1, st => match st with
      | .parMap sk _ _ outs k =>
          let isObs := match k with | .observePixel .. => true | _ => false
          "{\"kind\":\"parMap\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"isObserve\":" ++ (if isObs then "true" else "false") ++
          ",\"colPrefix\":\"" ++ escapeJson ((outs.head?.map (·.colPrefix)).getD "") ++ "\"}"
      | .parShear sk _ tgt _ _ =>
          "{\"kind\":\"parShear\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"colPrefix\":\"" ++ escapeJson tgt.colPrefix ++ "\"}"
      | .parEdgeFlux topo fld _ =>
          "{\"kind\":\"parEdgeFlux\",\"spaceKind\":\"" ++ spaceKindNameCli topo.space ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli topo.space ++
          ",\"boundary\":\"" ++ boundaryModeNameCli topo.boundary ++
          "\",\"domCard\":" ++ toString (WrelaIR.spaceCard topo.space) ++
          ",\"radius\":" ++ toString topo.radius ++
          ",\"colPrefix\":\"" ++ escapeJson fld.colPrefix ++ "\"}"
      | .parStencil topo r _ dst _ tc =>
          "{\"kind\":\"parStencil\",\"spaceKind\":\"" ++ spaceKindNameCli topo.space ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli topo.space ++
          ",\"boundary\":\"" ++ boundaryModeNameCli topo.boundary ++
          "\",\"domCard\":" ++ toString (WrelaIR.spaceCard topo.space) ++
          ",\"radius\":" ++ toString r ++
          ",\"tiled\":" ++ (if tc.isSome then "true" else "false") ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .parReduce sk _ _ _ dst =>
          "{\"kind\":\"parReduce\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colName ++ "\"}"
      | .parScan sk _ _ _ dst =>
          "{\"kind\":\"parScan\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .parScatter sk _ dst _ _ =>
          "{\"kind\":\"parScatter\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .parTopK sk k _ win =>
          "{\"kind\":\"parTopK\",\"spaceKind\":\"" ++ spaceKindNameCli sk ++
          "\",\"gridDims\":" ++ spaceGridDimsJsonCli sk ++
          ",\"domCard\":" ++ toString (WrelaIR.spaceCard sk) ++
          ",\"k\":" ++ toString k ++
          ",\"colPrefix\":\"" ++ escapeJson win.colPrefix ++ "\"}"
      | .parLinearOp op _ _ dst =>
          "{\"kind\":\"parLinearOp\",\"op\":\"" ++ toString (repr op) ++
          "\",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .coldSlabRead bank _ delay dst =>
          "{\"kind\":\"coldSlabRead\",\"bank\":\"" ++ escapeJson bank.bankName ++
          "\",\"delay\":" ++ toString delay ++
          ",\"colPrefix\":\"" ++ escapeJson dst.colPrefix ++ "\"}"
      | .parSpeculate fast _ exact eps =>
          let isObs := parStmtIsObserveCli f fast || parStmtIsObserveCli f exact
          "{\"kind\":\"parSpeculate\",\"eps\":" ++ toString eps ++
          ",\"isObserve\":" ++ (if isObs then "true" else "false") ++ "}"
      | .snapshot _ _ => "{\"kind\":\"snapshot\"}"
      | .clockGate _ body =>
          "{\"kind\":\"clockGate\",\"body\":[" ++
          String.intercalate "," (body.map (parStmtSummaryJsonCli f)) ++ "]}"
      | .seqKernel sk =>
          "{\"kind\":\"seqKernel\",\"owner\":\"" ++ escapeJson sk.ownerName ++
          "\",\"stmts\":" ++ toString sk.stmts.length ++ "}"

/-- Phase 36 unified `ParIR` lowering + `@workgroup_size(256)` WGSL + unified `v128` SIMD +
    3-way `DeclEval == ParIR == ParToWgsl(reversedPerm)` parity + `ParAD` blanket check:
    `wrela-oracle par-v2 --source F [--dep KEY=FILE ...] [--ticks N]` -/
def parV2Cmd (args : List String) : IO UInt32 := do
  match flagVal args "--source" with
  | some srcPath =>
      match ← loadAndElabV2Cli srcPath args with
      | .error errJson =>
          IO.println errJson
          return 1
      | .ok tp =>
          match WrelaLang.buildSoaLayout tp with
          | none =>
              IO.println "{\"ok\":false,\"stage\":\"layout\",\"message\":\"buildSoaLayout failed\"}"
              return 1
          | some lay =>
              let ticks := (flagVal args "--ticks").bind String.toNat? |>.getD 1
              let pp := WrelaIR.lowerToParIR tp lay
              let pwMod := WrelaBackends.lowerParToWgsl pp
              let wgslLines := WrelaBackends.emitParWgslLines pwMod
              let wgslText := WrelaBackends.emitParWgslText pwMod
              let wgslZeroFloat := WrelaBackends.parWgslZeroFloatLinesAudit wgslLines
              let wgsl256Ok := pwMod.passes.all (fun ps => ps.workgroupSize == 256 && ps.sharedBytes <= 16384)
              let simdLoops := WrelaIR.extractParSimdLoops pp
              let wasmHasV128 :=
                (WrelaIR.emitParSimdUnifiedWasmBody pp).any (fun b => b == (0xFD : UInt8))
              -- Run `ticks` steps in all 3 evaluators (DeclEval, ParIR, ParToWgsl with reversed workgroup perm!)
              let mem0 := WrelaLang.initDeclMem tp lay
              let mut mDecl := mem0
              let mut hDecl := WrelaCore.stateHash mem0
              for _ in List.range ticks do
                let (m', h') := WrelaLang.evalDeclStep tp lay mDecl
                mDecl := m'
                hDecl := h'
              let (hPar, parOk) :=
                match WrelaIR.evalParIRSteps pp mem0 ticks with
                | some (_, h) => (h.toNat, true)
                | none => (0, false)
              let revPerms := pwMod.passes.map (fun ps => (List.range ps.numWorkgroups).reverse)
              let mut mWg := mem0
              let mut hWg := WrelaCore.stateHash mem0
              let mut wgOk := true
              for _ in List.range ticks do
                match WrelaBackends.evalParWgslPerm pwMod revPerms mWg with
                | some (m', h') =>
                    mWg := m'
                    hWg := h'
                | none =>
                    wgOk := false
              let threeWayOk := parOk && wgOk && (hDecl.toNat == hPar) && (hDecl.toNat == hWg.toNat)
              let stmtJsons := pp.stmts.map (parStmtSummaryJsonCli 8)
              IO.println ("{\"ok\":true,\"world\":\"" ++ escapeJson tp.name ++
                "\",\"ticks\":" ++ toString ticks ++
                ",\"parStmts\":" ++ toString pp.stmts.length ++
                ",\"parStmtSummary\":[" ++ String.intercalate "," stmtJsons ++ "]" ++
                ",\"wgslPasses\":" ++ toString pwMod.passes.length ++
                ",\"wgslWorkgroup256\":" ++ (if wgsl256Ok then "true" else "false") ++
                ",\"wgslZeroFloat\":" ++ (if wgslZeroFloat then "true" else "false") ++
                ",\"wgslBytes\":" ++ toString wgslText.utf8ByteSize ++
                ",\"simdLoopCount\":" ++ toString simdLoops.length ++
                ",\"wasmHasV128\":" ++ (if wasmHasV128 then "true" else "false") ++
                ",\"stateHashDecl\":" ++ toString hDecl.toNat ++
                ",\"stateHashPar\":" ++ toString hPar ++
                ",\"stateHashWgslPerm\":" ++ toString hWg.toNat ++
                ",\"threeWayParityOk\":" ++ (if threeWayOk then "true" else "false") ++ "}")
              return 0
  | none =>
      usage "par-v2 --source F [--dep KEY=FILE ...] [--ticks N]"

def cliMain (args : List String) : IO UInt32 :=
  match args with
  | "gen" :: rest => genCmd rest
  | "eval" :: rest => evalCmd rest
  | "parse-check" :: rest => parseCheckCmd rest
  | "parse-decl" :: rest => parseDeclCmd rest
  | "decl-gen-cov" :: rest => declGenCovCmd rest
  | "check-decl" :: rest => checkDeclCmd rest
  | "check-v2" :: rest => checkV2Cmd rest
  | "check-module" :: rest => checkModuleCmd rest
  | "manifest-v2" :: rest => manifestV2Cmd rest
  | "eval-v2" :: rest => evalV2Cmd rest
  | "par-v2" :: rest => parV2Cmd rest
  | "lower-decl" :: rest => lowerDeclCmd rest
  | "lower-bundle" :: rest => lowerBundleCmd rest
  | "decl-godel-check" :: rest => declGodelCheckCmd rest
  | "verify" :: rest => verifyCmd rest
  | "compile" :: rest => compileCmd rest
  | "compile-wgsl" :: rest => compileWgslCmd rest
  | "compile-par-wgsl" :: rest => compileParWgslCmd rest
  | "compile-simd-loop" :: rest => compileSimdLoopCmd rest
  | "godel-check" :: rest => godelCheckCmd rest
  | "export-rules" :: _ => exportRulesCmd
  | "export-rvsdg" :: rest => exportRvsdgCmd rest
  | "certify-candidate" :: rest => certifyCandidateCmd rest
  | "promote-combinator" :: rest => promoteCombinatorCmd rest
  | "check-poly-tile" :: rest => checkPolyTileCmd rest
  | "check-decl-abi" :: rest => checkDeclAbiCmd rest
  | "check-law-cert" :: rest => checkLawCertCmd rest
  | "prove-laws" :: rest => proveLawsCmd rest
  | "lower-adjoint" :: rest => lowerAdjointCmd rest
  | "worker" :: _ => workerLoop
  | _ => usage "<gen|eval|parse-check|parse-decl|decl-gen-cov|check-decl|lower-decl|lower-bundle|decl-godel-check|verify|compile|compile-wgsl|compile-par-wgsl|compile-simd-loop|godel-check|export-rules|export-rvsdg|certify-candidate|promote-combinator|check-poly-tile|check-decl-abi|check-law-cert|prove-laws|lower-adjoint|worker> [options]"

theorem hexEncode_example : hexEncode [171, 5] = "ab05" := by
  decide

theorem parseNat_example : parseNat "4096" = some 4096 := by
  decide

end WrelaSpec

/-- Executable entry point (top-level `main`). -/
def main (args : List String) : IO UInt32 :=
  WrelaSpec.cliMain args
