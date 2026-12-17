/- Pure scalar expressions, wide integer geometry and bounded ray queries. -/
import WrelaIR.WordBlocks
import WrelaIR.WordHTable
import WrelaIR.ShapeRange
import WrelaIR.LoweringSite

namespace WrelaIR
open WrelaLang WrelaCore
namespace WordRegion

private def magnitude (a : Nat) : Build Nat := do
  emit (.choose (← binary .lt a (← literal 0) true) (← neg a) a)
def extremum (low : Bool) (a b : Nat) : Build Nat := do
  emit (.choose (← binary (if low then .lt else .gt) a b true) a b)

private abbrev Pair := Nat × Nat
private def addWide (a b : Pair) : Build Pair := do
  let lo ← binary .add a.1 b.1
  let carry ← binary .lt lo a.1
  return (lo,← binary .add (← binary .add a.2 b.2) carry)

private def mulWide (a b : Nat) : Build Pair := do
  let h ← literal 16
  let mask ← literal 65535
  let la ← binary .band a mask
  let lb ← binary .band b mask
  let ha ← binary .shr a h
  let hb ← binary .shr b h
  let x ← binary .mul la hb
  let y ← binary .mul ha lb
  let base := (← binary .mul la lb, ← binary .mul ha hb)
  let s ← addWide base (← binary .shl x h, ← binary .shr x h)
  addWide s (← binary .shl y h, ← binary .shr y h)

/-- For positive d, floor(2^32/d) underestimates the scaled reciprocal by
    less than one. The high product needs at most one correction. -/
def quotient (value d : Nat) : Build Nat := do
  if d ≤ 1 then return value
  if isPow2 d then return ← binary .shr value (← literal (log2Floor d)) true
  let sign ← binary .lt value (← literal 0) true
  let a ← emit (.choose sign (← binary .sub (← neg value) (← literal 1)) value)
  let (_,approx) ← mulWide a (← literal (4294967296 / d))
  let den ← literal d
  let rem ← binary .sub a (← binary .mul approx den)
  let q ← binary .add approx (← binary .ge rem den)
  emit (.choose sign (← binary .bxor q (← literal 4294967295)) q)

def length3 (x y z : Nat) (bits := 21) : Build Nat := do
  let x ← magnitude x
  let y ← magnitude y
  let z ← magnitude z
  let sum ← addWide (← addWide (← mulWide x x) (← mulWide y y)) (← mulWide z z)
  repeatWord (← literal 0) bits false fun acc i => do
    let bit ← binary .shl (← literal 1) (← binary .sub (← literal (bits-1)) i)
    let trial ← binary .bor acc bit
    let sq ← mulWide trial trial
    let ok ← binary .bor (← binary .lt sq.2 sum.2)
      (← binary .band (← binary .eq sq.2 sum.2) (← binary .le sq.1 sum.1))
    emit (.choose ok trial acc)

/-- If each component is at most 32767 in magnitude, all three
    squares and their sum fit in one unsigned word. -/
def shortNorm (x y z bits : Nat) : Build Nat := do
  let sum ← binary .add (← binary .add (← binary .mul x x) (← binary .mul y y)) (← binary .mul z z)
  repeatWord (← literal 0) bits false fun acc i => do
    let bit ← binary .shl (← literal 1) (← binary .sub (← literal (bits-1)) i)
    let trial ← binary .bor acc bit
    emit (.choose (← binary .le (← binary .mul trial trial) sum) trial acc)

/-- Match the two cases of OpticalRange.root_loop_exact. An unsigned
    sum of three squares and every trial square fit in a single word
    after testing all three magnitudes. A rejected lane still receives
    the full wide result. Keep the branches as actual guarded regions,
    since a select alone would execute both root loops. -/
def sphereNorm (x y z : Nat) : Build Nat := do
  let ax ← magnitude x
  let ay ← magnitude y
  let az ← magnitude z
  let high ← binary .bor ax (← binary .bor ay az)
  let small ← binary .lt high (← literal 32768)
  let yes ← literal 0
  let no ← litI (-1)
  let a ← repeatWord (← emit (.choose small yes no)) 1 true fun _ _ =>
    shortNorm ax ay az 16
  let b ← repeatWord (← emit (.choose small no yes)) 1 true fun _ _ =>
    length3 x y z 23
  emit (.choose small a b)

private def foldPeriod (v d : Nat) : Build Nat := do
  if d == 0 then return v
  let q ← quotient (← binary .add v (← literal (d/2))) d
  binary .sub v (← binary .mul q (← literal d))

private def rotatedComponent (x y z : Nat) (r : IntTriple) (n : Nat) : Build Nat := do
  let ax ← binary .mul x (← litI r.1)
  let byVal ← binary .mul y (← litI r.2.1)
  let cz ← binary .mul z (← litI r.2.2)
  quotient (← binary .add ax (← binary .add byVal cz)) n

def rotateWords (m : Pga16Motor) (x y z : Nat) : Build (Nat × Nat × Nat) := do
  let n := m.rotNormSq.toNat
  if n == 0 || (m.b23 == 0 && m.b31 == 0 && m.b12 == 0) then return (x,y,z)
  let (a,b,c) := sandwichRows m.s m.b23 m.b31 m.b12
  return (← rotatedComponent x y z a n, ← rotatedComponent x y z b n, ← rotatedComponent x y z c n)

def distanceCode (x y z : Nat) : ShapeExpr → Build Nat
  | .varS sp _ => unsupported sp "Unresolved shape"
  | .sphereS _ r => do binary .sub (← sphereNorm x y z) (← literal r)
  | .boxS _ a b c => do
    let dx ← binary .sub (← magnitude x) (← literal a)
    let dy ← binary .sub (← magnitude y) (← literal b)
    let dz ← binary .sub (← magnitude z) (← literal c)
    extremum false dx (← extremum false dy dz)
  | .moveS _ part a b c => do
    distanceCode (← binary .sub x (← litI a)) (← binary .sub y (← litI b)) (← binary .sub z (← litI c)) part
  | .repS _ part a b c => do
    let i ← foldPeriod x a
    let j ← foldPeriod y b
    let k ← foldPeriod z c
    if let .sphereS _ r := part then
      let limit := max a (max b c)
      if min a (min b c) > 0 && limit < 65536 then
        return ← binary .sub (← shortNorm i j k (log2Floor limit + 1)) (← literal r)
    distanceCode i j k part
  | .rotorS _ part rx ry rz s => do
    let m := shapeRotor rx ry rz s
    let (i,j,k) ← rotateWords {m with b23 := -m.b23,b31 := -m.b31,b12 := -m.b12} x y z
    distanceCode i j k part
  | .unionS _ a b => do extremum true (← distanceCode x y z a) (← distanceCode x y z b)
  | .interS _ a b => do extremum false (← distanceCode x y z a) (← distanceCode x y z b)
  | .diffS _ a b => do extremum false (← distanceCode x y z a) (← neg (← distanceCode x y z b))

/-- A signed Q8.8 component is either a small literal or a value bounded
    in the source. The backend never repairs an unbounded direction. -/
def axisMagnitude : TypedExpr → Option Nat
  | .lit _ .fix16 _ _ n | .unop _ .fix16 _ _ .neg (.lit _ .fix16 _ _ n) => some n
  | _ => none

def boundedAxis (e : TypedExpr) : Bool :=
  match e with
  | .call _ .fix16 _ _ "clamp" [_,lo,hi] =>
    (axisMagnitude lo).any (· ≤ 256) && (axisMagnitude hi).any (· ≤ 256)
  | x => (axisMagnitude x).any (· ≤ 256)

def march (sp : Span) (sh : ShapeDecl) (x y z a b c steps : Nat)
    (originBound : Nat := 32768) : Build Nat := do
  let scene := resolveShape sh
  let radius := originBound + rayLimit
  let some step := distanceBound radius scene | unsupported sp "Ray scene outside exact arithmetic range"
  unless originBound ≤ 1048576 && steps ≤ 4096 &&
      (distanceBound (radius + step) scene).isSome do unsupported sp "Unbounded ray or step count"
  if steps == 0 then return ← litI (-1)
  let result ← repeatWord (← literal 0) steps true fun t _ => do
    let point := fun (v d : Nat) => do
      binary .add v (← quotient (← binary .mul t d) 256)
    let dist ← distanceCode (← point x a) (← point y b) (← point z c) scene
    let hit ← binary .le dist (← literal 0) true
    -- Stop before the next query, even when it would land on a surface.
    let advance ← binary .add dist t
    let miss ← binary .gt advance (← literal rayLimit)
    let next ← emit (.choose miss (← litI (-1)) advance)
    emit (.choose hit (← binary .sub (← litI (-2)) t) next)
  let value ← binary .sub (← litI (-2)) result
  sign16 (← emit (.choose (← binary .lt result (← literal 0) true) value (← litI (-1))))

def packedWords (ty : DeclTy) : Nat :=
  if ty == .htable8 then HTable8.width else
  if ty == .leech24 then 12 else if ty == .fiber8 .i16 then 4 else if ty == .fiber8 .i32 then 8 else 0

def packetBase (env : Env) (sp : Span) (name dom x : String) (ty := DeclTy.leech24) : Build Nat := do
  let some info := env.p.prog.env.findField name | unsupported sp "Missing packet field"
  unless info.dom == dom && dom == env.dom && info.ty == ty && packedWords ty > 0 &&
      x == env.lane && (env.locals.lookup x).isNone && env.indices.isEmpty &&
      (env.foldIndices.lookup x).isNone && env.endpoints.isEmpty do
    unsupported sp "Expected a same-lane htable8, leech24, fiber8<i16> or fiber8<i32> field"
  storage env.p sp ("field." ++ name) (4 * packedWords ty) env.card

def pairIndex (j : Nat) (stride := 12) : Build Nat := do
  binary .add (← binary .mul (← emit .lane) (← literal stride)) (← literal j)

/-- Use the latest complete packet for ordered reads. A previous-value
    read bypasses all pending stores in this region. -/
def packetWord (env : Env) (j : Nat) : TypedExpr → Build Nat
  | .var sp ty _ _ x => do
    let some words := env.packetVars.lookup x | unsupported sp "Unknown packet binding"
    unless words.size == packedWords ty do unsupported sp "Invalid packet size"
    let some r := words[j]? | unsupported sp "Missing packet component"
    return r
  | .unop _ _ _ _ .prev arg => packetWord {env with prev := true} j arg
  | .indexGet sp ty _ _ name dom (.var _ _ _ _ x) => do
    let off ← packetBase env sp name dom x ty
    unless env.prev do
      if let some words := (← get).packets.lookup off then
        let some r := words[j]? | unsupported sp "Missing packet word"
        return r
    emit (.gather off (← pairIndex j (packedWords ty)))
  | e => unsupported e.span "Project a packet field or a bound packet"

private def butterfly8 (env : Env) (sp : Span) (input : Array Nat) : Build (Array Nat) := do
  unless input.size == 4 do unsupported sp "Walsh input must have eight signed lanes"
  let mut v := #[]
  for bits in input do
    v := (v.push (← sign16 bits)).push (← binary .shr bits (← literal 16) true)
  v ← executeFwht env sp v
  let mut words := #[]
  for j in [:4] do
    let lo ← binary .band v[2*j]! (← literal 65535)
    words := words.push (← binary .bor lo (← binary .shl v[2*j+1]! (← literal 16)))
  return words

/-- Preserve the innermost unsupported expression. Evaluating its type
    or rendering a token is unnecessary on the success path. -/
@[inline] def atExpr (env : Env) (e : TypedExpr) (job : Build α) : Build α := fun g =>
  match job.run g with
  | .ok result => .ok result
  | .error d =>
    if d.site.isSome then .error d
    else .error {d with site := some (Site.expression e env.path)}

/-- Scalar and packed returns share argument order and the same fresh
    parameter context. Evaluate all arguments in the caller's environment
    before binding even the first parameter. -/
private def callEnv (env : Env) (sp : Span) (step : TypedStepDecl) (args : List TypedExpr)
    (scalar : Env → TypedExpr → Build Nat)
    (packet : Env → TypedExpr → Build (Array Nat)) : Build Env := do
  unless args.length == step.params.length do unsupported sp "Step arity mismatch"
  let mut vals := []
  let mut packets := []
  for ((arg,(param,ty)),i) in (args.zip step.params).zipIdx do
    let ctx := env.child s!"arg{i}"
    unless ty == arg.ty do unsupported arg.span "Step argument type mismatch"
    if packedWords ty > 0 then
      packets := (param,← packet ctx arg) :: packets
    else
      vals := (param,← scalar ctx arg) :: vals
  return {env with locals := vals.reverse, packetVars := packets.reverse}

private def wordLanes (scalar : Env → TypedExpr → Build Nat) (env : Env)
    (sp : Span) (args : List TypedExpr) : Build (Array Nat) := do
  unless args.length == 8 && args.all (·.ty == .i32) do unsupported sp "Expected eight i32 lanes"
  let mut words := #[]
  for (a,j) in args.zipIdx do
    words := words.push (← scalar (env.child s!"arg{j}") a)
  return words

private def lowerPacked (scalar : Env → TypedExpr → Build Nat) :
    Nat → Env → TypedExpr → Build (Array Nat)
  | 0, env, e => atExpr env e (unsupported e.span "Packet exceeds the lowering depth budget")
  | f+1, env, e => atExpr env e do
    let n := packedWords e.ty
    unless n > 0 do unsupported e.span "Expected a packet expression"
    match e with
    | .unop _ _ _ _ .prev a => lowerPacked scalar f {env.child "a" with prev := true} a
    | .letE _ _ _ _ name val body =>
      let scope ← if packedWords val.ty > 0 then do
          let packet ← lowerPacked scalar f (env.child "v") val
          pure {env.child "b" with packetVars := (name,packet) :: env.packetVars}
        else do
          let slot ← scalar (env.child "v") val
          pure {env.child "b" with locals := (name,slot) :: env.locals}
      lowerPacked scalar f scope body
    | .ifE sp _ _ _ cond a b =>
      let test ← scalar (env.child "c") cond
      let yes ← lowerPacked scalar f (env.child "t") a
      let no ← lowerPacked scalar f (env.child "e") b
      unless yes.size == n && no.size == n do unsupported sp "Mismatched packet branches"
      let mut words := #[]
      for i in [:n] do
        words := words.push (← emit (.choose test yes[i]! no[i]!))
      return words
    | .call sp .htable8 _ _ "ht8_put" [bank,key,value] =>
      let slots ← lowerPacked scalar f (env.child "arg0") bank
      let k ← scalar (env.child "arg1") key
      Table.update sp slots k (← scalar (env.child "arg2") value)
    | .call sp (.fiber8 .i32) _ _ "topk8" [scores,.lit _ .i32 _ _ k] =>
      unless scores.ty == .fiber8 .i32 do unsupported sp "Expected eight signed scores"
      executeTopK env sp k (← lowerPacked scalar f (env.child "arg0") scores)
    | .call sp (.fiber8 .i32) _ _ "pack8_i32" args => wordLanes scalar env sp args
    | .call sp (.fiber8 .i32) _ _ "fwht8" args =>
      executeFwht env sp (← wordLanes scalar env sp args)
    | .call sp (.fiber8 .i16) _ _ "walsh8" [a] =>
      butterfly8 env sp (← lowerPacked scalar f (env.child "arg0") a)
    | .call sp .leech24 _ _ "pack24" args =>
      unless args.length == 24 && args.all (·.ty == .i16) do unsupported sp "Expected 24 signed lanes"
      let mut words := #[]
      let mut lo := 0
      for (a,j) in args.zipIdx do
        let reg ← scalar (env.child s!"arg{j}") a
        if j % 2 == 0 then lo ← binary .band reg (← literal 65535)
        else words := words.push (← binary .bor lo (← binary .shl reg (← literal 16)))
      return words
    | .call sp ty _ _ name args =>
      let some step := env.p.prog.steps.find? (·.name == name) |
        unsupported sp s!"Unsupported packet call {name}"
      unless step.retTy == ty do unsupported sp "Step result type mismatch"
      let scope ← callEnv env sp step args scalar (lowerPacked scalar f)
      lowerPacked scalar f scope step.body
    | _ => return (← (List.range n).mapM (fun j => packetWord env j e)).toArray

def lowerPacket (env : Env) (scalar : Env → TypedExpr → Build Nat)
    (e : TypedExpr) : Build (Array Nat) :=
  lowerPacked scalar 64 env e

private def projectLane (env : Env) (scalar : Env → TypedExpr → Build Nat)
    (f : Nat) (arg : TypedExpr) (j : Nat) : Build Nat := do
  let bits ← match arg with
    | .var .. | .indexGet .. => packetWord env (j/2) arg
    | _ => do
      let words ← lowerPacked scalar f env arg
      let some bits := words[j/2]? | unsupported arg.span "Missing packed projection"
      pure bits
  if j % 2 == 0 then sign16 bits else binary .shr bits (← literal 16) true

/-- Recognize the absorbing branch of a bounded signed recurrence.
    The alternate expression must be exactly the incoming accumulator. -/
def nonnegativeBody (acc : String) : TypedExpr → Option TypedExpr
  | .ifE _ .i32 _ _
      (.binop _ _ _ _ .ge (.var _ .i32 _ _ x) (.lit _ .i32 _ _ 0))
      body (.var _ .i32 _ _ y) =>
    if x == acc && y == acc then some body else none
  | _ => none

/-- Eager backends must mask before loading as well as after. The local
    carrying the address and the inlined index use the same sequence. -/
private def guardedDenseRead (env : Env) (sp : Span) (dom : String) (idx : Nat)
    (storageFor : Env → Build Nat) : Build Nat := do
  let some n := domainCardOf env.p.prog.env dom | unsupported sp "Missing index domain"
  unless env.endpoints.isEmpty && env.indices.isEmpty && (env.p.prog.env.findPool dom).isNone &&
      n > 0 && n < 4294967296 do
    unsupported sp "Stored indices require a dense word domain"
  let base ← storageFor {env with dom,card := n}
  modify fun g => {g with sharedReads := (base,sp) :: g.sharedReads}
  let valid ← binary .lt idx (← literal n)
  let z ← literal 0
  let safe ← emit (.choose valid idx z)
  emit (.choose valid (← emit (.gather base safe)) z)

private def indexedWord (env : Env) (sp : Span) (name dom : String) (ty : DeclTy) (idx : Nat) :
    Build Nat :=
  guardedDenseRead env sp dom idx (fun owner => address owner sp name ty)

/-- Floor division by a positive magnitude on the complemented numerator
    implements Euclidean division for negative dividends. Using unsigned
    division handles the magnitude of the signed minimum as well. -/
@[inline] def divisionCircuit {m : Type → Type} [Monad m] {α : Type}
    (lit : Nat → m α) (op : WordBin → Bool → α → α → m α)
    (mux : α → α → α → m α) (a b : α) (signed remainder : Bool) : m α := do
  let z ← lit 0
  let q ← if signed then do
    let mask ← lit 4294967295
    let left ← op .lt true a z
    let n ← mux left (← op .bxor false a mask) a
    let right ← op .lt true b z
    let d ← mux right (← op .sub false z b) b
    let u ← op .udiv false n d
    let s ← mux left (← op .bxor false u mask) u
    mux right (← op .sub false z s) s
  else op .udiv false a b
  let result ← if remainder then op .sub false a (← op .mul false b q) else pure q
  mux (← op .eq false b z) z result

def divideWord (a b : Nat) (signed remainder : Bool) : Build Nat :=
  divisionCircuit literal (fun op s x y => binary op x y s)
    (fun c y n => emit (.choose c y n)) a b signed remainder

def lowerExpr (env : Env) : Nat → TypedExpr → Build Nat
  | 0, e => atExpr env e (unsupported e.span "Expression exceeds the lowering depth budget")
  | f+1, e => atExpr env e do
    match e with
    | .boolLit sp _ _ b => emitAt (some sp) (.literal (if b then 1 else 0))
    | .lit sp ty _ _ n =>
      if halfScalar ty || ty == .i16 then return ← sign16 (← emitAt (some sp) (.literal (n % 65536)))
      unless word ty do unsupported sp "Expected a 32-bit literal"
      emitAt (some sp) (.literal (n % 2^32))
    | .var sp _ _ _ name =>
      if let some slot := env.locals.lookup name then return slot
      if let some binding := env.foldIndices.lookup name then return binding.reg
      if let some idx := env.indices.lookup name then return idx
      if let some idx := env.endpoints.lookup name then return ← emit (.literal idx)
      if name == env.lane then emit .lane else unsupported sp s!"Unknown lane variable {name}"
    | .vec3Lit sp .fix16 _ _ x y z =>
      let arg ← match env.component with
        | "x" => pure x
        | "y" => pure y
        | "z" => pure z
        | _ => unsupported sp "Missing component of vector"
      sign16 (← lowerExpr (env.child env.component) f arg)
    | .fieldGet _ _ _ _ obj fld => lowerExpr {env.child "i" with component := fld} f obj
    | .entityField sp ty _ _ name dom (.var _ _ _ _ i) fld =>
      unless dom == env.dom do unsupported sp "Cross-domain entity read"
      readHalf (← packedAddress env sp ("entity." ++ name ++ "." ++ fld) i ty) env.prev
    | .indexGet sp (.idx dest) _ _ key owner (.var _ ty _ _ i) =>
      if let some bound := env.locals.lookup i then
        unless ty == .idx owner && (env.foldIndices.lookup i).isNone do
          unsupported sp "Shadowed or mismatched index field owner"
        -- The gathered bits are an index value, not permission to access
        -- another column. Any later dereference checks its own range.
        return ← guardedDenseRead env sp owner bound fun source => do
          let some col := env.p.layout.findCol ("field." ++ key) |
            unsupported sp "Missing stored index column"
          unless col.elemTy == .idx dest do unsupported sp "Stored index type differs from layout"
          indexStorage source sp key dest
      unless owner == env.dom && i == env.lane && (env.locals.lookup i).isNone &&
          (env.foldIndices.lookup i).isNone && env.indices.isEmpty && env.endpoints.isEmpty do
        unsupported sp "Expected a same-owner index field"
      read (← indexStorage env sp key dest) env.prev
    | .indexGet sp ty _ _ name dom idx@(.call _ (.idx dest) _ _ "$index_at" _)
    | .indexGet sp ty _ _ name dom idx@(.indexGet _ (.idx dest) ..) =>
      unless dom == dest do unsupported sp "Index domain mismatch"
      indexedWord env sp name dom ty (← lowerExpr (env.child "i") f idx)
    | .indexGet sp ty _ _ name dom (.var _ indexTy _ _ i) =>
      if let some bound := env.locals.lookup i then
        unless indexTy == .idx dom && (env.foldIndices.lookup i).isNone do
          unsupported sp "Shadowed or mismatched stored index"
        return ← indexedWord env sp name dom ty bound
      if let some binding := env.foldIndices.lookup i then
        unless (env.locals.lookup i).isNone && binding.dom == dom do
          unsupported sp "Shadowed fold variable or mismatched domain"
        if halfField ty then
          let col ← if halfScalar ty then pure ("field." ++ name) else do
            unless ["x","y","z"].contains env.component do
              unsupported sp "Expected a folded vector component"
            pure ("field." ++ name ++ "." ++ env.component)
          let off ← storage env.p sp col 2 binding.card
          modify fun g => {g with sharedReads := (off,sp) :: g.sharedReads}
          let one ← literal 1
          let idx ← binary .shr binding.reg one
          let shift ← binary .shl (← binary .band binding.reg one) (← literal 4)
          return ← sign16 (← binary .shr (← emit (.gather off idx)) shift)
        let off ← address {env with dom, card := binding.card} sp name ty
        modify fun g => {g with sharedReads := (off,sp) :: g.sharedReads}
        return ← emit (.gather off binding.reg)
      unless dom == env.dom && (env.locals.lookup i).isNone do
        unsupported sp "Cross-domain or shadowed field index"
      if halfField ty then
        return ← readHalf (← packedAddress env sp ("field." ++ name) i ty) env.prev
      let base ← address env sp name ty
      if let some idx := env.indices.lookup i then
        unless env.prev do unsupported sp "A current edge read requires ordered collision handling"
        return ← emit (.gather base idx)
      if let some fixed := env.endpoints.lookup i then return ← read (base + 4*fixed) env.prev
      unless i == env.lane do unsupported sp "Cross-lane read needs a distinct snapshot"
      read base env.prev
    | .unop sp ty _ _ .hold inner =>
      let some slot := env.p.layout.findHoldSlotByKey env.path | unsupported sp "Missing hold slot"
      let .indexGet _ srcTy _ _ name dom (.var _ _ _ _ i) := inner |
        unsupported sp "Hold refresh requires a same-lane field"
      let some dst := env.p.layout.findCol slot.colPrefix | unsupported sp "Missing hold storage"
      unless i == env.lane && dom == env.dom && (env.locals.lookup i).isNone &&
          ty == srcTy && slot.ty == ty && slot.card == env.card && dst.seg == .state &&
          dst.card == env.card && dst.elemTy == ty && dst.elemBytes == 4 && dst.off % 4 == 0 &&
          dst.off ≥ 4 && dst.off + 4 * env.card ≤ env.p.layout.memLayout.stateBytes do
        unsupported sp "Invalid hold index, type or layout"
      let src ← address env sp name ty
      let period ← liftM (clockPeriod env.p sp inner.clk)
      modify fun g => {g with holds := ⟨slot,src,dst.off,period⟩ :: g.holds}
      emit (.load dst.off)
    | .unop _ _ _ _ .prev arg => lowerExpr { env.child "a" with prev := true } f arg
    | .unop _ ty _ _ .neg arg =>
      let neg ← binary .sub (← emit (.literal 0)) (← lowerExpr (env.child "a") f arg)
      if halfScalar ty || ty == .i16 then sign16 neg else pure neg
    | .unop _ _ _ _ .bitNot arg => binary .bxor (← emit (.literal 4294967295)) (← lowerExpr (env.child "a") f arg)
    | .unop _ _ _ _ .not arg => binary .eq (← emit (.literal 0)) (← lowerExpr (env.child "a") f arg)
    | .binop sp _ _ _ op left right =>
      if halfScalar left.ty then
        let a ← lowerExpr (env.child "l") f left
        let b ← lowerExpr (env.child "r") f right
        match op with
        | .add => return ← sat16 (← binary .add a b)
        | .sub => return ← sat16 (← binary .sub a b)
        | .mul | .mulSat =>
          unless left.ty == .q15 do unsupported sp "Expected a Q15 product"
          return ← sat16 (← binary .shr (← binary .mul a b) (← literal 15) true)
        | .lt => return ← binary .lt a b true
        | .le => return ← binary .le a b true
        | .gt => return ← binary .gt a b true
        | .ge => return ← binary .ge a b true
        | .eq => return ← binary .eq a b
        | .ne => return ← binary .ne a b
        | .bitAnd => return ← binary .band a b
        | .bitXor => return ← binary .bxor a b
        | .shr =>
          let z ← literal 0
          let amount ← emit (.choose (← binary .lt b z true) (← binary .sub z b) b)
          return ← binary .shr a (← binary .band amount (← literal 15)) true
        | _ => unsupported sp "Unsupported fixed-point operator"
      unless word left.ty || left.ty == .bool || (match left.ty with | .idx .. => true | _ => false) do unsupported sp "Unsupported operand type"
      let a ← lowerExpr (env.child "l") f left
      let b ← lowerExpr (env.child "r") f right
      let signed := left.ty == .i32
      match op with
      | .add => binary .add a b
      | .sub => binary .sub a b
      | .mul => binary .mul a b
      | .div | .mod => divideWord a b signed (op == .mod)
      | .bitAnd | .and => binary .band a b
      | .bitOr | .or => binary .bor a b
      | .bitXor => binary .bxor a b
      | .eq => binary .eq a b
      | .ne => binary .ne a b
      | .lt => binary .lt a b signed
      | .le => binary .le a b signed
      | .gt => binary .gt a b signed
      | .ge => binary .ge a b signed
      | .shl | .shr =>
        let mut amount := b
        if right.ty == .i32 then
          let zslot ← emit (.literal 0)
          amount ← emit (.choose (← binary .lt b zslot true) (← binary .sub zslot b) b)
        let shift ← binary .band amount (← emit (.literal 31))
        binary (if op == .shr then .shr else .shl) a shift signed
      | _ => unsupported sp s!"Unsupported word operator {(Site.expression e env.path).operation}"
    | .matchE sp _ _ _ scrut arms =>
      let key ← lowerExpr (env.child "s") f scrut
      let mut result ← literal 0
      for ((pat,rhs),i) in arms.zipIdx.reverse do
        let val ← lowerExpr (env.child s!"arm{i}") f rhs
        match pat with
        | .wild => result := val
        | .lit n =>
          let limit := if scrut.ty == .i32 then 2^31 else if halfScalar scrut.ty then 2^15 else 2^32
          if n < limit then result ← emit (.choose (← binary .eq key (← literal n)) val result)
        | .boolLit b => result ← emit (.choose key (if b then val else result) (if b then result else val))
        | _ => unsupported sp "Only integer literal and wildcard cases are word matches"
      return result
    | .foldE sp ty _ _ indexVar dom acc init body =>
      let some card := domainCardOf env.p.prog.env dom | unsupported sp "Unknown fold domain"
      let index := match ty with | .idx _ => true | _ => false
      unless (word ty || index) && (env.p.prog.env.findPool dom).isNone && card > 0 && card ≤ 4096 &&
          env.indices.isEmpty && env.endpoints.isEmpty && indexVar != env.lane &&
          (env.locals.lookup indexVar).isNone && (env.foldIndices.lookup indexVar).isNone do
        unsupported sp "Expected a fresh index and a bounded dense word fold"
      let start ← lowerExpr (env.child "i") f init
      repeatWord start card false fun value ordinal =>
        let binding : FoldIndex := ⟨dom,card,ordinal⟩
        lowerExpr {env.child "b" with
          locals := (acc,value) :: env.locals
          foldIndices := (indexVar,binding) :: env.foldIndices} f body
    | .repeatE sp _ _ _ n name init body =>
      let v ← lowerExpr (env.child "i") f init
      if n == 0 then return v
      unless n ≤ 4096 do unsupported sp "Repeat exceeds direct budget"
      if let some active := nonnegativeBody name body then
        return ← repeatWord v n true fun acc _ =>
          lowerExpr {(env.child "b").child "t" with locals := (name,acc) :: env.locals} (f-1) active
      repeatWord v n false fun acc _ =>
        lowerExpr {env.child "b" with locals := (name,acc) :: env.locals} f body
    | .ifE _ _ _ _ c a b =>
      -- A guarded fold need not run a nested query for rejected lanes.
      -- Keep the original select, since the payload may itself be negative.
      let cond ← lowerExpr (env.child "c") f c
      let guarded := !env.foldIndices.isEmpty && (match b with
        | .var .. => true
        | _ => false) && (match a with
        | .ifE .. | .letE .. | .call .. | .repeatE .. | .foldE .. => true
        | _ => false)
      let yes ← if guarded then do
          let start ← emit (.choose cond (← literal 0) (← litI (-1)))
          repeatWord start 1 true fun _ _ => lowerExpr (env.child "t") f a
        else lowerExpr (env.child "t") f a
      emit (.choose cond yes (← lowerExpr (env.child "e") f b))
    | .letE _ _ _ _ name val body =>
      if packedWords val.ty > 0 then
        let packet ← lowerPacked (fun c => lowerExpr c f) f (env.child "v") val
        return ← lowerExpr {env.child "b" with packetVars := (name,packet) :: env.packetVars} f body
      let slot ← lowerExpr (env.child "v") f val
      lowerExpr {env.child "b" with locals := (name,slot) :: env.locals} f body
    | .call sp .i32 _ _ "ht8_get" [bank,key] | .call sp .i32 _ _ "ht8_status" [bank,key] =>
      let slots ← lowerPacked (fun c => lowerExpr c f) f (env.child "arg0") bank
      let status := match e with | .call _ _ _ _ "ht8_status" _ => true | _ => false
      Table.readSlot sp slots (← lowerExpr (env.child "arg1") f key) status
    | .call sp .i32 _ _ "lane8_i32" [arg,.lit _ .i32 _ _ j] =>
      unless j < 8 && arg.ty == .fiber8 .i32 do unsupported sp "Expected i32 lane 0..7"
      let lanes ← lowerPacked (fun c => lowerExpr c f) f (env.child "arg0") arg
      let some r := lanes[j]? | unsupported sp "Missing i32 lane"
      return r
    | .call sp .i32 _ _ "lane8" [arg,.lit _ .i32 _ _ j] =>
      unless j < 8 && arg.ty == .fiber8 .i16 do unsupported sp "Expected fiber lane 0..7"
      projectLane (env.child "arg0") (fun c => lowerExpr c f) f arg j
    | .call sp .i32 _ _ "lane24" [arg,.lit _ .i32 _ _ j] =>
      unless j < 24 do unsupported sp "Expected packet lane 0..23"
      projectLane (env.child "arg0") (fun c => lowerExpr c f) f arg j
    | .call _ .q15 _ _ "q15_raw" [x] => sat16 (← lowerExpr (env.child "arg0") f x)
    | .call _ .q15 _ _ "phasor_re" [a,b,c,d] | .call _ .q15 _ _ "phasor_im" [a,b,c,d] =>
      let ar ← lowerExpr (env.child "arg0") f a
      let ai ← lowerExpr (env.child "arg1") f b
      let br ← lowerExpr (env.child "arg2") f c
      let bi ← lowerExpr (env.child "arg3") f d
      let im := match e with | .call _ _ _ _ "phasor_im" _ => true | _ => false
      let left ← binary .mul ar (if im then bi else br)
      let right ← binary .mul ai (if im then br else bi)
      let raw ← binary (if im then .add else .sub) left right
      let scaled ← sat16 (← binary .shr raw (← literal 15) true)
      -- The only unrepresentable numerator is +2^31. The lowest
      -- possible sum is strictly greater than −2^31.
      if !im then return scaled
      let overflow ← binary .eq raw (← literal 2147483648)
      emit (.choose overflow (← literal 32767) scaled)
    | .call _ .i16 _ _ "lo16" [x] => sign16 (← lowerExpr (env.child "arg0") f x)
    | .call _ _ _ _ "to_fix16" [x] => sign16 (← lowerExpr (env.child "arg0") f x)
    | .call _ _ _ _ "to_i32" [x] | .call _ _ _ _ "to_u32" [x] => lowerExpr (env.child "arg0") f x
    | .call _ .i32 _ _ "abs" [x] => magnitude (← lowerExpr (env.child "arg0") f x)
    | .call sp ty _ _ "$held_at" [bank,ix] =>
      let .forExpr _ elem _ _ binder dom (.unop _ t _ _ .hold inner) := bank |
        unsupported sp "Expected an explicitly held comprehension"
      let .indexGet _ s _ _ name srcDom (.var _ iTy _ _ i) := inner |
        unsupported sp "Held gather requires a direct field projection"
      let some n := domainCardOf env.p.prog.env dom | unsupported sp "Missing held domain"
      let path := ((env.child "arg0").child "b").path
      let some slot := env.p.layout.findHoldSlotByKey path | unsupported sp "Missing held bank"
      let some dst := env.p.layout.findCol slot.colPrefix | unsupported sp "Missing held storage"
      -- Multiple owners would require a tiled refresh with a repeated
      -- source. Fail closed until that schedule has been validated.
      unless env.card == 1 && env.indices.isEmpty && env.endpoints.isEmpty &&
          env.foldIndices.isEmpty && i == binder && dom == srcDom && iTy == .idx dom &&
          ix.ty == .idx dom && (env.p.prog.env.findPool dom).isNone && n > 0 && n ≤ 2^31 &&
          t == ty && elem == ty && s == ty && slot.ty == ty && slot.card == n &&
          dst.seg == .state && dst.card == n && dst.elemTy == ty && dst.elemBytes == 4 &&
          dst.off % 4 == 0 && dst.off ≥ 4 && dst.off + 4*n ≤ env.p.layout.memLayout.stateBytes do
        unsupported sp "Invalid held gather domain, owner, type or layout"
      let src ← address {env with dom,card := n} sp name ty
      let period ← liftM (clockPeriod env.p sp inner.clk)
      modify fun g => {g with holds := ⟨slot,src,dst.off,period⟩ :: g.holds, sharedReads := (dst.off,sp) :: g.sharedReads}
      let index ← lowerExpr (env.child "arg1") f ix
      let valid ← binary .lt index (← literal n)
      let zero ← literal 0
      let safe ← emit (.choose valid index zero)
      emit (.choose valid (← emit (.gather dst.off safe)) zero)
    | .call sp (.idx dom) _ _ "$index_at" [anchor,x,.lit _ .i32 _ _ hi] =>
      unless anchor.ty == .idx dom && x.ty == .i32 && (env.p.prog.env.findPool dom).isNone &&
          env.p.prog.env.domCard? dom == some (hi+1) && hi < 2^31 do
        unsupported sp "Invalid index_at bound"
      let _ ← lowerExpr (env.child "arg0") f anchor
      let value ← lowerExpr (env.child "arg1") f x
      let top ← literal hi
      let low ← literal 0
      let bounded ← emit (.choose (← binary .lt value top true) value top)
      emit (.choose (← binary .gt bounded low true) bounded low)
    | .call sp ty _ _ "clamp" [x,lo,hi] =>
      unless word ty || halfScalar ty do unsupported sp "Expected numeric clamp"
      let a ← lowerExpr (env.child "arg0") f x
      let l ← lowerExpr (env.child "arg1") f lo
      let h ← lowerExpr (env.child "arg2") f hi
      let m ← emit (.choose (← binary .lt a h (ty != .u32)) a h)
      emit (.choose (← binary .gt m l (ty != .u32)) m l)
    | .call sp _ _ _ "sdf_raymarch" [.var _ _ _ _ name,origin,dir,.lit _ _ _ _ count] =>
      let some sh := env.p.prog.raw.items.findSome? (fun
        | .shapeDecl a => if a.name == name then some a else none
        | _ => none) | unsupported sp "Missing ray shape"
      let v := env.child "arg1"
      let x ← lowerExpr {v with component := "x"} f origin
      let y ← lowerExpr {v with component := "y"} f origin
      let z ← lowerExpr {v with component := "z"} f origin
      let .vec3Lit _ .fix16 _ _ dx dy dz := dir |
        unsupported dir.span "Expected three Q8.8 ray components"
      for d in [dx,dy,dz] do
        unless boundedAxis d do
          unsupported d.span "Ray component needs a [-256,256] bound. Use an explicit clamp."
      let v := env.child "arg2"
      let a ← lowerExpr (v.child "x") f dx
      let b ← lowerExpr (v.child "y") f dy
      let c ← lowerExpr (v.child "z") f dz
      march sp sh x y z a b c count
    | .call sp ty _ _ name args =>
      if name == "min" || name == "max" then
        let [x,y] := args | unsupported sp "Expected two arguments"
        unless word ty || halfScalar ty || ty == .i16 do unsupported sp "Expected comparable numeric words"
        let a ← lowerExpr (env.child "arg0") f x
        let b ← lowerExpr (env.child "arg1") f y
        let keep ← binary (if name == "min" then .lt else .gt) a b (ty != .u32)
        return ← emit (.choose keep a b)
      if let some sh := env.p.prog.raw.items.findSome? (fun
        | .shapeDecl a => if a.name == name then some a else none
        | _ => none) then
        let [point] := args | unsupported sp "Expected a shape point"
        let scene := resolveShape sh
        unless (distanceBound 32768 scene).isSome do unsupported sp "Shape outside arithmetic range"
        let x ← lowerExpr {env with component := "x"} f point
        let y ← lowerExpr {env with component := "y"} f point
        let z ← lowerExpr {env with component := "z"} f point
        return ← sign16 (← distanceCode x y z scene)
      let some step := env.p.prog.steps.find? (·.name == name) | unsupported sp s!"Unsupported call {name}"
      let scalar := fun c => lowerExpr c f
      let scope ← callEnv env sp step args scalar (lowerPacked scalar f)
      lowerExpr scope f step.body
    | _ => unsupported e.span s!"Unsupported word expression of type {repr e.ty}"

end WordRegion
end WrelaIR
