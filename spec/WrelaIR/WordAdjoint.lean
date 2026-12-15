/- Integral offline reverse mode. Adjoint words are residues of the signed
   derivative, not derivatives modulo the i32 primal representation. Each
   sample owns one independent lane per modulus. All loops stay in the IR. -/
import WrelaIR.WordAD
import WrelaIR.Residue

namespace WrelaIR.WordAdjoint
open WrelaCore WrelaLang WordRegion WordAD

structure Layout where
  samples : Nat
  inputs : List Nat
  deriving Repr

def Layout.card (s : Layout) := s.samples * Residue.basis.length
def Layout.col (s : Layout) (i : Nat) := 64 + i * s.card * 4
def Layout.dx (s : Layout) (i : Nat) := s.col (s.inputs.length+i)
def Layout.prime (s : Layout) := s.col (2*s.inputs.length)
def Layout.mask (s : Layout) := s.col (2*s.inputs.length + 1)
def Layout.fault (s : Layout) := s.col (2*s.inputs.length + 2)
def Layout.loss (s : Layout) := s.col (2*s.inputs.length + 3)
def Layout.bytes (s : Layout) := s.col (2*s.inputs.length + 4)

structure Window where
  src : Nat
  tests : List Nat
  deriving Inhabited, Repr

/-- A signed or unsigned strict min or max with a passive bound. Compose
    nested min/max paths so that a clamp needs only one stored active bit.
    A shared intermediate with its own downstream use keeps a separate bit. -/
structure Slope where
  active : Bool := false
  window : Option Window := none
  deriving Inhabited, Repr

structure Pullback where
  ops : Array WordOp
  slopes : Array Slope
  masks : List (Nat × Window)

def analyze (graph : List WordOp) (outputs : List Nat) : Option Pullback := do
  let ops := graph.toArray
  let mut slopes : Array Slope := #[]
  for op in graph do
    let kind ← match op with
      | .load _ => pure {active := true : Slope}
      | .literal _ | .lane => pure {}
      | .binary k _ a b => do
        let active := (← slopes[a]?).active || (← slopes[b]?).active
        match k with
        | .add | .sub | .mul => pure {active}
        | .eq | .ne | .lt | .le | .gt | .ge => pure {}
        | _ => none
      | .choose c a b => do
        let .binary k _ x y ← ops[c]? | none
        guard ((k == .lt || k == .gt) && x == a && y == b && !(← slopes[b]?).active)
        let v ← slopes[a]?
        let w := v.window.getD {src := a,tests := []}
        pure {active := v.active, window := some {w with tests := c :: w.tests}}
      | _ => none
    slopes := slopes.push kind
  let mut live := outputs
  let mut masks := []
  for (op,i) in graph.zipIdx.reverse do
    unless live.contains i && (← slopes[i]?).active do continue
    if let some w := (← slopes[i]?).window then
      masks := (i,w) :: masks
      live := w.src :: live
    else live := operands op ++ live
  guard (masks.length ≤ 32)
  return {ops,slopes,masks}

private def bad {α} (s : String) : Build α :=
  throw {code := "E9114",span := default,message := s}

private def useReg (regs : Array Nat) (i : Nat) : Build Nat := do
  let some v := regs[i]? | bad "Missing adjoint operand"
  return v

private def mapped (indices : List (Nat × Nat)) (off : Nat) : Build Nat := do
  let some v := indices.lookup off | bad "Missing adjoint field"
  return v

private def sources (s : Layout) : Build (List (Nat × Nat)) := do
  s.inputs.zipIdx.mapM fun (off,i) => do pure (off,← emit (.load (s.col i)))

/-- Copy a liveness slice into this graph. Earlier writes take precedence
    over memory. An inverse slice can use only checked redirected loads. -/
private def evalOps (count : Nat) (ops : List (WordOp × Nat)) (fields : List (Nat × Nat)) :
    Build (Array Nat) := do
  let mut regs : Array Nat := Array.replicate count 0
  for (op,i) in ops do
    let v ← match op with
      | .literal n => literal n
      | .lane => binary .shr (← emit .lane) (← literal 5)
      | .load off => mapped fields off
      | .binary k sign a b => binary k (← useReg regs a) (← useReg regs b) sign
      | .choose c a b => emit (.choose (← useReg regs c) (← useReg regs a) (← useReg regs b))
      | _ => bad "Unrecognized lane-local adjoint operand"
    unless i < count do bad "Invalid inverse slice index"
    regs := regs.set! i v
  return regs

private def save (off v : Nat) : Build Unit :=
  modify fun g => {g with writes := (off,v) :: g.writes}

private def pack (regs : Array Nat) (masks : List (Nat × Window)) : Build Nat := do
  let mut bits ← literal 0
  for ((_,w),k) in masks.zipIdx do
    let mut flag ← literal 1
    for test in w.tests do flag ← binary .band flag (← useReg regs test)
    bits ← binary .bor bits (← binary .shl flag (← literal k))
  return bits

/-- Unwind the actual source writes in reverse order. Replay on the
    recovered state, OR any difference into a sticky fault, then publish
    the recovered primals and this step's packed tape. -/
private def recover (s : Layout) (m : Model) (d : Pullback) : Build Unit := do
  let after ← sources s
  let mut before := after
  for rule in m.rules do
    let regs ← evalOps (rule.rhs+1) rule.ops before
    let x ← binary .sub (← mapped before rule.off) (← useReg regs rule.rhs)
    before := (rule.off,x) :: before
  let replay ← evalOps d.ops.size m.region.ops.zipIdx before
  let mut fault ← emit (.load s.fault)
  for (off,v) in m.region.writes do
    let diff ← binary .bxor (← mapped after off) (← useReg replay v)
    fault ← binary .bor fault diff
    save (s.col (s.inputs.idxOf off)) (← mapped before off)
  save s.fault fault
  save s.mask (← pack replay d.masks)


/-- Each physical lane reduces its products by the same sequence of
    unsigned operations. All moduli exceed 65024 and fit in 16 bits. -/
structure Ring where
  prime : Nat
  diff : Nat
  low : Nat
  split : Nat
  zero : Nat
  one : Nat
  sign : Nat
  shift : Nat := 0
  deriving Inhabited

private def Ring.reduce (r : Ring) (z : Nat) : Build Nat := do
  let mut v := z
  for _ in [:3] do
    let hi ← binary .shr v r.split
    v ← binary .add (← binary .band v r.low) (← binary .mul r.diff hi)
  emit (.choose (← binary .ge v r.prime) (← binary .sub v r.prime) v)

private def ring (s : Layout) : Build Ring := do
  let p ← emit (.load s.prime)
  let diff ← binary .sub (← literal 65536) p
  let r : Ring := {
    prime := p,diff,low := ← literal 65535,split := ← literal 16,
    zero := ← literal 0, one := ← literal 1, sign := ← literal 2147483648}
  return {r with shift := ← r.reduce (← binary .mul diff diff)}

private def Ring.sub (r : Ring) (x y : Nat) : Build Nat := do
  let a ← emit (.choose (← binary .lt x y) (← binary .add x r.prime) x)
  binary .sub a y

private def Ring.add (r : Ring) (x y : Nat) : Build Nat := do
  let v ← binary .add x y
  emit (.choose (← binary .ge v r.prime) (← binary .sub v r.prime) v)

private def Ring.signed (r : Ring) (x : Nat) : Build Nat := do
  let v ← r.reduce x
  emit (.choose (← binary .ge x r.sign) (← r.sub v r.shift) v)

private def Ring.accum (r : Ring) (dx : Array (Option Nat)) (i delta : Nat) (neg := false) :
    Build (Array (Option Nat)) := do
  let some old := dx[i]? | bad "Invalid derivative edge"
  let value ← if neg then r.sub (old.getD r.zero) delta else
    match old with
    | none => pure delta
    | some x => r.add x delta
  return dx.set! i (some value)

/-- Start at the scalar loss, or at every field written by this dynamics.
    Fields left untouched by a transition propagate an identity term. -/
private def pull (s : Layout) (d : Pullback) (seed : Option Nat)
    (writes : List (Nat × Nat)) : Build Unit := do
  let regs ← evalOps d.ops.size d.ops.toList.zipIdx (← sources s)
  let r ← ring s
  let tape ← if seed.isSome then pure r.zero else emit (.load s.mask)
  if seed.isNone then
    let mismatch ← binary .bxor tape (← pack regs d.masks)
    save s.fault (← binary .bor (← emit (.load s.fault)) mismatch)
  let mut grads := Array.replicate s.inputs.length (none : Option Nat)
  let mut cot := Array.replicate d.ops.size (none : Option Nat)
  if let some output := seed then
    unless d.masks.isEmpty do bad "Terminal clamp needs a separate seed tape"
    save s.loss (← useReg regs output)
    cot ← r.accum cot output r.one
  else
    for (off,j) in s.inputs.zipIdx do
      let x ← emit (.load (s.dx j))
      match writes.lookup off with
      | some i => cot ← r.accum cot i x
      | none => grads := grads.set! j (some x)
  -- The primal has already been numbered. Keep construction of the
  -- arithmetic suffix linear in its instructions.
  modify fun g => {g with nextFresh := some g.ops.length}
  let mut factors := Array.replicate d.ops.size (none : Option Nat)
  for j in [:d.ops.size] do
    let i := d.ops.size-1-j
    let some op := d.ops[i]? | bad "Invalid derivative instruction"
    let some slope := d.slopes[i]? | bad "Missing input dependency"
    unless slope.active do continue
    let some (some z) := cot[i]? | continue
    match op with
    | .load off => grads ← r.accum grads (s.inputs.idxOf off) z
    | .binary k _ a b =>
      match k with
      | .add | .sub =>
        cot ← r.accum cot a z
        cot ← r.accum cot b z (k == .sub)
      | .mul =>
        for (v,w) in [(a,b),(b,a)] do
          let some dep := d.slopes[v]? | bad "Invalid factor"
          unless dep.active do continue
          let some factor := factors[w]? | bad "Missing factor"
          let k ← match factor with
            | some x => pure x
            | none => r.signed (← useReg regs w)
          factors := factors.set! w (some k)
          cot ← r.accum cot v (← r.reduce (← binary .mul z k))
      | _ => bad "Unsupported active derivative"
    | .choose .. =>
      let some ((_,w),k) := d.masks.zipIdx.find? (·.1.1 == i) | bad "Missing clamp tape bit"
      let flag ← binary .band (← binary .shr tape (← literal k)) r.one
      cot ← r.accum cot w.src (← emit (.choose flag z r.zero))
    | _ => bad "Invalid active derivative"
  for (g,j) in grads.toList.zipIdx do save (s.dx j) (g.getD r.zero)

structure Plan where
  storage : Layout
  tapeBits : Nat
  seed : WordRegion
  undo : WordRegion
  vjp : WordRegion

instance : Repr Plan where
  reprPrec p prec :=
    let dump := fun (r : WordRegion) => (r.name,r.card,r.ops,r.writes)
    reprPrec (p.storage,p.tapeBits,dump p.seed,dump p.undo,dump p.vjp) prec

private def region (s : Layout) (sp : Span) (name : String) (build : Build Unit) :
    CheckM WordRegion := do
  let (_,g) ← build.run {}
  let r : WordRegion := {
    name,span := sp,card := s.card,period := 1,ops := g.ops,
    writes := g.writes,requested := g.requested}
  unless r.wellScoped && !r.writes.isEmpty && (r.writes.map Prod.fst).Nodup do
    CheckM.fail "E9114" sp s!"Invalid adjoint region {name}"
  return r

def compile (m : Model) : CheckM Plan := do
  let sp := m.region.span
  let s := Layout.mk m.region.card m.offsets
  unless s.bytes < 2^31 && s.card > 0 && !s.inputs.isEmpty do
    CheckM.fail "E9114" sp "Adjoint storage exceeds the word-addressable range"
  let some d := analyze m.region.ops (m.region.writes.map Prod.snd) |
    CheckM.fail "E9114" sp "Expected integral shears and up to 32 strict passive clamps"
  let some obj := analyze m.objective.ops [m.output] |
    CheckM.fail "E9114" sp "Expected integral objective"
  let seed ← region s sp "terminal" (pull s obj (some m.output) [])
  let undo ← region s sp "recover" (recover s m d)
  let vjp ← region s sp "pullback" (pull s d none m.region.writes)
  return ⟨s,d.masks.length,seed,undo,vjp⟩


def memory (s : Layout) : MemoryLayout :=
  {stateBytes := s.bytes,inputBytes := 64,tableBytes := 64,
   outputBytes := 64,evalBytes := 64,scratchBytes := s.bytes}

def auxiliary (s : Layout) (p : ParProg) : Option ParProg := do
  let name := p.worldName ++ "_Adjoint"
  let mut cols := []
  for (off,i) in s.inputs.zipIdx do
    let some c := p.layout.columns.find? (fun c => c.seg == .state && c.off == off) | none
    cols := ("adjoint." ++ c.colName,s.dx i,DeclTy.u32) ::
            ("primal." ++ c.colName,s.col i,.i32) :: cols
  let controls := [("modulus",s.prime,DeclTy.u32),("mask",s.mask,.u32),
    ("fault",s.fault,.u32),("loss",s.loss,.i32)]
  let columns := (cols.reverse ++ controls).map fun (key,off,ty) =>
    ({colName := key,seg := .state,elemTy := ty,elemBytes := 4,card := s.card,
       off,bytes := 4*s.card} : SoaColumn)
  guard (memory s).valid
  let layout : SoaLayout := {
    worldName := name,columns,pools := [],channels := [],htables := [],coldBanks := [],
    holdSlots := [],usedStateBytes := s.bytes,usedInputBytes := 0,usedTableBytes := 0,
    usedOutputBytes := 0,memLayout := memory s}
  let prog := {p.prog with
    name,probes := [],laws := [],dynamics := [],
    raw := {p.prog.raw with items := []}}
  return {p with worldName := name,prog,layout,stmts := [],refreshHolds := false}

/-- The hardware starts from the terminal primal alone. In particular its
    adjoints, replay accumulator, loss and tape are zero before dispatch. -/
def start (s : Layout) (terminal : Mem) : Option Mem := do
  let mut m := defaultMemLayout (memory s)
  for (off,i) in s.inputs.zipIdx do
    for lane in [:s.samples] do
      let x ← (MemLens.u32Lens .state (off+4*lane)).read terminal
      for k in [:Residue.basis.length] do
        m ← (MemLens.u32Lens .state (s.col i + 4*(lane*Residue.basis.length+k))).write m x
  for lane in [:s.samples] do
    for (p,k) in Residue.basis.zipIdx do
      m ← (MemLens.u32Lens .state (s.prime + 4*(lane*Residue.basis.length+k))).write m (BitVec.ofNat 32 p)
  return m

abbrev Row := Int × List Int

def expected (s : Layout) (ref : Evidence) : Option (List Row) :=
  ref.lanesRev.reverse.mapM fun (loss,grad) => do
    let values ← s.inputs.mapM fun off => do
      let x := (grad.lookup off).getD 0
      guard (x.isInt && 2*x.num.natAbs < Residue.modulus)
      pure x.num
    pure (loss.toInt,values)

private def group (m : Mem) (lane off : Nat) : Option (List Nat) :=
  (List.range Residue.basis.length).mapM fun k => do
    let x ← (MemLens.u32Lens .state (off+4*(lane*Residue.basis.length+k))).read m
    pure x.toNat

private def uniform (m : Mem) (lane off : Nat) : Option Nat := do
  let xs ← group m lane off
  let x ← xs.head?
  guard (xs.all (· == x))
  return x

/-- Decode all coefficients. Check all reconstructed primal replicas,
    residue lane identities, branch agreement, replay and tick. -/
def readback (p : Plan) (initial : Mem) (bytes : ByteArray) : Option (Nat × List Row) := do
  let s := p.storage
  guard (bytes.size == s.bytes)
  let m : Mem := {initial with state := bytes}
  let tick ← tickLens.read m
  let result ← (List.range s.samples).mapM fun lane => do
    guard ((← group m lane s.prime) == Residue.basis)
    guard ((← uniform m lane s.fault) == 0 && (← uniform m lane s.mask) < 2^p.tapeBits)
    let loss := (BitVec.ofNat 32 (← uniform m lane s.loss)).toInt
    let grad ← s.inputs.zipIdx.mapM fun (off,j) => do
      let x ← (MemLens.u32Lens .state (off+4*lane)).read initial
      guard ((← uniform m lane (s.col j)) == x.toNat)
      Residue.decode (← group m lane (s.dx j))
    pure (loss,grad)
  return (tick.toNat,result)

end WrelaIR.WordAdjoint
