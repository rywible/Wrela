import WrelaIR.WordGraph

namespace WrelaIR.WordRegion
open WrelaCore WrelaLang

/- Executable semantics for scheduled ParIR. This evaluates registers and
   effects directly, without calling a source evaluator or a backend. -/
private abbrev Word := BitVec 32

def evalBinary (op : WordBin) (signed : Bool) (x y : Word) : Word :=
  let val := fun (w : Word) => if signed then w.toInt else (w.toNat : Int)
  match op with
  | .add => x + y
  | .sub => x - y
  | .mul => x * y
  | .udiv => x / (if y != 0 then y else 1)
  | .band => x &&& y
  | .bor => x ||| y
  | .bxor => x ^^^ y
  | .shl => x <<< (y.toNat % 32)
  | .shr => if signed then x.sshiftRight (y.toNat % 32) else x >>> (y.toNat % 32)
  | .eq => if x == y then 1 else 0
  | .ne => if x != y then 1 else 0
  | .lt => if val x < val y then 1 else 0
  | .le => if val x ≤ val y then 1 else 0
  | .gt => if val x > val y then 1 else 0
  | .ge => if val x ≥ val y then 1 else 0

/-- Native arithmetic for the executable interpreter. Mask the unsigned
    count before signed conversion so even a high-bit count stays in range. -/
def fastBinary (op : WordBin) (signed : Bool) (x y : BitVec 32) : BitVec 32 :=
  let a := UInt32.ofBitVec x
  let b := UInt32.ofBitVec y
  match op with
  | .add => (a + b).toBitVec
  | .sub => (a - b).toBitVec
  | .mul => (a * b).toBitVec
  | .band => (a &&& b).toBitVec
  | .bor => (a ||| b).toBitVec
  | .bxor => (a ^^^ b).toBitVec
  | .shl => (a <<< b).toBitVec
  | .shr => if signed then (a.toInt32 >>> (b % 32).toInt32).toBitVec else (a >>> b).toBitVec
  | k => evalBinary k signed x y

@[csimp] theorem fastBinary_eq : evalBinary = fastBinary := by
  funext op signed x y
  cases op <;> cases signed <;> try rfl
  simp [fastBinary, evalBinary, Int32.toBitVec_shiftRight]
  have h : (y % 32#32).msb = false := by simp [BitVec.msb_eq_decide]; omega
  simp [BitVec.smod_eq,h, show (32#32).msb = false from rfl]

private def portLens (a : PortAddress) (i : Word) :=
  MemLens.u32Lens (if a.input then .input else .output) (a.off + 4*i.toNat)

private structure Frame where
  mem : Mem
  regs : Array Word

private def block (r : WordRegion) (ops : Array WordOp) (lane offsetIndex : Nat) :
    Nat → Nat → Nat → Frame → Option Frame
  | 0, _, _, _ => none
  | depth+1, lo, hi, frame => do
    let mut regs := frame.regs
    let mut m := frame.mem
    let mut cursor := lo
    for pc in [lo:hi] do
      if pc < cursor then continue
      let op ← ops[pc]?
      let value ← match op with
        | .carry start count stop => do
          guard (ops[pc+1]? == some .ordinal)
          let endPc := ops.findIdx fun | .finish j _ => j == pc | _ => false
          guard (endPc < hi)
          let some (.finish _ next) := ops[endPc]? | none
          let mut acc ← regs[start]?
          for k in [:count] do
            if stop && acc.toInt < 0 then break
            regs := (regs.set! pc acc).set! (pc+1) (BitVec.ofNat 32 k)
            let res ← block r ops lane offsetIndex depth (pc+2) endPc ⟨m,regs⟩
            m := res.mem
            regs := res.regs
            if let some (j,off,i,v) := r.effect.stream then
              if j == pc then
                m ← (MemLens.u32Lens .state (off + 4*(← regs[i]?).toNat)).write m (← regs[v]?)
            acc ← regs[next]?
          regs := regs.set! endPc acc
          cursor := endPc+1
          pure acc
        | .ordinal | .finish .. => none
        | .literal n => pure n.toUInt32.toBitVec
        | .lane => pure lane.toUInt32.toBitVec
        | .axis d => pure (offsetIndex / r.width^d % r.width).toUInt32.toBitVec
        | .port a i => (portLens a (← regs[i]?)).read m
        | .load off => (MemLens.u32Lens (if r.copyBack then .scratch else .state) (off+4*lane)).read m
        | .gather off i => (MemLens.u32Lens .state (off + 4*(← regs[i]?).toNat)).read m
        | .binary k s i j => pure (evalBinary k s (← regs[i]?) (← regs[j]?))
        | .choose c i j => regs[if (← regs[c]?) != 0 then i else j]?
      regs := regs.set! pc value
    return ⟨m,regs⟩

def execute (r : WordRegion) (before : Mem) : Option Mem := do
  let mut m := before
  let ops := r.ops.toArray
  let mut regs := Array.replicate ops.size (0 : Word)
  for lane in [:r.card] do
    if r.axes != 0 then
      let mut sums ← r.writes.mapM fun (off,_) => (MemLens.u32Lens .state (off+4*lane)).read m
      for offsetIndex in [:r.width^r.axes] do
        let res ← block r ops lane offsetIndex (ops.size+1) 0 ops.size ⟨m,regs⟩
        regs := res.regs
        sums ← (sums.zip r.writes).mapM fun (v,_,i) => do pure (v + (← regs[i]?))
      for (v,off,_) in sums.zip r.writes do
        m ← (MemLens.u32Lens .scratch (off+4*lane)).write m v
    else
      let res ← block r ops lane 0 (ops.size+1) 0 ops.size ⟨m,regs⟩
      m := res.mem
      regs := res.regs
      if let some i := r.effect.guardReg then
        if (← regs[i]?) == 0 then continue
      for (off,i) in r.writes do
        m ← (MemLens.u32Lens .state (off+4*lane)).write m (← regs[i]?)
      for (a,i,v) in r.effect.ports do
        m ← (portLens a (← regs[i]?)).write m (← regs[v]?)
      for (off,i,v) in r.effect.stores do
        m ← (MemLens.u32Lens .state (off+4*(← regs[i]?).toNat)).write m (← regs[v]?)
  return m

def executeSchedule (rs : List WordRegion) (before : Mem) : Except String Mem := do
  let some tick := tickLens.read before | throw "Missing tick"
  let mut m := before
  for r in rs do
    if r.fires tick.toNat then
      let some next := execute r m | throw s!"Invalid register or address in {r.name} at byte {r.span.byteStart}"
      m := next
  let some result := tickLens.write m (tick + 1) | throw "Cannot commit tick"
  return result

end WrelaIR.WordRegion

namespace WrelaIR
open WrelaCore

/-- Shared evaluator sites are visible even when all comparison bytes match. -/
def referenceKernels : Nat → ParStmt → List String
  | 0, _ => ["<depth limit>"]
  | _, .seqKernel sk => [sk.ownerName]
  | n+1, .clockGate _ body => body.flatMap (referenceKernels n)
  | n+1, .parSpeculate x _ y _ => referenceKernels n x ++ referenceKernels n y
  | _, _ => []

/-- The direct executor takes either a complete list of lowered regions
    or a non-delegating gate program. No source program is available to
    the region interpreter, even on an error path. -/
inductive ScheduledPar where
  | words (first : WordRegion) (rest : List WordRegion)
  | gates (program : ParProg) (noDelegation : program.stmts.flatMap (referenceKernels 8) = [])

def ScheduledPar.step : ScheduledPar → Mem → Except String Mem
  | .words first rest, before => WordRegion.executeSchedule (first :: rest) before
  | .gates program _, before => do
    let some (next,_) := evalParIR program before | throw "Gate evaluation failed"
    return next

def ScheduledPar.references : ScheduledPar → List String
  | .words .. => []
  | .gates program _ => program.stmts.flatMap (referenceKernels 8)

theorem ScheduledPar.no_shared_kernel (s : ScheduledPar) : s.references = [] := by
  cases s with
  | words => rfl
  | gates _ h => exact h

end WrelaIR
