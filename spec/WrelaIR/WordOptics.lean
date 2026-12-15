/- Integer pinhole optics lowered to the same structured registers as
   ordinary dynamics. Each lane owns four consecutive storage words. -/
import WrelaIR.WordScalar

namespace WrelaIR.WordRegion
open WrelaLang WrelaCore

/-- Both callers divide by a positive integer norm. The absolute ratio
    is at most 511. The largest normal component is at most 2^22,
    so even 511 times the length fits an unsigned word. Complementing
    on both sides implements floor division of negative numerators. -/
private def ratio (x d : Nat) : Build Nat := do
  let sign ← binary .shr x (← literal 31) true
  let a ← binary .bxor x sign
  let q ← repeatWord (← literal 0) 9 false fun acc i => do
    let bit ← binary .shl (← literal 1) (← binary .sub (← literal 8) i)
    let trial ← binary .bor acc bit
    emit (.choose (← binary .le (← binary .mul d trial) a) trial acc)
  binary .bxor q sign

private def litChannel (amb num den fogDiv light fog : Nat) : Build Nat := do
  let brightness ← quotient (← binary .mul light (← literal num)) den
  let val ← binary .sub (← binary .add (← literal amb) brightness) (← quotient fog fogDiv)
  extremum true (← literal 255) (← extremum false (← literal 0) val)

def luma (r g b : Nat) : Build Nat := do
  quotient (← binary .add (← binary .add r b) (← binary .add g g)) 4

/-- Same finite query set as shadeRayExactRGB on a hit. On a miss the
    predicated normal is discarded. Nothing from that branch reaches
    storage or the screen. -/
def shadeRay (sp : Span) (sh : ShapeDecl) (x y z dx dy dz : Nat)
    (originBound : Nat := 32768) : Build (Nat × Nat × Nat × Nat) := do
  let scene := resolveShape sh
  let some maxDist := distanceBound (originBound + rayLimit + 4) scene | unsupported sp "Unbounded normal computation"
  let unit ← literal 256
  let len ← extremum false (← literal 1) (← shortNorm dx dy dz 11)
  let a ← ratio (← binary .mul dx unit) len
  let b ← ratio (← binary .mul dy unit) len
  let c ← ratio (← binary .mul dz unit) len
  let hit ← march sp sh x y z a b c 32 originBound
  let floorReg ← literal 0
  let t ← extremum false hit floorReg
  let hx ← binary .add x (← quotient (← binary .mul a t) 256)
  let hy ← binary .add y (← quotient (← binary .mul b t) 256)
  let hz ← binary .add z (← quotient (← binary .mul c t) 256)
  let eps ← literal 4
  let nx ← binary .sub (← distanceCode (← binary .add hx eps) hy hz scene)
    (← distanceCode (← binary .sub hx eps) hy hz scene)
  let ny ← binary .sub (← distanceCode hx (← binary .add hy eps) hz scene)
    (← distanceCode hx (← binary .sub hy eps) hz scene)
  let nz ← binary .sub (← distanceCode hx hy (← binary .add hz eps) scene)
    (← distanceCode hx hy (← binary .sub hz eps) scene)
  let nLen ← if maxDist < 16384 then shortNorm nx ny nz 16 else length3 nx ny nz 23
  let dot ← binary .sub (← binary .add (← binary .mul nx (← literal 148))
    (← binary .mul ny (← literal 180))) (← binary .mul nz (← literal 108))
  let lambert ← quotient (← ratio (← extremum false floorReg dot)
    (← extremum false nLen (← literal 1))) 2
  let fog ← extremum true (← literal 120) (← quotient t 32)
  let r ← litChannel 42 1 1 2 lambert fog
  let g ← litChannel 42 5 4 3 lambert fog
  let b ← litChannel 66 3 4 4 lambert fog
  return (← binary .lt hit floorReg true, r, g, b)

private def rayLuma (sp : Span) (sh : ShapeDecl) (x y z dx dy sky : Nat) : Build Nat := do
  let (miss, r, g, b) ← shadeRay sp sh x y z dx dy (← literal 256)
  emit (.choose miss sky (← luma r g b))

private def gazeOffset (v : Nat) : Build Nat := do
  extremum false (← litI (-256)) (← extremum true (← literal 256) v)

def lowerOpticalBlock (env : Env) (sp : Span) (off : Nat) (args : List TypedExpr) : Build Unit := do
  let [.var _ _ _ _ name,origin,lens,block] := args | unsupported sp "Missing lens or pose"
  let some sh := env.p.prog.raw.items.findSome? (fun
    | .shapeDecl a => if a.name == name then some a else none
    | _ => none) | unsupported sp "Missing optical shape"
  let vec := fun (path : String) (e : TypedExpr) (component : String) =>
    lowerExpr {env.child path with component} 64 e
  let x ← vec "arg1" origin "x"
  let y ← vec "arg1" origin "y"
  let z ← vec "arg1" origin "z"
  let yaw ← gazeOffset (← vec "arg2" lens "x")
  let pitch ← gazeOffset (← vec "arg2" lens "y")
  let narrow ← binary .eq (← vec "arg2" lens "z") (← literal 1)
  let ordinal ← lowerExpr (env.child "arg3") 64 block
  let pick := fun (a b : Nat) => emit (.choose narrow a b)
  let crop ← pick (← literal 32) (← literal 0)
  let col ← binary .band (← binary .add ordinal (← pick (← literal 4) (← literal 1)))
    (← pick (← literal 7) (← literal 1))
  let x0 ← binary .add crop (← binary .mul col (← literal 8))
  let row ← binary .shr ordinal (← pick (← literal 3) (← literal 1))
  let iy ← binary .add crop (← binary .band (← binary .add row (← pick (← literal 32) (← literal 8)))
    (← pick (← literal 63) (← literal 15)))
  let skyChannel := fun (base scale : Nat) => do
    let product ← binary .mul iy (← literal scale)
    binary .add (← literal base) (← pick (← quotient product 128) (← quotient product 16))
  let sky ← luma (← skyChannel 24 32) (← skyChannel 36 48) (← skyChannel 64 96)
  let step ← pick (← literal 4) (← literal 32)
  let bias ← pick (← literal 254) (← literal 240)
  let dy ← binary .add pitch (← binary .sub bias (← binary .mul iy step))
  let base ← pairIndex 0 4
  let _ ← repeatWord (← literal 0) 8 false fun acc j => do
    let dx ← binary .add yaw (← binary .sub (← binary .mul (← binary .add x0 j) step) bias)
    let sample ← rayLuma sp sh x y z dx dy sky
    let index ← binary .add base (← quotient j 2)
    -- The odd iteration completes the pair. No other lane or read
    -- observes the provisional contents of this lane-owned word.
    let word ← binary .bor acc (← binary .shl sample (← literal 16))
    modify fun g => {g with effect := {g.effect with stream := some (acc,off,index,word)}}
    return sample
  return ()

end WrelaIR.WordRegion
