/- Shared FNV word prefix and eight-slot private tables. All positions
   are computed from the 17 input registers. No data-dependent address
   can point into the next owner's table. -/
import WrelaIR.WordGraph

namespace WrelaIR.WordRegion
open WrelaLang WrelaCore

/-- For power-of-two tables the low word supplies the entire bucket
    index. 435 is the low word of the 64-bit FNV prime. -/
def hashWord (key : Nat) : Build Nat := do
  let mut hash ← literal ((fnv1a64 []).toNat % 4294967296)
  for shift in [0,8,16,24] do
    let b ← binary .band (← binary .shr key (← literal shift)) (← literal 255)
    hash ← binary .mul (← binary .bxor hash b) (← literal 435)
  return hash

namespace Table

/-- A bit per eligible slot. Repeating the mask once allows a wrapped
    probe to use the first set bit starting at the hashed position. -/
def pick (available start : Nat) : Build Nat := do
  let shift ← literal 8
  let twice ← binary .bor available (← binary .shl available shift)
  let tail ← binary .band twice (← binary .shl (← literal 4294967295) start)
  let first ← binary .band tail (← neg tail)
  binary .band (← binary .bor first (← binary .shr first shift)) (← literal 255)

def locate (sp : Span) (ws : Array Nat) (key : Nat) : Build Nat := do
  unless ws.size == HTable8.width do unsupported sp "Incomplete htable8"
  let start ← binary .band (← hashWord key) (← literal 7)
  let octet ← literal 255
  let mut candidates ← binary .band (← binary .bxor ws[0]! octet) octet
  for i in [:HTable8.capacity] do
    let equal ← binary .eq ws[1+i]! key
    candidates ← binary .bor candidates (← binary .shl equal (← literal i))
  pick candidates start

def readSlot (sp : Span) (ws : Array Nat) (key : Nat) (status : Bool) : Build Nat := do
  let chosen ← locate sp ws key
  let present ← binary .band chosen ws[0]!
  let emptyValue ← literal 0
  if status then
    let vacant ← emit (.choose chosen emptyValue (← litI (-1)))
    return ← emit (.choose present (← literal 1) vacant)
  let mut result := emptyValue
  for i in [:HTable8.capacity] do
    let use ← binary .band present (← literal (2^i))
    result ← emit (.choose use ws[1+HTable8.capacity+i]! result)
  return result

def update (sp : Span) (ws : Array Nat) (key value : Nat) : Build (Array Nat) := do
  let chosen ← locate sp ws key
  let mut out := ws.setIfInBounds 0 (← binary .bor ws[0]! chosen)
  for i in [:HTable8.capacity] do
    let use ← binary .band chosen (← literal (2^i))
    let j := 1+i
    let k := j+HTable8.capacity
    out := out.setIfInBounds j (← emit (.choose use key ws[j]!))
    out := out.setIfInBounds k (← emit (.choose use value ws[k]!))
  return out

end Table
end WrelaIR.WordRegion
