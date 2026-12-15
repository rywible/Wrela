import WrelaCore.MemRegion

namespace WrelaLang
open WrelaCore

/-- Canonical FNV-1a 64-bit byte-list hash. -/
def fnv1a64 (bs : List UInt8) : UInt64 :=
  UInt64.ofNat (stateHashBytes (ByteArray.mk bs.toArray)).toNat

namespace HTable

/-- First matching key or empty cell. The storage representation is
    supplied by the caller. A failed probe never chooses a victim. -/
def probe (cap : Nat) (stop : Nat → Bool) : Nat → Nat → Option Nat
  | 0, _ => none
  | left+1, cursor =>
    let i := cursor % cap
    if stop i then some i else probe cap stop left (cursor+1)

def locate (cap bound : Nat) (key : List UInt8)
    (occupied same : Nat → Bool) : Option Nat :=
  if cap == 0 then none
  else probe cap (fun i => !occupied i || same i) bound (fnv1a64 key).toNat

end HTable

/- The small inline representation of an i32 → i32 HTable occupies a
    single field element. An entire value is copied on assignment. -/
namespace HTable8

abbrev Words := List UInt32
def capacity : Nat := 8
def width : Nat := 1 + 2 * capacity
def empty : Words := List.replicate width 0

def bits (x : Int) : UInt32 := UInt32.ofNat (x % 4294967296).toNat

def flag (i : Nat) : UInt32 := 1 <<< UInt32.ofNat i
def word (ws : Words) (i : Nat) : UInt32 := ws[i]?.getD 0
def occupied (ws : Words) (i : Nat) : Bool := (word ws 0).toBitVec.getLsbD i
def keyAt (ws : Words) (i : Nat) : UInt32 := word ws (1+i)
def valueAt (ws : Words) (i : Nat) : UInt32 := word ws (1+capacity+i)

def slot (ws : Words) (key : UInt32) : Option Nat :=
  HTable.locate capacity capacity (encodeLEBytes 4 key.toNat)
    (occupied ws) (fun i => keyAt ws i == key)

/-- 1 for a hit, 0 for a vacant position and −1 for a full miss.
    The distinction matters for present zeroes and for failed updates. -/
def status (ws : Words) (key : UInt32) : Int :=
  (slot ws key).elim (-1) (fun i => if occupied ws i then 1 else 0)

def lookup (ws : Words) (key : UInt32) : UInt32 :=
  (slot ws key).elim 0 (fun i => if occupied ws i then valueAt ws i else 0)

def commit (ws : Words) (i : Nat) (key value : UInt32) : Words :=
  ((ws.set 0 (word ws 0 ||| flag i)).set (1+i) key).set (1+capacity+i) value

def put (ws : Words) (key value : UInt32) : Words :=
  (slot ws key).elim ws (fun i => commit ws i key value)

end HTable8
end WrelaLang
