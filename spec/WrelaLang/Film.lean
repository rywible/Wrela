/- Quantized image plane shared by the read-only observer, its exact
   row cache, and the moving agent's optical pages. -/
namespace WrelaLang.Film

def horizontal (w x : Nat) : Int :=
  let d : Int := if w == 0 then 1 else (w : Int)
  (((x : Int) * 2 - d + 1) * 256) / d

def vertical (h y : Nat) : Int :=
  let d : Int := if h == 0 then 1 else (h : Int)
  ((d - 1 - (y : Int) * 2) * 256) / d

structure Tile where
  extent : Nat
  x : Nat
  y : Nat
  deriving Repr, DecidableEq

def columns (spacing : Int) := if spacing == 1 then 8 else 2
def pages (spacing : Int) := 8 * columns spacing * columns spacing
def ordinal (spacing block : Int) := (block % (pages spacing : Int)).toNat

/-- The first page starts on the optical axis. Rows and octets
    wrap independently. Narrow uses the middle 64² of the 128² film. -/
def tile (spacing block : Int) : Tile :=
  let h : Nat := if spacing == 1 then 128 else 16
  let k := columns spacing
  let crop : Nat := if spacing == 1 then 32 else 0
  let i := ordinal spacing block
  ⟨h,crop + ((i + k/2) % k) * 8,crop + ((i / k + 4*k) % (8*k))⟩

def gaze (q : Int) := max (-256) (min 256 q)

def Tile.direction (t : Tile) (yaw pitch : Int) (lane : Nat) : Int × Int × Int :=
  (horizontal t.extent (t.x+lane) + gaze yaw,vertical t.extent t.y + gaze pitch,256)

end WrelaLang.Film
