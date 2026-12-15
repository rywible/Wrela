/- Integer reaction accounting. Formula counts are mathematical integers
   until the full candidate has passed the reservation and width checks.
   No program is classified as certified merely for using the same names. -/
import Std

namespace WrelaVerify.S3

structure Inventory where
  wood : Int
  coke : Int
  air : Int
  gas : Int
  water : Int
  oxide : Int
  iron : Int
  alloy : Int
  heat : Int
  deriving Repr, DecidableEq

structure Extents where
  burn : Int
  char : Int
  carbon : Int
  reduce : Int
  bind : Int
  deriving Repr, DecidableEq

structure Atoms where
  h : Int
  c : Int
  o : Int
  fe : Int
  deriving Repr, DecidableEq

def count (a : Inventory) : Atoms :=
  ⟨2*(a.wood+a.water),a.wood+a.coke+a.gas+a.alloy,
   a.wood+2*a.air+2*a.gas+a.water+3*a.oxide,2*a.oxide+a.iron⟩

def capacity (a : Inventory) (wall : Int) :=
  wall + 4*a.wood+a.coke+2*a.air+3*a.gas+3*a.water+5*a.oxide+a.iron+a.alloy

def chemical (a : Inventory) := 80*a.wood + 60*(a.coke+a.alloy) + 12000*a.iron

def energy (a : Inventory) := chemical a + a.heat

def evolve (a : Inventory) (x : Extents) (received : Int) : Inventory :=
  { wood := a.wood-x.burn-x.char
    coke := a.coke+x.char-x.carbon-3*x.reduce-x.bind
    air := a.air-x.burn-x.carbon
    gas := a.gas+x.burn+x.carbon+3*x.reduce
    water := a.water+x.burn+x.char
    oxide := a.oxide-2*x.reduce
    iron := a.iron+4*x.reduce
    alloy := a.alloy+x.bind
    heat := a.heat+received+80*x.burn+20*x.char+60*x.carbon-47820*x.reduce }

theorem elements (a : Inventory) (x : Extents) (q : Int) :
    count (evolve a x q) = count a := by
  simp only [count,evolve,Atoms.mk.injEq]
  omega

theorem heat_capacity (a : Inventory) (x : Extents) (q wall : Int) :
    capacity (evolve a x q) wall = capacity a wall := by
  simp only [capacity,evolve]
  omega

theorem first_law (a : Inventory) (x : Extents) (q : Int) :
    energy (evolve a x q) = energy a + q := by
  simp only [energy,chemical,evolve]
  omega

/-- The closed path char + carbon and the direct path include heat. -/
theorem alternate (a : Inventory) (k : Int) :
    evolve (evolve a ⟨0,k,0,0,0⟩ 0) ⟨0,0,k,0,0⟩ 0 =
      evolve a ⟨k,0,0,0,0⟩ 0 := by
  simp only [evolve,Inventory.mk.injEq]
  omega

def fits (a : Inventory) : Prop :=
  0 ≤ a.wood ∧ a.wood ≤ 32 ∧ 0 ≤ a.coke ∧ a.coke ≤ 32 ∧
  0 ≤ a.air ∧ a.air ≤ 32 ∧ 0 ≤ a.gas ∧ a.gas ≤ 32 ∧
  0 ≤ a.water ∧ a.water ≤ 32 ∧ 0 ≤ a.oxide ∧ a.oxide ≤ 32 ∧
  0 ≤ a.iron ∧ a.iron ≤ 32 ∧ 0 ≤ a.alloy ∧ a.alloy ≤ 32 ∧
  0 ≤ a.heat ∧ a.heat < 2^30

def permitted (a : Inventory) (x : Extents) (q : Int) : Prop :=
  fits a ∧ 0 ≤ a.heat+q ∧ a.heat+q < 2^30 ∧
  0 ≤ x.burn ∧ 0 ≤ x.char ∧ 0 ≤ x.carbon ∧ 0 ≤ x.reduce ∧ 0 ≤ x.bind ∧
  x.burn+x.char ≤ a.wood ∧ x.burn+x.carbon ≤ a.air ∧
  x.carbon + 3*x.reduce + x.bind ≤ a.coke ∧ 2*x.reduce ≤ a.oxide ∧
  47820*x.reduce ≤ a.heat+q ∧ 8*(x.bind+a.alloy) ≤ a.iron ∧
  fits (evolve a x q)

instance (a : Inventory) : Decidable (fits a) := by unfold fits; infer_instance
instance (a : Inventory) (x : Extents) (q : Int) : Decidable (permitted a x q) := by
  unfold permitted
  infer_instance

def commit (a : Inventory) (x : Extents) (q : Int) : Option Inventory :=
  if permitted a x q then some (evolve a x q) else none

theorem commit_safe {a b : Inventory} {x : Extents} {q : Int}
    (accepted : commit a x q = some b) :
    fits b ∧ count b = count a ∧ energy b = energy a + q ∧
    x.carbon + 3*x.reduce + x.bind ≤ a.coke ∧ 47820*x.reduce ≤ a.heat+q := by
  unfold commit at accepted
  split at accepted
  · rename_i ok
    obtain ⟨_,_,_,_,_,_,_,_,_,_,coke,_,cost,_,size⟩ := ok
    cases accepted
    exact ⟨size,elements a x q,first_law a x q,coke,cost⟩
  · contradiction

theorem widths {a : Inventory} (ok : fits a) {wall : Int} (fixed : 8 ≤ wall ∧ wall ≤ 32768-640) :
    8 ≤ capacity a wall ∧ capacity a wall ≤ 32768 ∧
    0 ≤ chemical a ∧ chemical a ≤ 390400 ∧ 0 ≤ energy a ∧ energy a < 2^31 := by
  unfold fits at ok
  simp only [capacity,energy,chemical]
  omega

inductive Sequence : Inventory → Inventory → Int → Prop
  | nil (a) : Sequence a a 0
  | more {a b c x net q} (earlier : Sequence a b net) (next : commit b x q = some c) :
    Sequence a c (net+q)

theorem history {a b : Inventory} {q : Int} (h : Sequence a b q) :
    count b = count a ∧ energy b = energy a+q := by
  induction h with
  | nil => simp
  | more earlier next ih =>
    obtain ⟨_,ne,ee,_,_⟩ := commit_safe next
    exact ⟨ne.trans ih.1,by omega⟩

theorem closed_cycle {a b : Inventory} {q : Int} (h : Sequence a b q)
    (same : chemical b = chemical a) :
    b.heat - a.heat = q := by
  have e := (history h).2
  unfold energy at e
  omega

end WrelaVerify.S3
